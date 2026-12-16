use std::cell::Cell;
use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use governor::{DefaultDirectRateLimiter, Quota, RateLimiter};
use rustc_hash::FxHashSet;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::warn;
use xai_safety_label_store::types::safety_label_metas;
use xai_visibility_filtering_proto as vf_pb;

use super::encoded::EncodedLabelMap;
use super::metrics::LabelMetrics;
use super::remote::{RemoteLabels, TwemcacheRead};
use super::source::label_is_live;

fn is_served_label(label_type: i32, label: &vf_pb::SafetyLabel, now_ms: i64) -> bool {
    static DECODED: LazyLock<FxHashSet<i32>> = LazyLock::new(|| {
        safety_label_metas()
            .iter()
            .map(|meta| i32::from(meta.label_type))
            .collect()
    });
    DECODED.contains(&label_type) && label_is_live(label.expires_at_msec, now_ms)
}

fn label_serving_equal(a: &vf_pb::SafetyLabel, b: &vf_pb::SafetyLabel) -> bool {
    let vf_pb::SafetyLabel {
        score,
        applicable_users,
        holdback_experiment,
        source,
        created_at_msec: _,
        expires_at_msec,
        applicable_countries,
        safety_label_source,
    } = a;
    score == &b.score
        && applicable_users == &b.applicable_users
        && holdback_experiment == &b.holdback_experiment
        && source == &b.source
        && expires_at_msec == &b.expires_at_msec
        && applicable_countries == &b.applicable_countries
        && safety_label_source == &b.safety_label_source
}

fn serving_labels_equal(
    a: &HashMap<i32, vf_pb::SafetyLabel>,
    b: &HashMap<i32, vf_pb::SafetyLabel>,
    now_ms: i64,
) -> bool {
    let mut count_a = 0usize;
    for (&k, v) in a {
        if is_served_label(k, v, now_ms) {
            if !b.get(&k).is_some_and(|bv| {
                label_is_live(bv.expires_at_msec, now_ms) && label_serving_equal(v, bv)
            }) {
                return false;
            }
            count_a += 1;
        }
    }
    let count_b = b
        .iter()
        .filter(|&(&k, v)| is_served_label(k, v, now_ms))
        .count();
    count_a == count_b
}

const MAX_KEYS_PER_SEC: u32 = 50;
const CONCURRENCY: usize = 4;
const CHECK_TIMEOUT: Duration = Duration::from_millis(100);
const MISMATCH_LOGS_PER_SEC: u32 = 5;

const AGE_LE_30S: Duration = Duration::from_secs(30);
const AGE_LE_300S: Duration = Duration::from_secs(300);
const AGE_LE_1800S: Duration = Duration::from_secs(1800);

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum ConsistencyClass {
    AllEqual,
    #[strum(serialize = "l1_differs")]
    L1Differs,
    TwemcacheDiffers,
    ManhattanDiffers,
    AllDiffer,
    TwemcacheMissMatch,
    TwemcacheMissMismatch,
    Failed,
}

impl ConsistencyClass {
    fn is_mismatch(self) -> bool {
        matches!(
            self,
            Self::L1Differs
                | Self::TwemcacheDiffers
                | Self::ManhattanDiffers
                | Self::AllDiffer
                | Self::TwemcacheMissMismatch
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum L1AgeBucket {
    #[strum(serialize = "le_30s")]
    Le30s,
    #[strum(serialize = "30s_300s")]
    From30sTo300s,
    #[strum(serialize = "300s_1800s")]
    From300sTo1800s,
    #[strum(serialize = "gt_1800s")]
    Gt1800s,
}

impl L1AgeBucket {
    fn of(age: Duration) -> Self {
        if age <= AGE_LE_30S {
            Self::Le30s
        } else if age <= AGE_LE_300S {
            Self::From30sTo300s
        } else if age <= AGE_LE_1800S {
            Self::From300sTo1800s
        } else {
            Self::Gt1800s
        }
    }
}

pub(crate) struct ConsistencyChecker {
    sample_one_in: NonZeroU64,
    rate_limiter: DefaultDirectRateLimiter,
    log_limiter: Arc<DefaultDirectRateLimiter>,
    in_flight: Arc<Semaphore>,
    remote: Arc<dyn RemoteLabels>,
    now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
    metrics: LabelMetrics,
}

impl ConsistencyChecker {
    pub(crate) fn new(
        sample_one_in: u64,
        remote: Arc<dyn RemoteLabels>,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: LabelMetrics,
    ) -> Option<Self> {
        let sample_one_in = NonZeroU64::new(sample_one_in)?;
        let per_second = |n| {
            RateLimiter::direct(Quota::per_second(
                NonZeroU32::new(n).unwrap_or(NonZeroU32::MIN),
            ))
        };
        Some(Self {
            sample_one_in,
            rate_limiter: per_second(MAX_KEYS_PER_SEC),
            log_limiter: Arc::new(per_second(MISMATCH_LOGS_PER_SEC)),
            in_flight: Arc::new(Semaphore::new(CONCURRENCY)),
            remote,
            now_ms,
            metrics,
        })
    }

    fn try_admit(&self) -> Option<OwnedSemaphorePermit> {
        thread_local! {
            static SAMPLE_COUNTER: Cell<u64> = const { Cell::new(0) };
        }
        let sampled = SAMPLE_COUNTER.with(|c| {
            let next = c.get().wrapping_add(1);
            c.set(next);
            next.is_multiple_of(self.sample_one_in.get())
        });
        if !sampled {
            return None;
        }
        if self.rate_limiter.check().is_err() {
            self.metrics.consistency_check_dropped("rate_limited");
            return None;
        }
        let Ok(permit) = Arc::clone(&self.in_flight).try_acquire_owned() else {
            self.metrics.consistency_check_dropped("in_flight_full");
            return None;
        };
        Some(permit)
    }

    pub(crate) fn maybe_sample(
        &self,
        tweet_id: u64,
        served: &Arc<vf_pb::SafetyLabelMap>,
        l1_age: Duration,
    ) {
        let Some(permit) = self.try_admit() else {
            return;
        };
        let served = Arc::clone(served);
        self.spawn_check(permit, tweet_id, l1_age, move || served);
    }

    pub(crate) fn maybe_sample_encoded(
        &self,
        tweet_id: u64,
        served: Option<&EncodedLabelMap>,
        l1_age: Duration,
    ) {
        let Some(permit) = self.try_admit() else {
            return;
        };
        let served = served.cloned();
        self.spawn_check(permit, tweet_id, l1_age, move || {
            Arc::new(served.map_or_else(vf_pb::SafetyLabelMap::default, |e| e.decode_proto()))
        });
    }

    fn spawn_check(
        &self,
        permit: OwnedSemaphorePermit,
        tweet_id: u64,
        l1_age: Duration,
        materialize: impl FnOnce() -> Arc<vf_pb::SafetyLabelMap> + Send + 'static,
    ) {
        let remote = Arc::clone(&self.remote);
        let now_ms = Arc::clone(&self.now_ms);
        let metrics = self.metrics.clone();
        let log_limiter = Arc::clone(&self.log_limiter);
        tokio::spawn(async move {
            let _permit = permit;
            let served = materialize();
            let (twemcache, manhattan) = remote
                .read_for_consistency_check(tweet_id, CHECK_TIMEOUT)
                .await;
            let now = now_ms();
            let class = classify(&served, &twemcache, manhattan.as_ref(), now);
            metrics.consistency_check_key(class, L1AgeBucket::of(l1_age));
            if class.is_mismatch()
                && let Some(mh) = &manhattan
            {
                record_lag(&served, &twemcache, mh, now, &metrics);
                if log_limiter.check().is_ok() {
                    let tc_ids = match &twemcache {
                        TwemcacheRead::Hit(tc) => Some(live_label_types(tc, now)),
                        TwemcacheRead::Miss | TwemcacheRead::Failed => None,
                    };
                    warn!(
                        tweet_id,
                        class = <&'static str>::from(class),
                        l1_age_ms = u64::try_from(l1_age.as_millis()).unwrap_or(u64::MAX),
                        l1 = ?live_label_types(&served, now),
                        twemcache = ?tc_ids,
                        manhattan = ?live_label_types(mh, now),
                        "safety label L1 consistency mismatch"
                    );
                }
            }
        });
    }
}

fn classify(
    l1: &vf_pb::SafetyLabelMap,
    twemcache: &TwemcacheRead,
    manhattan: Option<&vf_pb::SafetyLabelMap>,
    now_ms: i64,
) -> ConsistencyClass {
    let Some(mh) = manhattan else {
        return ConsistencyClass::Failed;
    };
    match twemcache {
        TwemcacheRead::Failed => ConsistencyClass::Failed,
        TwemcacheRead::Miss => {
            if serving_labels_equal(&l1.labels, &mh.labels, now_ms) {
                ConsistencyClass::TwemcacheMissMatch
            } else {
                ConsistencyClass::TwemcacheMissMismatch
            }
        }
        TwemcacheRead::Hit(tc) => {
            match (
                serving_labels_equal(&l1.labels, &mh.labels, now_ms),
                serving_labels_equal(&tc.labels, &mh.labels, now_ms),
            ) {
                (true, true) => ConsistencyClass::AllEqual,
                (false, true) => ConsistencyClass::L1Differs,
                (true, false) => ConsistencyClass::TwemcacheDiffers,
                (false, false) => {
                    if serving_labels_equal(&l1.labels, &tc.labels, now_ms) {
                        ConsistencyClass::ManhattanDiffers
                    } else {
                        ConsistencyClass::AllDiffer
                    }
                }
            }
        }
    }
}

fn record_lag(
    l1: &vf_pb::SafetyLabelMap,
    twemcache: &TwemcacheRead,
    manhattan: &vf_pb::SafetyLabelMap,
    now_ms: i64,
    metrics: &LabelMetrics,
) {
    let has_live = |map: &vf_pb::SafetyLabelMap, lt| {
        map.labels
            .get(&lt)
            .is_some_and(|l| label_is_live(l.expires_at_msec, now_ms))
    };
    for (&lt, label) in &manhattan.labels {
        if !is_served_label(lt, label, now_ms) {
            continue;
        }
        let Some(lag_ms) = label
            .created_at_msec
            .and_then(|c| now_ms.checked_sub(c))
            .filter(|&d| d >= 0)
        else {
            continue;
        };
        let lag_ms = lag_ms as f64;
        if !has_live(l1, lt) {
            metrics.consistency_lag_ms("l1", lag_ms);
        }
        if let TwemcacheRead::Hit(tc) = twemcache
            && !has_live(tc, lt)
        {
            metrics.consistency_lag_ms("twemcache", lag_ms);
        }
    }
}

fn live_label_types(map: &vf_pb::SafetyLabelMap, now_ms: i64) -> Vec<i32> {
    let mut ids: Vec<i32> = map
        .labels
        .iter()
        .filter(|&(&k, v)| is_served_label(k, v, now_ms))
        .map(|(&k, _)| k)
        .collect();
    ids.sort_unstable();
    ids
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::future::pending;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use quanta::{Clock, Mock};
    use tonic::async_trait;
    use xai_cache::{KVCacheError, Key, Value};
    use xai_manhattan::ManhattanError;
    use xai_x_thrift::servo_repo::{CachedValue, CachedValueStatus};
    use xai_x_thrift::tweet_safety_label::{SafetyLabel, SafetyLabelType};

    use super::*;
    use crate::decode::RawSafetyLabel;
    use crate::decode::tests::{cached_value_found_mval, minimal_mval, mval_with_score, raw_label};
    use crate::remote::{
        CacheOpResult, CacheRead, CacheWarmer, FetchResult, ManhattanLabelFetcher, RemoteSource,
        WarmFetcher, cache_key,
    };
    use crate::source::SafetyLabelSource;
    use crate::testing::{RecordedStats, cached_value_not_found, mval, settle};

    fn lbl(score: Option<f64>, created: Option<i64>, expires: Option<i64>) -> vf_pb::SafetyLabel {
        vf_pb::SafetyLabel {
            score,
            created_at_msec: created,
            expires_at_msec: expires,
            ..vf_pb::SafetyLabel::default()
        }
    }

    fn map(
        entries: impl IntoIterator<Item = (SafetyLabelType, vf_pb::SafetyLabel)>,
    ) -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap {
            labels: entries
                .into_iter()
                .map(|(lt, l)| (i32::from(lt), l))
                .collect(),
        }
    }

    #[derive(Default)]
    struct FakeBackends {
        cache: Mutex<HashMap<Key, CacheOpResult<Option<Value>>>>,
        mh: Mutex<HashMap<u64, Result<Vec<RawSafetyLabel>, String>>>,
        mh_reads: AtomicUsize,
        warmed: AtomicUsize,
        cache_hanging: AtomicBool,
        mh_hanging: AtomicBool,
    }

    #[async_trait]
    impl CacheRead for FakeBackends {
        async fn multi_get(&self, keys: &[Key]) -> HashMap<Key, CacheOpResult<Option<Value>>> {
            if self.cache_hanging.load(Ordering::SeqCst) {
                pending::<()>().await;
            }
            let guard = self.cache.lock().unwrap();
            keys.iter()
                .map(|k| (k.clone(), guard.get(k).cloned().unwrap_or(Ok(None))))
                .collect()
        }
    }

    #[async_trait]
    impl ManhattanLabelFetcher for FakeBackends {
        async fn fetch_labels(&self, ids: &[u64]) -> Result<Vec<FetchResult>, ManhattanError> {
            self.mh_reads.fetch_add(ids.len(), Ordering::SeqCst);
            if self.mh_hanging.load(Ordering::SeqCst) {
                pending::<()>().await;
            }
            let guard = self.mh.lock().unwrap();
            Ok(ids
                .iter()
                .map(|id| match guard.get(id) {
                    Some(Ok(items)) => Ok(items.clone()),
                    Some(Err(msg)) => Err(ManhattanError::NativeProtocol(msg.clone())),
                    None => Ok(Vec::new()),
                })
                .collect())
        }
    }

    #[async_trait]
    impl WarmFetcher for FakeBackends {
        async fn fetch(&self, ids: &[u64]) -> usize {
            self.warmed.fetch_add(ids.len(), Ordering::SeqCst);
            0
        }
    }

    fn harness(
        now_ms: i64,
        with_cache: bool,
        budget: Option<u32>,
        sample_one_in: u64,
    ) -> (
        SafetyLabelSource,
        Arc<FakeBackends>,
        Arc<RecordedStats>,
        Arc<Mock>,
    ) {
        let (clock, mock) = Clock::mock();
        let stats = Arc::new(RecordedStats::default());
        let metrics = LabelMetrics::new(Some(Arc::clone(&stats) as _));
        let backends = Arc::new(FakeBackends::default());
        let mut remote = RemoteSource::new(
            with_cache.then(|| Arc::clone(&backends) as _),
            with_cache.then(|| CacheWarmer::spawn(Arc::clone(&backends) as _, metrics.clone())),
            Arc::clone(&backends) as _,
            metrics.clone(),
        );
        if let Some(budget) = budget {
            remote = remote.with_outage_budget(budget);
        }
        let source = SafetyLabelSource::with_clocks(
            Arc::new(remote),
            Some(64),
            clock,
            Arc::new(move || now_ms),
            metrics,
        )
        .with_invalidation_ttl(Some(Duration::from_secs(3600)))
        .with_consistency_check(sample_one_in);
        source.set_invalidation_healthy(true);
        (source, backends, stats, mock)
    }

    #[test]
    fn classify_buckets_and_lag() {
        for (age_ms, expected) in [
            (0, L1AgeBucket::Le30s),
            (30_000, L1AgeBucket::Le30s),
            (30_001, L1AgeBucket::From30sTo300s),
            (300_000, L1AgeBucket::From30sTo300s),
            (300_001, L1AgeBucket::From300sTo1800s),
            (1_800_000, L1AgeBucket::From300sTo1800s),
            (1_800_001, L1AgeBucket::Gt1800s),
        ] {
            assert_eq!(L1AgeBucket::of(Duration::from_millis(age_ms)), expected);
        }

        let now = 100_000;
        let a = map([(SafetyLabelType::SPAM, lbl(Some(0.5), None, None))]);
        let b = map([(SafetyLabelType::SPAM, lbl(Some(0.9), None, None))]);
        let c = map([(SafetyLabelType::ABUSIVE, lbl(Some(1.0), None, None))]);
        for (tc, mh, expected) in [
            (
                TwemcacheRead::Hit(a.clone()),
                Some(&a),
                ConsistencyClass::AllEqual,
            ),
            (
                TwemcacheRead::Hit(b.clone()),
                Some(&b),
                ConsistencyClass::L1Differs,
            ),
            (
                TwemcacheRead::Hit(b.clone()),
                Some(&a),
                ConsistencyClass::TwemcacheDiffers,
            ),
            (
                TwemcacheRead::Hit(a.clone()),
                Some(&b),
                ConsistencyClass::ManhattanDiffers,
            ),
            (
                TwemcacheRead::Hit(b.clone()),
                Some(&c),
                ConsistencyClass::AllDiffer,
            ),
            (
                TwemcacheRead::Miss,
                Some(&a),
                ConsistencyClass::TwemcacheMissMatch,
            ),
            (
                TwemcacheRead::Miss,
                Some(&b),
                ConsistencyClass::TwemcacheMissMismatch,
            ),
            (TwemcacheRead::Failed, Some(&a), ConsistencyClass::Failed),
            (
                TwemcacheRead::Hit(a.clone()),
                None,
                ConsistencyClass::Failed,
            ),
        ] {
            assert_eq!(classify(&a, &tc, mh, now), expected);
        }

        let l1 = map([
            (
                SafetyLabelType::SPAM,
                lbl(Some(0.5), Some(90_000), Some(now + 1_000)),
            ),
            (SafetyLabelType::BOUNCE, lbl(None, Some(80_000), Some(now))),
        ]);
        let tc = map([(
            SafetyLabelType::SPAM,
            lbl(Some(0.5), Some(95_000), Some(now + 1_000)),
        )]);
        let mh_same = map([
            (
                SafetyLabelType::SPAM,
                lbl(Some(0.5), Some(99_000), Some(now + 1_000)),
            ),
            (
                SafetyLabelType::DEPRECATED_LABEL_144,
                lbl(None, Some(60_000), None),
            ),
        ]);
        assert_eq!(
            classify(&l1, &TwemcacheRead::Hit(tc.clone()), Some(&mh_same), now),
            ConsistencyClass::AllEqual
        );

        let stats = Arc::new(RecordedStats::default());
        let metrics = LabelMetrics::new(Some(Arc::clone(&stats) as _));
        let mh_lag = map([
            (SafetyLabelType::SPAM, lbl(None, Some(90_000), None)),
            (SafetyLabelType::ABUSIVE, lbl(None, Some(95_000), None)),
            (
                SafetyLabelType::BOUNCE,
                lbl(None, Some(80_000), Some(now + 5_000)),
            ),
            (SafetyLabelType::NSFW_HIGH_PRECISION, lbl(None, None, None)),
            (
                SafetyLabelType::NSFA_HIGH_PRECISION,
                lbl(None, Some(now + 1), None),
            ),
            (
                SafetyLabelType::AUTOMATION,
                lbl(None, Some(70_000), Some(now)),
            ),
            (
                SafetyLabelType::DEPRECATED_LABEL_144,
                lbl(None, Some(60_000), None),
            ),
        ]);
        record_lag(&l1, &TwemcacheRead::Hit(tc), &mh_lag, now, &metrics);
        let mut l1_obs =
            stats.vm_observations("vf_label_source_consistency_lag_ms", &[("tier", "l1")]);
        l1_obs.sort_by(f64::total_cmp);
        assert_eq!(l1_obs, vec![5_000.0, 20_000.0]);
        let mut tc_obs = stats.vm_observations(
            "vf_label_source_consistency_lag_ms",
            &[("tier", "twemcache")],
        );
        tc_obs.sort_by(f64::total_cmp);
        assert_eq!(tc_obs, vec![5_000.0, 20_000.0]);
    }

    #[tokio::test(start_paused = true)]
    async fn end_to_end_age_buckets_isolation_and_failure_modes() {
        let now_ms = 100_000i64;
        let (source, b, stats, mock) = harness(now_ms, true, Some(1), 1);
        let checks = |class, age| {
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", class), ("l1_age", age)],
            )
        };
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));

        assert!(source.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(b.mh_reads.load(Ordering::SeqCst), 0);

        mock.increment(Duration::from_secs(10));
        assert!(source.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(checks("all_equal", "le_30s"), 1);

        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_found_mval())));
        b.mh.lock().unwrap().insert(
            1,
            Ok(vec![raw_label(
                SafetyLabelType::NSFA_HIGH_PRECISION,
                mval(&SafetyLabel {
                    created_at_msec: Some(now_ms - 2_500),
                    ..SafetyLabel::default()
                })
                .unwrap(),
            )]),
        );
        mock.increment(Duration::from_secs(50));
        assert!(source.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(checks("l1_differs", "30s_300s"), 1);
        assert_eq!(
            stats.vm_observations("vf_label_source_consistency_lag_ms", &[("tier", "l1")]),
            vec![2_500.0]
        );

        b.cache.lock().unwrap().insert(cache_key(1), Ok(None));
        mock.increment(Duration::from_secs(600));
        assert!(source.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(checks("twemcache_miss_mismatch", "300s_1800s"), 1);
        assert_eq!(b.warmed.load(Ordering::SeqCst), 0);

        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Err(KVCacheError::Timeout("down".into())));
        mock.increment(Duration::from_secs(1_500));
        assert!(source.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(checks("failed", "gt_1800s"), 1);
        assert_eq!(
            stats.count("vf_label_source_manhattan_keys", &[("result", "success")]),
            0
        );

        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(99), Err(KVCacheError::Timeout("down".into())));
        b.mh.lock().unwrap().insert(
            99,
            Ok(vec![raw_label(SafetyLabelType::SPAM, mval_with_score(0.7))]),
        );
        assert!(source.get(&[99], None).await[&99].is_ok());
        assert_eq!(
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", "manhattan"), ("kind", "label_cache_unavailable")]
            ),
            1
        );

        b.mh_hanging.store(true, Ordering::SeqCst);
        assert!(source.get(&[1], None).await[&1].is_ok());
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert_eq!(checks("failed", "gt_1800s"), 2);

        b.mh_hanging.store(false, Ordering::SeqCst);
        let corrupt = xai_x_thrift::serialize_binary(&CachedValue {
            status: Some(CachedValueStatus::FOUND),
            value: Some(vec![0xff; 8]),
            ..Default::default()
        })
        .unwrap();
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(corrupt)));
        assert!(source.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(checks("failed", "gt_1800s"), 3);

        let (no_tc, b2, stats2, _) = harness(50_000, false, None, 1);
        b2.mh.lock().unwrap().insert(
            1,
            Ok(vec![raw_label(SafetyLabelType::SPAM, minimal_mval())]),
        );
        assert!(no_tc.get(&[1], None).await[&1].is_ok());
        assert!(no_tc.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(
            stats2.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "twemcache_miss_match"), ("l1_age", "le_30s")]
            ),
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn disabled_sampling_in_flight_and_rate_limit() {
        let (off, b, stats, _) = harness(10_000, true, None, 0);
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));
        assert!(off.get(&[1], None).await[&1].is_ok());
        assert!(off.get(&[1], None).await[&1].is_ok());
        settle().await;
        assert_eq!(b.mh_reads.load(Ordering::SeqCst), 0);
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "all_equal"), ("l1_age", "le_30s")]
            ),
            0
        );

        let (sampled, b, stats, _) = harness(10_000, true, None, 4);
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));
        assert!(sampled.get(&[1], None).await[&1].is_ok());
        for _ in 0..40 {
            assert!(sampled.get(&[1], None).await[&1].is_ok());
            tokio::task::yield_now().await;
        }
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "all_equal"), ("l1_age", "le_30s")]
            ),
            10
        );

        let (capped, b, stats, _) = harness(10_000, true, None, 1);
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));
        assert!(capped.get(&[1], None).await[&1].is_ok());
        b.mh_hanging.store(true, Ordering::SeqCst);
        for _ in 0..(CONCURRENCY + 2) {
            assert!(capped.get(&[1], None).await[&1].is_ok());
        }
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_dropped_keys",
                &[("reason", "in_flight_full")]
            ),
            2
        );

        let (limited, b, stats, _) = harness(10_000, true, None, 1);
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));
        assert!(limited.get(&[1], None).await[&1].is_ok());
        for _ in 0..(MAX_KEYS_PER_SEC + 10) {
            assert!(limited.get(&[1], None).await[&1].is_ok());
            tokio::task::yield_now().await;
        }
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "all_equal"), ("l1_age", "le_30s")]
            ),
            u64::from(MAX_KEYS_PER_SEC)
        );
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_dropped_keys",
                &[("reason", "rate_limited")]
            ),
            10
        );
    }

    #[tokio::test(start_paused = true)]
    async fn encoded_l1_consistency_check_samples_and_classifies_mismatches() {
        let now_ms = 100_000i64;
        let (clock, mock) = Clock::mock();
        let stats = Arc::new(RecordedStats::default());
        let metrics = LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _));
        let b = Arc::new(FakeBackends::default());
        let remote = RemoteSource::new(
            Some(Arc::<FakeBackends>::clone(&b) as _),
            None,
            Arc::<FakeBackends>::clone(&b) as _,
            metrics.clone(),
        );
        let source = SafetyLabelSource::with_clocks_encoded(
            Arc::new(remote),
            Some(64),
            clock,
            Arc::new(move || now_ms),
            metrics,
        )
        .with_invalidation_ttl(Some(Duration::from_secs(3600)))
        .with_consistency_check(1);
        source.set_invalidation_healthy(true);

        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));
        crate::response::GetSafetyLabelsBatch::fetch_unique(&source, &[1], None)
            .await
            .unwrap();
        settle().await;

        mock.increment(Duration::from_secs(10));
        crate::response::GetSafetyLabelsBatch::fetch_unique(&source, &[1], None)
            .await
            .unwrap();
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "all_equal"), ("l1_age", "le_30s")]
            ),
            1
        );

        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_found_mval())));
        b.mh.lock().unwrap().insert(
            1,
            Ok(vec![raw_label(
                SafetyLabelType::NSFA_HIGH_PRECISION,
                mval(&SafetyLabel {
                    created_at_msec: Some(now_ms - 1_500),
                    ..SafetyLabel::default()
                })
                .unwrap(),
            )]),
        );
        mock.increment(Duration::from_secs(50));
        crate::response::GetSafetyLabelsBatch::fetch_unique(&source, &[1], None)
            .await
            .unwrap();
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "l1_differs"), ("l1_age", "30s_300s")]
            ),
            1
        );
    }
}
