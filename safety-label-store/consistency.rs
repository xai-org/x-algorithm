use std::cell::Cell;
use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use anyhow::bail;
use governor::{DefaultDirectRateLimiter, Quota, RateLimiter};
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::warn;
use xai_safety_label_store::types::safety_label_metas;
use xai_safety_label_store_proto as sls_pb;

use super::encoded::EncodedLabelMap;
use super::l1_cache::LocalCache;
use super::label_serving::label_is_live;
use super::metrics::Metrics;
use super::remote::{RemoteLabels, TwemcacheRead};

fn is_served_label(label_type: i32, label: &sls_pb::SafetyLabel, now_ms: i64) -> bool {
    static DECODED: LazyLock<FxHashSet<i32>> = LazyLock::new(|| {
        safety_label_metas()
            .iter()
            .map(|meta| i32::from(meta.label_type))
            .collect()
    });
    DECODED.contains(&label_type) && label_is_live(label.expires_at_msec, now_ms)
}

fn label_serving_equal(a: &sls_pb::SafetyLabel, b: &sls_pb::SafetyLabel) -> bool {
    let sls_pb::SafetyLabel {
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
    a: &HashMap<i32, sls_pb::SafetyLabel>,
    b: &HashMap<i32, sls_pb::SafetyLabel>,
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

pub(crate) const DEFAULT_CONSISTENCY_MAX_KEYS_PER_SEC: u32 = 100;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_TTL_SECS: u64 = 60;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_DURATION_SECS: u64 = 300;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_FAST_WINDOW_SECS: u64 = 60;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_MISMATCHES: u64 = 3;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_SAMPLES: u64 = 1_000;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_WINDOW_SECS: u64 = 300;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_MISMATCHES: u64 = 3;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_SAMPLES: u64 = 5_000;
pub(crate) const DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_PPM: u64 = 150;
const MAX_CONSISTENCY_COOLDOWN_WINDOW_SECS: u64 = 3_600;

const CONCURRENCY: usize = 4;
const CHECK_TIMEOUT: Duration = Duration::from_millis(100);
const MISMATCH_LOGS_PER_SEC: u32 = 5;

const AGE_LE_30S: Duration = Duration::from_secs(30);
const AGE_LE_300S: Duration = Duration::from_secs(300);
const AGE_LE_1800S: Duration = Duration::from_secs(1800);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConsistencyCooldownConfig {
    pub(crate) ttl: Duration,
    pub(crate) duration: Duration,
    pub(crate) fast_window_secs: u64,
    pub(crate) fast_min_mismatches: u64,
    pub(crate) fast_min_samples: u64,
    pub(crate) sustained_window_secs: u64,
    pub(crate) sustained_min_mismatches: u64,
    pub(crate) sustained_min_samples: u64,
    pub(crate) sustained_min_ppm: u64,
}

impl ConsistencyCooldownConfig {
    pub(crate) fn is_enabled(&self) -> bool {
        !self.ttl.is_zero() && !self.duration.is_zero()
    }

    pub(crate) fn effective_ttl(&self) -> Duration {
        if self.is_enabled() {
            self.ttl
        } else {
            Duration::ZERO
        }
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        if !self.is_enabled() {
            return Ok(());
        }
        if !(1..=MAX_CONSISTENCY_COOLDOWN_WINDOW_SECS).contains(&self.fast_window_secs) {
            bail!(
                "L1_CONSISTENCY_COOLDOWN_FAST_WINDOW_SECS must be in 1..={MAX_CONSISTENCY_COOLDOWN_WINDOW_SECS}"
            );
        }
        if !(1..=MAX_CONSISTENCY_COOLDOWN_WINDOW_SECS).contains(&self.sustained_window_secs) {
            bail!(
                "L1_CONSISTENCY_COOLDOWN_SUSTAINED_WINDOW_SECS must be in 1..={MAX_CONSISTENCY_COOLDOWN_WINDOW_SECS}"
            );
        }
        if self.fast_min_mismatches == 0 {
            bail!("L1_CONSISTENCY_COOLDOWN_FAST_MIN_MISMATCHES must be at least 1");
        }
        if self.sustained_min_mismatches == 0 {
            bail!("L1_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_MISMATCHES must be at least 1");
        }
        Ok(())
    }
}

impl Default for ConsistencyCooldownConfig {
    fn default() -> Self {
        Self {
            ttl: Duration::from_secs(DEFAULT_CONSISTENCY_COOLDOWN_TTL_SECS),
            duration: Duration::from_secs(DEFAULT_CONSISTENCY_COOLDOWN_DURATION_SECS),
            fast_window_secs: DEFAULT_CONSISTENCY_COOLDOWN_FAST_WINDOW_SECS,
            fast_min_mismatches: DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_MISMATCHES,
            fast_min_samples: DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_SAMPLES,
            sustained_window_secs: DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_WINDOW_SECS,
            sustained_min_mismatches: DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_MISMATCHES,
            sustained_min_samples: DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_SAMPLES,
            sustained_min_ppm: DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_PPM,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConsistencyCheckConfig {
    pub(crate) sample_one_in: u64,
    pub(crate) max_keys_per_sec: u32,
    pub(crate) cooldown: ConsistencyCooldownConfig,
}

impl Default for ConsistencyCheckConfig {
    fn default() -> Self {
        Self {
            sample_one_in: 0,
            max_keys_per_sec: DEFAULT_CONSISTENCY_MAX_KEYS_PER_SEC,
            cooldown: ConsistencyCooldownConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum CooldownTrigger {
    FastBurst,
    SustainedRate,
}

#[derive(Clone, Copy, Default)]
struct SecondBucket {
        sec_plus_one: u64,
    total_checks: u64,
    l1_differs: u64,
}

struct CooldownDetector {
    config: ConsistencyCooldownConfig,
    buckets: Box<[SecondBucket]>,
    max_sec: u64,
    last_l1_differs_seq: u64,
    last_triggered_seq: u64,
}

impl CooldownDetector {
    fn new(config: ConsistencyCooldownConfig) -> Option<Self> {
        if !config.is_enabled() {
            return None;
        }
        let max_window = config
            .fast_window_secs
            .max(config.sustained_window_secs)
            .clamp(1, MAX_CONSISTENCY_COOLDOWN_WINDOW_SECS);
        let len = usize::try_from(max_window).unwrap_or(1).max(1);
        Some(Self {
            config,
            buckets: vec![SecondBucket::default(); len].into_boxed_slice(),
            max_sec: 0,
            last_l1_differs_seq: 0,
            last_triggered_seq: 0,
        })
    }

    fn record(&mut self, now_ns: u64, class: ConsistencyClass) -> Option<CooldownTrigger> {
        if class == ConsistencyClass::Failed {
            return None;
        }
        let sec = now_ns / 1_000_000_000;
        self.max_sec = self.max_sec.max(sec);
        let now_sec = self.max_sec;
        let len_u64 = u64::try_from(self.buckets.len()).unwrap_or(1);
        let idx = usize::try_from(sec % len_u64).unwrap_or(0);
        let sec_plus_one = sec.saturating_add(1);
        if let Some(bucket) = self.buckets.get_mut(idx) {
            if bucket.sec_plus_one < sec_plus_one {
                *bucket = SecondBucket {
                    sec_plus_one,
                    total_checks: 0,
                    l1_differs: 0,
                };
            } else if bucket.sec_plus_one > sec_plus_one {
                return None;
            }
            bucket.total_checks = bucket.total_checks.saturating_add(1);
            if class == ConsistencyClass::L1Differs {
                bucket.l1_differs = bucket.l1_differs.saturating_add(1);
                self.last_l1_differs_seq = self.last_l1_differs_seq.saturating_add(1);
            }
        }
        if self.last_l1_differs_seq == self.last_triggered_seq {
            return None;
        }

        let mut fast_samples = 0u64;
        let mut fast_l1_differs = 0u64;
        let mut sustained_samples = 0u64;
        let mut sustained_l1_differs = 0u64;
        for bucket in &self.buckets {
            let Some(bucket_sec) = bucket.sec_plus_one.checked_sub(1) else {
                continue;
            };
            let Some(age) = now_sec.checked_sub(bucket_sec) else {
                continue;
            };
            if age < self.config.fast_window_secs {
                fast_samples = fast_samples.saturating_add(bucket.total_checks);
                fast_l1_differs = fast_l1_differs.saturating_add(bucket.l1_differs);
            }
            if age < self.config.sustained_window_secs {
                sustained_samples = sustained_samples.saturating_add(bucket.total_checks);
                sustained_l1_differs = sustained_l1_differs.saturating_add(bucket.l1_differs);
            }
        }

        if fast_l1_differs == 0 && sustained_l1_differs == 0 {
            self.last_triggered_seq = self.last_l1_differs_seq;
            return None;
        }
        if self.config.fast_window_secs > 0
            && self.config.fast_min_mismatches > 0
            && fast_samples >= self.config.fast_min_samples
            && fast_l1_differs >= self.config.fast_min_mismatches
        {
            self.last_triggered_seq = self.last_l1_differs_seq;
            return Some(CooldownTrigger::FastBurst);
        }
        if self.config.sustained_window_secs > 0
            && self.config.sustained_min_mismatches > 0
            && sustained_samples >= self.config.sustained_min_samples
            && sustained_l1_differs >= self.config.sustained_min_mismatches
            && u128::from(sustained_l1_differs).saturating_mul(1_000_000)
                >= u128::from(self.config.sustained_min_ppm)
                    .saturating_mul(u128::from(sustained_samples))
        {
            self.last_triggered_seq = self.last_l1_differs_seq;
            return Some(CooldownTrigger::SustainedRate);
        }
        None
    }
}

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

#[must_use]
pub(crate) struct SampleToken<'a> {
    checker: &'a ConsistencyChecker,
    l1_age: Duration,
    entry_timestamp_ns: u64,
}

impl SampleToken<'_> {
        pub(crate) fn submit(self, tweet_id: u64, served: Option<EncodedLabelMap>) {
        if self.checker.rate_limiter.check().is_err() {
            self.checker
                .metrics
                .consistency_check_dropped("rate_limited");
            return;
        }
        let Ok(permit) = Arc::clone(&self.checker.in_flight).try_acquire_owned() else {
            self.checker
                .metrics
                .consistency_check_dropped("in_flight_full");
            return;
        };
        self.checker.spawn_check(
            permit,
            tweet_id,
            self.l1_age,
            self.entry_timestamp_ns,
            move || {
                Arc::new(served.map_or_else(sls_pb::SafetyLabelMap::default, |e| e.decode_proto()))
            },
        );
    }
}

pub(crate) struct ConsistencyChecker {
    sample_one_in: NonZeroU64,
    rate_limiter: DefaultDirectRateLimiter,
    log_limiter: Arc<DefaultDirectRateLimiter>,
    in_flight: Arc<Semaphore>,
    remote: Arc<dyn RemoteLabels>,
    local: Arc<LocalCache>,
    now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
    metrics: Metrics,
    cooldown_detector: Option<Arc<Mutex<CooldownDetector>>>,
    cooldown_duration: Duration,
}

impl ConsistencyChecker {
    pub(crate) fn new(
        config: ConsistencyCheckConfig,
        remote: Arc<dyn RemoteLabels>,
        local: Arc<LocalCache>,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: Metrics,
    ) -> Option<Self> {
        let sample_one_in = NonZeroU64::new(config.sample_one_in)?;
        let per_second = |n| {
            RateLimiter::direct(Quota::per_second(
                NonZeroU32::new(n).unwrap_or(NonZeroU32::MIN),
            ))
        };
        let cooldown_detector =
            CooldownDetector::new(config.cooldown).map(|d| Arc::new(Mutex::new(d)));
        metrics.l1_consistency_cooldown_active(false);
        Some(Self {
            sample_one_in,
            rate_limiter: per_second(config.max_keys_per_sec),
            log_limiter: Arc::new(per_second(MISMATCH_LOGS_PER_SEC)),
            in_flight: Arc::new(Semaphore::new(CONCURRENCY)),
            remote,
            local,
            now_ms,
            metrics,
            cooldown_detector,
            cooldown_duration: config.cooldown.duration,
        })
    }

        pub(crate) fn roll_sample(
        &self,
        l1_age: Duration,
        entry_timestamp_ns: u64,
    ) -> Option<SampleToken<'_>> {
        thread_local! {
            static SAMPLE_COUNTER: Cell<u64> = const { Cell::new(0) };
        }
        SAMPLE_COUNTER.with(|c| {
            let next = c.get().wrapping_add(1);
            c.set(next);
            next.is_multiple_of(self.sample_one_in.get())
                .then_some(SampleToken {
                    checker: self,
                    l1_age,
                    entry_timestamp_ns,
                })
        })
    }

    fn spawn_check(
        &self,
        permit: OwnedSemaphorePermit,
        tweet_id: u64,
        l1_age: Duration,
        entry_timestamp_ns: u64,
        materialize: impl FnOnce() -> Arc<sls_pb::SafetyLabelMap> + Send + 'static,
    ) {
        let remote = Arc::clone(&self.remote);
        let local = Arc::clone(&self.local);
        let now_ms = Arc::clone(&self.now_ms);
        let metrics = self.metrics.clone();
        let log_limiter = Arc::clone(&self.log_limiter);
        let cooldown_detector = self.cooldown_detector.as_ref().map(Arc::clone);
        let cooldown_duration = self.cooldown_duration;
        tokio::spawn(async move {
            let _permit = permit;
            let served = materialize();
            let (twemcache, manhattan) = remote
                .read_for_consistency_check(tweet_id, CHECK_TIMEOUT)
                .await;
            let now = now_ms();
            let class = classify(&served, &twemcache, manhattan.as_ref(), now);
            metrics.consistency_check_key(class, L1AgeBucket::of(l1_age));
            if class == ConsistencyClass::L1Differs {
                local.heal_if_timestamp(tweet_id, entry_timestamp_ns);
            }
            if let Some(detector) = &cooldown_detector {
                let now_ns = local.now_ns();
                match detector.lock().record(now_ns, class) {
                    Some(trigger) => {
                        local.activate_consistency_cooldown(cooldown_duration, trigger);
                    }
                    None => {
                        local.expire_consistency_cooldown_if_elapsed(now_ns);
                    }
                }
            }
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
    l1: &sls_pb::SafetyLabelMap,
    twemcache: &TwemcacheRead,
    manhattan: Option<&sls_pb::SafetyLabelMap>,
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
    l1: &sls_pb::SafetyLabelMap,
    twemcache: &TwemcacheRead,
    manhattan: &sls_pb::SafetyLabelMap,
    now_ms: i64,
    metrics: &Metrics,
) {
    let has_live = |map: &sls_pb::SafetyLabelMap, lt| {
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

fn live_label_types(map: &sls_pb::SafetyLabelMap, now_ms: i64) -> Vec<i32> {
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
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

    use quanta::{Clock, Mock};
    use tonic::async_trait;
    use xai_cache::{KVCacheError, Key, Value};
    use xai_manhattan::ManhattanError;
    use xai_visibility_common::testing::Recording;
    use xai_x_thrift::servo_repo::{CachedValue, CachedValueStatus};
    use xai_x_thrift::tweet_safety_label::{SafetyLabel, SafetyLabelType};

    use super::*;
    use crate::decode::RawSafetyLabel;
    use crate::decode::tests::{cached_value_found_mval, minimal_mval, mval_with_score, raw_label};
    use crate::encoded::PresenceLabelTypes;
    use crate::l1_cache::L1CacheConfig;
    use crate::remote::{
        CacheOpResult, CacheRead, CacheWarmer, FetchResult, ManhattanLabelFetcher, RemoteSource,
        WarmFetcher, cache_key,
    };
    use crate::store::{LabelStore, PresenceTweetIds};
    use crate::testing::{cached_value_not_found, mval, settle};

    fn lbl(score: Option<f64>, created: Option<i64>, expires: Option<i64>) -> sls_pb::SafetyLabel {
        sls_pb::SafetyLabel {
            score,
            created_at_msec: created,
            expires_at_msec: expires,
            ..sls_pb::SafetyLabel::default()
        }
    }

    fn map(
        entries: impl IntoIterator<Item = (SafetyLabelType, sls_pb::SafetyLabel)>,
    ) -> sls_pb::SafetyLabelMap {
        sls_pb::SafetyLabelMap {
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
    ) -> (LabelStore, Arc<FakeBackends>, Arc<Recording>, Arc<Mock>) {
        let (clock, mock) = Clock::mock();
        let (metrics, stats) = Metrics::recording();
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
        let store = LabelStore::with_config(
            Arc::new(remote),
            L1CacheConfig::for_test(Some(64))
                .with_invalidation_ttl(Some(Duration::from_secs(3600))),
            ConsistencyCheckConfig {
                sample_one_in,
                ..ConsistencyCheckConfig::default()
            },
            clock,
            Arc::new(move || now_ms),
            metrics,
        );
        mock.increment(Duration::from_secs(3_600));
        store.set_invalidation_healthy(true);
        (store, backends, stats, mock)
    }

    async fn fetch_ok(store: &LabelStore, id: u64) -> sls_pb::SafetyLabelMap {
        let (batch, _) = store.get_batch(&[id], None).await.unwrap();
        assert_eq!(batch.results_len(), 1);
        assert!(batch.failed_ids().is_empty());
        batch
            .decoded_results()
            .into_iter()
            .find(|(k, _)| *k == id)
            .unwrap()
            .1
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

        let (metrics, stats) = Metrics::recording();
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
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(2), Ok(Some(cached_value_not_found().unwrap())));

        fetch_ok(&source, 1).await;
        fetch_ok(&source, 2).await;
        settle().await;
        assert_eq!(b.mh_reads.load(Ordering::SeqCst), 0);

        mock.increment(Duration::from_secs(10));
        fetch_ok(&source, 1).await;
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
        let stale = fetch_ok(&source, 1).await;
        assert!(stale.labels.is_empty());
        settle().await;
        assert_eq!(checks("l1_differs", "30s_300s"), 1);
        assert_eq!(
            stats.count(
                "vf_label_source_l1_invalidations",
                &[("result", "consistency_healed")]
            ),
            1
        );
        assert_eq!(
            stats.vm_observations("vf_label_source_consistency_lag_ms", &[("tier", "l1")]),
            vec![2_500.0]
        );
        let healed = fetch_ok(&source, 1).await;
        assert!(
            healed
                .labels
                .contains_key(&i32::from(SafetyLabelType::NSFA_HIGH_PRECISION))
        );
        assert_eq!(
            stats.count(
                "vf_label_source_l1_invalidations",
                &[("result", "cooldown_capped")]
            ),
            1
        );

        b.cache.lock().unwrap().insert(cache_key(2), Ok(None));
        b.mh.lock().unwrap().insert(
            2,
            Ok(vec![raw_label(
                SafetyLabelType::NSFA_HIGH_PRECISION,
                mval(&SafetyLabel::default()).unwrap(),
            )]),
        );
        mock.increment(Duration::from_secs(600));
        fetch_ok(&source, 2).await;
        settle().await;
        assert_eq!(checks("twemcache_miss_mismatch", "300s_1800s"), 1);
        assert_eq!(b.warmed.load(Ordering::SeqCst), 0);

        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(2), Err(KVCacheError::Timeout("down".into())));
        mock.increment(Duration::from_secs(1_500));
        fetch_ok(&source, 2).await;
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
        fetch_ok(&source, 99).await;
        assert_eq!(
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", "manhattan"), ("kind", "label_cache_unavailable")]
            ),
            1
        );

        b.mh_hanging.store(true, Ordering::SeqCst);
        fetch_ok(&source, 2).await;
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
            .insert(cache_key(2), Ok(Some(corrupt)));
        fetch_ok(&source, 2).await;
        settle().await;
        assert_eq!(checks("failed", "gt_1800s"), 3);

        let (no_tc, b2, stats2, _) = harness(50_000, false, None, 1);
        b2.mh.lock().unwrap().insert(
            1,
            Ok(vec![raw_label(SafetyLabelType::SPAM, minimal_mval())]),
        );
        fetch_ok(&no_tc, 1).await;
        fetch_ok(&no_tc, 1).await;
        settle().await;
        assert_eq!(
            stats2.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "twemcache_miss_match"), ("l1_age", "le_30s")]
            ),
            1
        );

        let presence = no_tc
            .get_presence(
                &PresenceTweetIds::new(vec![1]),
                &PresenceLabelTypes::try_new(vec![i32::from(SafetyLabelType::SPAM)]).unwrap(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(presence.response.presence_masks, vec![0b1]);
        settle().await;
        assert_eq!(
            stats2.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "twemcache_miss_match"), ("l1_age", "le_30s")]
            ),
            2
        );
    }

    #[tokio::test(start_paused = true)]
    async fn presence_slow_hit_samples_expiry_stripped_payload_like_get_batch() {
        let now = Arc::new(AtomicI64::new(10_000));
        let now_ms = Arc::clone(&now);
        let (clock, _mock) = Clock::mock();
        let (metrics, stats) = Metrics::recording();
        let backends = Arc::new(FakeBackends::default());
        backends.mh.lock().unwrap().insert(
            1,
            Ok(vec![raw_label(
                SafetyLabelType::SPAM,
                mval(&SafetyLabel {
                    expires_at_msec: Some(20_000),
                    ..SafetyLabel::default()
                })
                .unwrap(),
            )]),
        );
        let remote = RemoteSource::new(None, None, Arc::clone(&backends) as _, metrics.clone());
        let store = LabelStore::with_config(
            Arc::new(remote),
            L1CacheConfig::for_test(Some(64)),
            ConsistencyCheckConfig {
                sample_one_in: 1,
                ..ConsistencyCheckConfig::default()
            },
            clock,
            Arc::new(move || now_ms.load(Ordering::Relaxed)),
            metrics,
        );

        let label_types =
            PresenceLabelTypes::try_new(vec![i32::from(SafetyLabelType::SPAM)]).unwrap();
        let ids = PresenceTweetIds::new(vec![1]);

        let warm = store.get_presence(&ids, &label_types, None).await.unwrap();
        assert_eq!(warm.response.presence_masks, vec![0b1]);

        backends.mh.lock().unwrap().insert(1, Ok(Vec::new()));
        now.store(20_000, Ordering::Relaxed);
        let hit = store.get_presence(&ids, &label_types, None).await.unwrap();
        assert_eq!(hit.response.presence_masks, vec![0]);

        now.store(10_000, Ordering::Relaxed);
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "twemcache_miss_match"), ("l1_age", "le_30s")]
            ),
            1
        );
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "twemcache_miss_mismatch"), ("l1_age", "le_30s")]
            ),
            0
        );
    }

    #[tokio::test(start_paused = true)]
    async fn disabled_sampling_in_flight_and_rate_limit() {
        let (off, b, stats, _) = harness(10_000, true, None, 0);
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));
        fetch_ok(&off, 1).await;
        fetch_ok(&off, 1).await;
        settle().await;
        assert_eq!(b.mh_reads.load(Ordering::SeqCst), 0);
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "all_equal"), ("l1_age", "le_30s")]
            ),
            0
        );
        assert!(
            stats
                .take_rendered("vf_label_store_l1_consistency_cooldown_active")
                .is_empty()
        );

        let (clock_no_cd, _mock_no_cd) = Clock::mock();
        let (metrics_no_cd, stats_no_cd) = Metrics::recording();
        let backends_no_cd = Arc::new(FakeBackends::default());
        let remote_no_cd = RemoteSource::new(
            None,
            None,
            Arc::clone(&backends_no_cd) as _,
            metrics_no_cd.clone(),
        );
        let _store_no_cd = LabelStore::with_config(
            Arc::new(remote_no_cd),
            L1CacheConfig::for_test(Some(64)),
            ConsistencyCheckConfig {
                sample_one_in: 1,
                cooldown: ConsistencyCooldownConfig {
                    ttl: Duration::ZERO,
                    ..ConsistencyCooldownConfig::default()
                },
                ..ConsistencyCheckConfig::default()
            },
            clock_no_cd,
            Arc::new(|| 10_000),
            metrics_no_cd,
        );
        assert_eq!(
            stats_no_cd.take_rendered("vf_label_store_l1_consistency_cooldown_active"),
            ["vf_label_store_l1_consistency_cooldown_active{} 0"]
        );

        let (sampled, b, stats, _) = harness(10_000, true, None, 4);
        b.cache
            .lock()
            .unwrap()
            .insert(cache_key(1), Ok(Some(cached_value_not_found().unwrap())));
        fetch_ok(&sampled, 1).await;
        for _ in 0..40 {
            fetch_ok(&sampled, 1).await;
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
        fetch_ok(&capped, 1).await;
        b.mh_hanging.store(true, Ordering::SeqCst);
        for _ in 0..(CONCURRENCY + 2) {
            fetch_ok(&capped, 1).await;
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
        fetch_ok(&limited, 1).await;
        for _ in 0..(DEFAULT_CONSISTENCY_MAX_KEYS_PER_SEC + 10) {
            fetch_ok(&limited, 1).await;
            tokio::task::yield_now().await;
        }
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_keys",
                &[("class", "all_equal"), ("l1_age", "le_30s")]
            ),
            u64::from(DEFAULT_CONSISTENCY_MAX_KEYS_PER_SEC)
        );
        assert_eq!(
            stats.count(
                "vf_label_source_consistency_check_dropped_keys",
                &[("reason", "rate_limited")]
            ),
            10
        );
    }

    #[test]
    fn cooldown_detector_dual_window_and_class_isolation() {
        let mut detector = CooldownDetector::new(ConsistencyCooldownConfig::default()).unwrap();
        let sec = |s: u64| s * 1_000_000_000;

        for _ in 0..1_200 {
            for class in [
                ConsistencyClass::ManhattanDiffers,
                ConsistencyClass::TwemcacheMissMismatch,
                ConsistencyClass::TwemcacheDiffers,
                ConsistencyClass::AllDiffer,
                ConsistencyClass::Failed,
            ] {
                assert_eq!(detector.record(sec(10), class), None);
            }
        }

        let mut fast = CooldownDetector::new(ConsistencyCooldownConfig::default()).unwrap();
        for _ in 0..996 {
            assert_eq!(fast.record(sec(10), ConsistencyClass::AllEqual), None);
        }
        assert_eq!(fast.record(sec(10), ConsistencyClass::L1Differs), None);
        assert_eq!(fast.record(sec(10), ConsistencyClass::L1Differs), None);
        assert_eq!(fast.record(sec(10), ConsistencyClass::L1Differs), None);
        assert_eq!(
            fast.record(sec(10), ConsistencyClass::AllEqual),
            Some(CooldownTrigger::FastBurst)
        );
        assert_eq!(fast.record(sec(50), ConsistencyClass::AllEqual), None);
        assert_eq!(
            fast.record(sec(50), ConsistencyClass::L1Differs),
            Some(CooldownTrigger::FastBurst)
        );

        let mut below_ppm = CooldownDetector::new(ConsistencyCooldownConfig::default()).unwrap();
        for _ in 0..19_998 {
            assert_eq!(below_ppm.record(sec(10), ConsistencyClass::AllEqual), None);
        }
        assert_eq!(below_ppm.record(sec(10), ConsistencyClass::L1Differs), None);
        assert_eq!(
            below_ppm.record(sec(100), ConsistencyClass::L1Differs),
            None
        );
        assert_eq!(
            below_ppm.record(sec(200), ConsistencyClass::L1Differs),
            None
        );

        let mut sustained = CooldownDetector::new(ConsistencyCooldownConfig::default()).unwrap();
        for _ in 0..19_997 {
            assert_eq!(sustained.record(sec(10), ConsistencyClass::AllEqual), None);
        }
        assert_eq!(sustained.record(sec(10), ConsistencyClass::L1Differs), None);
        assert_eq!(
            sustained.record(sec(100), ConsistencyClass::L1Differs),
            None
        );
        assert_eq!(
            sustained.record(sec(200), ConsistencyClass::L1Differs),
            Some(CooldownTrigger::SustainedRate)
        );

        assert_eq!(
            sustained.record(sec(501), ConsistencyClass::L1Differs),
            None
        );
    }

    #[tokio::test(start_paused = true)]
    async fn closed_loop_cooldown_caps_existing_entries_extends_and_restores_without_flipping_invalidation_health()
     {
        let now_ms = 1_700_000_000_000i64;
        let (clock, mock) = Clock::mock();
        let (metrics, stats) = Metrics::recording();
        let b = Arc::new(FakeBackends::default());
        let remote = RemoteSource::new(
            Some(Arc::clone(&b) as _),
            None,
            Arc::clone(&b) as _,
            metrics.clone(),
        );
        let cooldown = ConsistencyCooldownConfig {
            ttl: Duration::from_secs(60),
            duration: Duration::from_secs(300),
            fast_window_secs: 60,
            fast_min_mismatches: 3,
            fast_min_samples: 3,
            sustained_window_secs: 300,
            sustained_min_mismatches: 3,
            sustained_min_samples: 100,
            sustained_min_ppm: 150,
        };
        let store = LabelStore::with_config(
            Arc::new(remote),
            L1CacheConfig::for_test(Some(64)).with_invalidation_ttl(Some(Duration::from_secs(900))),
            ConsistencyCheckConfig {
                sample_one_in: 1,
                max_keys_per_sec: 100,
                cooldown,
            },
            clock,
            Arc::new(move || now_ms),
            metrics.clone(),
        );
        mock.increment(Duration::from_secs(3_600));
        store.set_invalidation_healthy(true);
        metrics.l1_invalidation_healthy(true);

        assert_eq!(
            stats.take_rendered("vf_label_store_l1_consistency_cooldown_active"),
            ["vf_label_store_l1_consistency_cooldown_active{} 0"]
        );

        let bystander_id = 10u64;
        b.cache.lock().unwrap().insert(
            cache_key(bystander_id),
            Ok(Some(cached_value_not_found().unwrap())),
        );
        fetch_ok(&store, bystander_id).await;

        mock.increment(Duration::from_secs(120));
        fetch_ok(&store, bystander_id).await;
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_source_cache_keys",
                &[("tier", "local"), ("result", "expired")]
            ),
            0
        );

        for id in [20u64, 21, 22] {
            b.cache
                .lock()
                .unwrap()
                .insert(cache_key(id), Ok(Some(cached_value_not_found().unwrap())));
            fetch_ok(&store, id).await;
            if id == 22 {
                b.cache.lock().unwrap().insert(cache_key(id), Ok(None));
            }
            b.mh.lock().unwrap().insert(
                id,
                Ok(vec![raw_label(
                    SafetyLabelType::NSFA_HIGH_PRECISION,
                    mval(&SafetyLabel::default()).unwrap(),
                )]),
            );
            fetch_ok(&store, id).await;
            settle().await;
        }
        assert_eq!(
            stats.count(
                "vf_label_store_l1_consistency_cooldown_activations",
                &[("trigger", "fast_burst")]
            ),
            0
        );

        for id in [30u64, 31, 32, 33] {
            b.cache
                .lock()
                .unwrap()
                .insert(cache_key(id), Ok(Some(cached_value_not_found().unwrap())));
            fetch_ok(&store, id).await;
            b.cache
                .lock()
                .unwrap()
                .insert(cache_key(id), Ok(Some(cached_value_found_mval())));
            b.mh.lock().unwrap().insert(
                id,
                Ok(vec![raw_label(
                    SafetyLabelType::NSFA_HIGH_PRECISION,
                    mval(&SafetyLabel::default()).unwrap(),
                )]),
            );
        }
        for id in [30u64, 31, 32] {
            fetch_ok(&store, id).await;
            settle().await;
        }
        assert_eq!(
            stats.count(
                "vf_label_store_l1_consistency_cooldown_activations",
                &[("trigger", "fast_burst")]
            ),
            1
        );
        assert_eq!(
            stats.take_rendered("vf_label_store_l1_consistency_cooldown_active"),
            ["vf_label_store_l1_consistency_cooldown_active{} 1"]
        );
        assert_eq!(
            stats.take_rendered("vf_label_store_l1_invalidation_healthy"),
            ["vf_label_store_l1_invalidation_healthy{} 1"]
        );

        fetch_ok(&store, bystander_id).await;
        assert_eq!(
            stats.count(
                "vf_label_source_cache_keys",
                &[("tier", "local"), ("result", "expired")]
            ),
            1
        );

        mock.increment(Duration::from_secs(20));
        fetch_ok(&store, 33).await;
        settle().await;
        assert_eq!(
            stats.count(
                "vf_label_store_l1_consistency_cooldown_activations",
                &[("trigger", "fast_burst")]
            ),
            1
        );

        mock.increment(Duration::from_secs(220));
        fetch_ok(&store, bystander_id).await;
        mock.increment(Duration::from_secs(65));
        fetch_ok(&store, bystander_id).await;
        assert_eq!(
            stats.count(
                "vf_label_source_cache_keys",
                &[("tier", "local"), ("result", "expired")]
            ),
            3
        );

        mock.increment(Duration::from_secs(30));
        fetch_ok(&store, bystander_id).await;
        assert_eq!(
            stats.take_rendered("vf_label_store_l1_consistency_cooldown_active"),
            ["vf_label_store_l1_consistency_cooldown_active{} 0"]
        );
        mock.increment(Duration::from_secs(120));
        fetch_ok(&store, bystander_id).await;
        assert_eq!(
            stats.count(
                "vf_label_source_cache_keys",
                &[("tier", "local"), ("result", "expired")]
            ),
            3
        );
    }
}
