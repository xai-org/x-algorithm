use enum_map::EnumMap;
use quanta::Clock;
use quick_cache::UnitWeighter;
use quick_cache::sync::{Cache, DefaultLifecycle};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::time::Instant;
use tracing::info;
use xai_visibility_filtering_proto as vf_pb;

use super::dragonfly::{LabelCachePolicy, RampSwitches};
use super::metrics::{CacheKeyCounts, CacheTier, LabelMetrics};
use super::probe::{DedupProbe, StaleAgeBucket, StaleAgeCounts, TweetAge};
use super::remote::{FailureKind, LookupError, LookupResults, RemoteLabels, StaleEntries};

const TTL: Duration = Duration::from_secs(10);
pub(crate) const REPLY_ALLOWANCE: Duration = Duration::from_millis(5);

pub(crate) fn tweet_timestamp_ms(tweet_id: u64) -> u64 {
    const SNOWFLAKE_EPOCH_MS: u64 = 1288834974657;
    const SNOWFLAKE_TIMESTAMP_SHIFT: u32 = 22;
    (tweet_id >> SNOWFLAKE_TIMESTAMP_SHIFT) + SNOWFLAKE_EPOCH_MS
}

fn is_future_dated(tweet_id: u64, now: SystemTime) -> bool {
    UNIX_EPOCH
        .checked_add(Duration::from_millis(tweet_timestamp_ms(tweet_id)))
        .is_none_or(|created_at| created_at > now)
}

pub(crate) fn system_unix_ms() -> i64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    i64::try_from(millis).unwrap_or(i64::MAX)
}

pub(crate) fn label_is_live(expires_at_msec: Option<i64>, now_ms: i64) -> bool {
    match expires_at_msec {
        Some(expires_at_msec) => expires_at_msec.wrapping_sub(now_ms) > 0,
        None => true,
    }
}

pub(crate) fn drop_expired_labels(
    map: &vf_pb::SafetyLabelMap,
    now_ms: i64,
) -> vf_pb::SafetyLabelMap {
    vf_pb::SafetyLabelMap {
        labels: map
            .labels
            .iter()
            .filter(|(_, label)| label_is_live(label.expires_at_msec, now_ms))
            .map(|(id, label)| (*id, label.clone()))
            .collect(),
    }
}

fn empty_labels() -> Arc<vf_pb::SafetyLabelMap> {
    thread_local! {
        static EMPTY: Arc<vf_pb::SafetyLabelMap> = Arc::new(vf_pb::SafetyLabelMap::default());
    }
    EMPTY.with(Arc::clone)
}

#[derive(Clone)]
struct Entry {
    labels: Option<Arc<vf_pb::SafetyLabelMap>>,
    expires_at: quanta::Instant,
}

impl Entry {
    fn labels(&self) -> Arc<vf_pb::SafetyLabelMap> {
        match &self.labels {
            Some(labels) => Arc::clone(labels),
            None => empty_labels(),
        }
    }
}

pub struct LabelResults {
        pub labels: FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>,
        pub stale: Vec<(u64, Arc<vf_pb::SafetyLabelMap>)>,
}

pub struct SafetyLabelSource {
        cache: Option<Cache<u64, Entry, UnitWeighter, FxBuildHasher>>,
    clock: Clock,
    remote: Arc<dyn RemoteLabels>,
    now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
    metrics: LabelMetrics,
    probe: Option<Box<DedupProbe>>,
}

impl SafetyLabelSource {
    pub(crate) fn new(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        metrics: LabelMetrics,
    ) -> Self {
        let now_ms = Arc::new(system_unix_ms);
        Self::with_clocks(remote, cache_capacity, Clock::new(), now_ms, metrics)
    }

        pub(crate) fn with_clocks(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        clock: Clock,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: LabelMetrics,
    ) -> Self {
        info!(
            cache_capacity = cache_capacity.unwrap_or(0),
            ttl_secs = TTL.as_secs(),
            "Hot-key cache initialized (single pool, per-entry TTL)"
        );
        Self {
            cache: cache_capacity.map(|capacity| {
                let cache = Cache::with(
                    capacity,
                    u64::try_from(capacity).unwrap_or(u64::MAX),
                    UnitWeighter,
                    FxBuildHasher,
                    DefaultLifecycle::default(),
                );
                cache.reserve(capacity);
                cache
            }),
            clock,
            remote,
            now_ms,
            metrics,
            probe: None,
        }
    }

        #[must_use]
    pub fn with_dedup_probe(mut self) -> Self {
        self.probe = Some(Box::new(DedupProbe::new()));
        self
    }

            pub async fn get(
        &self,
        ids: &[u64],
        deadline: Option<Instant>,
    ) -> FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>> {
        let LabelResults { mut labels, stale } = self.get_marking_stale(ids, deadline).await;
        labels.extend(
            stale
                .into_iter()
                .map(|(tweet_id, stale)| (tweet_id, Ok(stale))),
        );
        labels
    }

        pub async fn get_marking_stale(&self, ids: &[u64], deadline: Option<Instant>) -> LabelResults {
        if ids.is_empty() {
            return LabelResults {
                labels: FxHashMap::default(),
                stale: Vec::new(),
            };
        }
        let mut results: FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>> =
            FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());

        let (local_hits, local_misses, stale) = self.get_local(ids, &mut results);
        let (batch_size, expired) = (local_misses.len(), stale.len());
        let mut now_ms = None;

        let mut stale_answers = if local_misses.is_empty() {
            Vec::new()
        } else {
            let answer_by =
                deadline.map(|deadline| deadline.checked_sub(REPLY_ALLOWANCE).unwrap_or(deadline));
            let in_flight = self
                .probe
                .as_deref()
                .map(|probe| probe.begin(&local_misses, &self.metrics));
            let remote_results = self.remote.get(&local_misses, &stale, answer_by).await;
            let failed = self.backfill_local(remote_results, &mut results);
            drop(in_flight);
            if self.probe.is_some() && !stale.is_empty() {
                let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                DedupProbe::record_refetch(&stale, &results, now, &self.metrics);
            }
            if failed.is_empty() {
                Vec::new()
            } else {
                self.serve_stale(failed, stale)
            }
        };

        self.metrics.cache_keys(
            CacheTier::Local,
            &CacheKeyCounts {
                hit: local_hits,
                miss: batch_size - expired,
                expired,
                ..CacheKeyCounts::default()
            },
        );

        let mut dropped = 0;
        let answered = results
            .values_mut()
            .filter_map(|result| result.as_mut().ok());
        for map in answered.chain(stale_answers.iter_mut().map(|(_, labels)| labels)) {
            let has_expired = map.labels.values().any(|label| {
                label.expires_at_msec.is_some()
                    && !label_is_live(
                        label.expires_at_msec,
                        *now_ms.get_or_insert_with(|| (self.now_ms)()),
                    )
            });
            if has_expired {
                let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                let live = drop_expired_labels(map, now);
                dropped += map.labels.len() - live.labels.len();
                *map = if live.labels.is_empty() {
                    empty_labels()
                } else {
                    Arc::new(live)
                };
            }
        }
        self.metrics.expired_labels(dropped);

        LabelResults {
            labels: results,
            stale: stale_answers,
        }
    }

    pub(crate) fn hold_expired(&self, tweet_id: u64, labels: Arc<vf_pb::SafetyLabelMap>) {
        if let Some(cache) = &self.cache {
            let expires_at = self.clock.now();
            let labels = (!labels.labels.is_empty()).then_some(labels);
            cache.insert(tweet_id, Entry { labels, expires_at });
        }
    }

        pub fn set_label_cache_policy(&self, policy: LabelCachePolicy) {
        self.remote.set_policy(policy);
    }

            pub fn set_label_cache_ramp(&self, switches: RampSwitches) {
        self.remote.set_ramp(switches);
    }

    fn serve_stale(
        &self,
        failed: Vec<(u64, FailureKind)>,
        mut stale: StaleEntries,
    ) -> Vec<(u64, Arc<vf_pb::SafetyLabelMap>)> {
        let mut answers = Vec::new();
        let mut counts = EnumMap::<FailureKind, (usize, usize)>::default();
        for (tweet_id, kind) in failed {
            let labels = self
                .cache
                .as_ref()
                .and_then(|cache| cache.peek(&tweet_id))
                .map(|entry| entry.labels())
                .or_else(|| stale.remove(&tweet_id));
            let (answered, unanswered) = &mut counts[kind];
            match labels {
                Some(labels) => {
                    answers.push((tweet_id, labels));
                    *answered += 1;
                }
                None => *unanswered += 1,
            }
        }
        for (kind, (answered, unanswered)) in counts {
            self.metrics.outage_resolved(kind, answered, unanswered);
        }
        answers
    }

    fn get_local(
        &self,
        ids: &[u64],
        results: &mut FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>,
    ) -> (usize, Vec<u64>, StaleEntries) {
        let Some(cache) = &self.cache else {
            let misses = if ids.len() > 1 {
                let mut seen = FxHashSet::with_capacity_and_hasher(ids.len(), Default::default());
                ids.iter().copied().filter(|&id| seen.insert(id)).collect()
            } else {
                ids.to_vec()
            };
            return (0, misses, StaleEntries::default());
        };
        let mut hits = 0;
        let mut misses = Vec::new();
        let mut seen_misses = FxHashSet::default();
        let mut stale = StaleEntries::default();
        let mut stale_ages = self.probe.is_some().then(StaleAgeCounts::default);
        let mut wall_now_ms = None;
        let now = self.clock.now();
        let dedup = ids.len() > 1;
        for &tweet_id in ids {
            if dedup && (results.contains_key(&tweet_id) || seen_misses.contains(&tweet_id)) {
                continue;
            }
            match cache.get(&tweet_id) {
                Some(entry) if now < entry.expires_at => {
                    hits += 1;
                    results.insert(tweet_id, Ok(entry.labels()));
                }
                entry => {
                    if dedup {
                        seen_misses.insert(tweet_id);
                    }
                    if let Some(entry) = entry {
                        if let Some(stale_ages) = &mut stale_ages {
                            let now_ms = *wall_now_ms.get_or_insert_with(|| (self.now_ms)());
                            let bucket =
                                StaleAgeBucket::of(now.saturating_duration_since(entry.expires_at));
                            stale_ages[TweetAge::of(tweet_id, now_ms)][bucket] += 1;
                        }
                        stale.insert(tweet_id, entry.labels());
                    }
                    misses.push(tweet_id);
                }
            }
        }
        if let Some(stale_ages) = stale_ages
            && !stale.is_empty()
        {
            self.metrics.stale_age_keys(&stale_ages);
        }
        (hits, misses, stale)
    }

    fn backfill_local(
        &self,
        remote_results: LookupResults,
        results: &mut FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>,
    ) -> Vec<(u64, FailureKind)> {
        let mut wall_now = None;
        let mut expires_at = None;
        let mut failed = Vec::new();
        for (id, result) in remote_results {
            if let Err(failure) = &result {
                failed.push((id, failure.kind));
            }
            let result = result.map(|map| {
                if map.labels.is_empty() {
                    empty_labels()
                } else {
                    Arc::new(map)
                }
            });
            if let Some(cache) = &self.cache
                && let Ok(label_map) = &result
                && !is_future_dated(id, *wall_now.get_or_insert_with(SystemTime::now))
            {
                let labels = (!label_map.labels.is_empty()).then(|| Arc::clone(label_map));
                cache.insert(
                    id,
                    Entry {
                        labels,
                        expires_at: *expires_at.get_or_insert_with(|| self.clock.now() + TTL),
                    },
                );
            }
            results.insert(id, result);
        }
        failed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::remote::FailureKind;
    use crate::testing::RecordedStats;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
    use tonic::async_trait;

    struct FakeRemote {
        results: HashMap<u64, Result<vf_pb::SafetyLabelMap, LookupError>>,
        fetched_keys: AtomicUsize,
    }

    impl FakeRemote {
        fn new(results: HashMap<u64, Result<vf_pb::SafetyLabelMap, LookupError>>) -> Arc<Self> {
            Arc::new(Self {
                results,
                fetched_keys: AtomicUsize::new(0),
            })
        }

        fn fetched_keys(&self) -> usize {
            self.fetched_keys.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl RemoteLabels for FakeRemote {
        async fn get(
            &self,
            ids: &[u64],
            _stale: &StaleEntries,
            _answer_by: Option<Instant>,
        ) -> LookupResults {
            self.fetched_keys.fetch_add(ids.len(), Ordering::SeqCst);
            ids.iter()
                .filter_map(|id| self.results.get(id).map(|result| (*id, result.clone())))
                .collect()
        }

        fn set_policy(&self, _policy: LabelCachePolicy) {}

        fn set_ramp(&self, _switches: RampSwitches) {}
    }

    fn proto_label(expires_at_msec: Option<i64>) -> vf_pb::SafetyLabel {
        vf_pb::SafetyLabel {
            expires_at_msec,
            ..vf_pb::SafetyLabel::default()
        }
    }

    fn found(tweet_id: u64) -> Arc<FakeRemote> {
        FakeRemote::new(HashMap::from([(
            tweet_id,
            Ok(vf_pb::SafetyLabelMap {
                labels: HashMap::from([(1, proto_label(None))]),
            }),
        )]))
    }

    fn l1_expiry(source: &SafetyLabelSource, tweet_id: u64) -> Option<quanta::Instant> {
        source
            .cache
            .as_ref()
            .and_then(|cache| cache.get(&tweet_id))
            .map(|entry| entry.expires_at)
    }

    fn tweet_id_created_at(created_at: SystemTime) -> u64 {
        let since_epoch = created_at.duration_since(UNIX_EPOCH).unwrap();
        let created_ms = since_epoch
            .as_secs()
            .checked_mul(1000)
            .and_then(|secs_ms| secs_ms.checked_add(u64::from(since_epoch.subsec_millis())))
            .unwrap();
        created_ms.checked_sub(tweet_timestamp_ms(0)).unwrap() << 22
    }

    #[tokio::test]
    async fn get_backfills_remote_successes_into_l1() {
        let remote = found(42);
        let source = SafetyLabelSource::new(
            Arc::<FakeRemote>::clone(&remote),
            Some(1024),
            LabelMetrics::default(),
        );

        let results1 = source.get(&[42], None).await;
        let first = Arc::clone(results1.get(&42).unwrap().as_ref().unwrap());
        assert_eq!(remote.fetched_keys(), 1);
        assert!(l1_expiry(&source, 42).is_some());

        let results2 = source.get(&[42], None).await;
        assert!(Arc::ptr_eq(
            results2.get(&42).unwrap().as_ref().unwrap(),
            &first
        ));
        assert_eq!(remote.fetched_keys(), 1);
    }

    #[tokio::test]
    async fn get_never_backfills_a_remote_error_into_l1() {
        let remote = FakeRemote::new(HashMap::from([(
            42,
            Err(LookupError::new(FailureKind::ManhattanFetch, "down")),
        )]));
        let source = SafetyLabelSource::new(
            Arc::<FakeRemote>::clone(&remote),
            Some(1024),
            LabelMetrics::default(),
        );

        let results1 = source.get(&[42], None).await;
        assert!(results1.get(&42).unwrap().is_err());
        assert!(l1_expiry(&source, 42).is_none());

        let results2 = source.get(&[42], None).await;
        assert!(results2.get(&42).unwrap().is_err());
        assert_eq!(remote.fetched_keys(), 2);
    }

    #[tokio::test]
    async fn without_an_l1_every_read_goes_remote() {
        let remote = found(42);
        let source = SafetyLabelSource::new(
            Arc::<FakeRemote>::clone(&remote),
            None,
            LabelMetrics::default(),
        );

        for _ in 0..2 {
            assert!(source.get(&[42], None).await.get(&42).unwrap().is_ok());
        }
        assert_eq!(remote.fetched_keys(), 2);
    }

    #[tokio::test]
    async fn get_does_not_backfill_future_tweet_id_into_l1() {
        let tweet_id = tweet_id_created_at(SystemTime::now() + Duration::from_secs(60));
        let source = SafetyLabelSource::new(found(tweet_id), Some(1024), LabelMetrics::default());

        let results = source.get(&[tweet_id], None).await;

        assert!(results.get(&tweet_id).unwrap().is_ok());
        assert!(l1_expiry(&source, tweet_id).is_none());
    }

    #[tokio::test]
    async fn entry_at_ttl_is_refetched_and_restamped() {
        let (clock, mock) = Clock::mock();
        let tweet_id = tweet_id_created_at(SystemTime::now() - Duration::from_secs(60));
        let remote = found(tweet_id);
        let source = SafetyLabelSource::with_clocks(
            Arc::<FakeRemote>::clone(&remote),
            Some(1024),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::default(),
        );

        source.get(&[tweet_id], None).await;
        let first_expiry = l1_expiry(&source, tweet_id).expect("backfilled");

        mock.increment(TTL);
        source.get(&[tweet_id], None).await;
        let restamped = l1_expiry(&source, tweet_id).expect("re-backfilled");

        assert_eq!(remote.fetched_keys(), 2);
        assert!(restamped > first_expiry);
    }

    #[tokio::test]
    async fn an_expired_entry_evicted_by_the_batchs_backfill_still_answers_the_outage() {
        let (clock, _mock) = Clock::mock();
        let remote = FakeRemote::new(
            (2..66)
                .map(|id| (id, Ok(vf_pb::SafetyLabelMap::default())))
                .chain([(
                    1,
                    Err(LookupError::new(FailureKind::LabelCacheUnavailable, "down")),
                )])
                .collect(),
        );
        let source = SafetyLabelSource::with_clocks(
            remote,
            Some(1),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::default(),
        );
        let stale = Arc::new(vf_pb::SafetyLabelMap {
            labels: HashMap::from([(1, proto_label(None))]),
        });
        source.cache.as_ref().unwrap().insert(
            1,
            Entry {
                labels: Some(Arc::clone(&stale)),
                expires_at: source.clock.now(),
            },
        );

        let ids: Vec<u64> = (1..66).collect();
        let results = source.get(&ids, None).await;

        assert_eq!(results.get(&1).unwrap().as_deref().ok(), Some(&*stale));
    }

    #[tokio::test]
    async fn a_failed_manhattan_read_answers_from_the_expired_entry_and_fails_without_one() {
        let (clock, _mock) = Clock::mock();
        let failed = || Err(LookupError::new(FailureKind::ManhattanFetch, "down"));
        let stats = Arc::new(RecordedStats::default());
        let source = SafetyLabelSource::with_clocks(
            FakeRemote::new(HashMap::from([(1, failed()), (2, failed())])),
            Some(8),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _)),
        );
        let stale = Arc::new(vf_pb::SafetyLabelMap {
            labels: HashMap::from([(1, proto_label(None))]),
        });
        source.hold_expired(1, Arc::clone(&stale));

        let results = source.get(&[1, 2], None).await;

        assert_eq!(results.get(&1).unwrap().as_deref().ok(), Some(&*stale));
        assert!(matches!(
            results.get(&2),
            Some(Err(failure)) if failure.kind == FailureKind::ManhattanFetch
        ));
        let outage = |result| {
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", result), ("kind", "manhattan_fetch")],
            )
        };
        assert_eq!((outage("stale"), outage("failed")), (1, 1));
    }

    fn label_ids(map: &vf_pb::SafetyLabelMap) -> Vec<i32> {
        let mut ids: Vec<i32> = map.labels.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    #[tokio::test]
    async fn a_cached_label_drops_out_after_it_expires_without_a_refetch() {
        let now = Arc::new(AtomicI64::new(1_000));
        let now_ms = Arc::clone(&now);
        let remote = FakeRemote::new(HashMap::from([(
            42,
            Ok(vf_pb::SafetyLabelMap {
                labels: HashMap::from([
                    (1, proto_label(None)),
                    (2, proto_label(Some(1_000))),
                    (3, proto_label(Some(5_000))),
                ]),
            }),
        )]));
        let source = SafetyLabelSource::with_clocks(
            Arc::<FakeRemote>::clone(&remote),
            Some(8),
            Clock::new(),
            Arc::new(move || now_ms.load(Ordering::Relaxed)),
            LabelMetrics::default(),
        );

        let first = source.get(&[42], None).await;
        assert_eq!(
            label_ids(first.get(&42).unwrap().as_ref().unwrap()),
            vec![1, 3]
        );
        assert_eq!(remote.fetched_keys(), 1);

        now.store(5_000, Ordering::Relaxed);
        let later = source.get(&[42], None).await;
        assert_eq!(
            label_ids(later.get(&42).unwrap().as_ref().unwrap()),
            vec![1]
        );
        assert_eq!(remote.fetched_keys(), 1);

        now.store(0, Ordering::Relaxed);
        let rewound = source.get(&[42], None).await;
        assert_eq!(
            label_ids(rewound.get(&42).unwrap().as_ref().unwrap()),
            vec![1, 2, 3]
        );
        assert_eq!(remote.fetched_keys(), 1);
    }

    #[tokio::test]
    async fn empty_label_maps_share_static_storage_across_refetches() {
        let (clock, mock) = Clock::mock();
        let tweet_id = tweet_id_created_at(SystemTime::now() - Duration::from_secs(60));
        let remote = FakeRemote::new(HashMap::from([(
            tweet_id,
            Ok(vf_pb::SafetyLabelMap::default()),
        )]));
        let source = SafetyLabelSource::with_clocks(
            Arc::<FakeRemote>::clone(&remote),
            Some(16),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::default(),
        );

        let first = Arc::clone(
            source.get(&[tweet_id], None).await[&tweet_id]
                .as_ref()
                .unwrap(),
        );
        let hit = Arc::clone(
            source.get(&[tweet_id], None).await[&tweet_id]
                .as_ref()
                .unwrap(),
        );
        mock.increment(TTL);
        let refetched = Arc::clone(
            source.get(&[tweet_id], None).await[&tweet_id]
                .as_ref()
                .unwrap(),
        );

        assert!(first.labels.is_empty());
        assert!(Arc::ptr_eq(&first, &hit));
        assert!(Arc::ptr_eq(&first, &refetched));
        assert_eq!(remote.fetched_keys(), 2);

        let failing_id = tweet_id + (1 << 22);
        let outage_source = SafetyLabelSource::with_clocks(
            FakeRemote::new(HashMap::from([(
                failing_id,
                Err(LookupError::new(FailureKind::ManhattanFetch, "down")),
            )])),
            Some(16),
            Clock::new(),
            Arc::new(system_unix_ms),
            LabelMetrics::default(),
        );
        outage_source.hold_expired(failing_id, empty_labels());
        let stale_empty = Arc::clone(
            outage_source.get(&[failing_id], None).await[&failing_id]
                .as_ref()
                .unwrap(),
        );
        assert!(stale_empty.labels.is_empty());
        assert!(Arc::ptr_eq(&first, &stale_empty));
    }

    #[tokio::test]
    async fn duplicate_ids_are_idempotent_across_fresh_expired_and_absent_local_states() {
        let (clock, _mock) = Clock::mock();
        let stats = Arc::new(RecordedStats::default());
        let remote = FakeRemote::new(HashMap::from([
            (1, Ok(vf_pb::SafetyLabelMap::default())),
            (2, Ok(vf_pb::SafetyLabelMap::default())),
            (3, Ok(vf_pb::SafetyLabelMap::default())),
        ]));
        let source = SafetyLabelSource::with_clocks(
            Arc::<FakeRemote>::clone(&remote),
            Some(16),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _)),
        );
        source.get(&[1], None).await;
        assert_eq!(remote.fetched_keys(), 1);
        source.hold_expired(2, empty_labels());

        let dup = source.get(&[1, 2, 3, 1, 2, 3, 2, 3], None).await;
        assert_eq!(dup.len(), 3);
        assert!(dup.values().all(Result::is_ok));
        assert_eq!(
            remote.fetched_keys(),
            3,
            "only distinct expired/absent ids 2 and 3 hit remote"
        );
        let local = |result| {
            stats.count(
                "vf_label_source_cache_keys",
                &[("tier", "local"), ("result", result)],
            )
        };
        assert_eq!((local("hit"), local("expired"), local("miss")), (1, 1, 2));
    }

    #[tokio::test]
    async fn get_marking_stale_and_get_satisfy_completeness_and_expiry_laws() {
        let now_ms = 10_000i64;
        let (clock, _mock) = Clock::mock();
        let remote = FakeRemote::new(HashMap::from([
            (
                1,
                Ok(vf_pb::SafetyLabelMap {
                    labels: HashMap::from([
                        (10, proto_label(None)),
                        (11, proto_label(Some(now_ms))),
                    ]),
                }),
            ),
            (
                2,
                Err(LookupError::new(FailureKind::ManhattanFetch, "down")),
            ),
            (
                3,
                Err(LookupError::new(FailureKind::LabelCacheUnavailable, "down")),
            ),
            (
                4,
                Ok(vf_pb::SafetyLabelMap {
                    labels: HashMap::from([
                        (20, proto_label(Some(now_ms - 1))),
                        (21, proto_label(Some(now_ms + 1))),
                    ]),
                }),
            ),
        ]));
        let source = SafetyLabelSource::with_clocks(
            remote,
            Some(32),
            clock,
            Arc::new(move || now_ms),
            LabelMetrics::default(),
        );
        source.get(&[1], None).await;
        source.hold_expired(
            2,
            Arc::new(vf_pb::SafetyLabelMap {
                labels: HashMap::from([
                    (30, proto_label(Some(now_ms - 5))),
                    (31, proto_label(Some(now_ms + 5))),
                ]),
            }),
        );

        let request = [1, 2, 3, 4, 2, 1, 4, 3];
        let marked = source.get_marking_stale(&request, None).await;
        assert_eq!(marked.labels.len(), 4);
        assert_eq!(marked.stale.len(), 1);
        assert_eq!(marked.stale[0].0, 2);
        assert!(marked.labels[&2].is_err());
        assert!(marked.labels[&3].is_err());
        for (_, map) in &marked.stale {
            assert!(
                map.labels
                    .values()
                    .all(|l| label_is_live(l.expires_at_msec, now_ms))
            );
        }
        for map in marked.labels.values().filter_map(|r| r.as_ref().ok()) {
            assert!(
                map.labels
                    .values()
                    .all(|l| label_is_live(l.expires_at_msec, now_ms))
            );
        }

        let merged = source.get(&request, None).await;
        assert_eq!(merged.len(), 4);
        assert!(merged[&1].is_ok());
        assert!(merged[&2].is_ok());
        assert!(merged[&3].is_err());
        assert!(merged[&4].is_ok());
        for map in merged.values().filter_map(|r| r.as_ref().ok()) {
            assert!(
                map.labels
                    .values()
                    .all(|l| label_is_live(l.expires_at_msec, now_ms))
            );
        }
    }

    struct GatedRemote {
        started: tokio::sync::Notify,
        release: tokio::sync::Notify,
        results: HashMap<u64, Result<vf_pb::SafetyLabelMap, LookupError>>,
    }

    #[async_trait]
    impl RemoteLabels for GatedRemote {
        async fn get(
            &self,
            ids: &[u64],
            _stale: &StaleEntries,
            _answer_by: Option<Instant>,
        ) -> LookupResults {
            self.started.notify_one();
            self.release.notified().await;
            ids.iter()
                .filter_map(|id| self.results.get(id).map(|r| (*id, r.clone())))
                .collect()
        }

        fn set_policy(&self, _policy: LabelCachePolicy) {}

        fn set_ramp(&self, _switches: RampSwitches) {}
    }

    #[tokio::test]
    async fn dedup_probe_records_inflight_overlap_stale_age_and_refetch_diffs_only_when_enabled() {
        let now_time = SystemTime::now();
        let now_ms =
            i64::try_from(now_time.duration_since(UNIX_EPOCH).unwrap().as_millis()).unwrap();
        let new_id = tweet_id_created_at(now_time - Duration::from_secs(60));
        let old_id = tweet_id_created_at(now_time - Duration::from_secs(600));
        let miss_id = tweet_id_created_at(now_time - Duration::from_secs(120));

        let unchanged = vf_pb::SafetyLabelMap {
            labels: HashMap::from([(1, proto_label(None))]),
        };
        let changed = vf_pb::SafetyLabelMap {
            labels: HashMap::from([(2, proto_label(None))]),
        };
        let remote_results = HashMap::from([
            (new_id, Ok(unchanged.clone())),
            (old_id, Ok(changed)),
            (miss_id, Ok(vf_pb::SafetyLabelMap::default())),
        ]);

        let off_stats = Arc::new(RecordedStats::default());
        let (off_clock, off_mock) = Clock::mock();
        let off_source = SafetyLabelSource::with_clocks(
            FakeRemote::new(remote_results.clone()),
            Some(32),
            off_clock,
            Arc::new(move || now_ms),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&off_stats) as _)),
        );
        off_source.hold_expired(new_id, Arc::new(unchanged.clone()));
        off_mock.increment(Duration::from_secs(3));
        off_source.get(&[new_id, miss_id], None).await;
        assert_eq!(
            off_stats.count("vf_label_source_coalesce_keys", &[("role", "led")]),
            0
        );
        assert_eq!(
            off_stats.count(
                "vf_label_source_stale_age_keys",
                &[("bucket", "le_5s"), ("tweet_age", "new")]
            ),
            0
        );
        assert_eq!(
            off_stats.count(
                "vf_label_source_stale_refetch_keys",
                &[("result", "unchanged"), ("tweet_age", "new")]
            ),
            0
        );

        let stats = Arc::new(RecordedStats::default());
        let (clock, mock) = Clock::mock();
        let gated = Arc::new(GatedRemote {
            started: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            results: remote_results,
        });
        let source = Arc::new(
            SafetyLabelSource::with_clocks(
                Arc::<GatedRemote>::clone(&gated),
                Some(32),
                clock,
                Arc::new(move || now_ms),
                LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _)),
            )
            .with_dedup_probe(),
        );
        source.hold_expired(new_id, Arc::new(unchanged.clone()));
        mock.increment(Duration::from_secs(3));
        source.hold_expired(old_id, Arc::new(unchanged));
        mock.increment(Duration::from_secs(12));

        let s1 = Arc::clone(&source);
        let first = tokio::spawn(async move { s1.get(&[new_id, old_id], None).await });
        gated.started.notified().await;

        let s2 = Arc::clone(&source);
        let second = tokio::spawn(async move { s2.get(&[old_id, miss_id], None).await });
        gated.started.notified().await;

        gated.release.notify_waiters();
        first.await.unwrap();
        second.await.unwrap();

        assert_eq!(
            stats.count("vf_label_source_coalesce_keys", &[("role", "led")]),
            3
        );
        assert_eq!(
            stats.count("vf_label_source_coalesce_keys", &[("role", "joined")]),
            1
        );
        assert_eq!(
            stats.count(
                "vf_label_source_stale_age_keys",
                &[("bucket", "le_30s"), ("tweet_age", "new")]
            ),
            1
        );
        assert_eq!(
            stats.count(
                "vf_label_source_stale_age_keys",
                &[("bucket", "le_30s"), ("tweet_age", "old")]
            ),
            2
        );
        assert_eq!(
            stats.count(
                "vf_label_source_stale_refetch_keys",
                &[("result", "unchanged"), ("tweet_age", "new")]
            ),
            1
        );
        assert_eq!(
            stats.count(
                "vf_label_source_stale_refetch_keys",
                &[("result", "changed"), ("tweet_age", "old")]
            ),
            2
        );
    }
}
