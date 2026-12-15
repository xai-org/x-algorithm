use enum_map::EnumMap;
use quanta::Clock;
use quick_cache::UnitWeighter;
use quick_cache::sync::{Cache, DefaultLifecycle};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::time::Instant;
use tracing::info;
use xai_visibility_filtering_proto as vf_pb;

use super::consistency::ConsistencyChecker;
use super::dragonfly::{LabelCachePolicy, RampSwitches};
use super::encoded::EncodedLabelMap;
use super::metrics::{CacheKeyCounts, CacheTier, LabelMetrics};
use super::probe::{DedupProbe, StaleAgeBucket, StaleAgeCounts, StaleRefetchCounts, TweetAge};
use super::remote::{FailureKind, LookupError, LookupResults, RemoteLabels, StaleIds};
use super::response::{AccountedMismatch, GetSafetyLabelsBatch};

const TTL_NS: u64 = 10 * 1_000_000_000;
const TTL: Duration = Duration::from_nanos(TTL_NS);
pub(crate) const REPLY_ALLOWANCE: Duration = Duration::from_millis(5);
const EXPIRED_FLAG: u64 = 1 << 63;
const HAS_EXPIRY_FLAG: u64 = 1 << 62;
const TIME_MASK: u64 = !(EXPIRED_FLAG | HAS_EXPIRY_FLAG);
const HEALTHY_TTL_JITTER_DIVISOR: u64 = 6;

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

fn jittered_ttl_ns(tweet_id: u64, ttl_ns: u64) -> u64 {
    let span = ttl_ns / HEALTHY_TTL_JITTER_DIVISOR;
    if span == 0 {
        return ttl_ns;
    }
    let mut x = tweet_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ttl_ns - (x % span)
}

#[derive(Clone)]
struct ParsedEntry {
    labels: Option<Arc<vf_pb::SafetyLabelMap>>,
    stamp: u64,
}

const _: () = {
    assert!(std::mem::size_of::<ParsedEntry>() == 16);
};

impl ParsedEntry {
    fn live(labels: Option<Arc<vf_pb::SafetyLabelMap>>, inserted_ns: u64) -> Self {
        Self {
            labels,
            stamp: inserted_ns & TIME_MASK,
        }
    }

    fn force_expired(labels: Option<Arc<vf_pb::SafetyLabelMap>>, expired_ns: u64) -> Self {
        Self {
            labels,
            stamp: (expired_ns & TIME_MASK) | EXPIRED_FLAG,
        }
    }

    fn into_labels(self) -> Arc<vf_pb::SafetyLabelMap> {
        self.labels.unwrap_or_else(empty_labels)
    }

    fn is_force_expired(&self) -> bool {
        self.stamp & EXPIRED_FLAG != 0
    }

    fn timestamp_ns(&self) -> u64 {
        self.stamp & TIME_MASK
    }
}

#[derive(Clone)]
struct EncodedEntry {
    payload: Option<EncodedLabelMap>,
    stamp: u64,
}

const _: () = {
    assert!(std::mem::size_of::<EncodedEntry>() == 24);
};

impl EncodedEntry {
    fn new(payload: Option<EncodedLabelMap>, timestamp_ns: u64, flags: u64) -> Self {
        let expiry_flag = if payload
            .as_ref()
            .is_some_and(|p| p.min_expires_at_msec().is_some())
        {
            HAS_EXPIRY_FLAG
        } else {
            0
        };
        Self {
            payload,
            stamp: (timestamp_ns & TIME_MASK) | flags | expiry_flag,
        }
    }

    fn live(payload: Option<EncodedLabelMap>, inserted_ns: u64) -> Self {
        Self::new(payload, inserted_ns, 0)
    }

    fn force_expired(payload: Option<EncodedLabelMap>, expired_ns: u64) -> Self {
        Self::new(payload, expired_ns, EXPIRED_FLAG)
    }

    fn into_payload(self) -> Option<EncodedLabelMap> {
        self.payload
    }

    fn has_expiry(&self) -> bool {
        self.stamp & HAS_EXPIRY_FLAG != 0
    }

    fn is_force_expired(&self) -> bool {
        self.stamp & EXPIRED_FLAG != 0
    }

    fn timestamp_ns(&self) -> u64 {
        self.stamp & TIME_MASK
    }
}

type ParsedCache = Cache<u64, ParsedEntry, UnitWeighter, FxBuildHasher>;
type EncodedCache = Cache<u64, EncodedEntry, UnitWeighter, FxBuildHasher>;

enum LocalStore {
    Parsed(ParsedCache),
    Encoded(EncodedCache),
}

struct ParsedLocalLookup {
    hits: usize,
    misses: Vec<u64>,
    stale_ids: StaleIds,
    stale_values: Vec<(u64, Arc<vf_pb::SafetyLabelMap>)>,
}

struct LocalCache {
    store: LocalStore,
    clock: Clock,
    epoch: quanta::Instant,
}

fn build_cache<V: Clone>(capacity: usize) -> Cache<u64, V, UnitWeighter, FxBuildHasher> {
    let cache = Cache::with(
        capacity,
        u64::try_from(capacity).unwrap_or(u64::MAX),
        UnitWeighter,
        FxBuildHasher,
        DefaultLifecycle::default(),
    );
    cache.reserve(capacity);
    cache
}

impl LocalCache {
    fn new(capacity: usize, clock: Clock, encoded: bool) -> Self {
        let store = if encoded {
            LocalStore::Encoded(build_cache(capacity))
        } else {
            LocalStore::Parsed(build_cache(capacity))
        };
        let epoch = clock.now();
        Self {
            store,
            clock,
            epoch,
        }
    }

    fn now_ns(&self) -> u64 {
        let nanos = self
            .clock
            .now()
            .saturating_duration_since(self.epoch)
            .as_nanos();
        u64::try_from(nanos).unwrap_or(TIME_MASK) & TIME_MASK
    }

    fn insert_backfill_parsed(
        cache: &ParsedCache,
        tweet_id: u64,
        label_map: &Arc<vf_pb::SafetyLabelMap>,
        inserted_ns: u64,
        wall_now: &mut Option<SystemTime>,
    ) {
        if is_future_dated(tweet_id, *wall_now.get_or_insert_with(SystemTime::now)) {
            return;
        }
        let labels = (!label_map.labels.is_empty()).then(|| Arc::clone(label_map));
        cache.insert(tweet_id, ParsedEntry::live(labels, inserted_ns));
    }

    fn insert_backfill_encoded(
        cache: &EncodedCache,
        tweet_id: u64,
        payload: Option<EncodedLabelMap>,
        inserted_ns: u64,
        wall_now: &mut Option<SystemTime>,
    ) {
        if is_future_dated(tweet_id, *wall_now.get_or_insert_with(SystemTime::now)) {
            return;
        }
        cache.insert(tweet_id, EncodedEntry::live(payload, inserted_ns));
    }
}

#[derive(Clone, Copy)]
struct TtlWindow {
    now_ns: u64,
    local_ttl_ns: u64,
    healthy_ttl: HealthyTtl,
    healthy_since: Option<u64>,
    effective_healthy_ns: u64,
}

impl TtlWindow {
    fn new(source: &SafetyLabelSource, now_ns: u64) -> Self {
        let (healthy_since, effective_healthy_ns) = match source.healthy_ttl {
            HealthyTtl::Disabled => (None, source.local_ttl_ns),
            HealthyTtl::EvictionOnly => (
                source
                    .healthy_since_plus_one
                    .load(Ordering::Acquire)
                    .checked_sub(1),
                u64::MAX,
            ),
            HealthyTtl::Bounded(healthy_ns) => (
                source
                    .healthy_since_plus_one
                    .load(Ordering::Acquire)
                    .checked_sub(1),
                healthy_ns.max(source.local_ttl_ns),
            ),
        };
        Self {
            now_ns,
            local_ttl_ns: source.local_ttl_ns,
            healthy_ttl: source.healthy_ttl,
            healthy_since,
            effective_healthy_ns,
        }
    }

    #[inline]
    fn check(&self, tweet_id: u64, timestamp_ns: u64, force_expired: bool) -> Result<u64, u64> {
        let age_ns = self.now_ns.saturating_sub(timestamp_ns);
        if force_expired {
            return Err(age_ns);
        }
        let ttl_ns = match (self.healthy_ttl, self.healthy_since) {
            (HealthyTtl::EvictionOnly, Some(since_ns)) if timestamp_ns >= since_ns => u64::MAX,
            (HealthyTtl::Bounded(_), Some(since_ns)) if timestamp_ns >= since_ns => {
                jittered_ttl_ns(tweet_id, self.effective_healthy_ns).max(self.local_ttl_ns)
            }
            _ => self.local_ttl_ns,
        };
        if age_ns < ttl_ns {
            Ok(age_ns)
        } else {
            Err(age_ns.saturating_sub(ttl_ns))
        }
    }
}

fn filter_expired_parsed(
    map: &mut Arc<vf_pb::SafetyLabelMap>,
    now_ms: &mut Option<i64>,
    clock: &dyn Fn() -> i64,
) -> usize {
    if map.labels.is_empty() {
        return 0;
    }
    let has_expired = map.labels.values().any(|label| {
        label.expires_at_msec.is_some()
            && !label_is_live(label.expires_at_msec, *now_ms.get_or_insert_with(clock))
    });
    if !has_expired {
        return 0;
    }
    let now = *now_ms.get_or_insert_with(clock);
    let live = drop_expired_labels(map, now);
    let dropped = map.labels.len() - live.labels.len();
    *map = if live.labels.is_empty() {
        empty_labels()
    } else {
        Arc::new(live)
    };
    dropped
}

pub struct LabelResults {
        pub labels: FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>,
        pub stale: Vec<(u64, Arc<vf_pb::SafetyLabelMap>)>,
}

#[derive(Clone, Copy)]
enum HealthyTtl {
    Disabled,
    EvictionOnly,
    Bounded(u64),
}

pub struct SafetyLabelSource {
        local: Option<LocalCache>,
    local_ttl_ns: u64,
    healthy_ttl: HealthyTtl,
    remote: Arc<dyn RemoteLabels>,
    now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
    metrics: LabelMetrics,
    probe: Option<Box<DedupProbe>>,
    consistency: Option<ConsistencyChecker>,
            healthy_since_plus_one: AtomicU64,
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

    pub(crate) fn new_encoded(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        metrics: LabelMetrics,
    ) -> Self {
        let now_ms = Arc::new(system_unix_ms);
        Self::with_clocks_mode(remote, cache_capacity, Clock::new(), now_ms, metrics, true)
    }

        pub(crate) fn with_clocks(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        clock: Clock,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: LabelMetrics,
    ) -> Self {
        Self::with_clocks_mode(remote, cache_capacity, clock, now_ms, metrics, false)
    }

    #[cfg(test)]
    pub(crate) fn with_clocks_encoded(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        clock: Clock,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: LabelMetrics,
    ) -> Self {
        Self::with_clocks_mode(remote, cache_capacity, clock, now_ms, metrics, true)
    }

    fn with_clocks_mode(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        clock: Clock,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: LabelMetrics,
        encoded: bool,
    ) -> Self {
        info!(
            cache_capacity = cache_capacity.unwrap_or(0),
            ttl_secs = TTL.as_secs(),
            encoded_l1 = encoded,
            "Hot-key cache initialized (single pool, per-entry TTL)"
        );
        Self {
            local: cache_capacity.map(|capacity| LocalCache::new(capacity, clock, encoded)),
            local_ttl_ns: TTL_NS,
            healthy_ttl: HealthyTtl::Disabled,
            remote,
            now_ms,
            metrics,
            probe: None,
            consistency: None,
            healthy_since_plus_one: AtomicU64::new(0),
        }
    }

            #[must_use]
    pub fn with_local_ttl(mut self, ttl: Duration) -> Self {
        if !ttl.is_zero() {
            self.local_ttl_ns = u64::try_from(ttl.as_nanos()).unwrap_or(u64::MAX);
        }
        self
    }

        #[must_use]
    pub fn with_dedup_probe(mut self) -> Self {
        self.probe = Some(Box::new(DedupProbe::new()));
        self
    }

                #[must_use]
    pub fn with_invalidation_ttl(mut self, healthy_ttl: Option<Duration>) -> Self {
        if self.local.is_none() {
            return self;
        }
        self.healthy_ttl = match healthy_ttl {
            Some(ttl) => HealthyTtl::Bounded(u64::try_from(ttl.as_nanos()).unwrap_or(u64::MAX)),
            None => HealthyTtl::EvictionOnly,
        };
        self
    }

            #[must_use]
    pub fn with_consistency_check(mut self, sample_one_in: u64) -> Self {
        if self.local.is_none() {
            return self;
        }
        self.consistency = ConsistencyChecker::new(
            sample_one_in,
            Arc::clone(&self.remote),
            Arc::clone(&self.now_ms),
            self.metrics.clone(),
        );
        self
    }

                pub fn set_invalidation_healthy(&self, healthy: bool) {
        let Some(local) = &self.local else {
            return;
        };
        if healthy {
            let stamp = local.now_ns().saturating_add(1);
            let _ = self
                .healthy_since_plus_one
                .compare_exchange(0, stamp, Ordering::Release, Ordering::Relaxed)
                .ok();
        } else {
            self.healthy_since_plus_one.store(0, Ordering::Release);
        }
    }

        pub fn invalidate_local(&self, tweet_ids: &[u64]) -> usize {
        if tweet_ids.is_empty() {
            return 0;
        }
        let Some(local) = &self.local else {
            return 0;
        };
        let mut evicted = 0;
        match &local.store {
            LocalStore::Parsed(cache) => {
                for &id in tweet_ids {
                    if cache.remove(&id).is_some() {
                        evicted += 1;
                    }
                }
            }
            LocalStore::Encoded(cache) => {
                for &id in tweet_ids {
                    if cache.remove(&id).is_some() {
                        evicted += 1;
                    }
                }
            }
        }
        self.metrics.l1_invalidations(tweet_ids.len(), evicted);
        evicted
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

        let ParsedLocalLookup {
            hits: local_hits,
            misses: local_misses,
            stale_ids,
            stale_values,
        } = self.get_local(ids, &mut results);
        let (batch_size, expired) = (local_misses.len(), stale_values.len());
        let mut now_ms = None;

        let mut stale_answers = if local_misses.is_empty() {
            Vec::new()
        } else {
            let answer_by =
                deadline.map(|deadline| deadline.checked_sub(REPLY_ALLOWANCE).unwrap_or(deadline));
            let read_ns = self.local.as_ref().map(LocalCache::now_ns);
            let in_flight = self
                .probe
                .as_deref()
                .map(|probe| probe.begin(&local_misses, &self.metrics));
            let remote_results = self.remote.get(&local_misses, &stale_ids, answer_by).await;
            let failed = self.backfill_local(remote_results, read_ns, &mut results);
            drop(in_flight);
            if self.probe.is_some() && !stale_values.is_empty() {
                let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                DedupProbe::record_refetch(&stale_values, &results, now, &self.metrics);
            }
            if failed.is_empty() {
                Vec::new()
            } else {
                self.serve_stale(failed, &stale_values)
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
            dropped += filter_expired_parsed(map, &mut now_ms, self.now_ms.as_ref());
        }
        self.metrics.expired_labels(dropped);

        LabelResults {
            labels: results,
            stale: stale_answers,
        }
    }

    pub(crate) async fn get_batch_unique(
        &self,
        unique_ids: &[u64],
        deadline: Option<Instant>,
    ) -> Result<(GetSafetyLabelsBatch, EnumMap<FailureKind, usize>), AccountedMismatch> {
        if let Some(local) = &self.local
            && let LocalStore::Encoded(cache) = &local.store
        {
            return self
                .get_batch_unique_encoded(cache, local, unique_ids, deadline)
                .await;
        }
        let resolved = self.get(unique_ids, deadline).await;
        GetSafetyLabelsBatch::try_from_resolved(resolved, unique_ids.len())
    }

    async fn get_batch_unique_encoded(
        &self,
        cache: &EncodedCache,
        local: &LocalCache,
        unique_ids: &[u64],
        deadline: Option<Instant>,
    ) -> Result<(GetSafetyLabelsBatch, EnumMap<FailureKind, usize>), AccountedMismatch> {
        if unique_ids.is_empty() {
            return Ok((GetSafetyLabelsBatch::empty(), EnumMap::default()));
        }
        let mut results = Vec::with_capacity(unique_ids.len());
        let mut misses = Vec::new();
        let mut stale_ids = StaleIds::default();
        let mut stale_values: Vec<(u64, Option<EncodedLabelMap>)> = Vec::new();
        let mut stale_ages = self.probe.is_some().then(StaleAgeCounts::default);
        let mut now_ms = None;
        let mut hits = 0usize;
        let mut dropped = 0usize;
        let ttl = TtlWindow::new(self, local.now_ns());

        for &tweet_id in unique_ids {
            let Some(entry) = cache.get(&tweet_id) else {
                misses.push(tweet_id);
                continue;
            };
            let (ts, force, has_expiry) = (
                entry.timestamp_ns(),
                entry.is_force_expired(),
                entry.has_expiry(),
            );
            let mut payload = entry.into_payload();
            match ttl.check(tweet_id, ts, force) {
                Ok(age_ns) => {
                    hits += 1;
                    if has_expiry && let Some(encoded) = payload {
                        let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                        let (live, d) = encoded.drop_expired(now);
                        payload = live;
                        dropped += d;
                    }
                    if let Some(consistency) = &self.consistency {
                        consistency.maybe_sample_encoded(
                            tweet_id,
                            payload.as_ref(),
                            Duration::from_nanos(age_ns),
                        );
                    }
                    results.push((tweet_id, payload));
                }
                Err(expired_for_ns) => {
                    if let Some(stale_ages) = &mut stale_ages {
                        let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                        let bucket = StaleAgeBucket::of(Duration::from_nanos(expired_for_ns));
                        stale_ages[TweetAge::of(tweet_id, now)][bucket] += 1;
                    }
                    stale_ids.insert(tweet_id);
                    stale_values.push((tweet_id, payload));
                    misses.push(tweet_id);
                }
            }
        }
        if let Some(stale_ages) = stale_ages
            && !stale_values.is_empty()
        {
            self.metrics.stale_age_keys(&stale_ages);
        }

        let (batch_size, expired) = (misses.len(), stale_values.len());
        let mut failed_ids = Vec::new();
        let mut failure_counts = EnumMap::<FailureKind, usize>::default();

        if !misses.is_empty() {
            let answer_by =
                deadline.map(|deadline| deadline.checked_sub(REPLY_ALLOWANCE).unwrap_or(deadline));
            let read_ns = local.now_ns();
            let in_flight = self
                .probe
                .as_deref()
                .map(|probe| probe.begin(&misses, &self.metrics));
            let remote_results = self.remote.get(&misses, &stale_ids, answer_by).await;
            now_ms = None;

            let mut wall_now = None;
            let mut failed = Vec::new();
            let mut stale_refetch = (self.probe.is_some() && !stale_values.is_empty())
                .then(StaleRefetchCounts::default);
            for (id, result) in remote_results {
                match result {
                    Ok(map) => {
                        let has_any_expiry =
                            map.labels.values().any(|l| l.expires_at_msec.is_some());
                        let (encoded, d) = if has_any_expiry {
                            let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                            EncodedLabelMap::from_live_proto(&map, now)
                        } else {
                            (EncodedLabelMap::from_proto(&map), 0)
                        };
                        dropped += d;
                        LocalCache::insert_backfill_encoded(
                            cache,
                            id,
                            encoded.clone(),
                            read_ns,
                            &mut wall_now,
                        );
                        if let Some(counts) = &mut stale_refetch
                            && stale_ids.contains(&id)
                            && let Some((_, stale_payload)) =
                                stale_values.iter().find(|(sid, _)| *sid == id)
                        {
                            let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                            DedupProbe::observe_encoded_refetch(
                                counts,
                                id,
                                stale_payload.as_ref(),
                                &map,
                                encoded.is_none(),
                                now,
                            );
                        }
                        results.push((id, encoded));
                    }
                    Err(failure) => failed.push((id, failure.kind)),
                }
            }
            drop(in_flight);
            if let Some(counts) = stale_refetch {
                self.metrics.stale_refetch_keys(&counts);
            }

            if !failed.is_empty() {
                let mut outage_counts = EnumMap::<FailureKind, (usize, usize)>::default();
                for (tweet_id, kind) in failed {
                    let stale_entry = cache
                        .peek(&tweet_id)
                        .map(|e| (e.has_expiry(), e.into_payload()))
                        .or_else(|| {
                            stale_values
                                .iter()
                                .find(|(id, _)| *id == tweet_id)
                                .map(|(_, p)| (true, p.clone()))
                        });
                    let (answered, unanswered) = &mut outage_counts[kind];
                    match stale_entry {
                        Some((has_expiry, mut payload)) => {
                            if has_expiry && let Some(encoded) = payload {
                                let now = *now_ms.get_or_insert_with(|| (self.now_ms)());
                                let (live, d) = encoded.drop_expired(now);
                                payload = live;
                                dropped += d;
                            }
                            results.push((tweet_id, payload));
                            *answered += 1;
                        }
                        None => {
                            failed_ids.push(tweet_id);
                            failure_counts[kind] += 1;
                            *unanswered += 1;
                        }
                    }
                }
                for (kind, (answered, unanswered)) in outage_counts {
                    self.metrics.outage_resolved(kind, answered, unanswered);
                }
            }
        }

        self.metrics.cache_keys(
            CacheTier::Local,
            &CacheKeyCounts {
                hit: hits,
                miss: batch_size - expired,
                expired,
                ..CacheKeyCounts::default()
            },
        );
        self.metrics.expired_labels(dropped);

        let accounted = results.len() + failed_ids.len();
        if accounted != unique_ids.len() {
            return Err(AccountedMismatch {
                requested: unique_ids.len(),
                accounted,
            });
        }
        if failed_ids.len() > 1 {
            failed_ids.sort_unstable();
        }
        Ok((
            GetSafetyLabelsBatch::from_encoded(results, failed_ids),
            failure_counts,
        ))
    }

    pub(crate) fn hold_expired(&self, tweet_id: u64, labels: Arc<vf_pb::SafetyLabelMap>) {
        if let Some(local) = &self.local {
            let expired_ns = local.now_ns();
            match &local.store {
                LocalStore::Parsed(cache) => {
                    let labels = (!labels.labels.is_empty()).then_some(labels);
                    cache.insert(tweet_id, ParsedEntry::force_expired(labels, expired_ns));
                }
                LocalStore::Encoded(cache) => {
                    let payload = EncodedLabelMap::from_proto(&labels);
                    cache.insert(tweet_id, EncodedEntry::force_expired(payload, expired_ns));
                }
            }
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
        stale_values: &[(u64, Arc<vf_pb::SafetyLabelMap>)],
    ) -> Vec<(u64, Arc<vf_pb::SafetyLabelMap>)> {
        let mut answers = Vec::new();
        let mut counts = EnumMap::<FailureKind, (usize, usize)>::default();
        for (tweet_id, kind) in failed {
            let labels = self
                .local
                .as_ref()
                .and_then(|local| match &local.store {
                    LocalStore::Parsed(cache) => {
                        cache.peek(&tweet_id).map(ParsedEntry::into_labels)
                    }
                    LocalStore::Encoded(cache) => cache.peek(&tweet_id).map(|e| {
                        e.into_payload()
                            .map_or_else(empty_labels, |p| Arc::new(p.decode_proto()))
                    }),
                })
                .or_else(|| {
                    stale_values
                        .iter()
                        .find(|(id, _)| *id == tweet_id)
                        .map(|(_, l)| Arc::clone(l))
                });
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
    ) -> ParsedLocalLookup {
        let Some(local) = &self.local else {
            let misses = if ids.len() > 1 {
                let mut seen = FxHashSet::with_capacity_and_hasher(ids.len(), Default::default());
                ids.iter().copied().filter(|&id| seen.insert(id)).collect()
            } else {
                ids.to_vec()
            };
            return ParsedLocalLookup {
                hits: 0,
                misses,
                stale_ids: StaleIds::default(),
                stale_values: Vec::new(),
            };
        };
        let mut hits = 0;
        let mut misses = Vec::new();
        let mut seen_misses = FxHashSet::default();
        let mut stale_ids = StaleIds::default();
        let mut stale_values = Vec::new();
        let mut stale_ages = self.probe.is_some().then(StaleAgeCounts::default);
        let mut wall_now_ms = None;
        let ttl = TtlWindow::new(self, local.now_ns());
        let dedup = ids.len() > 1;

        for &tweet_id in ids {
            if dedup && (results.contains_key(&tweet_id) || seen_misses.contains(&tweet_id)) {
                continue;
            }
            let fetched = match &local.store {
                LocalStore::Parsed(cache) => cache.get(&tweet_id).map(|entry| {
                    (
                        entry.timestamp_ns(),
                        entry.is_force_expired(),
                        entry.into_labels(),
                    )
                }),
                LocalStore::Encoded(cache) => cache.get(&tweet_id).map(|entry| {
                    let ts = entry.timestamp_ns();
                    let force = entry.is_force_expired();
                    let labels = entry
                        .into_payload()
                        .map_or_else(empty_labels, |p| Arc::new(p.decode_proto()));
                    (ts, force, labels)
                }),
            };
            match fetched {
                Some((ts, force_expired, labels)) => match ttl.check(tweet_id, ts, force_expired) {
                    Ok(age_ns) => {
                        hits += 1;
                        if let Some(consistency) = &self.consistency {
                            consistency.maybe_sample(
                                tweet_id,
                                &labels,
                                Duration::from_nanos(age_ns),
                            );
                        }
                        results.insert(tweet_id, Ok(labels));
                    }
                    Err(expired_for_ns) => {
                        if dedup {
                            seen_misses.insert(tweet_id);
                        }
                        if let Some(stale_ages) = &mut stale_ages {
                            let now_ms = *wall_now_ms.get_or_insert_with(|| (self.now_ms)());
                            let bucket = StaleAgeBucket::of(Duration::from_nanos(expired_for_ns));
                            stale_ages[TweetAge::of(tweet_id, now_ms)][bucket] += 1;
                        }
                        stale_ids.insert(tweet_id);
                        stale_values.push((tweet_id, labels));
                        misses.push(tweet_id);
                    }
                },
                None => {
                    if dedup {
                        seen_misses.insert(tweet_id);
                    }
                    misses.push(tweet_id);
                }
            }
        }
        if let Some(stale_ages) = stale_ages
            && !stale_values.is_empty()
        {
            self.metrics.stale_age_keys(&stale_ages);
        }
        ParsedLocalLookup {
            hits,
            misses,
            stale_ids,
            stale_values,
        }
    }

    fn backfill_local(
        &self,
        remote_results: LookupResults,
        read_ns: Option<u64>,
        results: &mut FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>,
    ) -> Vec<(u64, FailureKind)> {
        let mut wall_now = None;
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
            if let (Some(local), Some(read_ns)) = (&self.local, read_ns)
                && let Ok(label_map) = &result
            {
                match &local.store {
                    LocalStore::Parsed(cache) => {
                        LocalCache::insert_backfill_parsed(
                            cache,
                            id,
                            label_map,
                            read_ns,
                            &mut wall_now,
                        );
                    }
                    LocalStore::Encoded(cache) => {
                        LocalCache::insert_backfill_encoded(
                            cache,
                            id,
                            EncodedLabelMap::from_proto(label_map),
                            read_ns,
                            &mut wall_now,
                        );
                    }
                }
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
            _stale: &StaleIds,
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

    fn l1_inserted_ns(source: &SafetyLabelSource, tweet_id: u64) -> Option<u64> {
        source.local.as_ref().and_then(|local| match &local.store {
            LocalStore::Parsed(cache) => cache.get(&tweet_id).map(|e| e.timestamp_ns()),
            LocalStore::Encoded(cache) => cache.get(&tweet_id).map(|e| e.timestamp_ns()),
        })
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
        assert!(l1_inserted_ns(&source, 42).is_some());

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
        assert!(l1_inserted_ns(&source, 42).is_none());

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
        assert!(l1_inserted_ns(&source, tweet_id).is_none());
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
        let first_stamp = l1_inserted_ns(&source, tweet_id).expect("backfilled");

        mock.increment(TTL);
        source.get(&[tweet_id], None).await;
        let restamped = l1_inserted_ns(&source, tweet_id).expect("re-backfilled");

        assert_eq!(remote.fetched_keys(), 2);
        assert!(restamped > first_stamp);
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
        source.hold_expired(1, Arc::clone(&stale));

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
            _stale: &StaleIds,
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

        for encoded_l1 in [false, true] {
            let off_stats = Arc::new(RecordedStats::default());
            let (off_clock, off_mock) = Clock::mock();
            let off_source = SafetyLabelSource::with_clocks_mode(
                FakeRemote::new(remote_results.clone()),
                Some(32),
                off_clock,
                Arc::new(move || now_ms),
                LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&off_stats) as _)),
                encoded_l1,
            );
            off_source.hold_expired(new_id, Arc::new(unchanged.clone()));
            off_mock.increment(Duration::from_secs(3));
            if encoded_l1 {
                off_source
                    .get_batch_unique(&[new_id, miss_id], None)
                    .await
                    .unwrap();
            } else {
                off_source.get(&[new_id, miss_id], None).await;
            }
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
                results: remote_results.clone(),
            });
            let source = Arc::new(
                SafetyLabelSource::with_clocks_mode(
                    Arc::<GatedRemote>::clone(&gated),
                    Some(32),
                    clock,
                    Arc::new(move || now_ms),
                    LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _)),
                    encoded_l1,
                )
                .with_dedup_probe(),
            );
            source.hold_expired(new_id, Arc::new(unchanged.clone()));
            mock.increment(Duration::from_secs(3));
            source.hold_expired(old_id, Arc::new(unchanged.clone()));
            mock.increment(Duration::from_secs(12));

            let s1 = Arc::clone(&source);
            let first = tokio::spawn(async move {
                if encoded_l1 {
                    s1.get_batch_unique(&[new_id, old_id], None).await.unwrap();
                } else {
                    s1.get(&[new_id, old_id], None).await;
                }
            });
            gated.started.notified().await;

            let s2 = Arc::clone(&source);
            let second = tokio::spawn(async move {
                if encoded_l1 {
                    s2.get_batch_unique(&[old_id, miss_id], None).await.unwrap();
                } else {
                    s2.get(&[old_id, miss_id], None).await;
                }
            });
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

    struct MutableRemote {
        results: std::sync::Mutex<HashMap<u64, Result<vf_pb::SafetyLabelMap, LookupError>>>,
        fetched_keys: AtomicUsize,
    }

    impl MutableRemote {
        fn new(results: HashMap<u64, Result<vf_pb::SafetyLabelMap, LookupError>>) -> Arc<Self> {
            Arc::new(Self {
                results: std::sync::Mutex::new(results),
                fetched_keys: AtomicUsize::new(0),
            })
        }

        fn set(&self, tweet_id: u64, value: Result<vf_pb::SafetyLabelMap, LookupError>) {
            self.results.lock().unwrap().insert(tweet_id, value);
        }

        fn fetched_keys(&self) -> usize {
            self.fetched_keys.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl RemoteLabels for MutableRemote {
        async fn get(
            &self,
            ids: &[u64],
            _stale: &StaleIds,
            _answer_by: Option<Instant>,
        ) -> LookupResults {
            self.fetched_keys.fetch_add(ids.len(), Ordering::SeqCst);
            let guard = self.results.lock().unwrap();
            ids.iter()
                .filter_map(|id| guard.get(id).map(|result| (*id, result.clone())))
                .collect()
        }

        fn set_policy(&self, _policy: LabelCachePolicy) {}

        fn set_ramp(&self, _switches: RampSwitches) {}
    }

    fn single_label_map(label_id: i32) -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap {
            labels: HashMap::from([(label_id, proto_label(None))]),
        }
    }

    #[tokio::test]
    async fn invalidate_local_evicts_resident_entries() {
        let stats = Arc::new(RecordedStats::default());
        let remote = MutableRemote::new(HashMap::from([(42, Ok(single_label_map(1)))]));
        let source = SafetyLabelSource::new(
            Arc::<MutableRemote>::clone(&remote),
            Some(64),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _)),
        );

        assert_eq!(
            label_ids(
                source
                    .get(&[42], None)
                    .await
                    .get(&42)
                    .unwrap()
                    .as_ref()
                    .unwrap()
            ),
            [1]
        );
        assert_eq!(source.invalidate_local(&[42, 99]), 1);
        assert_eq!(
            stats.count(
                "vf_label_source_l1_invalidations",
                &[("result", "received")]
            ),
            2
        );
        assert_eq!(
            stats.count("vf_label_source_l1_invalidations", &[("result", "evicted")]),
            1
        );

        remote.set(42, Ok(single_label_map(2)));
        assert_eq!(
            label_ids(
                source
                    .get(&[42], None)
                    .await
                    .get(&42)
                    .unwrap()
                    .as_ref()
                    .unwrap()
            ),
            [2]
        );
        assert_eq!(remote.fetched_keys(), 2);
    }

    #[tokio::test]
    async fn invalidation_health_gates_bounded_and_eviction_only_ttls() {
        let (clock, mock) = Clock::mock();
        let pre_id = tweet_id_created_at(SystemTime::now() - Duration::from_secs(60));
        let post_id = pre_id + 1;
        let remote = MutableRemote::new(HashMap::from([
            (pre_id, Ok(single_label_map(1))),
            (post_id, Ok(single_label_map(1))),
        ]));
        let source = SafetyLabelSource::with_clocks(
            Arc::<MutableRemote>::clone(&remote),
            Some(64),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::default(),
        )
        .with_local_ttl(Duration::from_secs(30))
        .with_invalidation_ttl(Some(Duration::from_secs(3600)));

        source.get(&[pre_id], None).await;
        mock.increment(Duration::from_secs(1));
        source.set_invalidation_healthy(true);
        source.get(&[post_id], None).await;
        assert_eq!(remote.fetched_keys(), 2);

        mock.increment(Duration::from_secs(29));
        source.get(&[pre_id, post_id], None).await;
        assert_eq!(remote.fetched_keys(), 3);

        mock.increment(Duration::from_secs(2_900));
        source.get(&[post_id], None).await;
        assert_eq!(remote.fetched_keys(), 3);

        mock.increment(Duration::from_secs(700));
        source.get(&[post_id], None).await;
        assert_eq!(remote.fetched_keys(), 4);

        mock.increment(Duration::from_secs(60));
        source.set_invalidation_healthy(false);
        source.get(&[post_id], None).await;
        assert_eq!(remote.fetched_keys(), 5);

        let (clock, mock) = Clock::mock();
        let remote = MutableRemote::new(HashMap::from([(post_id, Ok(single_label_map(1)))]));
        let floor_clamped = SafetyLabelSource::with_clocks(
            Arc::<MutableRemote>::clone(&remote),
            Some(64),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::default(),
        )
        .with_local_ttl(Duration::from_secs(30))
        .with_invalidation_ttl(Some(Duration::from_secs(32)));
        floor_clamped.set_invalidation_healthy(true);
        floor_clamped.get(&[post_id], None).await;
        mock.increment(Duration::from_secs(29));
        floor_clamped.get(&[post_id], None).await;
        assert_eq!(remote.fetched_keys(), 1);

        let (clock, mock) = Clock::mock();
        let remote = MutableRemote::new(HashMap::from([(post_id, Ok(single_label_map(1)))]));
        let eviction_only = SafetyLabelSource::with_clocks(
            Arc::<MutableRemote>::clone(&remote),
            Some(64),
            clock,
            Arc::new(system_unix_ms),
            LabelMetrics::default(),
        )
        .with_local_ttl(Duration::from_secs(30))
        .with_invalidation_ttl(None);
        eviction_only.set_invalidation_healthy(true);
        eviction_only.get(&[post_id], None).await;
        mock.increment(Duration::from_secs(86_400));
        eviction_only.get(&[post_id], None).await;
        assert_eq!(remote.fetched_keys(), 1);
        eviction_only.set_invalidation_healthy(false);
        eviction_only.get(&[post_id], None).await;
        assert_eq!(remote.fetched_keys(), 2);
    }

    #[test]
    fn healthy_ttl_jitter_stays_within_bounds_and_spreads_keys() {
        let ttl_ns = u64::try_from(Duration::from_secs(3600).as_nanos()).unwrap();
        let min_bound = ttl_ns - ttl_ns / HEALTHY_TTL_JITTER_DIVISOR;
        let mut distinct = FxHashSet::default();
        for id in 1_000..1_200 {
            let jittered = jittered_ttl_ns(id, ttl_ns);
            assert!(jittered > min_bound && jittered <= ttl_ns);
            distinct.insert(jittered);
        }
        assert!(distinct.len() > 150);
    }

    #[tokio::test]
    async fn encoded_l1_serves_hits_drops_expired_labels_invalidates_and_falls_back_on_outage() {
        let now = Arc::new(AtomicI64::new(10_000));
        let now_ms = Arc::clone(&now);
        let (clock, mock) = Clock::mock();
        let stats = Arc::new(RecordedStats::default());
        let id_labelled = tweet_id_created_at(SystemTime::now() - Duration::from_secs(60));
        let id_empty = id_labelled + 1;
        let id_outage = id_labelled + 2;

        let remote = MutableRemote::new(HashMap::from([
            (
                id_labelled,
                Ok(vf_pb::SafetyLabelMap {
                    labels: HashMap::from([
                        (1, proto_label(None)),
                        (2, proto_label(Some(5_000))),
                        (3, proto_label(Some(20_000))),
                    ]),
                }),
            ),
            (id_empty, Ok(vf_pb::SafetyLabelMap::default())),
            (
                id_outage,
                Ok(vf_pb::SafetyLabelMap {
                    labels: HashMap::from([(9, proto_label(Some(15_000)))]),
                }),
            ),
        ]));
        let source = SafetyLabelSource::with_clocks_encoded(
            Arc::<MutableRemote>::clone(&remote),
            Some(64),
            clock,
            Arc::new(move || now_ms.load(Ordering::Relaxed)),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _)),
        )
        .with_local_ttl(Duration::from_secs(30))
        .with_invalidation_ttl(Some(Duration::from_secs(1800)));
        source.set_invalidation_healthy(true);

        let (batch1, failures1) =
            GetSafetyLabelsBatch::fetch_unique(&source, &[id_labelled, id_empty, id_outage], None)
                .await
                .unwrap();
        assert_eq!(remote.fetched_keys(), 3);
        assert_eq!(batch1.results_len(), 3);
        assert!(failures1.values().all(|&c| c == 0));
        let decoded1: HashMap<_, _> = batch1.decoded_results().into_iter().collect();
        assert_eq!(label_ids(&decoded1[&id_labelled]), vec![1, 3]);
        assert!(decoded1[&id_empty].labels.is_empty());
        assert_eq!(label_ids(&decoded1[&id_outage]), vec![9]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 1);

        let (batch2, _) =
            GetSafetyLabelsBatch::fetch_unique(&source, &[id_labelled, id_empty], None)
                .await
                .unwrap();
        assert_eq!(remote.fetched_keys(), 3);
        let decoded2: HashMap<_, _> = batch2.decoded_results().into_iter().collect();
        assert_eq!(label_ids(&decoded2[&id_labelled]), vec![1, 3]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 1);

        now.store(20_000, Ordering::Relaxed);
        let (batch3, _) = GetSafetyLabelsBatch::fetch_unique(&source, &[id_labelled], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 3);
        let decoded3: HashMap<_, _> = batch3.decoded_results().into_iter().collect();
        assert_eq!(label_ids(&decoded3[&id_labelled]), vec![1]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 2);

        assert_eq!(source.invalidate_local(&[id_labelled]), 1);
        remote.set(id_labelled, Ok(single_label_map(42)));
        let (batch4, _) = GetSafetyLabelsBatch::fetch_unique(&source, &[id_labelled], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 4);
        let decoded4: HashMap<_, _> = batch4.decoded_results().into_iter().collect();
        assert_eq!(label_ids(&decoded4[&id_labelled]), vec![42]);

        remote.set(
            id_outage,
            Err(LookupError::new(FailureKind::ManhattanFetch, "down")),
        );
        mock.increment(Duration::from_secs(2000));
        let (batch5, failures5) = GetSafetyLabelsBatch::fetch_unique(&source, &[id_outage], None)
            .await
            .unwrap();
        assert_eq!(batch5.results_len(), 1);
        assert!(batch5.failed_ids().is_empty());
        assert!(failures5.values().all(|&c| c == 0));
        let decoded5: HashMap<_, _> = batch5.decoded_results().into_iter().collect();
        assert!(decoded5[&id_outage].labels.is_empty());
        assert_eq!(
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", "stale"), ("kind", "manhattan_fetch")]
            ),
            1
        );
    }
}
