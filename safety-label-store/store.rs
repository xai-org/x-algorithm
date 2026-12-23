use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use enum_map::EnumMap;
use quanta::Clock;
use rustc_hash::FxHashMap;
use tokio::time::Instant;
use tracing::info;
use xai_safety_label_store_proto as sls_pb;
use xai_visibility_common::safety_label_wire::UniqueTweetIds;

use crate::consistency::{ConsistencyCheckConfig, ConsistencyChecker};
use crate::encoded::{EncodedLabelMap, EncodedLabels, PresenceLabelTypes, PresenceQuery};
use crate::l1_cache::{BackfillOutcome, EncodedEntry, L1CacheConfig, L1Lookup, LocalCache};
use crate::metrics::{CacheKeyCounts, CacheTier, Metrics};
use crate::remote::{
    CacheWarmer, FailureKind, LookupResults, RemoteLabels, RemoteSource, StaleIds,
};
use crate::response::{AccountedMismatch, GetSafetyLabelsBatch};
use crate::server_deps::StorageBackends;

pub(crate) const REPLY_ALLOWANCE: Duration = Duration::from_millis(5);

pub(crate) fn system_unix_ms() -> i64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0);
    i64::try_from(millis).unwrap_or(i64::MAX)
}

struct ExpiryClock<'a> {
    now_ms: Option<i64>,
    clock_ms: &'a (dyn Fn() -> i64 + Send + Sync),
}

impl<'a> ExpiryClock<'a> {
    fn new(clock_ms: &'a (dyn Fn() -> i64 + Send + Sync)) -> Self {
        Self {
            now_ms: None,
            clock_ms,
        }
    }

    #[inline]
    fn now(&mut self) -> i64 {
        *self.now_ms.get_or_insert_with(self.clock_ms)
    }
}

fn strip_expired(
    payload: Option<EncodedLabelMap>,
    has_expiry: bool,
    clock: &mut ExpiryClock<'_>,
) -> (Option<EncodedLabelMap>, usize) {
    if has_expiry && let Some(encoded) = payload {
        encoded.drop_expired(clock.now())
    } else {
        (payload, 0)
    }
}

struct EncodedRemoteMap {
    labels: EncodedLabels,
    dropped: usize,
    has_expiry: bool,
}

fn encode_remote_map(
    map: &sls_pb::SafetyLabelMap,
    clock: &mut ExpiryClock<'_>,
) -> EncodedRemoteMap {
    let has_expiry = map.labels.values().any(|l| l.expires_at_msec.is_some());
    let (labels, dropped) = if has_expiry {
        EncodedLabels::from_live_proto(map, clock.now())
    } else {
        (EncodedLabels::from_proto(map), 0)
    };
    EncodedRemoteMap {
        labels,
        dropped,
        has_expiry,
    }
}

pub(crate) struct PresenceTweetIds {
    raw: Vec<u64>,
    deduped: Option<Vec<u64>>,
}

impl PresenceTweetIds {
    pub(crate) fn new(raw: Vec<u64>) -> Self {
        let deduped = UniqueTweetIds::from_slice(&raw).into_owned_if_deduped();
        Self { raw, deduped }
    }

    #[inline]
    pub(crate) fn raw(&self) -> &[u64] {
        &self.raw
    }

    #[inline]
    pub(crate) fn unique(&self) -> &[u64] {
        self.deduped.as_deref().unwrap_or(&self.raw)
    }

    #[inline]
    pub(crate) fn is_direct(&self) -> bool {
        self.deduped.is_none()
    }

    #[inline]
    pub(crate) fn unique_count(&self) -> usize {
        self.unique().len()
    }

    #[inline]
    pub(crate) fn duplicate_count(&self) -> usize {
        self.raw.len() - self.unique_count()
    }
}

enum PresenceStorage {
    Direct {
        masks: Vec<u64>,
        miss_indices: Vec<usize>,
    },
    Deduped(FxHashMap<u64, u64>),
}

struct BatchStats {
    succeeded: usize,
    failed_ids: Vec<u64>,
    failure_counts: EnumMap<FailureKind, usize>,
}

struct L1Probe {
    misses: Vec<u64>,
    stale_ids: StaleIds,
    stale_entries: Vec<(u64, EncodedEntry)>,
    hits: usize,
    dropped: usize,
}

struct RemoteOutcome {
    succeeded: usize,
    dropped: usize,
    extra_remote: usize,
    failed_ids: Vec<u64>,
    failure_counts: EnumMap<FailureKind, usize>,
}

trait BatchSink {
    type L1Hit;
    type PhaseCtx;

    fn begin_phase(&self) -> Self::PhaseCtx;

    fn read_l1_hit(
        &self,
        ctx: &Self::PhaseCtx,
        entry: &EncodedEntry,
        sampled: bool,
        clock: &mut ExpiryClock<'_>,
    ) -> Self::L1Hit;

    fn record_l1_hit(
        &mut self,
        ctx: &Self::PhaseCtx,
        idx: usize,
        tweet_id: u64,
        hit: Self::L1Hit,
        sampled: bool,
        clock: &mut ExpiryClock<'_>,
    ) -> (usize, Option<EncodedLabelMap>);

    fn record_miss(&mut self, _idx: usize) {}

    fn record_remote(
        &mut self,
        ctx: &Self::PhaseCtx,
        miss_pos: usize,
        tweet_id: u64,
        raw_map: &sls_pb::SafetyLabelMap,
        encoded: EncodedRemoteMap,
        needs_backfill: bool,
        clock: &mut ExpiryClock<'_>,
    ) -> Option<EncodedLabels>;

    fn record_stale(
        &mut self,
        ctx: &Self::PhaseCtx,
        miss_pos: usize,
        tweet_id: u64,
        entry: EncodedEntry,
        clock: &mut ExpiryClock<'_>,
    ) -> usize;
}

struct FullBatchSink {
    results: Vec<(u64, Option<EncodedLabelMap>)>,
}

impl BatchSink for FullBatchSink {
    type L1Hit = (Option<EncodedLabelMap>, bool);
    type PhaseCtx = ();

    fn begin_phase(&self) {}

    fn read_l1_hit(
        &self,
        _ctx: &(),
        entry: &EncodedEntry,
        _sampled: bool,
        _clock: &mut ExpiryClock<'_>,
    ) -> Self::L1Hit {
        (entry.payload().cloned(), entry.has_expiry())
    }

    fn record_l1_hit(
        &mut self,
        _ctx: &(),
        _idx: usize,
        tweet_id: u64,
        (payload, has_expiry): Self::L1Hit,
        sampled: bool,
        clock: &mut ExpiryClock<'_>,
    ) -> (usize, Option<EncodedLabelMap>) {
        let (payload, dropped) = strip_expired(payload, has_expiry, clock);
        let sampled_payload = if sampled { payload.clone() } else { None };
        self.results.push((tweet_id, payload));
        (dropped, sampled_payload)
    }

    fn record_remote(
        &mut self,
        _ctx: &(),
        _miss_pos: usize,
        tweet_id: u64,
        _raw_map: &sls_pb::SafetyLabelMap,
        encoded: EncodedRemoteMap,
        needs_backfill: bool,
        _clock: &mut ExpiryClock<'_>,
    ) -> Option<EncodedLabels> {
        if needs_backfill {
            let payload = encoded.labels.payload().cloned();
            self.results.push((tweet_id, payload));
            Some(encoded.labels)
        } else {
            self.results.push((tweet_id, encoded.labels.into_payload()));
            None
        }
    }

    fn record_stale(
        &mut self,
        _ctx: &(),
        _miss_pos: usize,
        tweet_id: u64,
        entry: EncodedEntry,
        clock: &mut ExpiryClock<'_>,
    ) -> usize {
        let has_expiry = entry.has_expiry();
        let (payload, dropped) = strip_expired(entry.into_payload(), has_expiry, clock);
        self.results.push((tweet_id, payload));
        dropped
    }
}

enum PresenceL1Hit {
    Fast {
        mask: u64,
        sampled_payload: Option<EncodedLabelMap>,
    },
    Slow {
        payload: Option<EncodedLabelMap>,
        has_expiry: bool,
    },
}

struct PresenceBatchSink<'a> {
    label_types: &'a PresenceLabelTypes,
    storage: PresenceStorage,
}

impl<'a> PresenceBatchSink<'a> {
    fn new(label_types: &'a PresenceLabelTypes, raw_len: usize, direct: bool) -> Self {
        let storage = if direct {
            PresenceStorage::Direct {
                masks: vec![0u64; raw_len],
                miss_indices: Vec::new(),
            }
        } else {
            PresenceStorage::Deduped(FxHashMap::default())
        };
        Self {
            label_types,
            storage,
        }
    }

    #[inline]
    fn set(&mut self, idx: usize, tweet_id: u64, mask: u64) {
        match &mut self.storage {
            PresenceStorage::Direct { masks, .. } => {
                if let Some(slot) = masks.get_mut(idx) {
                    *slot = mask;
                }
            }
            PresenceStorage::Deduped(non_zero) => {
                if mask != 0 {
                    non_zero.insert(tweet_id, mask);
                }
            }
        }
    }

    fn set_miss(&mut self, miss_pos: usize, tweet_id: u64, mask: u64) {
        let idx = match &self.storage {
            PresenceStorage::Direct { miss_indices, .. } if miss_indices.is_empty() => miss_pos,
            PresenceStorage::Direct { miss_indices, .. } => {
                let Some(&idx) = miss_indices.get(miss_pos) else {
                    return;
                };
                idx
            }
            PresenceStorage::Deduped(_) => 0,
        };
        self.set(idx, tweet_id, mask);
    }

    fn into_masks(self, raw_tweet_ids: &[u64]) -> Vec<u64> {
        match self.storage {
            PresenceStorage::Direct { masks, .. } => masks,
            PresenceStorage::Deduped(non_zero) if non_zero.is_empty() => {
                vec![0; raw_tweet_ids.len()]
            }
            PresenceStorage::Deduped(non_zero) => raw_tweet_ids
                .iter()
                .map(|id| non_zero.get(id).copied().unwrap_or(0))
                .collect(),
        }
    }
}

impl<'a> BatchSink for PresenceBatchSink<'a> {
    type L1Hit = PresenceL1Hit;
    type PhaseCtx = PresenceQuery<'a>;

    fn begin_phase(&self) -> PresenceQuery<'a> {
        PresenceQuery::new(self.label_types)
    }

    fn read_l1_hit(
        &self,
        query: &PresenceQuery<'a>,
        entry: &EncodedEntry,
        sampled: bool,
        clock: &mut ExpiryClock<'_>,
    ) -> Self::L1Hit {
        match entry.try_fast_mask(query, || clock.now()) {
            Some(mask) => PresenceL1Hit::Fast {
                mask,
                sampled_payload: sampled.then(|| entry.payload().cloned()).flatten(),
            },
            None => PresenceL1Hit::Slow {
                payload: entry.payload().cloned(),
                has_expiry: entry.has_expiry(),
            },
        }
    }

    fn record_l1_hit(
        &mut self,
        query: &PresenceQuery<'a>,
        idx: usize,
        tweet_id: u64,
        hit: Self::L1Hit,
        sampled: bool,
        clock: &mut ExpiryClock<'_>,
    ) -> (usize, Option<EncodedLabelMap>) {
        match hit {
            PresenceL1Hit::Fast {
                mask,
                sampled_payload,
            } => {
                self.set(idx, tweet_id, mask);
                (0, sampled_payload)
            }
            PresenceL1Hit::Slow {
                payload,
                has_expiry,
            } => {
                let Some(encoded) = payload else {
                    self.set(idx, tweet_id, 0);
                    return (0, None);
                };
                let now = if has_expiry { clock.now() } else { 0 };
                let (mask, dropped) = encoded.presence_mask(query, now);
                self.set(idx, tweet_id, mask);
                let sampled_payload = sampled
                    .then(|| {
                        if dropped > 0 {
                            encoded.drop_expired(now).0
                        } else {
                            Some(encoded)
                        }
                    })
                    .flatten();
                (dropped, sampled_payload)
            }
        }
    }

    fn record_miss(&mut self, idx: usize) {
        if let PresenceStorage::Direct { miss_indices, .. } = &mut self.storage {
            miss_indices.push(idx);
        }
    }

    fn record_remote(
        &mut self,
        query: &PresenceQuery<'a>,
        miss_pos: usize,
        tweet_id: u64,
        raw_map: &sls_pb::SafetyLabelMap,
        encoded: EncodedRemoteMap,
        needs_backfill: bool,
        clock: &mut ExpiryClock<'_>,
    ) -> Option<EncodedLabels> {
        let mask = if encoded.labels.is_empty() {
            0
        } else if encoded.labels.has_overflow() && query.has_out_of_range() {
            let now = if encoded.has_expiry { clock.now() } else { 0 };
            query.presence_mask_in_map(raw_map, now).0
        } else {
            query.match_bitset(encoded.labels.bits())
        };
        self.set_miss(miss_pos, tweet_id, mask);
        needs_backfill.then_some(encoded.labels)
    }

    fn record_stale(
        &mut self,
        query: &PresenceQuery<'a>,
        miss_pos: usize,
        tweet_id: u64,
        entry: EncodedEntry,
        clock: &mut ExpiryClock<'_>,
    ) -> usize {
        let (mask, dropped) = entry.presence_mask(query, || clock.now());
        self.set_miss(miss_pos, tweet_id, mask);
        dropped
    }
}

pub(crate) struct GetSafetyLabelPresenceResult {
    pub(crate) response: sls_pb::GetSafetyLabelPresenceResponse,
    pub(crate) succeeded: usize,
    pub(crate) failure_counts: EnumMap<FailureKind, usize>,
}

pub(crate) struct LabelStore {
        local: Option<Arc<LocalCache>>,
    remote: Arc<dyn RemoteLabels>,
    now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
    metrics: Metrics,
    consistency: Option<ConsistencyChecker>,
}

impl LabelStore {
    pub(crate) fn from_backends(
        backends: StorageBackends,
        l1_cache: L1CacheConfig,
        outage_manhattan_keys_per_sec: u32,
        consistency_check: ConsistencyCheckConfig,
        metrics: Metrics,
    ) -> Self {
        let warmer = backends.warmer.map(|fetcher| {
            info!("Twemcache warmer enabled");
            CacheWarmer::spawn(fetcher, metrics.clone())
        });
        let remote = RemoteSource::new(
            backends.label_cache,
            warmer,
            backends.manhattan,
            metrics.clone(),
        )
        .with_outage_budget(outage_manhattan_keys_per_sec);
        Self::with_config(
            Arc::new(remote),
            l1_cache,
            consistency_check,
            Clock::new(),
            Arc::new(system_unix_ms),
            metrics,
        )
    }

    pub(crate) fn local_cache(&self) -> Option<Arc<LocalCache>> {
        self.local.as_ref().map(Arc::clone)
    }

    pub(crate) fn with_config(
        remote: Arc<dyn RemoteLabels>,
        l1_cache: L1CacheConfig,
        consistency_check: ConsistencyCheckConfig,
        clock: Clock,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: Metrics,
    ) -> Self {
        let consistency_cooldown_ttl = if consistency_check.sample_one_in > 0 {
            consistency_check.cooldown.effective_ttl()
        } else {
            Duration::ZERO
        };
        let local =
            LocalCache::from_config(l1_cache, consistency_cooldown_ttl, clock, metrics.clone())
                .map(Arc::new);
        let consistency = local.as_ref().and_then(|local| {
            ConsistencyChecker::new(
                consistency_check,
                Arc::clone(&remote),
                Arc::clone(local),
                Arc::clone(&now_ms),
                metrics.clone(),
            )
        });
        Self {
            local,
            remote,
            now_ms,
            metrics,
            consistency,
        }
    }

    #[cfg(test)]
    pub(crate) fn new(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        metrics: Metrics,
    ) -> Self {
        Self::with_clocks(
            remote,
            cache_capacity,
            Clock::new(),
            Arc::new(system_unix_ms),
            metrics,
        )
    }

    #[cfg(test)]
    pub(crate) fn with_clocks(
        remote: Arc<dyn RemoteLabels>,
        cache_capacity: Option<usize>,
        clock: Clock,
        now_ms: Arc<dyn Fn() -> i64 + Send + Sync>,
        metrics: Metrics,
    ) -> Self {
        Self::with_config(
            remote,
            L1CacheConfig::for_test(cache_capacity),
            ConsistencyCheckConfig::default(),
            clock,
            now_ms,
            metrics,
        )
    }

    #[cfg(test)]
    pub(crate) fn set_invalidation_healthy(&self, healthy: bool) {
        if let Some(local) = &self.local {
            local.set_invalidation_healthy(healthy);
        }
    }

    #[cfg(test)]
    pub(crate) fn invalidate_hot_keys(&self, tweet_ids: &[u64]) -> usize {
        self.local
            .as_ref()
            .map_or(0, |local| local.invalidate_keys(tweet_ids))
    }

    #[cfg(test)]
    pub(crate) fn seed_l1(&self, tweet_id: u64, labels: &sls_pb::SafetyLabelMap) {
        if let Some(local) = &self.local {
            local.seed_live(tweet_id, EncodedLabels::from_proto(labels));
        }
    }

    fn probe_l1<S: BatchSink>(
        &self,
        local: &LocalCache,
        unique_ids: &[u64],
        sink: &mut S,
    ) -> L1Probe {
        let ctx = sink.begin_phase();
        let window = local.begin_probe();
        let mut clock = ExpiryClock::new(self.now_ms.as_ref());
        let mut misses = Vec::new();
        let mut stale_ids = StaleIds::default();
        let mut stale_entries = Vec::new();
        let mut hits = 0usize;
        let mut dropped = 0usize;

        for (idx, &tweet_id) in unique_ids.iter().enumerate() {
            let lookup = window.get_with(tweet_id, |entry, age_ns| {
                let sample = self.consistency.as_ref().and_then(|c| {
                    c.roll_sample(Duration::from_nanos(age_ns), entry.timestamp_ns())
                });
                let hit = sink.read_l1_hit(&ctx, entry, sample.is_some(), &mut clock);
                (hit, sample)
            });
            match lookup {
                L1Lookup::Hit((hit, sample)) => {
                    hits += 1;
                    let (d, sampled_payload) =
                        sink.record_l1_hit(&ctx, idx, tweet_id, hit, sample.is_some(), &mut clock);
                    dropped += d;
                    if let Some(token) = sample {
                        token.submit(tweet_id, sampled_payload);
                    }
                }
                L1Lookup::Expired(entry) => {
                    stale_ids.insert(tweet_id);
                    stale_entries.push((tweet_id, entry));
                    misses.push(tweet_id);
                    sink.record_miss(idx);
                }
                L1Lookup::Miss => {
                    misses.push(tweet_id);
                    sink.record_miss(idx);
                }
            }
        }

        L1Probe {
            misses,
            stale_ids,
            stale_entries,
            hits,
            dropped,
        }
    }

    fn apply_remote<S: BatchSink>(
        &self,
        misses: &[u64],
        mut remote_results: LookupResults,
        backfill: Option<(&LocalCache, u64)>,
        stale_entries: &[(u64, EncodedEntry)],
        sink: &mut S,
    ) -> RemoteOutcome {
        let ctx = sink.begin_phase();
        let mut clock = ExpiryClock::new(self.now_ms.as_ref());
        let mut succeeded = 0usize;
        let mut dropped = 0usize;
        let mut skipped_repoison = 0usize;
        let mut cooldown_capped = 0usize;
        let mut failed = Vec::new();
        let mut failed_ids = Vec::new();
        let mut failure_counts = EnumMap::<FailureKind, usize>::default();

        for (miss_pos, &id) in misses.iter().enumerate() {
            let Some(result) = remote_results.remove(&id) else {
                continue;
            };
            match result {
                Ok(map) => {
                    let encoded = encode_remote_map(&map, &mut clock);
                    dropped += encoded.dropped;
                    if let Some(labels) = sink.record_remote(
                        &ctx,
                        miss_pos,
                        id,
                        &map,
                        encoded,
                        backfill.is_some(),
                        &mut clock,
                    ) && let Some((local, read_ns)) = backfill
                    {
                        match local.insert_backfill(id, labels, read_ns, clock.now()) {
                            BackfillOutcome::Inserted | BackfillOutcome::SkippedFuture => {}
                            BackfillOutcome::SkippedRepoison => skipped_repoison += 1,
                            BackfillOutcome::InsertedCooldown => cooldown_capped += 1,
                        }
                    }
                    succeeded += 1;
                }
                Err(failure) => failed.push((miss_pos, id, failure.kind)),
            }
        }
        self.metrics
            .l1_invalidation_guard(skipped_repoison, cooldown_capped);
        let extra_remote = remote_results.len();

        if !failed.is_empty() {
            let mut outage_counts = EnumMap::<FailureKind, (usize, usize)>::default();
            for (miss_pos, tweet_id, kind) in failed {
                let stale_entry = self
                    .local
                    .as_ref()
                    .and_then(|local| local.peek_stale(tweet_id))
                    .or_else(|| {
                        stale_entries
                            .iter()
                            .find(|(id, _)| *id == tweet_id)
                            .map(|(_, entry)| entry.clone())
                    });
                let (answered, unanswered) = &mut outage_counts[kind];
                match stale_entry {
                    Some(entry) => {
                        dropped += sink.record_stale(&ctx, miss_pos, tweet_id, entry, &mut clock);
                        succeeded += 1;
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

        RemoteOutcome {
            succeeded,
            dropped,
            extra_remote,
            failed_ids,
            failure_counts,
        }
    }

    async fn resolve_batch<S: BatchSink>(
        &self,
        unique_ids: &[u64],
        deadline: Option<Instant>,
        sink: &mut S,
    ) -> Result<BatchStats, AccountedMismatch> {
        let L1Probe {
            misses,
            stale_ids,
            stale_entries,
            hits,
            mut dropped,
        } = if let Some(local) = &self.local {
            self.probe_l1(local, unique_ids, sink)
        } else {
            L1Probe {
                misses: unique_ids.to_vec(),
                stale_ids: StaleIds::default(),
                stale_entries: Vec::new(),
                hits: 0,
                dropped: 0,
            }
        };

        let (batch_size, expired) = (misses.len(), stale_entries.len());
        let mut succeeded = hits;
        let mut failed_ids = Vec::new();
        let mut failure_counts = EnumMap::<FailureKind, usize>::default();
        let mut extra_remote = 0usize;

        if !misses.is_empty() {
            let answer_by =
                deadline.map(|deadline| deadline.checked_sub(REPLY_ALLOWANCE).unwrap_or(deadline));
            let backfill = self.local.as_deref().map(|local| (local, local.now_ns()));
            let remote_results = self.remote.get(&misses, &stale_ids, answer_by).await;
            let outcome =
                self.apply_remote(&misses, remote_results, backfill, &stale_entries, sink);
            succeeded += outcome.succeeded;
            dropped += outcome.dropped;
            extra_remote = outcome.extra_remote;
            failed_ids = outcome.failed_ids;
            failure_counts = outcome.failure_counts;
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
        if let Some(local) = &self.local {
            local.record_batch_occupancy();
        }

        let accounted = succeeded + failed_ids.len();
        if accounted != unique_ids.len() {
            return Err(AccountedMismatch {
                requested: unique_ids.len(),
                accounted,
            });
        }
        if extra_remote != 0 {
            return Err(AccountedMismatch {
                requested: unique_ids.len(),
                accounted: accounted + extra_remote,
            });
        }
        if failed_ids.len() > 1 {
            failed_ids.sort_unstable();
        }
        Ok(BatchStats {
            succeeded,
            failed_ids,
            failure_counts,
        })
    }

        pub(crate) async fn get_batch(
        &self,
        unique_ids: &[u64],
        deadline: Option<Instant>,
    ) -> Result<(GetSafetyLabelsBatch, EnumMap<FailureKind, usize>), AccountedMismatch> {
        if unique_ids.is_empty() {
            return Ok((GetSafetyLabelsBatch::empty(), EnumMap::default()));
        }
        let mut sink = FullBatchSink {
            results: Vec::with_capacity(unique_ids.len()),
        };
        let stats = self.resolve_batch(unique_ids, deadline, &mut sink).await?;
        Ok((
            GetSafetyLabelsBatch::new(sink.results, stats.failed_ids),
            stats.failure_counts,
        ))
    }

        pub(crate) async fn get_presence(
        &self,
        tweet_ids: &PresenceTweetIds,
        label_types: &PresenceLabelTypes,
        deadline: Option<Instant>,
    ) -> Result<GetSafetyLabelPresenceResult, AccountedMismatch> {
        if tweet_ids.raw().is_empty() || label_types.is_empty() {
            return Ok(GetSafetyLabelPresenceResult {
                response: sls_pb::GetSafetyLabelPresenceResponse {
                    presence_masks: vec![0; tweet_ids.raw().len()],
                    failed_ids: Vec::new(),
                },
                succeeded: 0,
                failure_counts: EnumMap::default(),
            });
        }
        let mut sink =
            PresenceBatchSink::new(label_types, tweet_ids.raw().len(), tweet_ids.is_direct());
        let stats = self
            .resolve_batch(tweet_ids.unique(), deadline, &mut sink)
            .await?;
        Ok(GetSafetyLabelPresenceResult {
            response: sls_pb::GetSafetyLabelPresenceResponse {
                presence_masks: sink.into_masks(tweet_ids.raw()),
                failed_ids: stats.failed_ids,
            },
            succeeded: stats.succeeded,
            failure_counts: stats.failure_counts,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::mem::{size_of, size_of_val};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

    use tokio::sync::Notify;
    use tonic::async_trait;

    use super::*;
    use crate::l1_cache::{
        DEFAULT_LOCAL_TTL, DEFAULT_POST_AGE_TTL_TIERS_SPEC, PostAgeTtlTiers,
        tweet_id_for_created_ms,
    };
    use crate::remote::{FailureKind, LookupError, LookupResults};

    struct FakeRemote {
        results: HashMap<u64, Result<sls_pb::SafetyLabelMap, LookupError>>,
        fetched_keys: AtomicUsize,
    }

    impl FakeRemote {
        fn new(results: HashMap<u64, Result<sls_pb::SafetyLabelMap, LookupError>>) -> Arc<Self> {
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
    }

    struct MutableRemote {
        results: Mutex<HashMap<u64, Result<sls_pb::SafetyLabelMap, LookupError>>>,
        fetched_keys: AtomicUsize,
    }

    impl MutableRemote {
        fn new(results: HashMap<u64, Result<sls_pb::SafetyLabelMap, LookupError>>) -> Arc<Self> {
            Arc::new(Self {
                results: Mutex::new(results),
                fetched_keys: AtomicUsize::new(0),
            })
        }

        fn set(&self, tweet_id: u64, value: Result<sls_pb::SafetyLabelMap, LookupError>) {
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
    }

    fn proto_label(expires_at_msec: Option<i64>) -> sls_pb::SafetyLabel {
        sls_pb::SafetyLabel {
            expires_at_msec,
            ..sls_pb::SafetyLabel::default()
        }
    }

    fn single_label_map(label_id: i32) -> sls_pb::SafetyLabelMap {
        sls_pb::SafetyLabelMap {
            labels: HashMap::from([(label_id, proto_label(None))]),
        }
    }

    fn found(tweet_id: u64) -> Arc<FakeRemote> {
        FakeRemote::new(HashMap::from([(tweet_id, Ok(single_label_map(1)))]))
    }

    fn l1_inserted_ns(store: &LabelStore, tweet_id: u64) -> Option<u64> {
        store
            .local
            .as_ref()
            .and_then(|local| local.entry_timestamp_ns(tweet_id))
    }

    fn tweet_id_created_at(created_at: SystemTime) -> u64 {
        let created_ms =
            i64::try_from(created_at.duration_since(UNIX_EPOCH).unwrap().as_millis()).unwrap();
        tweet_id_for_created_ms(created_ms)
    }

    fn label_ids(map: &sls_pb::SafetyLabelMap) -> Vec<i32> {
        let mut ids: Vec<i32> = map.labels.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    fn decoded_map(batch: &GetSafetyLabelsBatch) -> HashMap<u64, sls_pb::SafetyLabelMap> {
        batch.decoded_results().into_iter().collect()
    }

    fn presence_types(ids: &[i32]) -> PresenceLabelTypes {
        PresenceLabelTypes::try_new(ids.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn get_batch_backfills_remote_successes_and_skips_errors_and_future_ids() {
        let remote = found(42);
        let store = LabelStore::new(
            Arc::<FakeRemote>::clone(&remote),
            Some(1024),
            Metrics::default(),
        );
        let (batch1, _) = store.get_batch(&[42], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 1);
        assert!(l1_inserted_ns(&store, 42).is_some());
        assert_eq!(label_ids(&decoded_map(&batch1)[&42]), vec![1]);

        let (batch2, _) = store.get_batch(&[42], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 1);
        assert_eq!(label_ids(&decoded_map(&batch2)[&42]), vec![1]);

        let err_remote = FakeRemote::new(HashMap::from([(
            42,
            Err(LookupError::new(FailureKind::ManhattanFetch, "down")),
        )]));
        let err_store = LabelStore::new(
            Arc::<FakeRemote>::clone(&err_remote),
            Some(1024),
            Metrics::default(),
        );
        let (b1, _) = err_store.get_batch(&[42], None).await.unwrap();
        assert_eq!(b1.failed_ids(), &[42]);
        assert!(l1_inserted_ns(&err_store, 42).is_none());
        let (b2, _) = err_store.get_batch(&[42], None).await.unwrap();
        assert_eq!(b2.failed_ids(), &[42]);
        assert_eq!(err_remote.fetched_keys(), 2);

        let no_l1_remote = found(42);
        let no_l1 = LabelStore::new(
            Arc::<FakeRemote>::clone(&no_l1_remote),
            None,
            Metrics::default(),
        );
        for _ in 0..2 {
            assert_eq!(
                no_l1.get_batch(&[42], None).await.unwrap().0.results_len(),
                1
            );
        }
        assert_eq!(no_l1_remote.fetched_keys(), 2);

        let future_id = tweet_id_created_at(SystemTime::now() + Duration::from_secs(60));
        let future_store = LabelStore::new(found(future_id), Some(1024), Metrics::default());
        assert_eq!(
            future_store
                .get_batch(&[future_id], None)
                .await
                .unwrap()
                .0
                .results_len(),
            1
        );
        assert!(l1_inserted_ns(&future_store, future_id).is_none());
    }

    #[tokio::test]
    async fn entry_at_ttl_is_refetched_and_evicted_expired_entry_still_answers_outage() {
        let (clock, mock) = Clock::mock();
        let tweet_id = tweet_id_created_at(SystemTime::now() - Duration::from_secs(60));
        let remote = found(tweet_id);
        let store = LabelStore::with_clocks(
            Arc::<FakeRemote>::clone(&remote),
            Some(1024),
            clock,
            Arc::new(system_unix_ms),
            Metrics::default(),
        );
        store.get_batch(&[tweet_id], None).await.unwrap();
        let first_stamp = l1_inserted_ns(&store, tweet_id).expect("backfilled");
        mock.increment(DEFAULT_LOCAL_TTL);
        store.get_batch(&[tweet_id], None).await.unwrap();
        let restamped = l1_inserted_ns(&store, tweet_id).expect("re-backfilled");
        assert_eq!(remote.fetched_keys(), 2);
        assert!(restamped > first_stamp);

        let (clock, mock) = Clock::mock();
        let remote = FakeRemote::new(
            (2..66)
                .map(|id| (id, Ok(sls_pb::SafetyLabelMap::default())))
                .chain([(
                    1,
                    Err(LookupError::new(FailureKind::LabelCacheUnavailable, "down")),
                )])
                .collect(),
        );
        let store = LabelStore::with_clocks(
            remote,
            Some(1),
            clock,
            Arc::new(system_unix_ms),
            Metrics::default(),
        );
        let stale = single_label_map(1);
        store.seed_l1(1, &stale);
        mock.increment(DEFAULT_LOCAL_TTL);
        let ids: Vec<u64> = (1..66).collect();
        let (batch, _) = store.get_batch(&ids, None).await.unwrap();
        assert_eq!(decoded_map(&batch).get(&1), Some(&stale));
    }

    #[tokio::test]
    async fn failed_manhattan_answers_from_expired_entry_and_fails_without_one() {
        let (clock, mock) = Clock::mock();
        let failed = || Err(LookupError::new(FailureKind::ManhattanFetch, "down"));
        let (metrics, stats) = Metrics::recording();
        let store = LabelStore::with_clocks(
            FakeRemote::new(HashMap::from([(1, failed()), (2, failed())])),
            Some(8),
            clock,
            Arc::new(system_unix_ms),
            metrics,
        );
        let stale = single_label_map(1);
        store.seed_l1(1, &stale);
        mock.increment(DEFAULT_LOCAL_TTL);

        let (batch, failures) = store.get_batch(&[1, 2], None).await.unwrap();
        assert_eq!(decoded_map(&batch).get(&1), Some(&stale));
        assert_eq!(batch.failed_ids(), &[2]);
        assert_eq!(failures[FailureKind::ManhattanFetch], 1);
        let outage = |result| {
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", result), ("kind", "manhattan_fetch")],
            )
        };
        assert_eq!((outage("stale"), outage("failed")), (1, 1));
    }

    #[tokio::test]
    async fn invalidation_health_gates_bounded_and_eviction_only_ttls() {
        let (clock, mock) = Clock::mock();
        let pre_id = tweet_id_created_at(SystemTime::now() - Duration::from_secs(8 * 3_600));
        let post_id = pre_id + 1;
        let remote = MutableRemote::new(HashMap::from([
            (pre_id, Ok(single_label_map(1))),
            (post_id, Ok(single_label_map(1))),
        ]));
        let store = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(30))
                .with_invalidation_ttl(Some(Duration::from_secs(3600))),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(system_unix_ms),
            Metrics::default(),
        );
        mock.increment(Duration::from_secs(3_600));

        store.get_batch(&[pre_id], None).await.unwrap();
        mock.increment(Duration::from_secs(1));
        store.set_invalidation_healthy(true);
        store.get_batch(&[post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 2);

        mock.increment(Duration::from_secs(29));
        store.get_batch(&[pre_id, post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 3);

        mock.increment(Duration::from_secs(2_900));
        store.get_batch(&[post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 3);

        mock.increment(Duration::from_secs(700));
        store.get_batch(&[post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 4);

        mock.increment(Duration::from_secs(60));
        store.set_invalidation_healthy(false);
        store.get_batch(&[post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 5);

        let (clock, mock) = Clock::mock();
        let remote = MutableRemote::new(HashMap::from([(post_id, Ok(single_label_map(1)))]));
        let floor_clamped = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(30))
                .with_invalidation_ttl(Some(Duration::from_secs(32))),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(system_unix_ms),
            Metrics::default(),
        );
        mock.increment(Duration::from_secs(32));
        floor_clamped.set_invalidation_healthy(true);
        floor_clamped.get_batch(&[post_id], None).await.unwrap();
        mock.increment(Duration::from_secs(29));
        floor_clamped.get_batch(&[post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 1);

        let (clock, mock) = Clock::mock();
        let remote = MutableRemote::new(HashMap::from([(post_id, Ok(single_label_map(1)))]));
        let eviction_only = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(30))
                .with_invalidation_ttl(None),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(system_unix_ms),
            Metrics::default(),
        );
        eviction_only.set_invalidation_healthy(true);
        eviction_only.get_batch(&[post_id], None).await.unwrap();
        mock.increment(Duration::from_secs(86_400));
        eviction_only.get_batch(&[post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 1);
        eviction_only.set_invalidation_healthy(false);
        eviction_only.get_batch(&[post_id], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 2);
    }

    #[tokio::test]
    async fn encoded_l1_serves_hits_drops_expired_labels_invalidates_and_falls_back_on_outage() {
        let now = Arc::new(AtomicI64::new(10_000));
        let now_ms = Arc::clone(&now);
        let (clock, mock) = Clock::mock();
        let (metrics, stats) = Metrics::recording();
        let id_labelled = tweet_id_created_at(SystemTime::now() - Duration::from_secs(60));
        let id_empty = id_labelled + 1;
        let id_outage = id_labelled + 2;

        let remote = MutableRemote::new(HashMap::from([
            (
                id_labelled,
                Ok(sls_pb::SafetyLabelMap {
                    labels: HashMap::from([
                        (1, proto_label(None)),
                        (2, proto_label(Some(5_000))),
                        (3, proto_label(Some(20_000))),
                    ]),
                }),
            ),
            (id_empty, Ok(sls_pb::SafetyLabelMap::default())),
            (
                id_outage,
                Ok(sls_pb::SafetyLabelMap {
                    labels: HashMap::from([(9, proto_label(Some(15_000)))]),
                }),
            ),
        ]));
        let store = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(30))
                .with_invalidation_ttl(Some(Duration::from_secs(1800))),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(move || now_ms.load(Ordering::Relaxed)),
            metrics,
        );
        store.set_invalidation_healthy(true);

        let (batch1, failures1) = store
            .get_batch(&[id_labelled, id_empty, id_outage], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 3);
        assert_eq!(batch1.results_len(), 3);
        assert!(failures1.values().all(|&c| c == 0));
        let decoded1 = decoded_map(&batch1);
        assert_eq!(label_ids(&decoded1[&id_labelled]), vec![1, 3]);
        assert!(decoded1[&id_empty].labels.is_empty());
        assert_eq!(label_ids(&decoded1[&id_outage]), vec![9]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 1);

        let (batch2, _) = store
            .get_batch(&[id_labelled, id_empty], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 3);
        let decoded2 = decoded_map(&batch2);
        assert_eq!(label_ids(&decoded2[&id_labelled]), vec![1, 3]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 1);

        now.store(20_000, Ordering::Relaxed);
        let (batch3, _) = store.get_batch(&[id_labelled], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 3);
        assert_eq!(label_ids(&decoded_map(&batch3)[&id_labelled]), vec![1]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 2);

        assert_eq!(store.invalidate_hot_keys(&[id_labelled, 999_999]), 1);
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
        remote.set(id_labelled, Ok(single_label_map(42)));
        let (batch4, _) = store.get_batch(&[id_labelled], None).await.unwrap();
        assert_eq!(remote.fetched_keys(), 4);
        assert_eq!(label_ids(&decoded_map(&batch4)[&id_labelled]), vec![42]);

        remote.set(
            id_outage,
            Err(LookupError::new(FailureKind::ManhattanFetch, "down")),
        );
        mock.increment(Duration::from_secs(2000));
        let (batch5, failures5) = store.get_batch(&[id_outage], None).await.unwrap();
        assert_eq!(batch5.results_len(), 1);
        assert!(batch5.failed_ids().is_empty());
        assert!(failures5.values().all(|&c| c == 0));
        assert!(decoded_map(&batch5)[&id_outage].labels.is_empty());
        assert_eq!(
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", "stale"), ("kind", "manhattan_fetch")]
            ),
            1
        );
    }

    #[tokio::test]
    async fn get_batch_enforces_accounting_and_counts_failure_kinds() {
        struct FixedRemote(Vec<(u64, Result<sls_pb::SafetyLabelMap, LookupError>)>);
        #[async_trait]
        impl RemoteLabels for FixedRemote {
            async fn get(&self, _: &[u64], _: &StaleIds, _: Option<Instant>) -> LookupResults {
                self.0.iter().cloned().collect()
            }
        }

        let multi = Arc::new(FixedRemote(vec![
            (1, Ok(sls_pb::SafetyLabelMap::default())),
            (
                3,
                Err(LookupError::new(FailureKind::ManhattanFetch, "mh down")),
            ),
            (
                2,
                Err(LookupError::new(FailureKind::ManhattanDecode, "decode")),
            ),
        ]));
        let (batch, failures) = LabelStore::new(multi, None, Metrics::default())
            .get_batch(&[1, 2, 3], None)
            .await
            .unwrap();
        assert_eq!(batch.results_len(), 1);
        assert_eq!(batch.failed_ids(), &[2, 3]);
        assert_eq!(failures[FailureKind::ManhattanFetch], 1);
        assert_eq!(failures[FailureKind::ManhattanDecode], 1);
        assert_eq!(failures[FailureKind::LabelCacheUnavailable], 0);
        assert_eq!(failures[FailureKind::Deadline], 0);

        let missing = Arc::new(FixedRemote(vec![(
            1,
            Ok(sls_pb::SafetyLabelMap::default()),
        )]));
        let extra = Arc::new(FixedRemote(vec![
            (1, Ok(sls_pb::SafetyLabelMap::default())),
            (2, Err(LookupError::new(FailureKind::Deadline, "timeout"))),
        ]));
        for capacity in [None, Some(32)] {
            let err = LabelStore::new(Arc::clone(&missing) as _, capacity, Metrics::default())
                .get_batch(&[1, 2], None)
                .await
                .unwrap_err();
            assert_eq!(
                err,
                AccountedMismatch {
                    requested: 2,
                    accounted: 1,
                }
            );
            let err = LabelStore::new(Arc::clone(&extra) as _, capacity, Metrics::default())
                .get_batch(&[1], None)
                .await
                .unwrap_err();
            assert_eq!(
                err,
                AccountedMismatch {
                    requested: 1,
                    accounted: 2,
                }
            );
        }
    }

    #[tokio::test]
    async fn get_presence_serves_bitset_hits_overflow_expiry_duplicates_and_stale_fallback() {
        let now = Arc::new(AtomicI64::new(10_000));
        let now_ms = Arc::clone(&now);
        let (clock, mock) = Clock::mock();
        let (metrics, stats) = Metrics::recording();
        let id_live = tweet_id_created_at(SystemTime::now() - Duration::from_secs(60));
        let id_empty = id_live + 1;
        let id_overflow = id_live + 2;
        let id_outage = id_live + 3;

        let remote = MutableRemote::new(HashMap::from([
            (
                id_live,
                Ok(sls_pb::SafetyLabelMap {
                    labels: HashMap::from([
                        (1, proto_label(None)),
                        (2, proto_label(Some(5_000))),
                        (200, proto_label(Some(20_000))),
                    ]),
                }),
            ),
            (id_empty, Ok(sls_pb::SafetyLabelMap::default())),
            (
                id_overflow,
                Ok(sls_pb::SafetyLabelMap {
                    labels: HashMap::from([
                        (7, proto_label(None)),
                        (-1, proto_label(None)),
                        (300, proto_label(Some(20_000))),
                        (-5, proto_label(Some(5_000))),
                    ]),
                }),
            ),
            (
                id_outage,
                Ok(sls_pb::SafetyLabelMap {
                    labels: HashMap::from([(9, proto_label(Some(25_000)))]),
                }),
            ),
        ]));
        let store = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(30))
                .with_invalidation_ttl(Some(Duration::from_secs(1800))),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(move || now_ms.load(Ordering::Relaxed)),
            metrics,
        );
        store.set_invalidation_healthy(true);

        let all_ids = PresenceTweetIds::new(vec![id_live, id_empty, id_overflow, id_outage]);
        let query_with_overflow = presence_types(&[-5, 1, 2, 7, 9, 200, 300]);
        let first = store
            .get_presence(&all_ids, &query_with_overflow, None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 4);
        assert_eq!(first.succeeded, 4);
        assert!(first.response.failed_ids.is_empty());
        assert_eq!(
            first.response.presence_masks,
            vec![0b010_0010, 0, 0b100_1000, 0b001_0000]
        );
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 2);

        let query_in_range = presence_types(&[1, 2, 7, 9, 200]);
        let hit_direct = store
            .get_presence(&all_ids, &query_in_range, None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 4);
        assert_eq!(
            hit_direct.response.presence_masks,
            vec![0b10001, 0, 0b00100, 0b01000]
        );

        let dup_ids = PresenceTweetIds::new(vec![id_overflow, id_live, id_overflow, id_empty]);
        let query_overflow = presence_types(&[-1, 7, 300, 200, -1]);
        let hit_dups = store
            .get_presence(&dup_ids, &query_overflow, None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 4);
        assert_eq!(hit_dups.succeeded, 3);
        assert_eq!(
            hit_dups.response.presence_masks,
            vec![0b10111, 0b01000, 0b10111, 0]
        );

        now.store(20_000, Ordering::Relaxed);
        let after_exp = store
            .get_presence(&PresenceTweetIds::new(vec![id_live]), &query_in_range, None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 4);
        assert_eq!(after_exp.response.presence_masks, vec![0b00001]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 3);

        remote.set(
            id_outage,
            Err(LookupError::new(FailureKind::ManhattanFetch, "down")),
        );
        mock.increment(Duration::from_secs(2_000));
        let stale_ok = store
            .get_presence(
                &PresenceTweetIds::new(vec![id_outage]),
                &query_in_range,
                None,
            )
            .await
            .unwrap();
        assert_eq!(stale_ok.succeeded, 1);
        assert!(stale_ok.response.failed_ids.is_empty());
        assert_eq!(stale_ok.response.presence_masks, vec![0b01000]);
        assert_eq!(
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", "stale"), ("kind", "manhattan_fetch")]
            ),
            1
        );

        now.store(25_000, Ordering::Relaxed);
        let stale_expired = store
            .get_presence(
                &PresenceTweetIds::new(vec![id_outage]),
                &query_in_range,
                None,
            )
            .await
            .unwrap();
        assert_eq!(stale_expired.succeeded, 1);
        assert_eq!(stale_expired.response.presence_masks, vec![0]);
        assert_eq!(stats.count("vf_label_source_expired_labels", &[]), 4);
    }

    #[tokio::test]
    async fn get_presence_serves_evicted_stale_fallback() {
        let (clock, mock) = Clock::mock();
        let remote = FakeRemote::new(
            (2..66)
                .map(|id| (id, Ok(sls_pb::SafetyLabelMap::default())))
                .chain([(
                    1,
                    Err(LookupError::new(FailureKind::LabelCacheUnavailable, "down")),
                )])
                .collect(),
        );
        let store = LabelStore::with_clocks(
            remote,
            Some(1),
            clock,
            Arc::new(system_unix_ms),
            Metrics::default(),
        );
        store.seed_l1(1, &single_label_map(7));
        mock.increment(DEFAULT_LOCAL_TTL);
        let ids = PresenceTweetIds::new((1..66).collect());
        let label_types = presence_types(&[7, 8]);
        let res = store.get_presence(&ids, &label_types, None).await.unwrap();
        assert_eq!(res.succeeded, 65);
        assert!(res.response.failed_ids.is_empty());
        assert_eq!(res.response.presence_masks[0], 0b01);
        assert!(res.response.presence_masks[1..].iter().all(|&m| m == 0));
    }

    #[test]
    fn get_presence_future_excludes_query_table() {
        let store = LabelStore::new(found(1), Some(64), Metrics::default());
        let ids = PresenceTweetIds::new(vec![1]);
        let label_types = presence_types(&[1, 2, 3]);
        let fut = store.get_presence(&ids, &label_types, None);
        assert!(
            size_of_val(&fut) < size_of::<PresenceQuery<'_>>(),
            "get_presence future ({} bytes) should not hold PresenceQuery ({} bytes) across .await",
            size_of_val(&fut),
            size_of::<PresenceQuery<'_>>(),
        );
    }

    struct BlockingRemote {
        started: Notify,
        release: Notify,
        response: Mutex<sls_pb::SafetyLabelMap>,
        fetches: AtomicUsize,
    }

    #[async_trait]
    impl RemoteLabels for BlockingRemote {
        async fn get(
            &self,
            tweet_ids: &[u64],
            _stale_ids: &StaleIds,
            _deadline: Option<Instant>,
        ) -> LookupResults {
            let fetch_num = self.fetches.fetch_add(1, Ordering::SeqCst);
            let map = self.response.lock().unwrap().clone();
            if fetch_num == 0 {
                self.started.notify_one();
                self.release.notified().await;
            }
            tweet_ids.iter().map(|&id| (id, Ok(map.clone()))).collect()
        }
    }

    #[tokio::test]
    async fn dynamic_post_age_ttl_tiers_and_fallbacks() {
        assert_eq!(
            PostAgeTtlTiers::parse(DEFAULT_POST_AGE_TTL_TIERS_SPEC).unwrap(),
            PostAgeTtlTiers::default_refined_safe()
        );
        let base_ms = 1_700_000_000_000i64;
        let fresh_id = tweet_id_for_created_ms(base_ms - 5_000);
        let medium_id = tweet_id_for_created_ms(base_ms - 60_000);
        let old_id = tweet_id_for_created_ms(base_ms - 8 * 3_600 * 1_000);
        let pre_epoch_id = 42u64;
        let now_unix_ms = Arc::new(AtomicI64::new(base_ms));
        let now_unix_ms_clock = Arc::clone(&now_unix_ms);

        let (clock, mock) = Clock::mock();
        let remote = MutableRemote::new(HashMap::from([
            (fresh_id, Ok(single_label_map(1))),
            (medium_id, Ok(single_label_map(2))),
            (old_id, Ok(single_label_map(3))),
            (pre_epoch_id, Ok(single_label_map(4))),
        ]));
        let store = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(10))
                .with_invalidation_ttl(Some(Duration::from_secs(900))),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(move || now_unix_ms_clock.load(Ordering::Relaxed)),
            Metrics::default(),
        );
        mock.increment(Duration::from_secs(1_000));
        store.set_invalidation_healthy(true);

        store
            .get_batch(&[fresh_id, medium_id, old_id, pre_epoch_id], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 4);

        mock.increment(Duration::from_secs(35));
        now_unix_ms.fetch_add(35_000, Ordering::Relaxed);
        store
            .get_batch(&[fresh_id, medium_id, old_id, pre_epoch_id], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 5);

        mock.increment(Duration::from_secs(10));
        now_unix_ms.fetch_add(10_000, Ordering::Relaxed);
        store
            .get_batch(&[medium_id, old_id, pre_epoch_id], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 6);

        mock.increment(Duration::from_secs(500));
        store
            .get_batch(&[old_id, pre_epoch_id], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 6);

        store.set_invalidation_healthy(false);
        store
            .get_batch(&[old_id, pre_epoch_id], None)
            .await
            .unwrap();
        assert_eq!(remote.fetched_keys(), 8);
    }

    #[tokio::test]
    async fn recent_invalidation_guard_anti_repoison_and_cooldown_metrics() {
        let base_ms = 1_700_000_000_000i64;
        let fresh_id = tweet_id_for_created_ms(base_ms - 5_000);
        let old_id = tweet_id_for_created_ms(base_ms - 8 * 3_600 * 1_000);
        let (clock, mock) = Clock::mock();
        let (metrics, stats) = Metrics::recording();
        let remote = Arc::new(BlockingRemote {
            started: Notify::new(),
            release: Notify::new(),
            response: Mutex::new(single_label_map(1)),
            fetches: AtomicUsize::new(0),
        });
        let store = Arc::new(LabelStore::with_config(
            Arc::clone(&remote) as Arc<dyn RemoteLabels>,
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(10))
                .with_invalidation_ttl(Some(Duration::from_secs(900))),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(move || base_ms),
            metrics,
        ));
        mock.increment(Duration::from_secs(1_000));
        store.set_invalidation_healthy(true);

        let reader = Arc::clone(&store);
        let read_task = tokio::spawn(async move { reader.get_batch(&[old_id], None).await });
        remote.started.notified().await;
        mock.increment(Duration::from_millis(50));
        store.invalidate_hot_keys(&[old_id, fresh_id]);
        *remote.response.lock().unwrap() = single_label_map(2);
        remote.release.notify_one();
        let (stale_batch, _) = read_task.await.unwrap().unwrap();
        assert_eq!(label_ids(&decoded_map(&stale_batch)[&old_id]), vec![1]);
        assert_eq!(
            stats.count(
                "vf_label_source_l1_invalidations",
                &[("result", "skipped_repoison")]
            ),
            1
        );

        mock.increment(Duration::from_secs(1));
        let (fresh_batch, _) = store.get_batch(&[old_id, fresh_id], None).await.unwrap();
        assert_eq!(label_ids(&decoded_map(&fresh_batch)[&old_id]), vec![2]);
        assert_eq!(remote.fetches.load(Ordering::SeqCst), 2);
        assert_eq!(
            stats.count(
                "vf_label_source_l1_invalidations",
                &[("result", "cooldown_capped")]
            ),
            1
        );

        mock.increment(Duration::from_secs(20));
        store.get_batch(&[old_id], None).await.unwrap();
        assert_eq!(remote.fetches.load(Ordering::SeqCst), 2);
        mock.increment(Duration::from_secs(10));
        store.get_batch(&[old_id], None).await.unwrap();
        assert_eq!(remote.fetches.load(Ordering::SeqCst), 3);

        mock.increment(Duration::from_secs(160));
        store.get_batch(&[old_id], None).await.unwrap();
        assert_eq!(remote.fetches.load(Ordering::SeqCst), 4);
        mock.increment(Duration::from_secs(120));
        store.get_batch(&[old_id], None).await.unwrap();
        assert_eq!(remote.fetches.load(Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn probe_l1_peeks_before_get_so_expired_entry_is_not_promoted_when_remote_fails() {
        let (clock, mock) = Clock::mock();
        let remote = MutableRemote::new(HashMap::from([
            (1, Ok(single_label_map(1))),
            (2, Ok(single_label_map(2))),
        ]));
        let store = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64)).with_local_ttl(Duration::from_secs(10)),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(system_unix_ms),
            Metrics::default(),
        );

        let local = store.local.as_ref().unwrap();
        for key in 1_000..1_064u64 {
            local.seed_live(key, EncodedLabels::default());
        }

        store.get_batch(&[1, 2], None).await.unwrap();
        store.get_batch(&[2], None).await.unwrap();

        mock.increment(Duration::from_secs(15));
        remote.set(1, Err(LookupError::new(FailureKind::Deadline, "timeout")));
        let (batch, _) = store.get_batch(&[1], None).await.unwrap();
        assert_eq!(label_ids(&decoded_map(&batch)[&1]), vec![1]);

        for key in 100..145u64 {
            local.seed_live(key, EncodedLabels::default());
        }
        assert!(local.peek_stale(1).is_none());
        assert!(local.peek_stale(2).is_some());
    }

    #[tokio::test]
    async fn invalidate_key_absent_fast_path_records_cooldown_and_resident_evicts() {
        let base_ms = 1_700_000_000_000i64;
        let old_id = tweet_id_for_created_ms(base_ms - 8 * 3_600 * 1_000);
        let (clock, mock) = Clock::mock();
        let (metrics, stats) = Metrics::recording();
        let remote = MutableRemote::new(HashMap::from([(old_id, Ok(single_label_map(1)))]));
        let store = LabelStore::with_config(
            Arc::<MutableRemote>::clone(&remote),
            L1CacheConfig::for_test(Some(64))
                .with_local_ttl(Duration::from_secs(10))
                .with_invalidation_ttl(Some(Duration::from_secs(900))),
            ConsistencyCheckConfig::default(),
            clock,
            Arc::new(move || base_ms),
            metrics,
        );
        mock.increment(Duration::from_secs(1_000));
        store.set_invalidation_healthy(true);

        store.invalidate_hot_keys(&[old_id]);
        assert_eq!(
            stats.count("vf_label_source_l1_invalidations", &[("result", "evicted")]),
            0
        );
        mock.increment(Duration::from_secs(1));
        store.get_batch(&[old_id], None).await.unwrap();
        assert_eq!(
            stats.count(
                "vf_label_source_l1_invalidations",
                &[("result", "cooldown_capped")]
            ),
            1
        );
        assert_eq!(store.local.as_ref().unwrap().occupancy().total, 1);

        store.invalidate_hot_keys(&[old_id]);
        assert_eq!(
            stats.count("vf_label_source_l1_invalidations", &[("result", "evicted")]),
            1
        );
        assert_eq!(store.local.as_ref().unwrap().occupancy().total, 0);
    }

    #[tokio::test]
    async fn resolve_batch_emits_l1_occupancy_and_shard_balance_metrics() {
        let (metrics, stats) = Metrics::recording();
        let remote = FakeRemote::new(HashMap::from([
            (1, Ok(single_label_map(1))),
            (2, Ok(single_label_map(2))),
        ]));
        let store = LabelStore::new(remote, Some(64), metrics);

        store.get_batch(&[1, 2], None).await.unwrap();
        assert_eq!(
            stats.take_rendered("vf_label_store_l1_cache_entries"),
            ["vf_label_store_l1_cache_entries{} 2"]
        );
        assert_eq!(
            stats.take_rendered("vf_label_store_l1_cache_shard_entries"),
            [
                "vf_label_store_l1_cache_shard_entries{stat=min} 2",
                "vf_label_store_l1_cache_shard_entries{stat=max} 2",
            ]
        );
    }
}
