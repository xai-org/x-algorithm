use std::hash::{BuildHasher, Hasher};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use quick_cache::unsync::Cache as UnsyncCache;
use quick_cache::{Lifecycle, OptionsBuilder, UnitWeighter};

use crate::hydration::batch::{Hydrated, RawHydrationBatch};
use crate::hydration::decode::author::AuthorFallbackCache;
use crate::hydration::decode::tweet::TweetFallbackCache;
use crate::hydration::metrics::{FallbackCacheCounts, FallbackCacheResult};
use crate::metrics::families::FALLBACK_CACHE_ENTRIES;
use crate::metrics::Metrics;

const TARGET_ENTRIES_PER_SHARD: usize = 8_192;
const MAX_CACHE_SHARDS: usize = 8_192;
const HOT_ALLOCATION: f64 = 0.90;
const GHOST_ALLOCATION: f64 = 0.22;

const _: () = {
    assert!(MAX_CACHE_SHARDS.is_power_of_two());
    assert!(HOT_ALLOCATION > 0.0 && HOT_ALLOCATION < 1.0);
    assert!(GHOST_ALLOCATION >= 0.0);
};

const OCCUPANCY_SAMPLE_INTERVAL: u64 = 1024;

pub(crate) trait Column {
    type Entry: Default;
    type Value: Clone;
    type Stored;
    const NAME: &'static str;
    const EVICTS_ENTRY_ON_NOT_FOUND: bool = false;

    fn store(key: u64, value: &Self::Value) -> Self::Stored;
    fn read(key: u64, entry: &Self::Entry) -> Option<Self::Value>;
    fn matches(key: u64, entry: &Self::Entry, value: &Self::Value) -> bool;
    fn write(entry: &mut Self::Entry, stored: Self::Stored) -> (bool, Option<Self::Stored>);
    fn clear(entry: &mut Self::Entry) -> Option<Self::Stored>;
    fn holds(entry: &Self::Entry) -> bool;
    fn others_hold(_entry: &Self::Entry) -> bool {
        false
    }
}

#[derive(Default)]
pub(crate) struct FallbackCaches {
    pub(crate) tweets: Option<TweetFallbackCache>,
    pub(crate) authors: Option<AuthorFallbackCache>,
    pub(crate) pure_core_read_through: bool,
}

fn cache_shards(capacity: usize) -> usize {
    capacity
        .div_ceil(TARGET_ENTRIES_PER_SHARD)
        .clamp(1, MAX_CACHE_SHARDS)
        .next_power_of_two()
}

struct DeferredDrop<E> {
    inline: [Option<E>; 2],
    overflow: Vec<E>,
}

struct DeferredDropLifecycle<E>(PhantomData<fn(E)>);

impl<E> Lifecycle<u64, E> for DeferredDropLifecycle<E> {
    type RequestState = DeferredDrop<E>;

    #[inline]
    fn begin_request(&self) -> Self::RequestState {
        DeferredDrop {
            inline: [None, None],
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn on_evict(&self, state: &mut Self::RequestState, _key: u64, val: E) {
        for slot in &mut state.inline {
            if slot.is_none() {
                *slot = Some(val);
                return;
            }
        }
        state.overflow.push(val);
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Default)]
struct U64MixHasher(u64);

impl Hasher for U64MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = mix64(self.0 ^ u64::from(byte));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = mix64(i);
    }
}

#[derive(Clone, Copy, Default)]
struct U64MixBuildHasher;

impl BuildHasher for U64MixBuildHasher {
    type Hasher = U64MixHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        U64MixHasher(0)
    }
}

type ShardCache<E> = UnsyncCache<u64, E, UnitWeighter, U64MixBuildHasher, DeferredDropLifecycle<E>>;

#[repr(align(64))]
struct AlignedShard<E> {
    cache: RwLock<ShardCache<E>>,
    len: AtomicUsize,
}

impl<E> AlignedShard<E> {
    #[inline]
    fn read(&self) -> RwLockReadGuard<'_, ShardCache<E>> {
        self.cache.read().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    fn write(&self) -> RwLockWriteGuard<'_, ShardCache<E>> {
        self.cache.write().unwrap_or_else(PoisonError::into_inner)
    }
}

pub(crate) struct FallbackCache<E> {
    cache: &'static str,
    shards: Box<[AlignedShard<E>]>,
    shards_mask: u64,
    recorded_batches: AtomicU64,
}

impl<E: Default> FallbackCache<E> {
    #[expect(
        clippy::expect_used,
        reason = "both options `build` requires are set, so it cannot fail"
    )]
    pub(crate) fn new(cache: &'static str, capacity: usize) -> Self {
        let num_shards = cache_shards(capacity);
        let per_shard = capacity.div_ceil(num_shards);
        let shards = (0..num_shards)
            .map(|_| {
                let options = OptionsBuilder::new()
                    .estimated_items_capacity(per_shard)
                    .weight_capacity(u64::try_from(per_shard).unwrap_or(u64::MAX))
                    .hot_allocation(HOT_ALLOCATION)
                    .ghost_allocation(GHOST_ALLOCATION)
                    .build()
                    .expect("capacity options are set");
                let mut shard = UnsyncCache::with_options(
                    options,
                    UnitWeighter,
                    U64MixBuildHasher,
                    DeferredDropLifecycle(PhantomData),
                );
                shard.reserve(per_shard);
                AlignedShard {
                    cache: RwLock::new(shard),
                    len: AtomicUsize::new(0),
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            cache,
            shards,
            shards_mask: u64::try_from(num_shards - 1).unwrap_or(0),
            recorded_batches: AtomicU64::new(0),
        }
    }

    #[inline]
    fn shard(&self, key: u64) -> Option<&AlignedShard<E>> {
        let idx = usize::try_from((mix64(key) >> 32) & self.shards_mask).unwrap_or(0);
        self.shards.get(idx)
    }

    fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| shard.len.load(Ordering::Relaxed))
            .sum()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    fn num_shards(&self) -> usize {
        self.shards.len()
    }

    #[cfg(test)]
    pub(crate) fn record_put_residency<C: Column<Entry = E>>(
        &self,
        key: u64,
        value: C::Value,
    ) -> Option<String> {
        use crate::hydration::batch::HydrationBatch;
        use crate::metrics::families::FALLBACK_CACHE_RESIDENT_KEYS;
        use rustc_hash::FxHashMap;

        let (metrics, recording) = Metrics::recording();
        let batch =
            HydrationBatch::from_hydrated(FxHashMap::from_iter([(key, Hydrated::Found(value))]));
        self.resolve_hydration_batch::<C>(&metrics, batch);
        recording
            .take(&FALLBACK_CACHE_RESIDENT_KEYS.family)
            .into_iter()
            .next()
            .and_then(|sample| sample.label("result").map(str::to_owned))
    }

    pub(crate) fn get<C: Column<Entry = E>>(&self, key: u64) -> Option<C::Value> {
        let guard = self.shard(key)?.read();
        let value = guard.peek(&key).and_then(|entry| C::read(key, entry))?;
        let _ = guard.get(&key);
        Some(value)
    }

    pub(crate) fn resolve_hydration_batch<C: Column<Entry = E>>(
        &self,
        metrics: &Metrics,
        batch: RawHydrationBatch<C::Value>,
    ) -> RawHydrationBatch<C::Value> {
        let mut counts = FallbackCacheCounts::default();
        let mut resolved = batch.into_hydrated();
        for (&key, hydrated) in &mut resolved {
            match hydrated {
                Hydrated::Found(value) => {
                    counts.add(FallbackCacheResult::Fresh, Some(self.set::<C>(key, value)))
                }
                Hydrated::NotFound => {
                    counts.add(FallbackCacheResult::NotFound, Some(self.clear::<C>(key)))
                }
                Hydrated::Partial(_) => match self.get::<C>(key) {
                    Some(cached) => {
                        counts.add(FallbackCacheResult::PartialStale, Some(true));
                        *hydrated = Hydrated::Found(cached);
                    }
                    None => counts.add(FallbackCacheResult::Partial, Some(false)),
                },
                Hydrated::Failed | Hydrated::Unanswered => match self.get::<C>(key) {
                    Some(value) => {
                        counts.add(FallbackCacheResult::Stale, None);
                        *hydrated = Hydrated::Found(value);
                    }
                    None => counts.add(FallbackCacheResult::Unavailable, None),
                },
            }
        }

        counts.record(metrics, self.cache, C::NAME);
        if metrics.records()
            && self
                .recorded_batches
                .fetch_add(1, Ordering::Relaxed)
                .is_multiple_of(OCCUPANCY_SAMPLE_INTERVAL)
        {
            let entries = self.len() as f64;
            metrics.set(&FALLBACK_CACHE_ENTRIES, [self.cache], entries);
        }
        RawHydrationBatch::from_hydrated(resolved)
    }

    fn set<C: Column<Entry = E>>(&self, key: u64, value: &C::Value) -> bool {
        let Some(shard) = self.shard(key) else {
            return false;
        };
        {
            let guard = shard.read();
            if guard
                .peek(&key)
                .is_some_and(|entry| C::matches(key, entry, value))
            {
                let _ = guard.get(&key);
                return true;
            }
        }

        let stored = C::store(key, value);
        let mut previous = None;
        let mut evicted = None;
        let was_held = {
            let mut guard = shard.write();
            if let Some(mut entry) = guard.peek_mut(&key) {
                let (was_held, replaced) = C::write(&mut entry, stored);
                previous = replaced;
                drop(entry);
                if was_held {
                    let _ = guard.get(&key);
                }
                was_held
            } else {
                let mut entry = E::default();
                let _ = C::write(&mut entry, stored);
                evicted = Some(guard.insert_with_lifecycle(key, entry));
                shard.len.store(guard.len(), Ordering::Relaxed);
                false
            }
        };
        drop(previous);
        drop(evicted);
        was_held
    }

    fn clear<C: Column<Entry = E>>(&self, key: u64) -> bool {
        let Some(shard) = self.shard(key) else {
            return false;
        };
        if shard.read().peek(&key).is_none_or(|entry| {
            !C::EVICTS_ENTRY_ON_NOT_FOUND && !C::holds(entry) && C::others_hold(entry)
        }) {
            return false;
        }

        let mut removed = None;
        let mut cleared = None;
        let held = {
            let mut guard = shard.write();
            let Some(mut entry) = guard.peek_mut(&key) else {
                return false;
            };
            let held = C::holds(&entry);
            if C::EVICTS_ENTRY_ON_NOT_FOUND || !C::others_hold(&entry) {
                drop(entry);
                removed = guard.remove(&key);
                shard.len.store(guard.len(), Ordering::Relaxed);
            } else if held {
                cleared = C::clear(&mut entry);
            }
            held
        };
        drop(removed);
        drop(cleared);
        held
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydration::batch::HydrationBatch;

    type Pair = (Option<String>, Option<String>);

    struct Left;
    struct Right;

    impl Column for Left {
        type Entry = Pair;
        type Value = String;
        type Stored = String;
        const NAME: &'static str = "left";

        fn store(_key: u64, value: &String) -> String {
            value.clone()
        }
        fn read(_key: u64, entry: &Pair) -> Option<String> {
            entry.0.clone()
        }
        fn matches(_key: u64, entry: &Pair, value: &String) -> bool {
            entry.0.as_ref() == Some(value)
        }
        fn write(entry: &mut Pair, stored: String) -> (bool, Option<String>) {
            let previous = entry.0.replace(stored);
            (previous.is_some(), previous)
        }
        fn clear(entry: &mut Pair) -> Option<String> {
            entry.0.take()
        }
        fn holds(entry: &Pair) -> bool {
            entry.0.is_some()
        }
        fn others_hold(entry: &Pair) -> bool {
            entry.1.is_some()
        }
    }

    impl Column for Right {
        type Entry = Pair;
        type Value = String;
        type Stored = String;
        const NAME: &'static str = "right";

        fn store(_key: u64, value: &String) -> String {
            value.clone()
        }
        fn read(_key: u64, entry: &Pair) -> Option<String> {
            entry.1.clone()
        }
        fn matches(_key: u64, entry: &Pair, value: &String) -> bool {
            entry.1.as_ref() == Some(value)
        }
        fn write(entry: &mut Pair, stored: String) -> (bool, Option<String>) {
            let previous = entry.1.replace(stored);
            (previous.is_some(), previous)
        }
        fn clear(entry: &mut Pair) -> Option<String> {
            entry.1.take()
        }
        fn holds(entry: &Pair) -> bool {
            entry.1.is_some()
        }
        fn others_hold(entry: &Pair) -> bool {
            entry.0.is_some()
        }
    }

    fn cache() -> FallbackCache<Pair> {
        FallbackCache::new("test", 8)
    }

    fn batch(
        entries: impl IntoIterator<Item = (u64, Hydrated<String>)>,
    ) -> HydrationBatch<u64, String> {
        HydrationBatch::from_hydrated(entries.into_iter().collect())
    }

    fn found(value: &str) -> Hydrated<String> {
        Hydrated::Found(value.to_string())
    }

    fn failed() -> Hydrated<String> {
        Hydrated::Failed
    }

    #[test]
    fn a_later_value_replaces_the_cached_one() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("old"))]));
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("new"))]));

        let failed =
            cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, failed())]));

        assert_eq!(failed.hydrated(&1), Some(&found("new")));
    }

    #[test]
    fn a_partial_answer_takes_the_complete_entry_and_leaves_it() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("complete"))]));

        let partial = cache.resolve_hydration_batch::<Left>(
            &Metrics::none(),
            batch([(1, Hydrated::Partial("partial".to_string()))]),
        );
        let later = cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, failed())]));

        assert_eq!(partial.hydrated(&1), Some(&found("complete")));
        assert_eq!(later.hydrated(&1), Some(&found("complete")));
    }

    #[test]
    fn the_first_recorded_batch_samples_the_occupancy_after_an_unrecorded_one() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("warm"))]));
        let (metrics, recording) = Metrics::recording();

        cache.resolve_hydration_batch::<Left>(&metrics, batch([(1, found("live"))]));

        assert_eq!(recording.take(&FALLBACK_CACHE_ENTRIES.family).len(), 1);
    }

    #[test]
    fn a_batch_counts_each_key_by_result_and_live_answers_by_residency() {
        use crate::metrics::families::{FALLBACK_CACHE_KEYS, FALLBACK_CACHE_RESIDENT_KEYS};
        let cache = cache();
        let warm = batch([1, 2, 3, 8].map(|key| (key, found("warm"))));
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), warm);
        let (metrics, recording) = Metrics::recording();

        cache.resolve_hydration_batch::<Left>(
            &metrics,
            batch([
                (1, found("live")),
                (4, found("live")),
                (2, Hydrated::NotFound),
                (5, Hydrated::NotFound),
                (3, Hydrated::Partial("partial".to_string())),
                (6, Hydrated::Partial("partial".to_string())),
                (8, failed()),
                (9, failed()),
            ]),
        );

        let counted = |family| {
            let mut counted: Vec<(String, f64)> = recording
                .take(family)
                .into_iter()
                .map(|sample| {
                    (
                        sample.label("result").unwrap_or_default().to_owned(),
                        sample.value,
                    )
                })
                .collect();
            counted.sort_by(|a, b| a.0.cmp(&b.0));
            counted
        };
        let pairs = |pairs: &[(&str, f64)]| -> Vec<(String, f64)> {
            pairs
                .iter()
                .map(|&(result, n)| (result.to_owned(), n))
                .collect()
        };
        assert_eq!(
            counted(&FALLBACK_CACHE_KEYS.family),
            pairs(&[
                ("fresh", 2.0),
                ("not_found", 2.0),
                ("partial", 1.0),
                ("partial_stale", 1.0),
                ("stale", 1.0),
                ("unavailable", 1.0),
            ])
        );
        assert_eq!(
            counted(&FALLBACK_CACHE_RESIDENT_KEYS.family),
            pairs(&[("absent", 3.0), ("resident", 3.0)])
        );
    }

    #[test]
    fn a_partial_answer_creates_no_entry() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(
            &Metrics::none(),
            batch([(1, Hydrated::Partial("partial".to_string()))]),
        );

        let later = cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, failed())]));

        assert_eq!(later.hydrated(&1), Some(&failed()));
    }

    #[test]
    fn each_column_serves_only_what_its_own_source_wrote() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(
            &Metrics::none(),
            batch([(1, found("left")), (2, found("left"))]),
        );
        cache.resolve_hydration_batch::<Right>(&Metrics::none(), batch([(1, found("right"))]));

        let left = cache.resolve_hydration_batch::<Left>(
            &Metrics::none(),
            batch([(1, failed()), (2, failed())]),
        );
        let right = cache.resolve_hydration_batch::<Right>(
            &Metrics::none(),
            batch([(1, failed()), (2, failed())]),
        );

        assert_eq!(left.hydrated(&1), Some(&found("left")));
        assert_eq!(left.hydrated(&2), Some(&found("left")));
        assert_eq!(right.hydrated(&1), Some(&found("right")));
        assert_eq!(right.hydrated(&2), Some(&failed()));
    }

    #[test]
    fn a_not_found_clears_only_its_own_column() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("left"))]));
        cache.resolve_hydration_batch::<Right>(&Metrics::none(), batch([(1, found("right"))]));

        cache.resolve_hydration_batch::<Right>(&Metrics::none(), batch([(1, Hydrated::NotFound)]));
        let left = cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, failed())]));
        let right =
            cache.resolve_hydration_batch::<Right>(&Metrics::none(), batch([(1, failed())]));

        assert_eq!(left.hydrated(&1), Some(&found("left")));
        assert_eq!(right.hydrated(&1), Some(&failed()));

        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, Hydrated::NotFound)]));
        assert!(cache.is_empty());
        let left = cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, failed())]));
        assert_eq!(left.hydrated(&1), Some(&failed()));
    }

    struct EvictingRight;

    impl Column for EvictingRight {
        type Entry = Pair;
        type Value = String;
        type Stored = String;
        const NAME: &'static str = "evicting_right";
        const EVICTS_ENTRY_ON_NOT_FOUND: bool = true;

        fn store(_key: u64, value: &String) -> String {
            value.clone()
        }
        fn read(_key: u64, entry: &Pair) -> Option<String> {
            entry.1.clone()
        }
        fn matches(_key: u64, entry: &Pair, value: &String) -> bool {
            entry.1.as_ref() == Some(value)
        }
        fn write(entry: &mut Pair, stored: String) -> (bool, Option<String>) {
            let previous = entry.1.replace(stored);
            (previous.is_some(), previous)
        }
        fn clear(entry: &mut Pair) -> Option<String> {
            entry.1.take()
        }
        fn holds(entry: &Pair) -> bool {
            entry.1.is_some()
        }
        fn others_hold(entry: &Pair) -> bool {
            entry.0.is_some()
        }
    }

    #[test]
    fn a_not_found_on_an_evicting_column_removes_the_whole_entry() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("left"))]));
        cache.resolve_hydration_batch::<EvictingRight>(
            &Metrics::none(),
            batch([(1, found("right"))]),
        );

        cache.resolve_hydration_batch::<EvictingRight>(
            &Metrics::none(),
            batch([(1, Hydrated::NotFound)]),
        );

        assert!(cache.is_empty());
        assert_eq!(cache.get::<Left>(1), None);
    }

    #[test]
    fn cache_shards_scales_with_capacity_and_wires_into_fallback_cache() {
        assert_eq!(cache_shards(0), 1);
        assert_eq!(cache_shards(8_192), 1);
        assert_eq!(cache_shards(8_193), 2);
        assert_eq!(cache_shards(6_000_000), 1_024);
        assert_eq!(cache_shards(16_000_000), 2_048);
        assert_eq!(cache_shards(100_000_000), MAX_CACHE_SHARDS);
        assert_eq!(cache_shards(usize::MAX), MAX_CACHE_SHARDS);

        let cache: FallbackCache<Pair> = FallbackCache::new("test", 32_768);
        assert_eq!(cache.num_shards(), 4);
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("hit"))]));
        let stale = cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, failed())]));
        assert_eq!(stale.hydrated(&1), Some(&found("hit")));
    }

    #[test]
    fn one_hit_dual_column_flood_does_not_evict_hot_entries() {
        let cache: FallbackCache<Pair> = FallbackCache::new("test", 100);
        assert_eq!(cache.num_shards(), 1);

        let hot_keys = 1u64..=60;
        for key in hot_keys.clone() {
            assert!(!cache.set::<Left>(key, &"hot".to_owned()));
            assert!(cache.set::<Left>(key, &"hot".to_owned()));
        }

        let flood_keys = 1_000u64..1_200;
        for key in flood_keys.clone() {
            assert!(!cache.set::<Left>(key, &"cold_left".to_owned()));
            assert!(!cache.set::<Right>(key, &"cold_right".to_owned()));
        }

        for key in hot_keys {
            assert_eq!(
                cache.get::<Left>(key),
                Some("hot".to_owned()),
                "hot key {key} was evicted by one-hit dual-column flood"
            );
        }
        assert_eq!(cache.len(), 100);
        let surviving_flood = flood_keys
            .filter(|&key| cache.get::<Left>(key).is_some())
            .count();
        assert_eq!(surviving_flood, 40);
    }

    #[test]
    fn shifted_snowflake_keys_spread_uniformly_across_shards() {
        let cache: FallbackCache<Pair> = FallbackCache::new("test", 65_536);
        assert_eq!(cache.num_shards(), 8);

        for ts in 0u64..16_384 {
            assert!(!cache.set::<Left>(ts << 22, &"v".to_owned()));
        }

        assert_eq!(cache.len(), 16_384);
        let expected = 16_384 / 8;
        for (idx, shard) in cache.shards.iter().enumerate() {
            let count = shard.len.load(Ordering::Relaxed);
            assert!(
                count >= expected / 2 && count <= expected * 2,
                "shard {idx} skewed: {count} vs expected ~{expected}"
            );
        }
    }

    #[test]
    fn get_miss_on_absent_column_does_not_promote_cold_entry() {
        let cache: FallbackCache<Pair> = FallbackCache::new("test", 100);
        assert_eq!(cache.num_shards(), 1);

        let hot_keys = 1u64..=60;
        for key in hot_keys.clone() {
            assert!(!cache.set::<Left>(key, &"hot".to_owned()));
            assert!(cache.set::<Left>(key, &"hot".to_owned()));
        }

        let probed_cold_keys = 1_000u64..1_200;
        for key in probed_cold_keys {
            assert!(!cache.set::<Left>(key, &"cold".to_owned()));
            assert_eq!(cache.get::<Right>(key), None);
        }

        for key in hot_keys {
            assert_eq!(
                cache.get::<Left>(key),
                Some("hot".to_owned()),
                "hot key {key} was evicted after absent-column get probes"
            );
        }
    }
}
