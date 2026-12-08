use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use quick_cache::sync::{Cache, EntryAction, EntryResult};
use quick_cache::OptionsBuilder;

use crate::hydration::batch::{Hydrated, RawHydrationBatch};
use crate::hydration::decode::author::AuthorFallbackCache;
use crate::hydration::decode::tweet::TweetFallbackCache;
use crate::hydration::metrics::{FallbackCacheCounts, FallbackCacheResult};
use crate::metrics::families::FALLBACK_CACHE_ENTRIES;
use crate::metrics::Metrics;

const CACHE_SHARDS: usize = 64;
const OCCUPANCY_SAMPLE_INTERVAL: u64 = 1024;
const NO_WAIT: Option<Duration> = Some(Duration::ZERO);

pub(crate) trait Column {
    type Entry: Clone + Default;
    type Value: Clone;
    type Stored;
    const NAME: &'static str;
    const EVICTS_ENTRY_ON_NOT_FOUND: bool = false;

    fn store(value: &Self::Value) -> Self::Stored;
    fn read(stored: &Self::Stored) -> Self::Value;
    fn slot(entry: &Self::Entry) -> Option<&Self::Stored>;
    fn slot_mut(entry: &mut Self::Entry) -> &mut Option<Self::Stored>;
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

pub(crate) struct FallbackCache<E> {
    cache: &'static str,
    entries: Cache<u64, E>,
    recorded_batches: AtomicU64,
}

impl<E: Clone + Default> FallbackCache<E> {
    #[expect(
        clippy::expect_used,
        reason = "both options `build` requires are set, so it cannot fail"
    )]
    pub(crate) fn new(cache: &'static str, capacity: usize) -> Self {
        let options = OptionsBuilder::new()
            .shards(CACHE_SHARDS)
            .estimated_items_capacity(capacity)
            .weight_capacity(u64::try_from(capacity).unwrap_or(u64::MAX))
            .build()
            .expect("capacity options are set");
        let entries = Cache::with_options(
            options,
            Default::default(),
            Default::default(),
            Default::default(),
        );
        entries.reserve(capacity);
        Self {
            cache,
            entries,
            recorded_batches: AtomicU64::new(0),
        }
    }

    pub(crate) fn get<C: Column<Entry = E>>(&self, key: u64) -> Option<C::Value> {
        self.entries
            .get(&key)
            .as_ref()
            .and_then(|entry| C::slot(entry).map(C::read))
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
            let entries = self.entries.len() as f64;
            metrics.set(&FALLBACK_CACHE_ENTRIES, [self.cache], entries);
        }
        RawHydrationBatch::from_hydrated(resolved)
    }

    #[expect(
        clippy::let_underscore_must_use,
        reason = "a placeholder insert fails only when a concurrent write already replaced it, and that write stands"
    )]
    fn set<C: Column<Entry = E>>(&self, key: u64, value: &C::Value) -> bool {
        let mut stored = Some(C::store(value));
        let written = self.entries.entry(&key, NO_WAIT, |_, entry| {
            EntryAction::Retain(
                stored
                    .take()
                    .and_then(|stored| C::slot_mut(entry).replace(stored)),
            )
        });
        match written {
            EntryResult::Retained(previous) => previous.is_some(),
            EntryResult::Vacant(guard) => {
                if let Some(stored) = stored {
                    let mut entry = E::default();
                    *C::slot_mut(&mut entry) = Some(stored);
                    let _ = guard.insert(entry);
                }
                false
            }
            EntryResult::Removed(..) | EntryResult::Replaced(..) | EntryResult::Timeout => false,
        }
    }

    fn clear<C: Column<Entry = E>>(&self, key: u64) -> bool {
        let mut seen = None;
        self.entries.remove_if(&key, |entry| {
            let others_hold = C::others_hold(entry);
            seen = Some((C::slot(entry).is_some(), others_hold));
            C::EVICTS_ENTRY_ON_NOT_FOUND || !others_hold
        });
        let Some((held, others_hold)) = seen else {
            return false;
        };
        if !C::EVICTS_ENTRY_ON_NOT_FOUND && held && others_hold {
            let mut cleared = None;
            self.entries.entry(&key, NO_WAIT, |_, entry| {
                cleared = C::slot_mut(entry).take();
                if C::others_hold(entry) {
                    EntryAction::Retain(())
                } else {
                    EntryAction::Remove
                }
            });
        }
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

        fn store(value: &String) -> String {
            value.clone()
        }
        fn read(stored: &String) -> String {
            stored.clone()
        }
        fn slot(entry: &Pair) -> Option<&String> {
            entry.0.as_ref()
        }
        fn slot_mut(entry: &mut Pair) -> &mut Option<String> {
            &mut entry.0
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

        fn store(value: &String) -> String {
            value.clone()
        }
        fn read(stored: &String) -> String {
            stored.clone()
        }
        fn slot(entry: &Pair) -> Option<&String> {
            entry.1.as_ref()
        }
        fn slot_mut(entry: &mut Pair) -> &mut Option<String> {
            &mut entry.1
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

        assert_eq!(failed.get(&1), Some(&"new".to_string()));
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
    fn authoritative_not_found_invalidates_stale_value() {
        let cache = cache();
        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, found("cached"))]));

        cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, Hydrated::NotFound)]));
        let failed =
            cache.resolve_hydration_batch::<Left>(&Metrics::none(), batch([(1, failed())]));

        assert!(matches!(failed.hydrated(&1), Some(Hydrated::Failed)));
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
        assert!(cache.entries.is_empty());
    }

    struct EvictingRight;

    impl Column for EvictingRight {
        type Entry = Pair;
        type Value = String;
        type Stored = String;
        const NAME: &'static str = "evicting_right";
        const EVICTS_ENTRY_ON_NOT_FOUND: bool = true;

        fn store(value: &String) -> String {
            value.clone()
        }
        fn read(stored: &String) -> String {
            stored.clone()
        }
        fn slot(entry: &Pair) -> Option<&String> {
            entry.1.as_ref()
        }
        fn slot_mut(entry: &mut Pair) -> &mut Option<String> {
            &mut entry.1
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

        assert!(cache.entries.is_empty());
        assert_eq!(cache.get::<Left>(1), None);
    }
}
