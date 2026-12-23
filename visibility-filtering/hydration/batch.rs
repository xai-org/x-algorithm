use crate::clients::hedge::{HedgeBatch, NotFoundPolicy};
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash};
use std::slice;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Hydrated<V> {
    Found(V),
    Partial(V),
    NotFound,
    Failed,
    Unanswered,
}

impl<V> Hydrated<V> {
    pub(crate) fn value(&self) -> Option<&V> {
        match self {
            Hydrated::Found(value) | Hydrated::Partial(value) => Some(value),
            Hydrated::NotFound | Hydrated::Failed | Hydrated::Unanswered => None,
        }
    }

    pub(crate) fn into_value(self) -> Option<V> {
        match self {
            Hydrated::Found(value) | Hydrated::Partial(value) => Some(value),
            Hydrated::NotFound | Hydrated::Failed | Hydrated::Unanswered => None,
        }
    }

    pub(crate) fn is_complete(&self) -> bool {
        matches!(self, Hydrated::Found(_) | Hydrated::NotFound)
    }

    pub(crate) fn hedge_rank(&self) -> u8 {
        match self {
            Hydrated::Unanswered => 0,
            Hydrated::Failed => 1,
            Hydrated::NotFound => 2,
            Hydrated::Partial(_) => 3,
            Hydrated::Found(_) => 4,
        }
    }

    pub(crate) fn map<V2>(self, f: impl FnOnce(V) -> V2) -> Hydrated<V2> {
        match self {
            Hydrated::Found(value) => Hydrated::Found(f(value)),
            Hydrated::Partial(value) => Hydrated::Partial(f(value)),
            Hydrated::NotFound => Hydrated::NotFound,
            Hydrated::Failed => Hydrated::Failed,
            Hydrated::Unanswered => Hydrated::Unanswered,
        }
    }
}

impl<V, E> From<Result<Option<V>, E>> for Hydrated<V> {
    fn from(result: Result<Option<V>, E>) -> Self {
        match result {
            Ok(Some(value)) => Hydrated::Found(value),
            Ok(None) => Hydrated::NotFound,
            Err(_) => Hydrated::Failed,
        }
    }
}

#[derive(Clone)]
pub(crate) struct HydrationBatch<K, V> {
    results: FxHashMap<K, Hydrated<V>>,
}

pub(crate) type RawHydrationBatch<V> = HydrationBatch<u64, V>;

impl<K: Eq + Hash, V> HydrationBatch<K, V> {
    pub(crate) fn from_results<E, S: BuildHasher>(
        expected: impl IntoIterator<Item = K>,
        results: HashMap<K, Result<Option<V>, E>, S>,
    ) -> Self {
        Self::from_results_with(expected, results, Hydrated::from)
    }

    pub(crate) fn from_results_with<R, S: BuildHasher>(
        expected: impl IntoIterator<Item = K>,
        mut results: HashMap<K, R, S>,
        mut decode: impl FnMut(R) -> Hydrated<V>,
    ) -> Self {
        Self::from_expected(expected, |key| {
            results
                .remove(key)
                .map_or(Hydrated::Unanswered, &mut decode)
        })
    }

    pub(crate) fn from_hydrated(results: FxHashMap<K, Hydrated<V>>) -> Self {
        Self { results }
    }

    fn from_expected(
        expected: impl IntoIterator<Item = K>,
        mut resolve: impl FnMut(&K) -> Hydrated<V>,
    ) -> Self {
        let expected = expected.into_iter();
        let mut results =
            FxHashMap::with_capacity_and_hasher(expected.size_hint().0, Default::default());
        for key in expected {
            if let Entry::Vacant(entry) = results.entry(key) {
                let hydrated = resolve(entry.key());
                entry.insert(hydrated);
            }
        }
        Self { results }
    }

    pub(crate) fn failed(expected: impl IntoIterator<Item = K>) -> Self {
        Self {
            results: expected
                .into_iter()
                .map(|key| (key, Hydrated::Failed))
                .collect(),
        }
    }

    pub(crate) fn hydrated(&self, key: &K) -> Option<&Hydrated<V>> {
        self.results.get(key)
    }

    pub(crate) fn into_hydrated(self) -> FxHashMap<K, Hydrated<V>> {
        self.results
    }

    #[cfg(test)]
    pub(crate) fn map<V2>(self, mut f: impl FnMut(V) -> V2) -> HydrationBatch<K, V2> {
        self.map_hydrated(|hydrated| hydrated.map(&mut f))
    }

    #[cfg(test)]
    pub(crate) fn map_hydrated<V2>(
        self,
        mut f: impl FnMut(Hydrated<V>) -> Hydrated<V2>,
    ) -> HydrationBatch<K, V2> {
        HydrationBatch {
            results: self
                .results
                .into_iter()
                .map(|(key, hydrated)| (key, f(hydrated)))
                .collect(),
        }
    }
}

impl<K, V> AsRef<[HydrationBatch<K, V>]> for HydrationBatch<K, V> {
    fn as_ref(&self) -> &[Self] {
        slice::from_ref(self)
    }
}

impl<K: Eq + Hash, V> Default for HydrationBatch<K, V> {
    fn default() -> Self {
        Self {
            results: FxHashMap::default(),
        }
    }
}

impl<K: Eq + Hash, V> HedgeBatch<K> for HydrationBatch<K, V> {
    fn is_complete(&self, keys: &[K], not_found: NotFoundPolicy) -> bool {
        keys.iter().all(|key| match self.hydrated(key) {
            Some(Hydrated::Found(_)) => true,
            Some(Hydrated::NotFound) => not_found == NotFoundPolicy::Complete,
            Some(Hydrated::Partial(_) | Hydrated::Failed | Hydrated::Unanswered) | None => false,
        })
    }

    fn has_any_ok(&self) -> bool {
        self.results.values().any(|answer| {
            matches!(
                answer,
                Hydrated::Found(_) | Hydrated::NotFound | Hydrated::Partial(_)
            )
        })
    }

    fn merge(mut self, second: Self) -> (Self, bool) {
        let mut rescued = false;
        for (key, candidate) in second.results {
            let replace = match self.results.get(&key) {
                None => true,
                Some(existing) => candidate.hedge_rank() > existing.hedge_rank(),
            };
            if replace {
                rescued |= matches!(
                    candidate,
                    Hydrated::Found(_) | Hydrated::Partial(_) | Hydrated::NotFound
                );
                self.results.insert(key, candidate);
            }
        }
        (self, rescued)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_expected_key_the_results_leave_out_is_unanswered() {
        let batch: HydrationBatch<u64, u32> =
            HydrationBatch::from_results([1, 2], HashMap::from([(1, Ok::<_, &str>(Some(7)))]));

        assert_eq!(batch.hydrated(&2), Some(&Hydrated::Unanswered));
    }

    #[test]
    fn hedge_completeness_follows_explicit_not_found_policy() {
        let batch: HydrationBatch<u64, u32> =
            HydrationBatch::from_hydrated(FxHashMap::from_iter([
                (1, Hydrated::Found(7)),
                (2, Hydrated::NotFound),
            ]));
        assert!(batch.is_complete(&[1, 2], NotFoundPolicy::Complete));
        assert!(!batch.is_complete(&[1, 2], NotFoundPolicy::Incomplete));
        assert!(batch.is_complete(&[1], NotFoundPolicy::Incomplete));

        let with_partial: HydrationBatch<u64, u32> =
            HydrationBatch::from_hydrated(FxHashMap::from_iter([
                (1, Hydrated::Found(7)),
                (2, Hydrated::Partial(8)),
            ]));
        assert!(!with_partial.is_complete(&[1, 2], NotFoundPolicy::Complete));
    }
}
