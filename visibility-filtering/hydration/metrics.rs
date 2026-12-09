use rustc_hash::FxHashMap;
use std::hash::Hash;
use strum::VariantArray;

use tracing::debug;

use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::sources::Expired;
use crate::hydration::tweet_source::TweetState;
use crate::metrics::families::{
    FALLBACK_CACHE_KEYS, FALLBACK_CACHE_RESIDENT_KEYS, FLOCK_MISSING_KEYS, HYDRATOR_CANDIDATES,
    HYDRATOR_KEYS, HYDRATOR_LATENCY_MS, HYDRATOR_REQUESTS, PURE_CORE_CACHE_BATCHES,
    PURE_CORE_CACHE_KEYS, REQUESTS_BY_COUNTRY, TWEET_STATE_KEYS, VIEWER_COUNTRY_LOOKUPS,
};
use crate::metrics::{Metrics, RequestMetrics};
use crate::params::CountryList;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum HydratorOutcome {
    Success,
    Partial,
    Timeout,
    Error,
}

#[derive(Clone, Copy, strum::IntoStaticStr, strum::VariantArray)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum FallbackCacheResult {
    Fresh,
    Stale,
    NotFound,
    Partial,
    PartialStale,
    Unavailable,
}

#[derive(Clone, Copy, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum PureCoreCacheBatchOutcome {
    AllHit,
    PartialHit,
    AllMiss,
}

#[derive(Clone, Copy, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum PureCoreCacheKeyResult {
    Hit,
    Miss,
}

pub(crate) fn record_pure_core_cache(
    metrics: &RequestMetrics,
    initial_hits: usize,
    initial_misses: usize,
    all_hit: bool,
    total_hits: usize,
    total_misses: usize,
) {
    if initial_hits > 0 || initial_misses > 0 {
        let outcome = if all_hit {
            PureCoreCacheBatchOutcome::AllHit
        } else if initial_hits == 0 {
            PureCoreCacheBatchOutcome::AllMiss
        } else {
            PureCoreCacheBatchOutcome::PartialHit
        };
        metrics.count(&PURE_CORE_CACHE_BATCHES, [outcome.into()], 1);
    }
    if total_hits > 0 {
        metrics.count(
            &PURE_CORE_CACHE_KEYS,
            [PureCoreCacheKeyResult::Hit.into()],
            total_hits as u64,
        );
    }
    if total_misses > 0 {
        metrics.count(
            &PURE_CORE_CACHE_KEYS,
            [PureCoreCacheKeyResult::Miss.into()],
            total_misses as u64,
        );
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    keys: usize,
    candidates: usize,
}

impl Tally {
    fn add(&mut self, candidates: usize) {
        self.keys += 1;
        self.candidates += candidates;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct KeyedResultCounts {
    success: Tally,
    partial: Tally,
    timeout: Tally,
    error: Tally,
}

impl KeyedResultCounts {
    fn tally(self, outcome: HydratorOutcome) -> Tally {
        match outcome {
            HydratorOutcome::Success => self.success,
            HydratorOutcome::Partial => self.partial,
            HydratorOutcome::Timeout => self.timeout,
            HydratorOutcome::Error => self.error,
        }
    }

    fn from_batch<K, V>(
        candidate_count_by_claimed_key: &FxHashMap<K, usize>,
        batches: &impl AsRef<[HydrationBatch<K, V>]>,
    ) -> Self
    where
        K: Eq + Hash,
    {
        let mut counts = Self::default();
        for (key, &candidate_count) in candidate_count_by_claimed_key {
            let hydrated = batches
                .as_ref()
                .iter()
                .find_map(|batch| batch.hydrated(key));
            let tally = match hydrated {
                Some(Hydrated::Found(_) | Hydrated::NotFound) => &mut counts.success,
                Some(Hydrated::Partial(_)) => &mut counts.partial,
                Some(Hydrated::Failed | Hydrated::Unanswered) | None => &mut counts.error,
            };
            tally.add(candidate_count);
        }
        counts
    }

    fn timed_out<K>(candidate_count_by_claimed_key: &FxHashMap<K, usize>) -> Self {
        Self {
            timeout: Tally {
                keys: candidate_count_by_claimed_key.len(),
                candidates: candidate_count_by_claimed_key.values().sum(),
            },
            ..Self::default()
        }
    }

    fn outcome(self) -> HydratorOutcome {
        let answered = self.success.keys + self.partial.keys;
        let failures = self.timeout.keys + self.error.keys;
        match (answered, failures) {
            (_, 0) if self.partial.keys == 0 => HydratorOutcome::Success,
            (0, _) if self.error.keys == 0 => HydratorOutcome::Timeout,
            (0, _) => HydratorOutcome::Error,
            _ => HydratorOutcome::Partial,
        }
    }
}

pub(crate) fn record_keyed_hydrator_request<K, V>(
    metrics: &RequestMetrics,
    backend: &str,
    call: &str,
    candidate_count_by_claimed_key: &FxHashMap<K, usize>,
    answer: Result<&impl AsRef<[HydrationBatch<K, V>]>, &Expired>,
    latency_ms: f64,
) where
    K: Eq + Hash,
{
    let counts = match answer {
        Ok(answer) => KeyedResultCounts::from_batch(candidate_count_by_claimed_key, answer),
        Err(Expired) => KeyedResultCounts::timed_out(candidate_count_by_claimed_key),
    };
    let outcome = counts.outcome();
    if outcome != HydratorOutcome::Success {
        debug!(
            backend,
            call,
            outcome = <&str>::from(outcome),
            success_keys = counts.success.keys,
            partial_keys = counts.partial.keys,
            timeout_keys = counts.timeout.keys,
            error_keys = counts.error.keys,
            "Hydrator fail-open"
        );
    }
    metrics.count(&HYDRATOR_REQUESTS, [backend, call, outcome.into()], 1);
    for &result in HydratorOutcome::VARIANTS {
        let Tally { keys, candidates } = counts.tally(result);
        let values = [backend, call, result.into()];
        metrics.count(&HYDRATOR_KEYS, values, keys as u64);
        metrics.count(&HYDRATOR_CANDIDATES, values, candidates as u64);
    }
    metrics
        .plain()
        .observe(&HYDRATOR_LATENCY_MS, [backend, call], latency_ms);
}

pub(crate) fn record_viewer_country(metrics: &RequestMetrics, result: &'static str) {
    metrics.count(&VIEWER_COUNTRY_LOOKUPS, [result], 1);
}

pub(crate) fn record_tweet_states(
    metrics: &RequestMetrics,
    states: RawHydrationBatch<TweetState>,
) -> RawHydrationBatch<TweetState> {
    let answers = states.into_hydrated();
    let mut keys_by_state = [0; TweetState::VARIANTS.len()];
    let mut failed = 0;
    for answer in answers.values() {
        let state = match answer {
            Hydrated::Found(state) | Hydrated::Partial(state) => *state,
            Hydrated::NotFound => TweetState::NotFound,
            Hydrated::Failed | Hydrated::Unanswered => {
                failed += 1;
                continue;
            }
        };
        #[expect(
            clippy::indexing_slicing,
            reason = "TweetState::VARIANTS sizes the array, so every TweetState indexes it"
        )]
        let slot = &mut keys_by_state[state as usize];
        *slot += 1;
    }
    for (&state, keys) in TweetState::VARIANTS.iter().zip(keys_by_state) {
        metrics.count(&TWEET_STATE_KEYS, [state.into()], keys);
    }
    metrics.count(&TWEET_STATE_KEYS, ["failed"], failed);
    HydrationBatch::from_hydrated(answers)
}

const REQUEST_COUNTRY_EXTRA: [&str; 28] = [
    "ae", "ch", "cl", "co", "ec", "eg", "gh", "hk", "il", "iq", "jp", "ke", "kw", "my", "ng", "om",
    "pe", "pk", "sa", "sg", "tr", "tw", "ua", "us", "ve", "vn", "ye", "za",
];

fn request_country_label(request_country: Option<&str>) -> &'static str {
    let Some(code) = request_country else {
        return "none";
    };
    CountryList::listed_by_default(code)
        .or_else(|| {
            REQUEST_COUNTRY_EXTRA
                .into_iter()
                .find(|&extra| extra == code)
        })
        .unwrap_or("other")
}

pub(crate) fn record_request_country(metrics: &Metrics, request_country: Option<&str>) {
    metrics.count(
        &REQUESTS_BY_COUNTRY,
        [request_country_label(request_country)],
        1,
    );
}

pub(crate) fn record_flock_missing_keys(
    metrics: &RequestMetrics,
    backend: &str,
    call: &str,
    keys: usize,
) {
    metrics.count(&FLOCK_MISSING_KEYS, [backend, call], keys as u64);
}

#[derive(Default)]
pub(crate) struct FallbackCacheCounts {
    keys: [usize; FallbackCacheResult::VARIANTS.len()],
    resident: usize,
    absent: usize,
}

impl FallbackCacheCounts {
    pub(crate) fn add(&mut self, result: FallbackCacheResult, resident: Option<bool>) {
        #[expect(
            clippy::indexing_slicing,
            reason = "FallbackCacheResult::VARIANTS sizes the array, so every result indexes it"
        )]
        let slot = &mut self.keys[result as usize];
        *slot += 1;
        match resident {
            Some(true) => self.resident += 1,
            Some(false) => self.absent += 1,
            None => {}
        }
    }

    pub(crate) fn record(&self, metrics: &Metrics, cache: &'static str, column: &'static str) {
        for (&result, &count) in FallbackCacheResult::VARIANTS.iter().zip(&self.keys) {
            metrics.count(
                &FALLBACK_CACHE_KEYS,
                [cache, column, result.into()],
                count as u64,
            );
        }
        for (result, count) in [("resident", self.resident), ("absent", self.absent)] {
            metrics.count(
                &FALLBACK_CACHE_RESIDENT_KEYS,
                [cache, column, result],
                count as u64,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydration::sources::{Reply, Source};
    use crate::hydration::store::Store;
    use crate::models::{RawCandidate, RequestFacts, RetweetMerge, TweetFeatures, TweetId};
    use crate::rules::RuleEngine;
    use crate::rules::SafetyLevel;
    use std::collections::HashMap;

    #[test]
    fn a_request_country_reads_its_listed_code_other_or_none() {
        for (country, label) in [
            (Some("de"), "de"),
            (Some("us"), "us"),
            (Some("zz"), "other"),
            (None, "none"),
        ] {
            assert_eq!(request_country_label(country), label, "{country:?}");
        }
        for extra in REQUEST_COUNTRY_EXTRA {
            assert_eq!(
                CountryList::listed_by_default(extra),
                None,
                "{extra} is listed"
            );
        }
    }

    #[test]
    fn keyed_hydrator_requests_emit_outcome_key_candidate_and_latency_metrics() {
        use crate::metrics::families::Family;
        use crate::metrics::{Endpoint, RequestLevel};

        let batch = |entries: &[(u64, Hydrated<u8>)]| -> HydrationBatch<u64, u8> {
            HydrationBatch::from_hydrated(entries.iter().cloned().collect())
        };
        struct Case<'a> {
            name: &'a str,
            claimed: Vec<(u64, usize)>,
            answer: Result<HydrationBatch<u64, u8>, Expired>,
            outcome: &'a str,
            keys: &'a [(&'a str, f64)],
            candidates: &'a [(&'a str, f64)],
        }
        let cases = [
            Case {
                name: "found and not found are success",
                claimed: vec![(1, 1), (2, 2)],
                answer: Ok(batch(&[(1, Hydrated::Found(7)), (2, Hydrated::NotFound)])),
                outcome: "success",
                keys: &[("success", 2.0)],
                candidates: &[("success", 3.0)],
            },
            Case {
                name: "found and partial are partial",
                claimed: vec![(10, 1), (20, 2)],
                answer: Ok(batch(&[
                    (10, Hydrated::Found(1)),
                    (20, Hydrated::Partial(2)),
                ])),
                outcome: "partial",
                keys: &[("partial", 1.0), ("success", 1.0)],
                candidates: &[("partial", 2.0), ("success", 1.0)],
            },
            Case {
                name: "failed and partial are partial",
                claimed: vec![(10, 1), (20, 2)],
                answer: Ok(batch(&[(10, Hydrated::Failed), (20, Hydrated::Partial(2))])),
                outcome: "partial",
                keys: &[("error", 1.0), ("partial", 1.0)],
                candidates: &[("error", 1.0), ("partial", 2.0)],
            },
            Case {
                name: "not found counts as success and missing or unanswered as error",
                claimed: vec![(1, 1), (2, 2), (3, 3), (4, 4)],
                answer: Ok(HydrationBatch::from_results(
                    [1, 2, 3, 4],
                    HashMap::from([(1, Ok(Some(7))), (2, Ok(None)), (3, Err("boom"))]),
                )),
                outcome: "partial",
                keys: &[("error", 2.0), ("success", 2.0)],
                candidates: &[("error", 7.0), ("success", 3.0)],
            },
            Case {
                name: "failed one-key call is error",
                claimed: vec![(50, 1)],
                answer: Ok(HydrationBatch::from_results(
                    [50],
                    HashMap::from([(50, Err::<Option<u8>, _>("gizmoduck unavailable"))]),
                )),
                outcome: "error",
                keys: &[("error", 1.0)],
                candidates: &[("error", 1.0)],
            },
            Case {
                name: "timeout with zero-candidate claimed key",
                claimed: vec![(40, 0), (41, 3)],
                answer: Err(Expired),
                outcome: "timeout",
                keys: &[("timeout", 2.0)],
                candidates: &[("timeout", 3.0)],
            },
        ];

        for Case {
            name,
            claimed,
            answer,
            outcome,
            keys,
            candidates,
        } in cases
        {
            let (metrics, recording) = Metrics::recording();
            let request = metrics.request(
                Endpoint::FilterTweets,
                RequestLevel::Named(SafetyLevel::TimelineHome),
            );
            let claimed = FxHashMap::from_iter(claimed);
            record_keyed_hydrator_request(
                &request,
                "gizmoduck",
                "authors",
                &claimed,
                answer.as_ref(),
                12.5,
            );

            let taken = |family: &Family, label: &str| {
                let mut rows: Vec<(String, f64)> = recording
                    .take(family)
                    .into_iter()
                    .map(|sample| {
                        (
                            sample.label(label).unwrap_or_default().to_owned(),
                            sample.value,
                        )
                    })
                    .collect();
                rows.sort_by(|a, b| a.0.cmp(&b.0));
                rows
            };
            let pairs = |rows: &[(&str, f64)]| -> Vec<(String, f64)> {
                rows.iter().map(|&(k, v)| (k.to_owned(), v)).collect()
            };

            assert_eq!(
                taken(&HYDRATOR_REQUESTS.family, "outcome"),
                pairs(&[(outcome, 1.0)]),
                "{name}"
            );
            assert_eq!(
                taken(&HYDRATOR_KEYS.family, "result"),
                pairs(keys),
                "{name}"
            );
            assert_eq!(
                taken(&HYDRATOR_CANDIDATES.family, "result"),
                pairs(candidates),
                "{name}"
            );
            let latencies: Vec<f64> = recording
                .take(&HYDRATOR_LATENCY_MS.family)
                .into_iter()
                .map(|sample| sample.value)
                .collect();
            assert_eq!(latencies, [12.5], "{name}");
        }
    }

    #[test]
    fn a_tweet_keyed_call_counts_its_keys_before_pure_core_resolves_authors() {
        let engine = RuleEngine::for_tests();
        let plan = engine.plan(SafetyLevel::TimelineHomeHydration);
        let raw = [RawCandidate {
            tweet_id: TweetId(1),
            request_author_id: None,
        }];
        let mut store = Store::new(
            plan,
            RequestFacts::logged_in(50),
            &raw,
            RetweetMerge::Unmerged,
        );
        let group = |source| {
            plan.groups()
                .find(|group| group.fetcher.source == source)
                .unwrap()
        };
        let tweets = store.offer(group(Source::TesTweetForVisibility)).unwrap();
        let circle = TweetFeatures {
            trusted_friends_list_id: Some(7),
            ..Default::default()
        };
        let landed =
            HydrationBatch::from_results([1], HashMap::from([(1, Ok::<_, ()>(Some(circle)))]));
        store.land(&tweets, Reply::TesTweetForVisibility(landed));

        let call = store.offer(group(Source::TrustedFriends)).unwrap();
        let failed: HydrationBatch<u64, bool> =
            HydrationBatch::from_results(call.keys.clone(), HashMap::<_, Result<_, ()>>::new());
        let counts = KeyedResultCounts::from_batch(&call.candidate_count_by_claimed_key, &failed);
        assert_eq!((counts.error.keys, counts.error.candidates), (1, 1));
        assert_eq!(counts.outcome(), HydratorOutcome::Error);
    }
}
