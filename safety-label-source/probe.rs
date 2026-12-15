use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use enum_map::EnumMap;
use rustc_hash::FxHashMap;
use xai_visibility_filtering_proto as vf_pb;

use crate::encoded::EncodedLabelMap;
use crate::metrics::LabelMetrics;
use crate::remote::LookupError;
use crate::source::{label_is_live, tweet_timestamp_ms};

const SHARDS: usize = 64;
const SHARD_SHIFT: u32 = 64 - SHARDS.trailing_zeros();
const NEW_TWEET_MAX_AGE_MS: u64 = 5 * 60 * 1000;
const STALE_LE_2S: Duration = Duration::from_secs(2);
const STALE_LE_5S: Duration = Duration::from_secs(5);
const STALE_LE_10S: Duration = Duration::from_secs(10);
const STALE_LE_30S: Duration = Duration::from_secs(30);

const _: () = {
    assert!(SHARDS.is_power_of_two());
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, enum_map::Enum, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum TweetAge {
    New,
    Old,
}

impl TweetAge {
    pub(crate) fn of(tweet_id: u64, now_ms: i64) -> Self {
        let Ok(now_ms) = u64::try_from(now_ms) else {
            return Self::New;
        };
        if now_ms.saturating_sub(tweet_timestamp_ms(tweet_id)) < NEW_TWEET_MAX_AGE_MS {
            Self::New
        } else {
            Self::Old
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, enum_map::Enum, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum StaleAgeBucket {
    #[strum(serialize = "le_2s")]
    Le2s,
    #[strum(serialize = "le_5s")]
    Le5s,
    #[strum(serialize = "le_10s")]
    Le10s,
    #[strum(serialize = "le_30s")]
    Le30s,
    #[strum(serialize = "gt_30s")]
    Gt30s,
}

impl StaleAgeBucket {
    pub(crate) fn of(expired_for: Duration) -> Self {
        if expired_for <= STALE_LE_2S {
            Self::Le2s
        } else if expired_for <= STALE_LE_5S {
            Self::Le5s
        } else if expired_for <= STALE_LE_10S {
            Self::Le10s
        } else if expired_for <= STALE_LE_30S {
            Self::Le30s
        } else {
            Self::Gt30s
        }
    }
}

#[derive(Default)]
pub(crate) struct RefetchCounts {
    pub(crate) unchanged: usize,
    pub(crate) changed: usize,
}

pub(crate) type StaleAgeCounts = EnumMap<TweetAge, EnumMap<StaleAgeBucket, usize>>;
pub(crate) type StaleRefetchCounts = EnumMap<TweetAge, RefetchCounts>;

fn shard_index(tweet_id: u64) -> usize {
    let mixed = tweet_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> SHARD_SHIFT;
    usize::try_from(mixed).unwrap_or(0)
}

pub(crate) struct DedupProbe {
    shards: [Mutex<FxHashMap<u64, u32>>; SHARDS],
}

impl DedupProbe {
    pub(crate) fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(FxHashMap::default())),
        }
    }

    pub(crate) fn begin<'a>(&'a self, ids: &'a [u64], metrics: &LabelMetrics) -> InFlightGuard<'a> {
        let mut led = 0usize;
        let mut joined = 0usize;
        for &id in ids {
            if let Some(shard) = self.shards.get(shard_index(id)) {
                let mut map = shard.lock().unwrap_or_else(PoisonError::into_inner);
                let count = map.entry(id).or_insert(0);
                if *count == 0 {
                    led += 1;
                } else {
                    joined += 1;
                }
                *count = count.saturating_add(1);
            }
        }
        metrics.coalesce_keys(led, joined);
        InFlightGuard { probe: self, ids }
    }

    pub(crate) fn record_refetch(
        stale: &[(u64, Arc<vf_pb::SafetyLabelMap>)],
        results: &FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>,
        now_ms: i64,
        metrics: &LabelMetrics,
    ) {
        let mut counts = StaleRefetchCounts::default();
        for (id, stale_map) in stale {
            let Some(Ok(fresh_map)) = results.get(id) else {
                continue;
            };
            let entry = &mut counts[TweetAge::of(*id, now_ms)];
            if Arc::ptr_eq(stale_map, fresh_map) || live_labels_equal(stale_map, fresh_map, now_ms)
            {
                entry.unchanged += 1;
            } else {
                entry.changed += 1;
            }
        }
        metrics.stale_refetch_keys(&counts);
    }

    pub(crate) fn observe_encoded_refetch(
        counts: &mut StaleRefetchCounts,
        id: u64,
        stale: Option<&EncodedLabelMap>,
        fresh: &vf_pb::SafetyLabelMap,
        fresh_is_empty: bool,
        now_ms: i64,
    ) {
        let unchanged = match stale {
            None => fresh_is_empty,
            Some(stale_encoded) => live_labels_equal(&stale_encoded.decode_proto(), fresh, now_ms),
        };
        let entry = &mut counts[TweetAge::of(id, now_ms)];
        if unchanged {
            entry.unchanged += 1;
        } else {
            entry.changed += 1;
        }
    }
}

pub(crate) struct InFlightGuard<'a> {
    probe: &'a DedupProbe,
    ids: &'a [u64],
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        for &id in self.ids {
            if let Some(shard) = self.probe.shards.get(shard_index(id)) {
                let mut map = shard.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(count) = map.get_mut(&id) {
                    if *count <= 1 {
                        map.remove(&id);
                    } else {
                        *count -= 1;
                    }
                }
            }
        }
    }
}

fn has_expired_label(map: &vf_pb::SafetyLabelMap, now_ms: i64) -> bool {
    map.labels
        .values()
        .any(|label| !label_is_live(label.expires_at_msec, now_ms))
}

fn live_labels_equal(a: &vf_pb::SafetyLabelMap, b: &vf_pb::SafetyLabelMap, now_ms: i64) -> bool {
    if !has_expired_label(a, now_ms) && !has_expired_label(b, now_ms) {
        return a == b;
    }
    let live_a = a
        .labels
        .values()
        .filter(|l| label_is_live(l.expires_at_msec, now_ms))
        .count();
    let live_b = b
        .labels
        .values()
        .filter(|l| label_is_live(l.expires_at_msec, now_ms))
        .count();
    if live_a != live_b {
        return false;
    }
    a.labels
        .iter()
        .filter(|(_, l)| label_is_live(l.expires_at_msec, now_ms))
        .all(|(k, l)| b.labels.get(k) == Some(l))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::testing::RecordedStats;

    fn tweet_id_at(unix_ms: u64) -> u64 {
        unix_ms.saturating_sub(tweet_timestamp_ms(0)) << 22
    }

    fn label_map(entries: &[(i32, Option<f64>, Option<i64>)]) -> Arc<vf_pb::SafetyLabelMap> {
        Arc::new(vf_pb::SafetyLabelMap {
            labels: entries
                .iter()
                .map(|&(id, score, expires_at_msec)| {
                    (
                        id,
                        vf_pb::SafetyLabel {
                            score,
                            expires_at_msec,
                            ..vf_pb::SafetyLabel::default()
                        },
                    )
                })
                .collect::<HashMap<_, _>>(),
        })
    }

    #[test]
    fn inflight_guard_tracks_overlap_and_clears_on_drop() {
        let stats = Arc::new(RecordedStats::default());
        let metrics = LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _));
        let probe = DedupProbe::new();

        let first = probe.begin(&[10, 20], &metrics);
        let second = probe.begin(&[20, 30], &metrics);
        drop(first);
        let third = probe.begin(&[10, 20], &metrics);
        drop(second);
        drop(third);
        let fourth = probe.begin(&[20, 30], &metrics);
        drop(fourth);

        let role = |r| stats.count("vf_label_source_coalesce_keys", &[("role", r)]);
        assert_eq!((role("led"), role("joined")), (6, 2));
        assert!(probe.shards.iter().all(|s| s.lock().unwrap().is_empty()));
    }

    #[test]
    fn stale_age_buckets_and_tweet_age_classify_boundaries() {
        for (dur, expected, tag) in [
            (Duration::ZERO, StaleAgeBucket::Le2s, "le_2s"),
            (Duration::from_secs(2), StaleAgeBucket::Le2s, "le_2s"),
            (Duration::from_millis(2_001), StaleAgeBucket::Le5s, "le_5s"),
            (Duration::from_secs(5), StaleAgeBucket::Le5s, "le_5s"),
            (
                Duration::from_millis(5_001),
                StaleAgeBucket::Le10s,
                "le_10s",
            ),
            (Duration::from_secs(10), StaleAgeBucket::Le10s, "le_10s"),
            (
                Duration::from_millis(10_001),
                StaleAgeBucket::Le30s,
                "le_30s",
            ),
            (Duration::from_secs(30), StaleAgeBucket::Le30s, "le_30s"),
            (
                Duration::from_millis(30_001),
                StaleAgeBucket::Gt30s,
                "gt_30s",
            ),
        ] {
            let bucket = StaleAgeBucket::of(dur);
            assert_eq!(bucket, expected);
            assert_eq!(<&str>::from(bucket), tag);
        }

        let now_ms = tweet_timestamp_ms(0) + 10_000_000;
        let now_i64 = i64::try_from(now_ms).unwrap();
        assert_eq!(
            TweetAge::of(tweet_id_at(now_ms - 60_000), now_i64),
            TweetAge::New
        );
        assert_eq!(
            TweetAge::of(tweet_id_at(now_ms + 60_000), now_i64),
            TweetAge::New
        );
        assert_eq!(
            TweetAge::of(tweet_id_at(now_ms - NEW_TWEET_MAX_AGE_MS), now_i64),
            TweetAge::Old
        );
    }

    #[test]
    fn live_labels_equal_ignores_expired_labels_and_detects_live_changes() {
        let now_ms = 10_000;
        let same_a = label_map(&[(1, Some(0.5), None), (2, Some(0.9), Some(now_ms))]);
        let same_b = label_map(&[(1, Some(0.5), None)]);
        assert!(live_labels_equal(&same_a, &same_b, now_ms));

        let changed = label_map(&[(1, Some(0.8), None)]);
        assert!(!live_labels_equal(&same_b, &changed, now_ms));

        let added = label_map(&[(1, Some(0.5), None), (3, None, Some(now_ms + 1))]);
        assert!(!live_labels_equal(&same_b, &added, now_ms));
    }
}
