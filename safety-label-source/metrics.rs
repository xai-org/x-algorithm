use std::sync::Arc;

use enum_map::EnumMap;
use xai_stats_receiver::StatsReceiverExt;

use super::consistency::{ConsistencyClass, L1AgeBucket};
use super::probe::{StaleAgeCounts, StaleRefetchCounts};
use super::remote::{FailureKind, FallbackReason, LabelSource};

const SOURCE_REQUESTS: &str = "vf_label_source_requests";
const SOURCE_LATENCY_MS: &str = "vf_label_source_latency_ms";
const CACHE_KEYS: &str = "vf_label_source_cache_keys";
const MANHATTAN_KEYS: &str = "vf_label_source_manhattan_keys";
const CACHE_FALLBACK_KEYS: &str = "vf_label_source_cache_fallback_keys";
const CACHE_WARM_KEYS: &str = "vf_label_source_cache_warm_keys";
const EXPIRED_LABELS: &str = "vf_label_source_expired_labels";
const CACHE_FILL_KEYS: &str = "vf_label_source_cache_fill_keys";
const CACHE_REFRESH_KEYS: &str = "vf_label_source_cache_refresh_keys";
const SHADOW_KEYS: &str = "vf_label_source_shadow_keys";
const SHADOW_MANHATTAN_KEYS: &str = "vf_label_source_shadow_manhattan_keys";
const SHADOW_MANHATTAN_CHECK_KEYS: &str = "vf_label_source_shadow_manhattan_check_keys";
const OUTAGE_KEYS: &str = "vf_label_source_outage_keys";
const COALESCE_KEYS: &str = "vf_label_source_coalesce_keys";
const STALE_AGE_KEYS: &str = "vf_label_source_stale_age_keys";
const STALE_REFETCH_KEYS: &str = "vf_label_source_stale_refetch_keys";
const L1_INVALIDATIONS: &str = "vf_label_source_l1_invalidations";
const CONSISTENCY_CHECK_KEYS: &str = "vf_label_source_consistency_check_keys";
const CONSISTENCY_CHECK_DROPPED_KEYS: &str = "vf_label_source_consistency_check_dropped_keys";
const CONSISTENCY_LAG_MS: &str = "vf_label_source_consistency_lag_ms";
const DELETES: &str = "vf_label_store_deletes";

#[derive(Clone, Copy, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum CacheTier {
    Local,
    Twemcache,
    Dragonfly,
    DragonflyShadow,
}

#[derive(Default)]
pub(crate) struct CacheKeyCounts {
    pub(crate) hit: usize,
    pub(crate) not_found: usize,
    pub(crate) miss: usize,
    pub(crate) expired: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum RefreshResult {
    Unchanged,
        Rewritten,
        Changed,
        Added,
        Removed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum MhCheckClass {
        AllEqual,
        TwemcacheDiffers,
        DragonflyDiffers,
        AllDiffer,
        ManhattanDiffers,
    ManhattanFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum MhCheckSample {
    Mismatch,
    Match,
}

#[derive(Clone, Default)]
pub(crate) struct LabelMetrics {
    sink: Option<Arc<dyn StatsReceiverExt>>,
}

impl LabelMetrics {
    pub(crate) fn new(sink: Option<Arc<dyn StatsReceiverExt>>) -> Self {
        Self { sink }
    }

    fn incr(&self, metric: &str, labels: &[(&str, &str)], count: usize) {
        if let Some(sink) = &self.sink
            && count > 0
        {
            sink.incr(metric, labels, count as u64);
        }
    }

    fn incr_result(&self, metric: &str, result: &str, count: usize) {
        self.incr(metric, &[("result", result)], count);
    }

    pub(crate) fn source_request(&self, source: LabelSource, ok: bool, elapsed_ms: f64) {
        let source = ("source", source.into());
        let outcome = if ok { "success" } else { "failure" };
        self.incr(SOURCE_REQUESTS, &[source, ("outcome", outcome)], 1);
        if let Some(sink) = &self.sink {
            sink.observe_vm(SOURCE_LATENCY_MS, &[source], elapsed_ms);
        }
    }

    pub(crate) fn cache_keys(&self, tier: CacheTier, counts: &CacheKeyCounts) {
        let tier = ("tier", tier.into());
        for (result, count) in [
            ("hit", counts.hit),
            ("not_found", counts.not_found),
            ("miss", counts.miss),
            ("expired", counts.expired),
        ] {
            self.incr(CACHE_KEYS, &[tier, ("result", result)], count);
        }
    }

    pub(crate) fn manhattan_keys(&self, succeeded: usize, failed: usize) {
        self.incr_result(MANHATTAN_KEYS, "success", succeeded);
        self.incr_result(MANHATTAN_KEYS, "failed", failed);
    }

    pub(crate) fn cache_fallback_keys(
        &self,
        source: LabelSource,
        counts: EnumMap<FallbackReason, usize>,
    ) {
        let source = ("source", source.into());
        for (reason, count) in counts {
            self.incr(
                CACHE_FALLBACK_KEYS,
                &[source, ("reason", reason.into())],
                count,
            );
        }
    }

    pub(crate) fn warm_enqueued(&self, count: usize, enqueued: bool) {
        self.incr_result(CACHE_WARM_KEYS, "eligible_miss", count);
        let result = if enqueued {
            "enqueued"
        } else {
            "dropped_channel_full"
        };
        self.incr_result(CACHE_WARM_KEYS, result, count);
    }

    pub(crate) fn warm_deduped(&self, count: usize) {
        self.incr_result(CACHE_WARM_KEYS, "deduped", count);
    }

    pub(crate) fn warm_fetched(&self, issued: usize, failed: usize) {
        self.incr_result(CACHE_WARM_KEYS, "fetch_issued", issued);
        self.incr_result(CACHE_WARM_KEYS, "fetch_failed", failed);
    }

    pub(crate) fn fill_queued(&self, enqueued: usize, deduped: usize, dropped: usize) {
        self.incr_result(CACHE_FILL_KEYS, "enqueued", enqueued);
        self.incr_result(CACHE_FILL_KEYS, "deduped", deduped);
        self.incr_result(CACHE_FILL_KEYS, "dropped_queue_full", dropped);
    }

    pub(crate) fn fill_completed(&self, written: usize, old_reads: usize, failed: usize) {
        self.incr_result(CACHE_FILL_KEYS, "written", written);
        self.incr_result(CACHE_FILL_KEYS, "dropped_old_read", old_reads);
        self.incr_result(CACHE_FILL_KEYS, "failed", failed);
    }

    pub(crate) fn cache_refresh_keys(
        &self,
        step: u8,
        status: &'static str,
        result: RefreshResult,
        count: usize,
    ) {
        let step = match step {
            0 => "0",
            1 => "1",
            _ => "2_plus",
        };
        self.incr(
            CACHE_REFRESH_KEYS,
            &[
                ("step", step),
                ("status", status),
                ("result", result.into()),
            ],
            count,
        );
    }

    pub(crate) fn shadow_compared(
        &self,
        matched: usize,
        mismatched: usize,
        failed: usize,
        would_read: usize,
    ) {
        self.incr_result(SHADOW_KEYS, "match", matched);
        self.incr_result(SHADOW_KEYS, "mismatch", mismatched);
        self.incr_result(SHADOW_KEYS, "failed", failed);
        self.incr(SHADOW_MANHATTAN_KEYS, &[], would_read + failed);
    }

    pub(crate) fn shadow_shed(&self, count: usize) {
        self.incr_result(SHADOW_KEYS, "shed", count);
        self.incr(SHADOW_MANHATTAN_KEYS, &[], count);
    }

    pub(crate) fn shadow_mh_check_keys(
        &self,
        class: MhCheckClass,
        sample: MhCheckSample,
        filtered: bool,
        count: usize,
    ) {
        let view = if filtered { "filtered" } else { "raw" };
        self.incr(
            SHADOW_MANHATTAN_CHECK_KEYS,
            &[
                ("class", class.into()),
                ("sample", sample.into()),
                ("view", view),
            ],
            count,
        );
    }

    pub(crate) fn first_deletes(&self, deleted: usize, failed: usize, dropped_repeats: usize) {
        self.incr(
            DELETES,
            &[("attempt", "first"), ("result", "deleted")],
            deleted,
        );
        self.incr(
            DELETES,
            &[("attempt", "first"), ("result", "failed")],
            failed,
        );
        self.incr(
            DELETES,
            &[("attempt", "repeat"), ("result", "dropped_queue_full")],
            dropped_repeats,
        );
    }

    pub(crate) fn repeat_delete(&self, deleted: bool) {
        let result = if deleted { "deleted" } else { "failed" };
        self.incr(DELETES, &[("attempt", "repeat"), ("result", result)], 1);
    }

    pub(crate) fn retry_delete(&self, deleted: bool) {
        let result = if deleted { "deleted" } else { "failed" };
        self.incr(DELETES, &[("attempt", "retry"), ("result", result)], 1);
    }

    pub(crate) fn retry_dropped(&self, count: usize) {
        self.incr(
            DELETES,
            &[("attempt", "retry"), ("result", "dropped_queue_full")],
            count,
        );
    }

    pub(crate) fn outage_manhattan(&self, kind: FailureKind, count: usize) {
        self.incr(
            OUTAGE_KEYS,
            &[("result", "manhattan"), ("kind", kind.into())],
            count,
        );
    }

    pub(crate) fn outage_resolved(&self, kind: FailureKind, stale: usize, failed: usize) {
        let kind = ("kind", kind.into());
        self.incr(OUTAGE_KEYS, &[("result", "stale"), kind], stale);
        self.incr(OUTAGE_KEYS, &[("result", "failed"), kind], failed);
    }

    pub(crate) fn expired_labels(&self, count: usize) {
        self.incr(EXPIRED_LABELS, &[], count);
    }

    pub(crate) fn coalesce_keys(&self, led: usize, joined: usize) {
        self.incr(COALESCE_KEYS, &[("role", "led")], led);
        self.incr(COALESCE_KEYS, &[("role", "joined")], joined);
    }

    pub(crate) fn stale_age_keys(&self, counts: &StaleAgeCounts) {
        for (tweet_age, buckets) in counts {
            let tweet_age = ("tweet_age", tweet_age.into());
            for (bucket, &count) in buckets {
                self.incr(
                    STALE_AGE_KEYS,
                    &[("bucket", bucket.into()), tweet_age],
                    count,
                );
            }
        }
    }

    pub(crate) fn stale_refetch_keys(&self, counts: &StaleRefetchCounts) {
        for (tweet_age, count) in counts {
            let tweet_age = ("tweet_age", tweet_age.into());
            self.incr(
                STALE_REFETCH_KEYS,
                &[("result", "unchanged"), tweet_age],
                count.unchanged,
            );
            self.incr(
                STALE_REFETCH_KEYS,
                &[("result", "changed"), tweet_age],
                count.changed,
            );
        }
    }

    pub(crate) fn l1_invalidations(&self, received: usize, evicted: usize) {
        self.incr_result(L1_INVALIDATIONS, "received", received);
        self.incr_result(L1_INVALIDATIONS, "evicted", evicted);
    }

    pub(crate) fn consistency_check_key(&self, class: ConsistencyClass, age_bucket: L1AgeBucket) {
        self.incr(
            CONSISTENCY_CHECK_KEYS,
            &[("class", class.into()), ("l1_age", age_bucket.into())],
            1,
        );
    }

    pub(crate) fn consistency_check_dropped(&self, reason: &'static str) {
        self.incr(CONSISTENCY_CHECK_DROPPED_KEYS, &[("reason", reason)], 1);
    }

    pub(crate) fn consistency_lag_ms(&self, tier: &'static str, lag_ms: f64) {
        if let Some(sink) = &self.sink {
            sink.observe_vm(CONSISTENCY_LAG_MS, &[("tier", tier)], lag_ms);
        }
    }
}
