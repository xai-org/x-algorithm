use std::sync::Arc;

use enum_map::EnumMap;
use xai_stats_receiver::StatsReceiverExt;

use super::consistency::{ConsistencyClass, L1AgeBucket};
use super::remote::{FailureKind, FallbackReason, LabelSource};

const SOURCE_REQUESTS: &str = "vf_label_source_requests";
const SOURCE_LATENCY_MS: &str = "vf_label_source_latency_ms";
const CACHE_KEYS: &str = "vf_label_source_cache_keys";
const MANHATTAN_KEYS: &str = "vf_label_source_manhattan_keys";
const CACHE_FALLBACK_KEYS: &str = "vf_label_source_cache_fallback_keys";
const CACHE_WARM_KEYS: &str = "vf_label_source_cache_warm_keys";
const EXPIRED_LABELS: &str = "vf_label_source_expired_labels";
const OUTAGE_KEYS: &str = "vf_label_source_outage_keys";
const L1_INVALIDATIONS: &str = "vf_label_source_l1_invalidations";
const CONSISTENCY_CHECK_KEYS: &str = "vf_label_source_consistency_check_keys";
const CONSISTENCY_CHECK_DROPPED_KEYS: &str = "vf_label_source_consistency_check_dropped_keys";
const CONSISTENCY_LAG_MS: &str = "vf_label_source_consistency_lag_ms";

#[derive(Clone, Copy, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum CacheTier {
    Local,
    Twemcache,
}

#[derive(Default)]
pub(crate) struct CacheKeyCounts {
    pub(crate) hit: usize,
    pub(crate) not_found: usize,
    pub(crate) miss: usize,
    pub(crate) expired: usize,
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
