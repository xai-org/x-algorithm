use std::sync::Arc;
use std::time::Duration;

use enum_map::EnumMap;
use tokio::time::Instant;
use xai_stats_receiver::StatsReceiverExt;
use xai_visibility_common::deadline::{DeadlineOutcome, RequestOutcome};
use xai_visibility_common::metrics::{self as common_metrics, Counter, Gauge, Histogram};
#[cfg(test)]
use xai_visibility_common::metrics::{Family, Kind};
#[cfg(test)]
use xai_visibility_common::testing::Recording;

use crate::consistency::{ConsistencyClass, CooldownTrigger, L1AgeBucket};
use crate::remote::{FailureKind, FallbackReason, LabelSource};

const LOOKUP_TWEETS: Counter<1> = Counter::new("vf_label_store_lookup_tweets", &["result"]);
const LOOKUP_FAILURES: Counter<1> = Counter::new("vf_label_store_lookup_failures", &["kind"]);
const REQUESTS: Counter<1> = Counter::new("vf_label_store_requests", &["outcome"]);
const REQUEST_LATENCY_MS: Histogram<0> = Histogram::new("vf_label_store_request_latency_ms", &[]);
const REQUESTS_BY_CALLER: Counter<2> = Counter::new(
    "vf_label_store_requests_by_caller",
    &["caller_identity", "outcome"],
);
const REQUEST_LATENCY_BY_CALLER_MS: Histogram<1> = Histogram::new(
    "vf_label_store_request_latency_by_caller_ms",
    &["caller_identity"],
);
const REQUESTS_BY_DEADLINE: Counter<1> =
    Counter::new("vf_label_store_requests_by_deadline", &["outcome"]);
const REQUEST_ENTRIES: Histogram<0> = Histogram::new("vf_label_store_request_entries", &[]);
const DUPLICATE_IDS_BY_CALLER: Counter<1> = Counter::new(
    "vf_label_store_duplicate_ids_by_caller",
    &["caller_identity"],
);
const PRESENCE_REQUESTS: Counter<1> =
    Counter::new("vf_label_store_presence_requests", &["outcome"]);
const PRESENCE_REQUEST_LATENCY_MS: Histogram<0> =
    Histogram::new("vf_label_store_presence_request_latency_ms", &[]);
const PRESENCE_REQUESTS_BY_CALLER: Counter<2> = Counter::new(
    "vf_label_store_presence_requests_by_caller",
    &["caller_identity", "outcome"],
);
const PRESENCE_REQUEST_LATENCY_BY_CALLER_MS: Histogram<1> = Histogram::new(
    "vf_label_store_presence_request_latency_by_caller_ms",
    &["caller_identity"],
);
const PRESENCE_REQUESTS_BY_DEADLINE: Counter<1> =
    Counter::new("vf_label_store_presence_requests_by_deadline", &["outcome"]);
const PRESENCE_REQUEST_ENTRIES: Histogram<0> =
    Histogram::new("vf_label_store_presence_request_entries", &[]);
const PRESENCE_DUPLICATE_IDS_BY_CALLER: Counter<1> = Counter::new(
    "vf_label_store_presence_duplicate_ids_by_caller",
    &["caller_identity"],
);
const L1_CACHE_ENTRIES: Gauge<0> = Gauge::new("vf_label_store_l1_cache_entries", &[]);
const L1_CACHE_SHARD_ENTRIES: Gauge<1> =
    Gauge::new("vf_label_store_l1_cache_shard_entries", &["stat"]);
const L1_CONSISTENCY_COOLDOWN_ACTIVATIONS: Counter<1> = Counter::new(
    "vf_label_store_l1_consistency_cooldown_activations",
    &["trigger"],
);
const L1_CONSISTENCY_COOLDOWN_ACTIVE: Gauge<0> =
    Gauge::new("vf_label_store_l1_consistency_cooldown_active", &[]);
const L1_INVALIDATION_HEALTHY: Gauge<0> = Gauge::new("vf_label_store_l1_invalidation_healthy", &[]);
const L1_INVALIDATION_SKIPS: Counter<1> =
    Counter::new("vf_label_store_l1_invalidation_skips", &["reason"]);

const SOURCE_REQUESTS: Counter<2> =
    Counter::new("vf_label_source_requests", &["source", "outcome"]);
const SOURCE_LATENCY_MS: Histogram<1> = Histogram::new("vf_label_source_latency_ms", &["source"]);
const CACHE_KEYS: Counter<2> = Counter::new("vf_label_source_cache_keys", &["tier", "result"]);
const MANHATTAN_KEYS: Counter<1> = Counter::new("vf_label_source_manhattan_keys", &["result"]);
const CACHE_FALLBACK_KEYS: Counter<2> =
    Counter::new("vf_label_source_cache_fallback_keys", &["source", "reason"]);
const CACHE_WARM_KEYS: Counter<1> = Counter::new("vf_label_source_cache_warm_keys", &["result"]);
const EXPIRED_LABELS: Counter<0> = Counter::new("vf_label_source_expired_labels", &[]);
const OUTAGE_KEYS: Counter<2> = Counter::new("vf_label_source_outage_keys", &["result", "kind"]);
const L1_INVALIDATIONS: Counter<1> = Counter::new("vf_label_source_l1_invalidations", &["result"]);
const CONSISTENCY_CHECK_KEYS: Counter<2> = Counter::new(
    "vf_label_source_consistency_check_keys",
    &["class", "l1_age"],
);
const CONSISTENCY_CHECK_DROPPED_KEYS: Counter<1> = Counter::new(
    "vf_label_source_consistency_check_dropped_keys",
    &["reason"],
);
const CONSISTENCY_LAG_MS: Histogram<1> =
    Histogram::new("vf_label_source_consistency_lag_ms", &["tier"]);

#[cfg(test)]
pub(crate) const FAMILIES: &[Family] = &[
    CACHE_FALLBACK_KEYS.family,
    CACHE_KEYS.family,
    CACHE_WARM_KEYS.family,
    CONSISTENCY_CHECK_DROPPED_KEYS.family,
    CONSISTENCY_CHECK_KEYS.family,
    CONSISTENCY_LAG_MS.family,
    EXPIRED_LABELS.family,
    L1_INVALIDATIONS.family,
    SOURCE_LATENCY_MS.family,
    MANHATTAN_KEYS.family,
    OUTAGE_KEYS.family,
    SOURCE_REQUESTS.family,
    DUPLICATE_IDS_BY_CALLER.family,
    L1_CACHE_ENTRIES.family,
    L1_CACHE_SHARD_ENTRIES.family,
    L1_CONSISTENCY_COOLDOWN_ACTIVATIONS.family,
    L1_CONSISTENCY_COOLDOWN_ACTIVE.family,
    L1_INVALIDATION_HEALTHY.family,
    L1_INVALIDATION_SKIPS.family,
    LOOKUP_FAILURES.family,
    LOOKUP_TWEETS.family,
    PRESENCE_DUPLICATE_IDS_BY_CALLER.family,
    PRESENCE_REQUEST_ENTRIES.family,
    PRESENCE_REQUEST_LATENCY_BY_CALLER_MS.family,
    PRESENCE_REQUEST_LATENCY_MS.family,
    PRESENCE_REQUESTS.family,
    PRESENCE_REQUESTS_BY_CALLER.family,
    PRESENCE_REQUESTS_BY_DEADLINE.family,
    REQUEST_ENTRIES.family,
    REQUEST_LATENCY_BY_CALLER_MS.family,
    REQUEST_LATENCY_MS.family,
    REQUESTS.family,
    REQUESTS_BY_CALLER.family,
    REQUESTS_BY_DEADLINE.family,
];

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum L1InvalidationSkipReason {
    Lag,
    DroppedRepeat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RpcKind {
    GetSafetyLabels,
    GetSafetyLabelPresence,
}

#[derive(Clone, Copy)]
struct RpcMetrics {
    requests: &'static Counter<1>,
    request_latency_ms: &'static Histogram<0>,
    requests_by_caller: &'static Counter<2>,
    request_latency_by_caller_ms: &'static Histogram<1>,
    requests_by_deadline: &'static Counter<1>,
    request_entries: &'static Histogram<0>,
    duplicate_ids_by_caller: &'static Counter<1>,
}

impl RpcKind {
    const fn metrics(self) -> RpcMetrics {
        match self {
            Self::GetSafetyLabels => RpcMetrics {
                requests: &REQUESTS,
                request_latency_ms: &REQUEST_LATENCY_MS,
                requests_by_caller: &REQUESTS_BY_CALLER,
                request_latency_by_caller_ms: &REQUEST_LATENCY_BY_CALLER_MS,
                requests_by_deadline: &REQUESTS_BY_DEADLINE,
                request_entries: &REQUEST_ENTRIES,
                duplicate_ids_by_caller: &DUPLICATE_IDS_BY_CALLER,
            },
            Self::GetSafetyLabelPresence => RpcMetrics {
                requests: &PRESENCE_REQUESTS,
                request_latency_ms: &PRESENCE_REQUEST_LATENCY_MS,
                requests_by_caller: &PRESENCE_REQUESTS_BY_CALLER,
                request_latency_by_caller_ms: &PRESENCE_REQUEST_LATENCY_BY_CALLER_MS,
                requests_by_deadline: &PRESENCE_REQUESTS_BY_DEADLINE,
                request_entries: &PRESENCE_REQUEST_ENTRIES,
                duplicate_ids_by_caller: &PRESENCE_DUPLICATE_IDS_BY_CALLER,
            },
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Metrics {
    sink: Option<Arc<dyn StatsReceiverExt>>,
}

pub(crate) struct RequestGuard {
    metrics: Metrics,
    rpc: RpcKind,
    caller_identity: Option<Arc<str>>,
    grpc_timeout: Option<Duration>,
    start: Instant,
    outcome: RequestOutcome,
}

impl RequestGuard {
    pub(crate) fn record_request_ids(&self, unique_ids: usize, duplicate_ids: usize) {
        self.metrics.request_ids(
            self.rpc,
            self.caller_identity.as_deref(),
            unique_ids,
            duplicate_ids,
        );
    }

    pub(crate) fn set_success(&mut self) {
        self.outcome = RequestOutcome::Success;
    }

    pub(crate) fn set_failure(&mut self) {
        self.outcome = RequestOutcome::Failure;
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        let outcome: &'static str = self.outcome.into();
        let caller = self.caller_identity.as_deref().unwrap_or("unknown");
        let rpc = self.rpc.metrics();
        self.metrics.count(rpc.requests, [outcome], 1);
        self.metrics
            .count(rpc.requests_by_caller, [caller, outcome], 1);
        if let RequestOutcome::Success = self.outcome {
            let latency_ms = elapsed.as_secs_f64() * 1000.0;
            self.metrics.observe(rpc.request_latency_ms, [], latency_ms);
            self.metrics
                .observe(rpc.request_latency_by_caller_ms, [caller], latency_ms);
        }
        if let Some(deadline) = DeadlineOutcome::of(self.outcome, self.grpc_timeout, elapsed) {
            self.metrics
                .count(rpc.requests_by_deadline, [deadline.into()], 1);
        }
    }
}

impl Metrics {
    pub(crate) fn new(sink: Option<Arc<dyn StatsReceiverExt>>) -> Self {
        Self { sink }
    }

    pub(crate) fn records(&self) -> bool {
        self.sink.is_some()
    }

    fn count<const N: usize>(&self, family: &Counter<N>, values: [&str; N], count: usize) {
        if let Some(sink) = &self.sink {
            common_metrics::count(
                &**sink,
                family,
                values,
                &[],
                u64::try_from(count).unwrap_or(u64::MAX),
            );
        }
    }

    fn observe<const N: usize>(&self, family: &Histogram<N>, values: [&str; N], value: f64) {
        if let Some(sink) = &self.sink {
            common_metrics::observe(&**sink, family, values, &[], value);
        }
    }

    fn set<const N: usize>(&self, family: &Gauge<N>, values: [&str; N], value: f64) {
        if let Some(sink) = &self.sink {
            common_metrics::set(&**sink, family, values, value);
        }
    }

    pub(crate) fn start_request(
        &self,
        rpc: RpcKind,
        caller_identity: Option<Arc<str>>,
        grpc_timeout: Option<Duration>,
        start: Instant,
    ) -> RequestGuard {
        let families = rpc.metrics();
        self.count(families.requests, [RequestOutcome::Started.into()], 1);
        RequestGuard {
            metrics: self.clone(),
            rpc,
            caller_identity,
            grpc_timeout,
            start,
            outcome: RequestOutcome::Cancelled,
        }
    }

    pub(crate) fn lookup_tweet_ids(&self, succeeded: usize, failed: usize) {
        self.count(&LOOKUP_TWEETS, ["success"], succeeded);
        self.count(&LOOKUP_TWEETS, ["failed"], failed);
    }

    pub(crate) fn lookup_failures(&self, kind: FailureKind, count: usize) {
        self.count(&LOOKUP_FAILURES, [kind.into()], count);
    }

    pub(crate) fn request_ids(
        &self,
        rpc: RpcKind,
        caller_identity: Option<&str>,
        unique_ids: usize,
        duplicate_ids: usize,
    ) {
        let families = rpc.metrics();
        self.observe(
            families.request_entries,
            [],
            f64::from(u32::try_from(unique_ids).unwrap_or(u32::MAX)),
        );
        let caller = caller_identity.unwrap_or("unknown");
        self.count(families.duplicate_ids_by_caller, [caller], duplicate_ids);
    }

    pub(crate) fn l1_cache_occupancy(&self, total: usize, shard_min: usize, shard_max: usize) {
        self.set(
            &L1_CACHE_ENTRIES,
            [],
            f64::from(u32::try_from(total).unwrap_or(u32::MAX)),
        );
        self.set(
            &L1_CACHE_SHARD_ENTRIES,
            ["min"],
            f64::from(u32::try_from(shard_min).unwrap_or(u32::MAX)),
        );
        self.set(
            &L1_CACHE_SHARD_ENTRIES,
            ["max"],
            f64::from(u32::try_from(shard_max).unwrap_or(u32::MAX)),
        );
    }

    pub(crate) fn l1_consistency_cooldown_active(&self, active: bool) {
        self.set(
            &L1_CONSISTENCY_COOLDOWN_ACTIVE,
            [],
            if active { 1.0 } else { 0.0 },
        );
    }

    pub(crate) fn l1_consistency_cooldown_activation(&self, trigger: CooldownTrigger) {
        self.count(&L1_CONSISTENCY_COOLDOWN_ACTIVATIONS, [trigger.into()], 1);
    }

    pub(crate) fn l1_invalidation_healthy(&self, healthy: bool) {
        self.set(
            &L1_INVALIDATION_HEALTHY,
            [],
            if healthy { 1.0 } else { 0.0 },
        );
    }

    pub(crate) fn l1_invalidation_skip(&self, reason: L1InvalidationSkipReason, count: usize) {
        self.count(&L1_INVALIDATION_SKIPS, [reason.into()], count);
    }

    pub(crate) fn source_request(&self, source: LabelSource, ok: bool, elapsed_ms: f64) {
        let source: &'static str = source.into();
        let outcome = if ok { "success" } else { "failure" };
        self.count(&SOURCE_REQUESTS, [source, outcome], 1);
        self.observe(&SOURCE_LATENCY_MS, [source], elapsed_ms);
    }

    pub(crate) fn cache_keys(&self, tier: CacheTier, counts: &CacheKeyCounts) {
        let tier: &'static str = tier.into();
        for (result, count) in [
            ("hit", counts.hit),
            ("not_found", counts.not_found),
            ("miss", counts.miss),
            ("expired", counts.expired),
        ] {
            self.count(&CACHE_KEYS, [tier, result], count);
        }
    }

    pub(crate) fn manhattan_keys(&self, succeeded: usize, failed: usize) {
        self.count(&MANHATTAN_KEYS, ["success"], succeeded);
        self.count(&MANHATTAN_KEYS, ["failed"], failed);
    }

    pub(crate) fn cache_fallback_keys(
        &self,
        source: LabelSource,
        counts: EnumMap<FallbackReason, usize>,
    ) {
        let source: &'static str = source.into();
        for (reason, count) in counts {
            self.count(&CACHE_FALLBACK_KEYS, [source, reason.into()], count);
        }
    }

    pub(crate) fn warm_enqueued(&self, count: usize, enqueued: bool) {
        self.count(&CACHE_WARM_KEYS, ["eligible_miss"], count);
        let result = if enqueued {
            "enqueued"
        } else {
            "dropped_channel_full"
        };
        self.count(&CACHE_WARM_KEYS, [result], count);
    }

    pub(crate) fn warm_deduped(&self, count: usize) {
        self.count(&CACHE_WARM_KEYS, ["deduped"], count);
    }

    pub(crate) fn warm_fetched(&self, issued: usize, failed: usize) {
        self.count(&CACHE_WARM_KEYS, ["fetch_issued"], issued);
        self.count(&CACHE_WARM_KEYS, ["fetch_failed"], failed);
    }

    pub(crate) fn outage_manhattan(&self, kind: FailureKind, count: usize) {
        self.count(&OUTAGE_KEYS, ["manhattan", kind.into()], count);
    }

    pub(crate) fn outage_resolved(&self, kind: FailureKind, stale: usize, failed: usize) {
        let kind: &'static str = kind.into();
        self.count(&OUTAGE_KEYS, ["stale", kind], stale);
        self.count(&OUTAGE_KEYS, ["failed", kind], failed);
    }

    pub(crate) fn expired_labels(&self, count: usize) {
        self.count(&EXPIRED_LABELS, [], count);
    }

    pub(crate) fn l1_invalidations(&self, received: usize, evicted: usize) {
        self.count(&L1_INVALIDATIONS, ["received"], received);
        self.count(&L1_INVALIDATIONS, ["evicted"], evicted);
    }

    pub(crate) fn l1_invalidation_guard(&self, skipped_repoison: usize, cooldown_capped: usize) {
        self.count(&L1_INVALIDATIONS, ["skipped_repoison"], skipped_repoison);
        self.count(&L1_INVALIDATIONS, ["cooldown_capped"], cooldown_capped);
    }

    pub(crate) fn l1_consistency_healed(&self) {
        self.count(&L1_INVALIDATIONS, ["consistency_healed"], 1);
    }

    pub(crate) fn consistency_check_key(&self, class: ConsistencyClass, age_bucket: L1AgeBucket) {
        self.count(
            &CONSISTENCY_CHECK_KEYS,
            [class.into(), age_bucket.into()],
            1,
        );
    }

    pub(crate) fn consistency_check_dropped(&self, reason: &'static str) {
        self.count(&CONSISTENCY_CHECK_DROPPED_KEYS, [reason], 1);
    }

    pub(crate) fn consistency_lag_ms(&self, tier: &'static str, lag_ms: f64) {
        self.observe(&CONSISTENCY_LAG_MS, [tier], lag_ms);
    }
}

#[cfg(test)]
impl Metrics {
    pub(crate) fn recording() -> (Self, Arc<Recording>) {
        let recording = Arc::new(Recording::with_validator(|name, kind, scopes| {
            let declared = FAMILIES
                .iter()
                .any(|family| family.matches(name, kind, scopes));
            assert!(
                declared,
                "{name} ({kind:?}){scopes:?} matches no family in FAMILIES"
            );
        }));
        let sink: Arc<dyn StatsReceiverExt> = Arc::clone(&recording) as _;
        (Self::new(Some(sink)), recording)
    }
}

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;
    use std::path::Path;
    use std::{env, fs};

    use super::*;

    #[test]
    fn the_registry_is_pinned() {
        let path = "tests/fixtures/metric_families.txt";
        let rendered: String = FAMILIES.iter().map(ToString::to_string).collect();
        let cargo = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
        let target = if cargo.exists() {
            cargo
        } else {
            Path::new("crates/x-product/xai-safety-label-store-service").join(path)
        };
        let pinned = match fs::read_to_string(&target) {
            Ok(pinned) => Some(pinned),
            Err(e) if e.kind() == ErrorKind::NotFound => None,
            Err(e) => panic!("{path}: {e}"),
        };
        if pinned.as_deref() == Some(rendered.as_str()) {
            return;
        }
        if env::var("BLESS").as_deref() == Ok("1") {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(&target, &rendered).unwrap();
            return;
        }
        if let Some(outputs) = env::var_os("TEST_UNDECLARED_OUTPUTS_DIR") {
            let output = Path::new(&outputs).join("pinned").join(path);
            fs::create_dir_all(output.parent().unwrap()).unwrap();
            fs::write(output, &rendered).unwrap();
        }
        panic!(
            "pinned file {path} differs from rendered FAMILIES (re-run with BLESS=1 or copy from TEST_UNDECLARED_OUTPUTS_DIR/pinned/{path})"
        );
    }

    #[test]
    fn families_are_sorted_by_name_and_named_once() {
        let names: Vec<&str> = FAMILIES.iter().map(|family| family.name).collect();
        assert!(names.is_sorted_by(|a, b| a < b), "{names:?}");
    }

    #[test]
    fn each_family_follows_naming_convention() {
        const NON_MS_HISTOGRAMS: &[&str] = &[
            "vf_label_store_presence_request_entries",
            "vf_label_store_request_entries",
        ];
        for family in FAMILIES {
            assert!(
                family.name.starts_with("vf_label_source_")
                    || family.name.starts_with("vf_label_store_"),
                "{} must start with vf_label_source_ or vf_label_store_",
                family.name
            );
            let ends_ms = family.name.ends_with("_ms");
            let expects_ms =
                matches!(family.kind, Kind::Histogram) && !NON_MS_HISTOGRAMS.contains(&family.name);
            assert_eq!(
                ends_ms, expects_ms,
                "{}: _ms suffix belongs iff the family is a latency histogram",
                family.name
            );
        }
    }

    async fn assert_rpc_request_series(rpc: RpcKind, other: RpcKind) {
        let (metrics, recording) = Metrics::recording();
        let caller: Arc<str> = Arc::from("twtr:svc:example-caller:example-caller:prod:atla");
        let families = rpc.metrics();
        let other_families = other.metrics();

        {
            let mut guard = metrics.start_request(
                rpc,
                Some(Arc::clone(&caller)),
                Some(Duration::from_millis(400)),
                Instant::now(),
            );
            guard.record_request_ids(50, 3);
            tokio::time::advance(Duration::from_millis(100)).await;
            guard.set_success();
        }
        {
            let mut guard = metrics.start_request(
                rpc,
                Some(Arc::clone(&caller)),
                Some(Duration::from_millis(400)),
                Instant::now(),
            );
            tokio::time::advance(Duration::from_millis(450)).await;
            guard.set_success();
        }
        {
            let mut guard =
                metrics.start_request(rpc, None, Some(Duration::from_millis(400)), Instant::now());
            tokio::time::advance(Duration::from_millis(10)).await;
            guard.set_failure();
        }
        {
            let _guard = metrics.start_request(
                rpc,
                Some(Arc::clone(&caller)),
                Some(Duration::from_millis(400)),
                Instant::now(),
            );
            tokio::time::advance(Duration::from_millis(100)).await;
        }
        {
            let mut guard = metrics.start_request(rpc, None, None, Instant::now());
            guard.record_request_ids(10, 0);
            tokio::time::advance(Duration::from_millis(10)).await;
            guard.set_success();
        }
        {
            let _guard = metrics.start_request(rpc, None, None, Instant::now());
            tokio::time::advance(Duration::from_millis(10)).await;
        }

        let requests = families.requests.family.name;
        let by_caller = families.requests_by_caller.family.name;
        let latency = families.request_latency_ms.family.name;
        let latency_by_caller = families.request_latency_by_caller_ms.family.name;
        let by_deadline = families.requests_by_deadline.family.name;
        let entries = families.request_entries.family.name;
        let dupes = families.duplicate_ids_by_caller.family.name;

        assert_eq!(
            recording.take_rendered(requests),
            [
                format!("{requests}{{outcome=started}} 1"),
                format!("{requests}{{outcome=success}} 1"),
                format!("{requests}{{outcome=started}} 1"),
                format!("{requests}{{outcome=success}} 1"),
                format!("{requests}{{outcome=started}} 1"),
                format!("{requests}{{outcome=failure}} 1"),
                format!("{requests}{{outcome=started}} 1"),
                format!("{requests}{{outcome=cancelled}} 1"),
                format!("{requests}{{outcome=started}} 1"),
                format!("{requests}{{outcome=success}} 1"),
                format!("{requests}{{outcome=started}} 1"),
                format!("{requests}{{outcome=cancelled}} 1"),
            ]
        );
        assert_eq!(
            recording.take_rendered(by_caller),
            [
                format!("{by_caller}{{caller_identity={caller},outcome=success}} 1"),
                format!("{by_caller}{{caller_identity={caller},outcome=success}} 1"),
                format!("{by_caller}{{caller_identity=unknown,outcome=failure}} 1"),
                format!("{by_caller}{{caller_identity={caller},outcome=cancelled}} 1"),
                format!("{by_caller}{{caller_identity=unknown,outcome=success}} 1"),
                format!("{by_caller}{{caller_identity=unknown,outcome=cancelled}} 1"),
            ]
        );
        assert_eq!(
            recording.take_rendered(latency),
            [
                format!("{latency}{{}} 100"),
                format!("{latency}{{}} 450"),
                format!("{latency}{{}} 10"),
            ]
        );
        assert_eq!(
            recording.take_rendered(latency_by_caller),
            [
                format!("{latency_by_caller}{{caller_identity={caller}}} 100"),
                format!("{latency_by_caller}{{caller_identity={caller}}} 450"),
                format!("{latency_by_caller}{{caller_identity=unknown}} 10"),
            ]
        );
        assert_eq!(
            recording.take_rendered(by_deadline),
            [
                format!("{by_deadline}{{outcome=within}} 1"),
                format!("{by_deadline}{{outcome=overrun}} 1"),
                format!("{by_deadline}{{outcome=cancelled_early}} 1"),
                format!("{by_deadline}{{outcome=absent}} 1"),
                format!("{by_deadline}{{outcome=cancelled_no_deadline}} 1"),
            ]
        );
        assert_eq!(
            recording.take_rendered(entries),
            [format!("{entries}{{}} 50"), format!("{entries}{{}} 10")]
        );
        assert_eq!(
            recording.take_rendered(dupes),
            [format!("{dupes}{{caller_identity={caller}}} 3")]
        );

        for other_family in [
            other_families.requests.family.name,
            other_families.requests_by_caller.family.name,
            other_families.request_latency_ms.family.name,
            other_families.request_latency_by_caller_ms.family.name,
            other_families.requests_by_deadline.family.name,
            other_families.request_entries.family.name,
            other_families.duplicate_ids_by_caller.family.name,
        ] {
            assert!(
                recording.take_rendered(other_family).is_empty(),
                "expected no cross-emission into {other_family}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn each_outcome_emits_request_caller_latency_and_deadline_series() {
        assert_rpc_request_series(RpcKind::GetSafetyLabels, RpcKind::GetSafetyLabelPresence).await;
        assert_rpc_request_series(RpcKind::GetSafetyLabelPresence, RpcKind::GetSafetyLabels).await;
    }
}
