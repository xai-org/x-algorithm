#[cfg(test)]
pub(crate) use xai_visibility_common::metrics::Family;
#[cfg(test)]
use xai_visibility_common::metrics::Kind;
pub(crate) use xai_visibility_common::metrics::{Counter, Gauge, Histogram, Plain};

pub(crate) struct ByRequest;

impl ByRequest {
    const fn counter<const N: usize>(
        name: &'static str,
        labels: &'static [&'static str; N],
    ) -> Counter<N, Self> {
        Counter::scoped(name, labels, &["rpc", "safety_level"])
    }

    const fn histogram<const N: usize>(
        name: &'static str,
        labels: &'static [&'static str; N],
    ) -> Histogram<N, Self> {
        Histogram::scoped(name, labels, &["rpc"])
    }
}

pub(crate) const REQUESTS: Counter<1, ByRequest> = ByRequest::counter("vf_requests", &["outcome"]);

pub(crate) const REQUEST_LATENCY_MS: Histogram<0, ByRequest> =
    ByRequest::histogram("vf_request_latency_ms", &[]);

pub(crate) const REQUESTS_BY_DEADLINE: Counter<1, ByRequest> =
    ByRequest::counter("vf_requests_by_deadline", &["outcome"]);

pub(crate) const REQUEST_ENTRIES: Histogram<0, ByRequest> =
    ByRequest::histogram("vf_request_entries", &[]);

pub(crate) const REQUESTS_BY_CALLER: Counter<3, Plain> = Counter::new(
    "vf_requests_by_caller",
    &["caller_identity", "rpc", "outcome"],
);

pub(crate) const REQUEST_LATENCY_BY_CALLER_MS: Histogram<2, Plain> = Histogram::new(
    "vf_request_latency_by_caller_ms",
    &["caller_identity", "rpc"],
);

pub(crate) const VERDICTS: Counter<1, ByRequest> = ByRequest::counter("vf_verdicts", &["action"]);

pub(crate) const VERDICTS_BY_RULE: Counter<2, ByRequest> =
    ByRequest::counter("vf_verdicts_by_rule", &["rule", "action"]);

pub(crate) const EVALUATED_CANDIDATES: Counter<1, ByRequest> =
    ByRequest::counter("vf_evaluated_candidates", &["fail_open_defaults"]);

pub(crate) const UNRESOLVED_TWEETS: Counter<2, ByRequest> =
    ByRequest::counter("vf_unresolved_tweets", &["lookup", "cause"]);

pub(crate) const PHASE_LATENCY_MS: Histogram<2, ByRequest> =
    ByRequest::histogram("vf_phase_latency_ms", &["stage", "sources"]);

pub(crate) const NOTIFICATIONS: Counter<3, ByRequest> = ByRequest::counter(
    "vf_notifications",
    &["notification_type", "outcome", "reason"],
);

pub(crate) const QUOTE_PASS_ENTRIES: Counter<1, ByRequest> =
    ByRequest::counter("vf_quote_pass_entries", &["outcome"]);

pub(crate) const HYDRATOR_REQUESTS: Counter<3, ByRequest> =
    ByRequest::counter("vf_hydrator_requests", &["backend", "call", "outcome"]);

pub(crate) const HYDRATOR_KEYS: Counter<3, ByRequest> =
    ByRequest::counter("vf_hydrator_keys", &["backend", "call", "result"]);

pub(crate) const HYDRATOR_CANDIDATES: Counter<3, ByRequest> =
    ByRequest::counter("vf_hydrator_candidates", &["backend", "call", "result"]);

pub(crate) const HYDRATOR_LATENCY_MS: Histogram<2, Plain> =
    Histogram::new("vf_hydrator_latency_ms", &["backend", "call"]);

pub(crate) const HYDRATOR_EXPANDED_BATCHES: Counter<2, Plain> =
    Counter::new("vf_hydrator_expanded_batches", &["backend", "call"]);

pub(crate) const HYDRATOR_EXPANDED_KEYS: Counter<2, Plain> =
    Counter::new("vf_hydrator_expanded_keys", &["backend", "call"]);

pub(crate) const HYDRATOR_UNASKED_KEYS: Counter<2, Plain> =
    Counter::new("vf_hydrator_unasked_keys", &["backend", "call"]);

pub(crate) const HEDGE_ATTEMPTS: Counter<3, Plain> =
    Counter::new("vf_hedge_attempts", &["backend", "call", "outcome"]);

pub(crate) const FALLBACK_CACHE_KEYS: Counter<3, Plain> =
    Counter::new("vf_fallback_cache_keys", &["cache", "column", "result"]);

pub(crate) const FALLBACK_CACHE_RESIDENT_KEYS: Counter<3, Plain> = Counter::new(
    "vf_fallback_cache_resident_keys",
    &["cache", "column", "result"],
);

pub(crate) const FALLBACK_CACHE_ENTRIES: Gauge<1> =
    Gauge::new("vf_fallback_cache_entries", &["cache"]);

pub(crate) const PURE_CORE_CACHE_BATCHES: Counter<1, ByRequest> =
    ByRequest::counter("vf_pure_core_cache_batches", &["outcome"]);

pub(crate) const PURE_CORE_CACHE_KEYS: Counter<1, ByRequest> =
    ByRequest::counter("vf_pure_core_cache_keys", &["result"]);

pub(crate) const SAFETY_LABELS_METADATA_FALLBACK_CALLS: Counter<1, ByRequest> =
    ByRequest::counter("vf_safety_labels_metadata_fallback_calls", &["outcome"]);

pub(crate) const SAFETY_LABELS_METADATA_FALLBACK_KEYS: Counter<1, ByRequest> =
    ByRequest::counter("vf_safety_labels_metadata_fallback_keys", &["result"]);

pub(crate) const REQUESTS_BY_VIEWER_STATE: Counter<1, ByRequest> =
    ByRequest::counter("vf_requests_by_viewer_state", &["state"]);

pub(crate) const TWEET_STATE_KEYS: Counter<1, ByRequest> =
    ByRequest::counter("vf_tweet_state_keys", &["state"]);

pub(crate) const REQUESTS_BY_COUNTRY: Counter<1, Plain> =
    Counter::new("vf_requests_by_country", &["country"]);

pub(crate) const AGE_UNVERIFIED_REQUESTS: Counter<2, Plain> =
    Counter::new("vf_age_unverified_requests", &["country", "age"]);

pub(crate) const TWEETYPIE_REFERENCE_COMPARISONS: Counter<11, Plain> = Counter::new(
    "vf_tweetypie_reference_comparisons",
    &[
        "safety_level",
        "placement",
        "tp",
        "tp_reason",
        "vf",
        "vf_reason",
        "vf_rule",
        "quoted_tweet_rule",
        "quote_pass",
        "renders_alike",
        "build_sha",
    ],
);

pub(crate) const TWEETYPIE_REFERENCE_BATCHES: Counter<3, Plain> = Counter::new(
    "vf_tweetypie_reference_batches",
    &["safety_level", "outcome", "build_sha"],
);

pub(crate) const FEATURE_SWITCH_LOAD_FAILURES: Counter<1, Plain> =
    Counter::new("vf_feature_switch_load_failures", &["file"]);

pub(crate) const LIMITED_ACTIONS_POLICY_MISSES: Counter<2, Plain> =
    Counter::new("vf_limited_actions_policy_misses", &["reason", "missing"]);

pub(crate) const LIMITED_ACTIONS_COPY_KEYS: Gauge<0> =
    Gauge::new("vf_limited_actions_copy_keys", &[]);

pub(crate) const LIMITED_ACTIONS_COPY_DRIFT_CHECKS: Counter<1, Plain> =
    Counter::new("vf_limited_actions_copy_drift_checks", &["result"]);

#[cfg(test)]
pub(crate) const REQUEST_LABEL_EXEMPTIONS: &[(&Family, &str)] = &[
    (
        &HEDGE_ATTEMPTS.family,
        "measures pod-wide hedge budgets grouped by backend and call",
    ),
    (
        &HYDRATOR_LATENCY_MS.family,
        "its one panel groups by backend and call; rpc waits for a panel that splits by it",
    ),
    (
        &HYDRATOR_EXPANDED_BATCHES.family,
        "its panel groups by backend and call; rpc waits for a panel that splits by it",
    ),
    (
        &HYDRATOR_EXPANDED_KEYS.family,
        "its panel groups by backend and call; rpc waits for a panel that splits by it",
    ),
    (
        &HYDRATOR_UNASKED_KEYS.family,
        "reads 0 on every request; a count is a bug whatever the request",
    ),
    (
        &FALLBACK_CACHE_KEYS.family,
        "measures the shared fallback cache",
    ),
    (
        &FALLBACK_CACHE_RESIDENT_KEYS.family,
        "measures the shared fallback cache",
    ),
    (
        &FALLBACK_CACHE_ENTRIES.family,
        "measures the shared fallback cache",
    ),
    (
        &REQUESTS_BY_COUNTRY.family,
        "country times safety_level multiplies the series",
    ),
    (
        &AGE_UNVERIFIED_REQUESTS.family,
        "country times safety_level multiplies the series",
    ),
    (
        &REQUESTS_BY_CALLER.family,
        "keeps its own rpc; caller times safety_level multiplies the series",
    ),
    (
        &REQUEST_LATENCY_BY_CALLER_MS.family,
        "keeps its own rpc beside the caller",
    ),
    (
        &LIMITED_ACTIONS_POLICY_MISSES.family,
        "EvaluateTweets only; its panel groups by reason and missing",
    ),
    (
        &TWEETYPIE_REFERENCE_COMPARISONS.family,
        "keeps its own safety_level, the staging comparator's re-evaluation level",
    ),
    (
        &TWEETYPIE_REFERENCE_BATCHES.family,
        "keeps its own safety_level, the staging comparator's re-evaluation level",
    ),
    (
        &FEATURE_SWITCH_LOAD_FAILURES.family,
        "not on the request path",
    ),
    (&LIMITED_ACTIONS_COPY_KEYS.family, "not on the request path"),
    (
        &LIMITED_ACTIONS_COPY_DRIFT_CHECKS.family,
        "not on the request path",
    ),
];

#[cfg(test)]
pub(crate) const FAMILIES: &[Family] = &[
    AGE_UNVERIFIED_REQUESTS.family,
    EVALUATED_CANDIDATES.family,
    FALLBACK_CACHE_ENTRIES.family,
    FALLBACK_CACHE_KEYS.family,
    FALLBACK_CACHE_RESIDENT_KEYS.family,
    FEATURE_SWITCH_LOAD_FAILURES.family,
    HEDGE_ATTEMPTS.family,
    HYDRATOR_CANDIDATES.family,
    HYDRATOR_EXPANDED_BATCHES.family,
    HYDRATOR_EXPANDED_KEYS.family,
    HYDRATOR_KEYS.family,
    HYDRATOR_LATENCY_MS.family,
    HYDRATOR_REQUESTS.family,
    HYDRATOR_UNASKED_KEYS.family,
    LIMITED_ACTIONS_COPY_DRIFT_CHECKS.family,
    LIMITED_ACTIONS_COPY_KEYS.family,
    LIMITED_ACTIONS_POLICY_MISSES.family,
    NOTIFICATIONS.family,
    PHASE_LATENCY_MS.family,
    PURE_CORE_CACHE_BATCHES.family,
    PURE_CORE_CACHE_KEYS.family,
    QUOTE_PASS_ENTRIES.family,
    REQUEST_ENTRIES.family,
    REQUEST_LATENCY_BY_CALLER_MS.family,
    REQUEST_LATENCY_MS.family,
    REQUESTS.family,
    REQUESTS_BY_CALLER.family,
    REQUESTS_BY_COUNTRY.family,
    REQUESTS_BY_DEADLINE.family,
    REQUESTS_BY_VIEWER_STATE.family,
    SAFETY_LABELS_METADATA_FALLBACK_CALLS.family,
    SAFETY_LABELS_METADATA_FALLBACK_KEYS.family,
    TWEET_STATE_KEYS.family,
    TWEETYPIE_REFERENCE_BATCHES.family,
    TWEETYPIE_REFERENCE_COMPARISONS.family,
    UNRESOLVED_TWEETS.family,
    VERDICTS.family,
    VERDICTS_BY_RULE.family,
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn the_registry_is_pinned() {
        let rendered: String = FAMILIES.iter().map(ToString::to_string).collect();
        crate::pinned::assert_pinned("tests/fixtures/metric_families.txt", &rendered);
    }

    #[test]
    fn families_are_sorted_by_name_and_named_once() {
        let names: Vec<&str> = FAMILIES.iter().map(|family| family.name).collect();
        assert!(names.is_sorted_by(|a, b| a < b), "{names:?}");
    }

    #[test]
    fn each_family_follows_naming_convention() {
        const NON_MS_HISTOGRAMS: &[&str] = &["vf_request_entries"];
        for family in FAMILIES {
            assert!(
                family.name.starts_with("vf_"),
                "{} must start with vf_",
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

    #[test]
    fn each_family_takes_the_request_labels_or_names_its_exemption() {
        for family in FAMILIES {
            let exempt = REQUEST_LABEL_EXEMPTIONS
                .iter()
                .any(|(exempt, _)| exempt.name == family.name);
            let by_request = !family.scope_labels.is_empty();
            assert_ne!(
                by_request, exempt,
                "{}: record it by request or list it in REQUEST_LABEL_EXEMPTIONS",
                family.name
            );
            let own_request_key = family
                .labels
                .iter()
                .any(|&key| matches!(key, "rpc" | "safety_level"));
            assert!(!(by_request && own_request_key), "{}", family.name);
        }
    }

    fn documented_keys() -> Vec<(String, BTreeSet<String>)> {
        let doc = std::fs::read_to_string(crate::pinned::crate_path("docs/metrics.md")).unwrap();
        let server = doc.split("Client-side").next().unwrap();
        server
            .lines()
            .filter_map(|line| {
                let mut cells = line.strip_prefix("| `")?.splitn(3, '|');
                let name = cells.next()?.trim().strip_suffix('`')?.to_owned();
                let tags = cells.next()?.replace('`', "");
                let mut depth = 0;
                let mut keys = BTreeSet::new();
                let mut key = String::new();
                for c in tags.chars().chain([',']) {
                    match c {
                        '{' => depth += 1,
                        '}' => depth -= 1,
                        ',' if depth == 0 => {
                            let tag = std::mem::take(&mut key);
                            let tag = tag.split('=').next().unwrap_or_default().trim();
                            if !matches!(tag, "" | "-") {
                                keys.insert(tag.to_owned());
                            }
                        }
                        _ if depth == 0 => key.push(c),
                        _ => {}
                    }
                }
                Some((name, keys))
            })
            .collect()
    }

    #[test]
    fn docs_metrics_md_lists_each_family_with_its_label_keys() {
        let documented = documented_keys();
        for family in FAMILIES {
            let keys: BTreeSet<String> = family.all_labels().map(str::to_owned).collect();
            assert!(
                documented.contains(&(family.name.to_owned(), keys.clone())),
                "docs/metrics.md has no `{}` row with tags {keys:?}",
                family.name
            );
        }
        for (name, _) in &documented {
            assert!(
                FAMILIES.iter().any(|family| family.name == name),
                "docs/metrics.md documents {name}, which FAMILIES lacks"
            );
        }
    }
}
