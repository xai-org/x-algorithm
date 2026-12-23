use super::{
    ENV_IMAGE, ENV_TWEETYPIE_CLIENT_ID, ENV_TWEETYPIE_TLS_DOMAIN, ENV_TWEETYPIE_XDS_LISTENER,
    Sample,
};
use crate::config::ENV_REFERENCE;
use crate::metrics::Metrics;
use crate::metrics::families::{TWEETYPIE_REFERENCE_BATCHES, TWEETYPIE_REFERENCE_COMPARISONS};
use crate::models::{Evaluation, Placement, TweetId};
use crate::params::LimitedActionsPolicies;
use crate::post_evaluator::PostEvaluation;
use crate::result_label::{
    Class, Failure, Label, NONE, evaluate_tweets_label, failed, label, quote_label, renders_alike,
    state_label, without_avoid_label,
};
use crate::rules::{SafetyLevel, TweetypieVisibilityPolicy};
use crate::server_deps::{XdsStratoParams, build_xds_strato, init_client_with_retry};
use crate::treatment;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::env;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::spawn;
use tokio::sync::Semaphore;
use tokio::time::Instant;
use tonic::metadata::MetadataMap;
use tracing::warn;
use xai_build_version::current_build_information;
use xai_strato::strato_thrift::{StratoResult, strato_decode};
use xai_strato::{StratoGrpc, encode};
use xai_twittercontext_proto::TwitterContextViewer;
use xai_x_rpc::balanced_channel::LbPolicy;
use xai_x_rpc::retry::RetryConfig;
use xai_x_thrift::get_tweet_fields::{
    GetTweetFieldsOptions, GetTweetFieldsResult, VISIBILITY_POLICY_NO_FILTERING,
    VISIBILITY_POLICY_USER_VISIBLE,
};
use xai_x_thrift::safety_level::SafetyLevel as ThriftSafetyLevel;

pub(crate) mod quotes;

const COLUMN: &str = "tweetypie/getTweetFields.Tweet";
const TWEETYPIE_MAX_BATCH_SIZE: usize = 250;
const MAX_IN_FLIGHT: usize = 256;
const TWEETYPIE_TIMEOUT: Duration = Duration::from_millis(1500);
const RECORD_LINE_MARKER: &str = "vf_tweetypie_reference_record";
const RECORD_CAP_PER_MINUTE: u32 = 20;
const BEST_EFFORT_DEFAULTS: &str = "best_effort_defaults";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TweetypieParams {
    safety_level: ThriftSafetyLevel,
    visibility_policy: i32,
}

fn tweetypie_request_params(safety_level: SafetyLevel) -> Option<TweetypieParams> {
    let spec = safety_level.spec();
    let thrift_level = spec.evaluate_tweets_thrift()?;
    let visibility_policy = match spec.tweetypie_visibility_policy()? {
        TweetypieVisibilityPolicy::UserVisible => VISIBILITY_POLICY_USER_VISIBLE,
        TweetypieVisibilityPolicy::NoFiltering => VISIBILITY_POLICY_NO_FILTERING,
    };
    Some(TweetypieParams {
        safety_level: thrift_level,
        visibility_policy,
    })
}
#[derive(Clone, Copy, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum BatchOutcome {
    Compared,
    TweetypieTimeout,
    Busy,
}

#[derive(Clone)]
pub(crate) struct TpResult {
    pub(crate) label: Label,
    renders_as: Label,
    result: Option<String>,
    strato_error: Option<String>,
    quoted: Option<Box<TpResult>>,
}

impl TpResult {
    fn from_state(state: &xai_x_thrift::get_tweet_fields::TweetFieldsResultState) -> Self {
        Self {
            label: state_label(state),
            renders_as: without_avoid_label(state),
            result: Some(format!("{state:?}")),
            strato_error: None,
            quoted: None,
        }
    }
}

fn tp_failed(failure: Failure) -> TpResult {
    let label = failed(failure);
    TpResult {
        renders_as: label.clone(),
        label,
        result: None,
        strato_error: None,
        quoted: None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum Lens {
    Standalone,
    Outer,
    InnerQuoted,
    QuotePass,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Bucket {
    safety_level: SafetyLevel,
    lens: Lens,
    tp: Label,
    vf: Label,
    vf_rule: &'static str,
    quoted_tweet_rule: &'static str,
    quote_pass: &'static str,
    renders_alike: bool,
}

impl Bucket {
    fn counter_values<'a>(&'a self, build_sha: &'a str) -> [&'a str; 11] {
        [
            self.safety_level.into(),
            self.lens.into(),
            &self.tp.0,
            &self.tp.1,
            &self.vf.0,
            &self.vf.1,
            self.vf_rule,
            self.quoted_tweet_rule,
            self.quote_pass,
            if self.renders_alike { "true" } else { "false" },
            build_sha,
        ]
    }
}

pub(super) async fn build(
    init_deadline: Instant,
    sample: Sample,
    metrics: Metrics,
    metadata: Option<&MetadataMap>,
) -> Arc<TweetypieReference> {
    let tweetypie = connect(init_deadline, metadata).await;
    warn!("reference comparator: tweetypie enabled, sample {sample:?}");
    Arc::new(TweetypieReference {
        tweetypie,
        sample,
        metrics,
        permits: Arc::new(Semaphore::new(MAX_IN_FLIGHT)),
        sampler: Mutex::default(),
        build_sha: resolve_build_sha(
            &current_build_information().git_commit_sha,
            env::var(ENV_IMAGE).ok().as_deref(),
        ),
        pod: env::var("HOSTNAME").ok(),
    })
}

#[expect(
    clippy::expect_used,
    reason = "startup fail-fast: init failure is fatal"
)]
pub(crate) async fn connect(init_deadline: Instant, metadata: Option<&MetadataMap>) -> StratoGrpc {
    let [xds_listener, tls_domain, client_id] = &[
        ENV_TWEETYPIE_XDS_LISTENER,
        ENV_TWEETYPIE_TLS_DOMAIN,
        ENV_TWEETYPIE_CLIENT_ID,
    ]
    .map(required_env);
    init_client_with_retry("tweetypie_reference", init_deadline, || {
        build_xds_strato(
            XdsStratoParams {
                name: "tweetypie-xds",
                xds_listener: xds_listener.clone(),
                tls_domain: tls_domain.clone(),
                lb_policy: LbPolicy::least_request(),
                client_id: client_id.clone(),
                retry_config: Some(RetryConfig::for_idempotent()),
                connections_per_endpoint: 1,
                aperture_size: 12,
                readiness_probe: None,
                max_batch_size: TWEETYPIE_MAX_BATCH_SIZE,
                metadata: metadata.cloned(),
            },
            false,
        )
    })
    .await
    .expect("Failed to initialize Tweetypie client (reference comparator)")
}

#[expect(clippy::panic, reason = "startup fail-fast on misconfiguration")]
fn required_env(name: &str) -> String {
    env::var(name)
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| panic!("{name} must be set when {ENV_REFERENCE}=tweetypie"))
}

const BUILD_SHA_LEN: usize = 12;

fn resolve_build_sha(compiled: &str, image: Option<&str>) -> String {
    if let Some(sha) = sha_prefix(compiled) {
        return sha.to_owned();
    }
    if let Some(image) = image
        && let Some(tag) = image.rsplit(':').next()
        && let Some(sha) = sha_prefix(tag)
    {
        return sha.to_owned();
    }
    let mut fallback = compiled.to_owned();
    fallback.truncate(BUILD_SHA_LEN);
    fallback
}

fn sha_prefix(s: &str) -> Option<&str> {
    s.get(..BUILD_SHA_LEN)
        .filter(|prefix| prefix.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub(super) struct TweetypieReference {
    tweetypie: StratoGrpc,
    sample: Sample,
    metrics: Metrics,
    permits: Arc<Semaphore>,
    sampler: Mutex<(u64, HashMap<Bucket, u32>)>,
    build_sha: String,
    pod: Option<String>,
}

impl TweetypieReference {
    fn detach<F>(
        self: &Arc<Self>,
        safety_level: SafetyLevel,
        comparison: impl FnOnce(Arc<Self>) -> F,
    ) where
        F: Future<Output = BatchOutcome> + Send + 'static,
    {
        let Ok(permit) = Arc::clone(&self.permits).try_acquire_owned() else {
            self.count(safety_level, BatchOutcome::Busy);
            return;
        };
        let reference = Arc::clone(self);
        let comparison = comparison(Arc::clone(self));
        spawn(async move {
            let _permit = permit;
            let outcome = comparison.await;
            reference.count(safety_level, outcome);
        });
    }

    fn record<'a>(&self, comparisons: impl Iterator<Item = Compared<'a>>) {
        let minute = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs() / 60);
        let mut counts: HashMap<Bucket, u64> = HashMap::new();
        let mut sampler = self.sampler.lock().unwrap_or_else(PoisonError::into_inner);
        if sampler.0 != minute {
            *sampler = (minute, HashMap::new());
        }
        for compared in comparisons {
            let bucket = compared.bucket();
            let seen = sampler.1.entry(bucket.clone()).or_default();
            *seen += 1;
            if *seen <= RECORD_CAP_PER_MINUTE {
                #[expect(clippy::print_stdout, reason = "stdout is the record sink")]
                {
                    println!(
                        "{}",
                        compared.to_json(&bucket, &self.build_sha, self.pod.as_deref())
                    );
                }
            }
            *counts.entry(bucket).or_default() += 1;
        }
        drop(sampler);
        for (bucket, count) in counts {
            self.metrics.count(
                &TWEETYPIE_REFERENCE_COMPARISONS,
                bucket.counter_values(&self.build_sha),
                count,
            );
        }
    }

    fn count(&self, safety_level: SafetyLevel, outcome: BatchOutcome) {
        self.metrics.count(
            &TWEETYPIE_REFERENCE_BATCHES,
            [safety_level.into(), outcome.into(), &self.build_sha],
            1,
        );
    }
}

async fn get_tweet_fields(
    tweetypie: &StratoGrpc,
    client: &TwitterContextViewer,
    params: TweetypieParams,
    tweet_ids: &[TweetId],
) -> Vec<TpResult> {
    let view = GetTweetFieldsOptions {
        for_user_id: Some(client.user_id).filter(|&user_id| user_id != 0),
        language_tag: Some("en"),
        safety_level: params.safety_level,
        visibility_policy: params.visibility_policy,
        ..Default::default()
    };
    let calls = tweet_ids
        .iter()
        .map(|id| {
            (
                COLUMN.to_string(),
                "fetch".to_string(),
                vec![encode(&(id.0.cast_signed(), view))],
            )
        })
        .collect();
    tweetypie
        .batch_call(calls, Some(client))
        .await
        .into_iter()
        .map(|result| match result {
            Ok(bytes) => match strato_decode::<GetTweetFieldsResult>(&bytes) {
                Ok(result) => tp_result(result),
                Err(_) => tp_failed(Failure::DecodeError),
            },
            Err(_) => tp_failed(Failure::RpcError),
        })
        .collect()
}

struct Compared<'a> {
    safety_level: SafetyLevel,
    lens: Lens,
    tweet_id: TweetId,
    viewer_id: u64,
    country_code: Option<&'a str>,
    tp: &'a TpResult,
    vf: Option<&'a PostEvaluation>,
    safety_labels: Option<&'a crate::models::SafetyLabelMap>,
}

impl Compared<'_> {
    fn bucket(&self) -> Bucket {
        let vf = match self.vf {
            None => label(Class::Missing, NONE),
            Some(PostEvaluation {
                evaluation:
                    Evaluation::Complete {
                        fail_open_defaults, ..
                    },
                ..
            }) if !fail_open_defaults.is_empty() => label(Class::Failed, BEST_EFFORT_DEFAULTS),
            Some(outcome) => vf_label(outcome, self.safety_level),
        };
        let pass = self.vf.and_then(|outcome| outcome.quote_pass);
        let (vf, quote_pass) = match (self.lens, pass) {
            (Lens::QuotePass, Some(pass)) => (
                quote_label(pass.outcome.rendering(), vf),
                (&pass.outcome).into(),
            ),
            (Lens::Standalone | Lens::Outer | Lens::InnerQuoted | Lens::QuotePass, _) => (vf, NONE),
        };
        let allow: &str = Class::Allow.into();
        let (tp, tp_renders_as, vf) = if self.tp.label.0 == allow && vf.0 == allow {
            (
                label(Class::Allow, NONE),
                label(Class::Allow, NONE),
                label(Class::Allow, NONE),
            )
        } else {
            (self.tp.label.clone(), self.tp.renders_as.clone(), vf)
        };
        let vf_rule = self
            .vf
            .and_then(|outcome| treatment::decided_by(outcome.evaluation.verdict()))
            .unwrap_or(NONE);
        let quoted_tweet_rule = pass.and_then(|pass| pass.author_rule).unwrap_or(NONE);
        Bucket {
            safety_level: self.safety_level,
            lens: self.lens,
            renders_alike: renders_alike(&vf, &tp_renders_as),
            tp,
            vf,
            vf_rule,
            quoted_tweet_rule,
            quote_pass,
        }
    }

    fn to_json(&self, bucket: &Bucket, build_sha: &str, pod: Option<&str>) -> Value {
        let vf_rules: Vec<String> = self
            .vf
            .into_iter()
            .flat_map(|outcome| treatment::decided_rows(outcome.evaluation.verdict()))
            .map(|(rule, action)| format!("{rule}:{}", <&str>::from(action)))
            .collect();
        let labels: BTreeMap<i32, Option<i64>> = self
            .safety_labels
            .into_iter()
            .flat_map(crate::models::SafetyLabelMap::label_types)
            .map(|label_type| (label_type.0, None))
            .collect();
        let outer = self.vf.and_then(|outcome| match outcome.placement {
            Placement::InnerQuoted { outer } => Some(outer.0),
            Placement::Standalone | Placement::RetweetSource => None,
        });
        json!({
            "h": RECORD_LINE_MARKER,
            "v": 1,
            "level": <&str>::from(self.safety_level),
            "placement": <&str>::from(self.lens),
            "outer": outer,
            "build": build_sha,
            "pod": pod,
            "tweet": self.tweet_id.0,
            "viewer": self.viewer_id,
            "country": self.country_code,
            "tp": [&bucket.tp.0, &bucket.tp.1],
            "tp_result": self.tp.result,
            "tp_strato_error": self.tp.strato_error,
            "vf": [&bucket.vf.0, &bucket.vf.1],
            "vf_status": self.vf.map(|outcome| vf_status(&outcome.evaluation)),
            "vf_rules": vf_rules,
            "quoted_tweet_rule": bucket.quoted_tweet_rule,
            "quote_pass": bucket.quote_pass,
            "renders_alike": bucket.renders_alike,
            "labels": labels,
        })
    }
}

fn tp_result(result: StratoResult<GetTweetFieldsResult>) -> TpResult {
    match result {
        StratoResult::Ok { value: None, .. } => tp_failed(Failure::NoValue),
        StratoResult::Ok {
            value: Some(value), ..
        } => TpResult {
            quoted: value
                .quoted_tweet_result
                .as_ref()
                .map(|quoted| Box::new(TpResult::from_state(quoted))),
            ..TpResult::from_state(&value.tweet_result)
        },
        StratoResult::Err { code, message } => TpResult {
            strato_error: Some(format!("{code}: {message}")),
            ..tp_failed(if message.contains("RateLimited") {
                Failure::RateLimited
            } else {
                Failure::StratoError
            })
        },
    }
}

fn vf_status(evaluation: &Evaluation) -> &'static str {
    match evaluation {
        Evaluation::Complete { .. } => "Evaluated",
        Evaluation::Partial { .. } => "Failed",
        Evaluation::NotFound(_) | Evaluation::Deleted(_) => "NotFound",
        Evaluation::Failed(_) => "LookupFailed",
    }
}

fn vf_label(outcome: &PostEvaluation, level: SafetyLevel) -> Label {
    evaluate_tweets_label(
        &outcome.evaluation,
        level,
        outcome.placement,
        &LimitedActionsPolicies::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydration::{Hydrator, Hydrators, Lookup};
    use crate::metrics::{Metrics, Recorded};
    use crate::models::viewer::Client;
    use crate::models::{
        Decided, DropReason, LimitedEngagement, LimitedEngagementReason as VfLimitedReason,
        MediaInterstitial as VfMediaInterstitial, MediaRestriction, RequestViewer, Verdict,
        Withholding,
    };
    use crate::params::ClientSwitches;
    use crate::rules::RuleId;
    use crate::rules::fixtures::{CLIENT_CLASSES, allow};
    use strum::VariantArray;
    use xai_visibility_filtering::models::FilteredReason as VfFilteredReason;
    use xai_x_thrift::action::{
        Action, AnyInterstitial, Avoid, BlockedViewer, BlurredImageInterstitial,
        BrandSafetyRiskLevel, ComposedMediaVisibilityActions, ConversationControl,
        Drop as ThriftDrop, Interstitial, InterstitialReason, LimitedEngagementReason,
        LimitedEngagements, LocalizedMessage, MediaInterstitial, StaleTweet, TweetInterstitial,
    };
    use xai_x_thrift::get_tweet_fields::{TweetFieldsResultFound, TweetFieldsResultState};
    use xai_x_thrift::safety_result::{FilteredReason, SafetyResult};
    use xai_x_thrift::tweet_service::{
        TweetFieldsResultFailed, TweetFieldsResultFiltered, TweetFieldsResultNotFound,
    };

    const GOLDEN_RECORD: &str = "scripts/tests/fixtures/tweetypie_reference_record.json";

    pub(super) fn outcome(verdict: Verdict) -> PostEvaluation {
        PostEvaluation {
            tweet_id: TweetId(1),
            placement: Placement::Standalone,
            source_tweet_id: None,
            evaluation: Evaluation::complete(verdict),
            quote_pass: None,
        }
    }

    pub(super) fn pair(class: &str, reason: &str) -> Label {
        (class.to_string(), reason.to_string())
    }

    pub(super) fn tp(class: &str, reason: &str) -> TpResult {
        let label = pair(class, reason);
        TpResult {
            renders_as: label.clone(),
            label,
            result: None,
            strato_error: None,
            quoted: None,
        }
    }

    pub(super) fn compared<'a>(tp: &'a TpResult, vf: Option<&'a PostEvaluation>) -> Compared<'a> {
        Compared {
            safety_level: SafetyLevel::TimelineHomeHydration,
            lens: Lens::Standalone,
            tweet_id: TweetId(1),
            viewer_id: 2,
            country_code: Some("us"),
            tp,
            vf,
            safety_labels: None,
        }
    }

    #[test]
    fn a_post_resting_on_best_effort_defaults_is_labelled_uncomparable() {
        let tp = tp("allow", NONE);
        let vf = PostEvaluation {
            evaluation: Evaluation::Complete {
                verdict: allow(),
                fail_open_defaults: Hydrators::of(Hydrator::Follows),
            },
            ..outcome(allow())
        };
        let bucket = compared(&tp, Some(&vf)).bucket();
        assert_eq!(bucket.vf, pair("failed", "best_effort_defaults"));
        assert!(!bucket.renders_alike);
    }

    #[test]
    fn the_record_names_each_evaluation() {
        assert_eq!(
            [
                Evaluation::complete(allow()),
                Evaluation::Partial {
                    verdict: allow(),
                    fail_open_defaults: Hydrators::empty(),
                },
                Evaluation::NotFound(Lookup::Tweet),
                Evaluation::Failed(Lookup::Author),
            ]
            .iter()
            .map(vf_status)
            .collect::<Vec<_>>(),
            ["Evaluated", "Failed", "NotFound", "LookupFailed"]
        );
    }

    #[test]
    fn tweetypie_labels_and_buckets() {
        let safety_result = |action| FilteredReason::SafetyResult(SafetyResult::new(None, action));
        let blocked_viewer = safety_result(Action::LimitedEngagements(LimitedEngagements::new(
            LimitedEngagementReason::BlockedViewer(BlockedViewer::default()),
            None,
            None,
        )));
        let found = |reason| TweetFieldsResultState::Found(TweetFieldsResultFound::new(reason));
        let filtered =
            |reason| TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(reason));
        let cases = [
            (found(None), ("allow", "none")),
            (
                found(Some(blocked_viewer)),
                ("limited_engagements", "blocked_viewer"),
            ),
            (
                found(Some(FilteredReason::ReportedTweet(true))),
                ("suppressed", "reported_tweet"),
            ),
            (
                filtered(FilteredReason::AuthorIsSuspended(true)),
                ("drop", "author_is_suspended"),
            ),
            (
                filtered(safety_result(Action::Drop(ThriftDrop::new(None, None)))),
                ("bare_drop", "none"),
            ),
            (
                TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(
                    true,
                    None,
                    None::<FilteredReason>,
                )),
                ("not_found", "none"),
            ),
            (
                TweetFieldsResultState::Failed(TweetFieldsResultFailed::new(true, None::<String>)),
                ("failed", "over_capacity"),
            ),
            (
                TweetFieldsResultState::Failed(TweetFieldsResultFailed::new(false, None::<String>)),
                ("failed", "tweetypie_failed"),
            ),
        ];
        for (state, (class, reason)) in cases {
            assert_eq!(state_label(&state), pair(class, reason), "{state:?}");
        }
        let rate_limited = tp_result(StratoResult::Err {
            code: 305,
            message: "ClientError(RateLimited: exceeded the rate limit)".to_string(),
        });
        assert_eq!(rate_limited.label, pair("failed", "rate_limited"));

        let shown = outcome(allow());
        let allow = tp("allow", "safety_result_reason_14");
        assert_eq!(
            compared(&allow, Some(&shown)).bucket(),
            Bucket {
                safety_level: SafetyLevel::TimelineHomeHydration,
                lens: Lens::Standalone,
                tp: pair("allow", NONE),
                vf: pair("allow", NONE),
                vf_rule: NONE,
                quoted_tweet_rule: NONE,
                quote_pass: NONE,
                renders_alike: true,
            }
        );
        let suspended = outcome(Verdict::Withheld(Decided {
            value: Withholding::Drop(DropReason::Legacy(VfFilteredReason::AuthorIsSuspended)),
            id: RuleId::SuspendedAuthor,
            by: "suspended_author/drop",
        }));
        let bucket = compared(&allow, Some(&suspended)).bucket();
        assert_eq!(
            (bucket.vf, bucket.vf_rule),
            (pair("drop", "author_is_suspended"), "suspended_author/drop")
        );
        let not_found = tp("not_found", NONE);
        let deleted = PostEvaluation {
            evaluation: Evaluation::NotFound(Lookup::Tweet),
            ..shown
        };
        let bucket = compared(&not_found, Some(&deleted)).bucket();
        assert_eq!(
            (bucket.tp, bucket.vf, bucket.vf_rule),
            (
                pair("not_found", NONE),
                pair("not_found", NONE),
                "not_found"
            )
        );
    }

    #[test]
    fn each_client_resolves_its_fixture_class_capability() {
        let switches = ClientSwitches::for_tests();
        for &client in Client::VARIANTS {
            let name = serde_json::to_value(client).unwrap();
            let class = CLIENT_CLASSES
                .iter()
                .find(|class| name == class.name)
                .unwrap_or_else(|| panic!("no client class named {name}"));
            assert_eq!(
                switches.resolve(&RequestViewer::with_context(
                    Some(1),
                    Some(client.context(Some(1), Some("fr")))
                )),
                class.capability,
                "{name}"
            );
        }
    }

    #[test]
    fn a_reason_after_multi_byte_text_keeps_its_label() {
        let message =
            LocalizedMessage::new("Contenu réservé ✓".to_string(), "fr".to_string(), None);
        let action = Action::TweetInterstitial(TweetInterstitial {
            interstitial: Some(AnyInterstitial::Interstitial(Interstitial::new(
                None::<InterstitialReason>,
                message,
            ))),
            limited_engagements: Some(LimitedEngagements::new(
                LimitedEngagementReason::BlockedViewer(BlockedViewer::default()),
                None,
                None,
            )),
            ..TweetInterstitial::default()
        });
        let state = TweetFieldsResultState::Found(TweetFieldsResultFound::new(Some(
            FilteredReason::SafetyResult(SafetyResult::new(None, action)),
        )));
        assert_eq!(
            state_label(&state),
            pair("tweet_interstitial", "blocked_viewer")
        );
    }

    #[test]
    fn each_lens_labels_its_counter_and_record() {
        let tp = tp("tombstone", "bounced");
        for (lens, placement, name, outer) in [
            (Lens::Standalone, Placement::Standalone, "standalone", None),
            (Lens::Outer, Placement::Standalone, "outer", None),
            (
                Lens::InnerQuoted,
                Placement::InnerQuoted { outer: TweetId(7) },
                "inner_quoted",
                Some(7),
            ),
        ] {
            let vf = PostEvaluation {
                placement,
                ..outcome(allow())
            };
            let compared = Compared {
                lens,
                ..compared(&tp, Some(&vf))
            };
            let bucket = compared.bucket();
            assert_eq!(counted(&bucket).label("placement"), Some(name));
            let record = compared.to_json(&bucket, "sha", None);
            assert_eq!(
                (record["placement"].as_str(), record["outer"].as_u64()),
                (Some(name), outer)
            );
        }
        for (level, name) in [
            (SafetyLevel::DesTweetDetail, "des_tweet_detail"),
            (
                SafetyLevel::ExploreNsfwRecommendations,
                "explore_nsfw_recommendations",
            ),
        ] {
            let level_vf = outcome(allow());
            let level_compared = Compared {
                safety_level: level,
                ..compared(&tp, Some(&level_vf))
            };
            let level_bucket = level_compared.bucket();
            assert_eq!(counted(&level_bucket).label("safety_level"), Some(name));
            assert_eq!(
                level_compared.to_json(&level_bucket, "sha", None)["level"].as_str(),
                Some(name)
            );
        }
    }

    pub(super) fn counted(bucket: &Bucket) -> Recorded {
        let (metrics, recording) = Metrics::recording();
        metrics.count(
            &TWEETYPIE_REFERENCE_COMPARISONS,
            bucket.counter_values("sha"),
            1,
        );
        let [sample] = recording
            .take(&TWEETYPIE_REFERENCE_COMPARISONS.family)
            .try_into()
            .unwrap();
        sample
    }

    #[test]
    fn record_and_counter_labels_match_the_golden_fixture() {
        let tp = tp("drop", "author_is_suspended");
        let vf = outcome(allow());
        let compared = compared(&tp, Some(&vf));
        let bucket = compared.bucket();
        let mut emitted = json!({
            "compare_metric": TWEETYPIE_REFERENCE_COMPARISONS.family.name,
            "compare_labels": TWEETYPIE_REFERENCE_COMPARISONS.family.labels,
            "record": compared.to_json(&bucket, "abc123def456", Some("xai-vf-service-cand--abcde-0")),
        });
        emitted.sort_all_objects();
        crate::pinned::assert_pinned(
            GOLDEN_RECORD,
            &(serde_json::to_string_pretty(&emitted).unwrap() + "\n"),
        );
    }

    #[test]
    fn avoid_wrapped_tweet_interstitial_renders_alike_while_preserving_wire_tp_label() {
        let tp_ti = |ti| {
            let state = TweetFieldsResultState::Found(TweetFieldsResultFound::new(Some(
                FilteredReason::SafetyResult(SafetyResult::new(
                    None,
                    Action::TweetInterstitial(ti),
                )),
            )));
            tp_result(StratoResult::Ok {
                value: Some(GetTweetFieldsResult::new(1, state, None)),
                ttl: -1,
            })
        };
        let avoid = || Some(Avoid::new(None, BrandSafetyRiskLevel::NORMAL, None));
        let shown = |media, engagement| {
            outcome(Verdict::Shown {
                label_interstitial: None,
                media,
                engagement,
            })
        };
        let blur_ti = || TweetInterstitial {
            all_media_visibility_results: Some(ComposedMediaVisibilityActions::new(Box::new(
                MediaInterstitial::BlurredImageInterstitial(BlurredImageInterstitial::new(
                    InterstitialReason::Nudity(true),
                    None,
                    None,
                    None,
                )),
            ))),
            avoid: avoid(),
            ..TweetInterstitial::default()
        };
        let cases = [
            (
                SafetyLevel::DesTweetDetail,
                tp_ti(TweetInterstitial {
                    interstitial: Some(AnyInterstitial::Interstitial(Interstitial::new(
                        InterstitialReason::ContainsNsfwMedia(true),
                        None,
                    ))),
                    avoid: avoid(),
                    ..TweetInterstitial::default()
                }),
                shown(
                    Some(Decided {
                        value: MediaRestriction::NsfwInterstitial,
                        id: RuleId::NsfwHighPrecision,
                        by: "nsfw_high_precision/legacy_interstitial",
                    }),
                    None,
                ),
                ("tweet_interstitial", "contains_nsfw_media"),
                ("suppressed", "contain_nsfw_media"),
                true,
            ),
            (
                SafetyLevel::DesTweetDetail,
                tp_ti(TweetInterstitial {
                    limited_engagements: Some(LimitedEngagements::new(
                        LimitedEngagementReason::StaleTweet(StaleTweet::new()),
                        None,
                        None,
                    )),
                    avoid: avoid(),
                    ..TweetInterstitial::default()
                }),
                shown(
                    None,
                    Some(Decided {
                        value: LimitedEngagement::new(VfLimitedReason::StaleTweet),
                        id: RuleId::StaleTweet,
                        by: "stale_tweet/limited_engagement",
                    }),
                ),
                ("tweet_interstitial", "stale_tweet"),
                ("limited_engagements", "stale_tweet"),
                true,
            ),
            (
                SafetyLevel::TimelineHomePromotedHydration,
                tp_ti(TweetInterstitial {
                    limited_engagements: Some(LimitedEngagements::new(
                        LimitedEngagementReason::ConversationControl(ConversationControl::new()),
                        None,
                        None,
                    )),
                    avoid: avoid(),
                    ..TweetInterstitial::default()
                }),
                shown(
                    None,
                    Some(Decided {
                        value: LimitedEngagement::new(VfLimitedReason::ConversationControl),
                        id: RuleId::LimitRepliesByInvitation,
                        by: "limit_replies_by_invitation/limited_engagement",
                    }),
                ),
                ("tweet_interstitial", "conversation_control"),
                ("limited_engagements", "conversation_control"),
                true,
            ),
            (
                SafetyLevel::TimelineHomePromotedHydration,
                tp_ti(blur_ti()),
                shown(
                    Some(Decided {
                        value: MediaRestriction::MediaInterstitial(VfMediaInterstitial {
                            reason: InterstitialReason::Nudity(true),
                            prompt: None,
                        }),
                        id: RuleId::NsfwHighPrecision,
                        by: "nsfw_high_precision/blur/nudity",
                    }),
                    None,
                ),
                ("tweet_interstitial", "nudity"),
                ("composed_media_visibility_results", "nudity"),
                true,
            ),
            (
                SafetyLevel::TimelineHomePromotedHydration,
                tp_ti(blur_ti()),
                outcome(allow()),
                ("tweet_interstitial", "nudity"),
                ("allow", NONE),
                false,
            ),
        ];
        for (safety_level, tp, vf, (tp_class, tp_reason), (vf_class, vf_reason), alike) in cases {
            let bucket = Compared {
                safety_level,
                ..compared(&tp, Some(&vf))
            }
            .bucket();
            assert_eq!(bucket.tp, pair(tp_class, tp_reason));
            assert_eq!(bucket.vf, pair(vf_class, vf_reason));
            assert_eq!(bucket.renders_alike, alike, "{bucket:?}");
        }
    }
}
