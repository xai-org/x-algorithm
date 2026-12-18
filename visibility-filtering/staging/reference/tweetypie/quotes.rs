use super::{
    get_tweet_fields, tweetypie_request_params, BatchOutcome, Compared, Lens, TpResult,
    TweetypieParams, TweetypieReference, TWEETYPIE_TIMEOUT,
};
use crate::hydration::Hydration;
use crate::models::viewer::Client;
use crate::models::{Placement, RequestViewer, TweetId};
use crate::post_evaluator::PostEvaluation;
use crate::result_label::{label, Class, NONE};
use crate::rules::SafetyLevel;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::time::timeout;
use xai_safety_label_store_proto as sls_pb;
use xai_twittercontext_proto::TwitterContextViewer;

impl Lens {
    fn answer(self, outer: &TpResult) -> TpResult {
        let failed_class: &str = Class::Failed.into();
        match (self, &outer.quoted) {
            (Self::Standalone | Self::Outer, _) => outer.clone(),
            (Self::InnerQuoted | Self::QuotePass, Some(quoted)) => (**quoted).clone(),
            (Self::InnerQuoted | Self::QuotePass, None) => TpResult {
                label: if outer.label.0 == failed_class {
                    outer.label.clone()
                } else {
                    label(Class::Missing, NONE)
                },
                result: None,
                strato_error: outer.strato_error.clone(),
                quoted: None,
            },
        }
    }
}

impl TweetypieReference {
    pub(in crate::staging::reference) fn spawn_entry_comparison(
        self: &Arc<Self>,
        viewer: &RequestViewer,
        safety_level: SafetyLevel,
        outcomes: &[PostEvaluation],
        hydration: &Hydration,
    ) {
        let viewer_id = viewer.id().unwrap_or(0);
        if !self.sample.selects(viewer_id, outcomes) {
            return;
        }
        let Some(entries) = entry_comparisons(safety_level, outcomes, |id| {
            hydration.safety_labels(id).cloned()
        }) else {
            return;
        };
        let client = TwitterContextViewer {
            user_id: viewer_id.cast_signed(),
            ..viewer
                .context()
                .cloned()
                .unwrap_or_else(|| Client::Web.context(None, viewer.country_code()))
        };
        let country_code = viewer.country_code().map(str::to_owned);
        self.detach(safety_level, move |reference| async move {
            reference
                .compare_entries(safety_level, viewer_id, country_code, client, entries)
                .await
        });
    }

    async fn compare_entries(
        &self,
        safety_level: SafetyLevel,
        viewer_id: u64,
        country_code: Option<String>,
        client: TwitterContextViewer,
        entries: EntryComparisons,
    ) -> BatchOutcome {
        let Ok(tp) = timeout(
            TWEETYPIE_TIMEOUT,
            get_tweet_fields(&self.tweetypie, &client, entries.params, &entries.fetched),
        )
        .await
        else {
            return BatchOutcome::TweetypieTimeout;
        };
        let by_id: HashMap<TweetId, &TpResult> = entries.fetched.iter().copied().zip(&tp).collect();
        let answers: Vec<(&Served, TpResult)> = entries
            .served
            .iter()
            .filter_map(|served| Some((served, served.lens.answer(by_id.get(&served.fetched)?))))
            .collect();
        self.record(answers.iter().map(|(served, tp)| Compared {
            safety_level,
            lens: served.lens,
            tweet_id: served.outcome.tweet_id,
            viewer_id,
            country_code: country_code.as_deref(),
            tp,
            vf: Some(&served.outcome),
            safety_labels: served.safety_labels.as_deref(),
        }));
        BatchOutcome::Compared
    }
}

struct Served {
    lens: Lens,
    fetched: TweetId,
    outcome: PostEvaluation,
    safety_labels: Option<Arc<sls_pb::SafetyLabelMap>>,
}

struct EntryComparisons {
    params: TweetypieParams,
    fetched: Vec<TweetId>,
    served: Vec<Served>,
}

fn entry_comparisons(
    safety_level: SafetyLevel,
    outcomes: &[PostEvaluation],
    safety_labels: impl Fn(TweetId) -> Option<Arc<sls_pb::SafetyLabelMap>>,
) -> Option<EntryComparisons> {
    let params = tweetypie_request_params(safety_level)?;
    let outers: HashSet<TweetId> = outcomes
        .iter()
        .filter_map(|outcome| match outcome.placement {
            Placement::InnerQuoted { outer } => Some(outer),
            Placement::Standalone | Placement::RetweetSource => None,
        })
        .collect();
    let mut seen = HashSet::new();
    let mut fetched = Vec::new();
    let mut served = Vec::new();
    for outcome in outcomes {
        let (lens, id) = match outcome.placement {
            Placement::InnerQuoted { outer } => (Lens::InnerQuoted, outer),
            Placement::Standalone if outers.contains(&outcome.tweet_id) => {
                (Lens::Outer, outcome.tweet_id)
            }
            Placement::Standalone => (Lens::Standalone, outcome.tweet_id),
            Placement::RetweetSource => continue,
        };
        if !seen.insert(outcome.key()) {
            continue;
        }
        if !fetched.contains(&id) {
            fetched.push(id);
        }
        let labels = safety_labels(outcome.tweet_id);
        if outcome.quote_pass.is_some() {
            served.push(Served {
                lens: Lens::QuotePass,
                fetched: id,
                outcome: outcome.clone(),
                safety_labels: labels.clone(),
            });
        }
        served.push(Served {
            lens,
            fetched: id,
            outcome: outcome.clone(),
            safety_labels: labels,
        });
    }
    (!served.is_empty()).then_some(EntryComparisons {
        params,
        fetched,
        served,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::{compared, counted, outcome, pair};
    use super::super::{tp_failed, tp_result};
    use super::*;
    use crate::hydration::{Hydrators, Lookup};
    use crate::models::{Decided, DropReason, Evaluation, Verdict, Withholding};
    use crate::quote::{PassOutcome, QuotePass, Rerendered};
    use crate::result_label::Failure;
    use crate::rules::fixtures::allow;
    use crate::rules::{RerenderReason, RuleId};
    use strum::VariantArray;
    use xai_strato::strato_thrift::StratoResult;
    use xai_visibility_filtering::models::FilteredReason as VfFilteredReason;
    use xai_x_thrift::get_tweet_fields::{
        GetTweetFieldsResult, TweetFieldsResultFound, TweetFieldsResultState,
        VISIBILITY_POLICY_NO_FILTERING, VISIBILITY_POLICY_USER_VISIBLE,
    };
    use xai_x_thrift::safety_level::SafetyLevel as ThriftSafetyLevel;
    use xai_x_thrift::safety_result::FilteredReason;
    use xai_x_thrift::tweet_service::TweetFieldsResultFiltered;

    #[test]
    fn a_quote_entry_reads_its_outers_quoted_tweet_result_else_missing_or_the_outers_failure() {
        let found = TweetFieldsResultState::Found(TweetFieldsResultFound::new(None));
        let suspended = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
            FilteredReason::AuthorIsSuspended(true),
        ));
        let outer = |state: &TweetFieldsResultState, quoted| {
            tp_result(StratoResult::Ok {
                value: Some(GetTweetFieldsResult::new(5, state.clone(), quoted)),
                ttl: -1,
            })
        };
        let cases = [
            (
                outer(&found, Some(suspended.clone())),
                Lens::InnerQuoted,
                ("drop", "author_is_suspended"),
            ),
            (
                outer(&found, Some(suspended.clone())),
                Lens::Outer,
                ("allow", "none"),
            ),
            (outer(&found, None), Lens::InnerQuoted, ("missing", "none")),
            (
                outer(&suspended, None),
                Lens::InnerQuoted,
                ("missing", "none"),
            ),
            (
                tp_failed(Failure::RpcError),
                Lens::InnerQuoted,
                ("failed", "rpc_error"),
            ),
        ];
        for (outer, lens, (class, reason)) in cases {
            assert_eq!(
                lens.answer(&outer).label,
                pair(class, reason),
                "{lens:?} {:?}",
                outer.label
            );
        }
    }

    fn entry(tweet_id: u64, placement: Placement) -> PostEvaluation {
        PostEvaluation {
            tweet_id: TweetId(tweet_id),
            placement,
            ..outcome(allow())
        }
    }

    #[test]
    fn compared_levels_select_their_tweetypie_params_and_deduplicate_entries() {
        let quoting = |outer| Placement::InnerQuoted {
            outer: TweetId(outer),
        };
        let mut request = [
            entry(10, Placement::Standalone),
            entry(1, quoting(10)),
            entry(3, Placement::Standalone),
            entry(1, quoting(10)),
            entry(4, Placement::RetweetSource),
            entry(2, quoting(20)),
        ];
        let selected = |level, outcomes: &[PostEvaluation]| {
            entry_comparisons(level, outcomes, |_| None).map(|entries| {
                let served: Vec<_> = entries
                    .served
                    .iter()
                    .map(|served| (served.lens, served.fetched.0, served.outcome.tweet_id.0))
                    .collect();
                (
                    entries.params.safety_level,
                    entries.params.visibility_policy,
                    entries.fetched,
                    served,
                )
            })
        };
        let expected_fetched = vec![TweetId(10), TweetId(3), TweetId(20)];
        let expected_served = vec![
            (Lens::Outer, 10, 10),
            (Lens::InnerQuoted, 10, 1),
            (Lens::Standalone, 3, 3),
            (Lens::InnerQuoted, 20, 2),
        ];
        let compared_levels = [
            (
                SafetyLevel::TimelineHomeHydration,
                ThriftSafetyLevel::TIMELINE_HOME_HYDRATION,
                VISIBILITY_POLICY_USER_VISIBLE,
            ),
            (
                SafetyLevel::TimelineHomePromotedHydration,
                ThriftSafetyLevel::TIMELINE_HOME_PROMOTED_HYDRATION,
                VISIBILITY_POLICY_NO_FILTERING,
            ),
            (
                SafetyLevel::DesTweetDetail,
                ThriftSafetyLevel::DES_TWEET_DETAIL,
                VISIBILITY_POLICY_USER_VISIBLE,
            ),
        ];
        for (level, thrift_level, policy) in compared_levels {
            assert_eq!(
                selected(level, &request),
                Some((
                    thrift_level,
                    policy,
                    expected_fetched.clone(),
                    expected_served.clone(),
                )),
                "{level:?}"
            );
        }
        for &level in SafetyLevel::VARIANTS {
            if !compared_levels
                .iter()
                .any(|&(compared_level, _, _)| compared_level == level)
            {
                assert!(selected(level, &request).is_none(), "{level:?}");
            }
        }
        assert_eq!(
            selected(SafetyLevel::TimelineHomeHydration, &request[2..3]),
            Some((
                ThriftSafetyLevel::TIMELINE_HOME_HYDRATION,
                VISIBILITY_POLICY_USER_VISIBLE,
                vec![TweetId(3)],
                vec![(Lens::Standalone, 3, 3)],
            ))
        );
        request[1].quote_pass = Some(QuotePass {
            outcome: PassOutcome::Passed,
            author_rule: None,
        });
        let lenses: Vec<_> = entry_comparisons(SafetyLevel::DesTweetDetail, &request, |_| None)
            .unwrap()
            .served
            .iter()
            .map(|served| {
                (
                    served.lens,
                    served.outcome.tweet_id.0,
                    served.outcome.quote_pass.is_some(),
                )
            })
            .collect();
        assert_eq!(
            lenses,
            [
                (Lens::Outer, 10, false),
                (Lens::QuotePass, 1, true),
                (Lens::InnerQuoted, 1, true),
                (Lens::Standalone, 3, false),
                (Lens::InnerQuoted, 2, false),
            ]
        );
    }

    #[test]
    fn a_withheld_partial_or_failed_served_entry_is_compared() {
        let suspended = Verdict::Withheld(Decided {
            value: Withholding::Drop(DropReason::Legacy(VfFilteredReason::AuthorIsSuspended)),
            id: RuleId::SuspendedAuthor,
            by: "suspended_author/drop",
        });
        let request = [
            PostEvaluation {
                evaluation: Evaluation::complete(suspended),
                ..entry(1, Placement::Standalone)
            },
            PostEvaluation {
                evaluation: Evaluation::Partial {
                    verdict: allow(),
                    fail_open_defaults: Hydrators::empty(),
                },
                ..entry(2, Placement::Standalone)
            },
            PostEvaluation {
                evaluation: Evaluation::Failed(Lookup::Author),
                ..entry(3, Placement::Standalone)
            },
        ];
        let entries =
            entry_comparisons(SafetyLevel::TimelineHomeHydration, &request, |_| None).unwrap();
        assert_eq!(entries.fetched, [TweetId(1), TweetId(2), TweetId(3)]);
        let tp = TpResult {
            label: pair("allow", NONE),
            result: None,
            strato_error: None,
            quoted: None,
        };
        let vf: Vec<_> = entries
            .served
            .iter()
            .map(|served| {
                Compared {
                    lens: served.lens,
                    ..compared(&tp, Some(&served.outcome))
                }
                .bucket()
                .vf
            })
            .collect();
        assert_eq!(
            vf,
            [
                pair("drop", "author_is_suspended"),
                pair("failed", NONE),
                pair("failed", NONE),
            ]
        );
    }

    #[test]
    fn the_quote_pass_lens_compares_the_pass_result_and_names_its_outcome() {
        let tp = TpResult {
            label: pair("drop", "author_is_suspended"),
            result: None,
            strato_error: None,
            quoted: None,
        };
        let dropped = PassOutcome::Dropped(Rerendered {
            by: RuleId::SuspendedAuthor,
            reason: RerenderReason::AuthorSuspended,
        });
        let pass = |outcome, author_rule| {
            Some(QuotePass {
                outcome,
                author_rule,
            })
        };
        for (quote_pass, lens, vf, quote_pass_label, quoted_tweet_rule) in [
            (
                pass(dropped, Some("suspended_author/drop")),
                Lens::QuotePass,
                pair("drop", "author_is_suspended"),
                "dropped",
                "suspended_author/drop",
            ),
            (
                pass(dropped, Some("suspended_author/drop")),
                Lens::InnerQuoted,
                pair("allow", NONE),
                NONE,
                "suspended_author/drop",
            ),
            (
                pass(PassOutcome::OuterWithheld, Some("suspended_author/drop")),
                Lens::QuotePass,
                pair("missing", NONE),
                "outer_withheld",
                "suspended_author/drop",
            ),
            (
                pass(PassOutcome::FailedOpen, Some("suspended_author/drop")),
                Lens::QuotePass,
                pair("allow", NONE),
                "failed_open",
                "suspended_author/drop",
            ),
            (
                pass(PassOutcome::Unquoted, Some("suspended_author/drop")),
                Lens::QuotePass,
                pair("allow", NONE),
                "unquoted",
                "suspended_author/drop",
            ),
            (
                pass(PassOutcome::Passed, None),
                Lens::InnerQuoted,
                pair("allow", NONE),
                NONE,
                NONE,
            ),
            (None, Lens::InnerQuoted, pair("allow", NONE), NONE, NONE),
        ] {
            let inner = PostEvaluation {
                placement: Placement::InnerQuoted { outer: TweetId(7) },
                quote_pass,
                ..outcome(allow())
            };
            let compared = Compared {
                lens,
                ..compared(&tp, Some(&inner))
            };
            let bucket = compared.bucket();
            assert_eq!(
                (&bucket.vf, bucket.quote_pass, bucket.quoted_tweet_rule),
                (&vf, quote_pass_label, quoted_tweet_rule),
                "{lens:?} {:?}",
                quote_pass.map(|p| p.outcome)
            );
            assert_eq!(counted(&bucket).label("quote_pass"), Some(quote_pass_label));
            assert_eq!(
                counted(&bucket).label("quoted_tweet_rule"),
                Some(quoted_tweet_rule)
            );
            let json = compared.to_json(&bucket, "sha", None);
            assert_eq!(json["quote_pass"], quote_pass_label);
            assert_eq!(json["quoted_tweet_rule"], quoted_tweet_rule);
        }
    }
}
