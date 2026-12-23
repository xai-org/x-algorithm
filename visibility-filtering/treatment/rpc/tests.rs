use super::*;
use crate::result_label::{label, state_label, Class, NONE};
use crate::rules::fixtures::{allow, dropped};
use xai_visibility_filtering::models::FilteredReason;
use xai_x_thrift::safety_result::FilteredReason as ThriftFilteredReason;
use xai_x_thrift::tweet_service::{TweetFieldsResultFiltered, TweetFieldsResultFound};

#[test]
fn decided_by_names_the_deciding_rule_or_why_the_rules_never_ran() {
    use crate::hydration::{Hydrator, Hydrators};
    let suspended = dropped(FilteredReason::AuthorIsSuspended, "rule");
    for (evaluation, rule) in [
        (Evaluation::complete(allow()), None),
        (Evaluation::complete(suspended.clone()), Some("rule")),
        (
            Evaluation::Partial {
                verdict: suspended,
                fail_open_defaults: Hydrators::of(Hydrator::Follows),
            },
            Some("rule"),
        ),
        (Evaluation::NotFound(Lookup::Author), Some("not_found")),
        (Evaluation::Failed(Lookup::Tweet), Some("lookup_failed")),
    ] {
        assert_eq!(decided_by(evaluation.verdict()), rule, "{evaluation:?}");
    }
}

#[test]
fn dashboard_generator_pins_the_verdict_mix_labels() {
    use strum::VariantArray;
    let emitted: std::collections::BTreeSet<String> = VerdictAction::VARIANTS
        .iter()
        .map(|&action| <&str>::from(action).to_owned())
        .collect();
    let dashboard = crate::pinned::dashboard_tuple("FT_VERDICT_ACTIONS");
    assert_eq!(dashboard, emitted);
}

#[test]
fn each_evaluation_sends_and_labels_as_vf_counts_it() {
    use crate::hydration::{Hydrator, Hydrators};
    let shown = TweetFieldsResultState::Found(TweetFieldsResultFound::new(None));
    let suspended = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
        ThriftFilteredReason::AuthorIsSuspended(true),
    ));
    let not_found =
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(false, false, None));
    let cases = [
        (
            Evaluation::complete(allow()),
            Some(&shown),
            ("allow", "none"),
        ),
        (
            Evaluation::complete(dropped(FilteredReason::AuthorIsSuspended, "rule")),
            Some(&suspended),
            ("drop", "author_is_suspended"),
        ),
        (
            Evaluation::Partial {
                verdict: dropped(FilteredReason::AuthorIsSuspended, "rule"),
                fail_open_defaults: Hydrators::of(Hydrator::Follows),
            },
            None,
            ("failed", "none"),
        ),
        (
            Evaluation::NotFound(Lookup::Author),
            Some(&not_found),
            ("not_found", "none"),
        ),
        (Evaluation::Failed(Lookup::Tweet), None, ("failed", "none")),
    ];
    let policies = LimitedActionsPolicies::default();
    let level = SafetyLevel::TimelineHomeHydration;
    for (evaluation, sent, (class, reason)) in &cases {
        let state = evaluate_tweets_state(evaluation, level, Placement::Standalone, &policies);
        assert_eq!(state.as_ref(), *sent, "{evaluation:?}");
        assert_eq!(
            state.map_or_else(|| label(Class::Failed, NONE), |state| state_label(&state)),
            ((*class).to_owned(), (*reason).to_owned()),
            "{evaluation:?}"
        );
    }
}

#[test]
fn every_evaluation_arm_obeys_each_rpcs_failure_and_projection_contract() {
    use crate::hydration::{Hydrator, Hydrators};
    use crate::models::{Placement, TweetId};
    use crate::rules::fixtures::fosnr;
    use strum::VariantArray;
    use vf_pb::notification_visibility_result::Outcome as NotifOutcome;
    use vf_pb::search_visibility_result::Outcome as SearchOutcome;

    let verdicts = [
        allow(),
        dropped(FilteredReason::AuthorIsSuspended, "suspended_author/drop"),
        fosnr(
            true,
            false,
            "fosnr_abuse_insults_follower/soft_intervention/abuse",
        ),
    ];
    let policies = LimitedActionsPolicies::default();
    let level = SafetyLevel::TimelineHomeHydration;
    let mut evaluations = Vec::new();
    for verdict in &verdicts {
        for defaults in [Hydrators::empty(), Hydrators::of(Hydrator::Follows)] {
            evaluations.push(Evaluation::Complete {
                verdict: verdict.clone(),
                fail_open_defaults: defaults,
            });
            evaluations.push(Evaluation::Partial {
                verdict: verdict.clone(),
                fail_open_defaults: defaults,
            });
        }
    }
    for &lookup in Lookup::VARIANTS {
        evaluations.push(Evaluation::NotFound(lookup));
        evaluations.push(Evaluation::Failed(lookup));
    }
    for deletion in [Deletion::Deleted, Deletion::BounceDeleted] {
        evaluations.push(Evaluation::Deleted(deletion));
    }

    for evaluation in &evaluations {
        let outcome =
            evaluate_tweets_outcome(Some(evaluation), level, Placement::Standalone, &policies);
        let expects_thrift = matches!(
            evaluation,
            Evaluation::Complete { .. } | Evaluation::NotFound(_) | Evaluation::Deleted(_)
        );
        assert_eq!(
            matches!(outcome, TweetEvaluationOutcome::ResultStateThriftCompact(_)),
            expects_thrift,
            "EvaluateTweets outcome mismatch for {evaluation:?}"
        );
        assert_eq!(
            matches!(outcome, TweetEvaluationOutcome::Failed(_)),
            !expects_thrift,
            "EvaluateTweets failure mismatch for {evaluation:?}"
        );

        let filter_row = filter_tweets_result(&PostEvaluation {
            tweet_id: TweetId(1),
            placement: Placement::Standalone,
            source_tweet_id: None,
            evaluation: evaluation.clone(),
            quote_pass: None,
        });
        assert!(
            filter_row.action.is_some(),
            "FilterTweets always sets action"
        );
        if matches!(
            evaluation,
            Evaluation::NotFound(_) | Evaluation::Deleted(_) | Evaluation::Failed(_)
        ) {
            assert_eq!(
                filter_row.action.and_then(|action| action.kind),
                Some(vf_pb::action::Kind::Drop(vf_pb::DropReason {})),
                "{evaluation:?}"
            );
        }

        let (notif, _) = notification_result(Some(evaluation));
        match evaluation {
            Evaluation::Complete {
                verdict,
                fail_open_defaults,
            }
            | Evaluation::Partial {
                verdict,
                fail_open_defaults,
            } if fail_open_defaults.is_empty() => match verdict {
                Verdict::Withheld(_) => {
                    assert!(matches!(notif.outcome, Some(NotifOutcome::Dropped(_))));
                }
                Verdict::Fosnr(_) | Verdict::Shown { .. } => {
                    assert!(matches!(notif.outcome, Some(NotifOutcome::Allowed(_))));
                }
            },
            Evaluation::NotFound(_) | Evaluation::Deleted(_) => {
                assert!(matches!(notif.outcome, Some(NotifOutcome::Dropped(_))));
            }
            Evaluation::Complete { .. } | Evaluation::Partial { .. } | Evaluation::Failed(_) => {
                assert!(matches!(notif.outcome, Some(NotifOutcome::Failed(_))));
            }
        }

        let search = search_result(evaluation);
        match evaluation {
            Evaluation::Complete { verdict, .. } => match verdict {
                Verdict::Withheld(_) => {
                    assert!(matches!(search.outcome, Some(SearchOutcome::Dropped(_))));
                }
                Verdict::Fosnr(_) | Verdict::Shown { .. } => {
                    assert!(matches!(search.outcome, Some(SearchOutcome::Allowed(_))));
                }
            },
            Evaluation::NotFound(Lookup::Tweet | Lookup::SharedTweet) | Evaluation::Deleted(_) => {
                assert!(matches!(search.outcome, Some(SearchOutcome::NotFound(_))));
            }
            Evaluation::NotFound(Lookup::Author | Lookup::SharedAuthor) => {
                assert_eq!(
                    search.outcome,
                    Some(SearchOutcome::Dropped(vf_pb::SearchDropped {
                        reason: Some(SearchDropReason::AuthorInactive.into()),
                    }))
                );
            }
            Evaluation::Partial { .. } | Evaluation::Failed(_) => {
                assert!(matches!(search.outcome, Some(SearchOutcome::Failed(_))));
            }
        }
    }
    assert!(matches!(
        notification_result(None).0.outcome,
        Some(NotifOutcome::Failed(_))
    ));
}

fn assert_drop_reason_table<R>(
    name: &str,
    table: &[(RuleId, R)],
    levels: &[SafetyLevel],
    unique_reasons: bool,
    outside_table: &[R],
) where
    R: Copy + Eq + std::fmt::Debug + TryFrom<i32> + Into<i32>,
{
    use std::collections::BTreeSet;

    let mut mapped_rules: Vec<RuleId> = Vec::new();
    let mut mapped_reasons: BTreeSet<i32> = BTreeSet::new();
    for &(id, reason) in table {
        assert!(
            !mapped_rules.contains(&id),
            "duplicate RuleId {id:?} in {name}"
        );
        mapped_rules.push(id);
        let inserted = mapped_reasons.insert(reason.into());
        if unique_reasons {
            assert!(inserted, "duplicate drop reason {reason:?} in {name}");
        }
    }

    let wired: Vec<RuleId> = levels
        .iter()
        .flat_map(|level| level.wired_rule_ids())
        .collect();
    for &id in &mapped_rules {
        assert!(
            wired.contains(&id),
            "{name} maps {id:?}, which none of {levels:?} wire"
        );
    }

    for raw in 0..=100 {
        let Ok(reason) = R::try_from(raw) else {
            continue;
        };
        let in_table = mapped_reasons.contains(&raw);
        if outside_table.contains(&reason) {
            assert!(!in_table, "{reason:?} is handled outside {name}");
        } else {
            assert!(in_table, "{reason:?} must be mapped in {name}");
        }
    }
}

#[test]
fn drop_reason_tables_cover_every_proto_reason_and_wired_rule() {
    use crate::rules::{LevelSpec, Rpc};
    use strum::VariantArray;

    let notification_levels: Vec<SafetyLevel> = SafetyLevel::VARIANTS
        .iter()
        .copied()
        .filter(|level| matches!(level.spec(), LevelSpec::Notifications { .. }))
        .collect();
    assert!(!notification_levels.is_empty());
    assert_drop_reason_table(
        "NOTIFICATION_DROP_REASONS",
        &NOTIFICATION_DROP_REASONS,
        &notification_levels,
        true,
        &[
            NotificationDropReason::Unspecified,
            NotificationDropReason::ActorNotFound,
            NotificationDropReason::PostNotFound,
        ],
    );

    let search_levels: Vec<SafetyLevel> = SafetyLevel::VARIANTS
        .iter()
        .copied()
        .filter(|level| level.is_carried_by(Rpc::FilterSearch))
        .collect();
    assert!(!search_levels.is_empty());
    let search_wired: Vec<RuleId> = search_levels
        .iter()
        .flat_map(|level| level.wired_rule_ids())
        .collect();
    let search_table: Vec<(RuleId, SearchDropReason)> = RuleId::VARIANTS
        .iter()
        .copied()
        .filter_map(|id| {
            let reason = search_drop_reason(id);
            let is_wired = search_wired.contains(&id);
            assert_eq!(
                reason.is_some(),
                is_wired,
                "search_drop_reason({id:?}) = {reason:?} disagrees with search wiring ({is_wired})"
            );
            reason.map(|reason| (id, reason))
        })
        .collect();
    assert_drop_reason_table(
        "search_drop_reason",
        &search_table,
        &search_levels,
        false,
        &[],
    );

    for level in &search_levels {
        for id in level.wired_rule_ids() {
            if <&str>::from(id).starts_with("safe_search_") {
                assert_eq!(
                    search_drop_reason(id),
                    Some(SearchDropReason::SafeSearch),
                    "{id:?} wired on {level:?} must map to SearchDropReason::SafeSearch"
                );
            }
        }
    }
}

#[test]
fn static_evaluate_tweets_outcomes_match_compact_serialization_byte_for_byte() {
    use crate::rules::fixtures::legacy_interstitial;

    let policies = LimitedActionsPolicies::default();
    let level = SafetyLevel::TimelineHomeHydration;
    let evaluations = [
        Evaluation::complete(allow()),
        Evaluation::complete(legacy_interstitial("nsfw_account/legacy_interstitial")),
        Evaluation::complete(dropped(FilteredReason::TweetIsBounced, "bounce/drop")),
        Evaluation::complete(dropped(FilteredReason::AuthorBlockViewer, "block/drop")),
        Evaluation::complete(dropped(FilteredReason::AuthorIsProtected, "protected/drop")),
        Evaluation::complete(dropped(FilteredReason::AuthorIsSuspended, "suspended/drop")),
        Evaluation::complete(dropped(FilteredReason::ExclusiveTweet, "exclusive/drop")),
        Evaluation::NotFound(Lookup::Tweet),
        Evaluation::Deleted(Deletion::Deleted),
        Evaluation::Deleted(Deletion::BounceDeleted),
    ];
    for evaluation in &evaluations {
        let state =
            evaluate_tweets_state(evaluation, level, Placement::Standalone, &policies).unwrap();
        let expected = TweetEvaluationOutcome::ResultStateThriftCompact(
            xai_x_thrift::serialize_compact(&state).unwrap().into(),
        );
        assert_eq!(
            evaluate_tweets_outcome(Some(evaluation), level, Placement::Standalone, &policies),
            expected,
            "{evaluation:?}"
        );
    }

    for reason in [
        RerenderReason::AuthorDeactivated,
        RerenderReason::AuthorInactive,
        RerenderReason::AuthorSuspended,
        RerenderReason::AuthorBlocksViewer,
        RerenderReason::AuthorProtected,
        RerenderReason::Unspecified,
        RerenderReason::Tombstone(TombstoneReason::Unspecified),
        RerenderReason::Tombstone(TombstoneReason::DeactivatedAuthor),
        RerenderReason::Tombstone(TombstoneReason::SuspendedAuthor),
        RerenderReason::Tombstone(TombstoneReason::ProtectedAuthor),
    ] {
        let expected = TweetEvaluationOutcome::ResultStateThriftCompact(
            xai_x_thrift::serialize_compact(&crate::treatment::rerendered_state(reason))
                .unwrap()
                .into(),
        );
        let rerendered = Rerendered {
            by: RuleId::SuspendedAuthor,
            reason,
        };
        assert_eq!(rerendered_outcome(&rerendered), expected, "{reason:?}");
    }

    let focal = SafetyLevel::ConversationFocalTweet;
    let inner = Placement::InnerQuoted {
        outer: crate::models::TweetId(9),
    };
    let deleted = Evaluation::Deleted(Deletion::Deleted);
    let bounce_deleted = Evaluation::Deleted(Deletion::BounceDeleted);
    let deleted_tombstone_state = |bounce_deleted, reason| {
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(
            true,
            bounce_deleted,
            Some(ThriftFilteredReason::SafetyResult(ThriftSafetyResult::new(
                None,
                Action::Tombstone(Tombstone::new(Some(reason), None)),
            ))),
        ))
    };
    assert_eq!(
        evaluate_tweets_state(&deleted, focal, Placement::Standalone, &policies),
        Some(TweetFieldsResultState::NotFound(
            TweetFieldsResultNotFound::new(true, false, None),
        )),
    );
    assert_eq!(
        evaluate_tweets_state(&deleted, focal, inner, &policies),
        Some(deleted_tombstone_state(
            false,
            ThriftTombstoneReason::DELETED,
        )),
    );
    for placement in [Placement::Standalone, inner] {
        assert_eq!(
            evaluate_tweets_state(&bounce_deleted, focal, placement, &policies),
            Some(deleted_tombstone_state(
                true,
                ThriftTombstoneReason::BOUNCE_DELETED,
            )),
        );
    }
    for (evaluation, placement) in [
        (&deleted, Placement::Standalone),
        (&deleted, inner),
        (&bounce_deleted, Placement::Standalone),
        (&bounce_deleted, inner),
    ] {
        let state = evaluate_tweets_state(evaluation, focal, placement, &policies).unwrap();
        let expected = TweetEvaluationOutcome::ResultStateThriftCompact(
            xai_x_thrift::serialize_compact(&state).unwrap().into(),
        );
        assert_eq!(
            evaluate_tweets_outcome(Some(evaluation), focal, placement, &policies),
            expected,
            "{evaluation:?} {placement:?}"
        );
    }
}
