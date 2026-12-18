use super::thrift::{rerendered_state, thrift_result_state};
use crate::hydration::{Hydrators, Lookup};
use crate::models::{
    Decided, Deletion, DropReason, Evaluation, MediaRestriction, Verdict, VerdictAction,
    Withholding,
};
use crate::params::LimitedActionsPolicies;
use crate::post_evaluator::PostEvaluation;
use crate::quote::Rerendered;
use crate::rules::{RerenderReason, RuleId, SafetyLevel};
use prost::bytes::Bytes;
use std::sync::LazyLock;
use vf_pb::tweet_evaluation::Outcome as TweetEvaluationOutcome;
use vf_pb::{NotificationDropReason, SearchDropReason};
use xai_visibility_filtering::models::FilteredReason;
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::tweet_service::{TweetFieldsResultNotFound, TweetFieldsResultState};

pub(crate) fn proto_action(verdict: &Verdict) -> (vf_pb::Action, Option<vf_pb::FilteredReason>) {
    let (kind, filtered_reason) = match verdict {
        Verdict::Withheld(Decided {
            value: Withholding::Drop(reason),
            ..
        }) => (
            vf_pb::action::Kind::Drop(vf_pb::DropReason {}),
            Some(reason.legacy().clone().into()),
        ),
        Verdict::Withheld(Decided {
            value: Withholding::Tombstone(_),
            ..
        }) => (
            vf_pb::action::Kind::Drop(vf_pb::DropReason {}),
            Some(FilteredReason::UnspecifiedReason.into()),
        ),
        Verdict::Shown {
            label_interstitial: None | Some(_),
            media: Some(_),
            engagement: None | Some(_),
        } => (
            vf_pb::action::Kind::Interstitial(true),
            Some(FilteredReason::ContainNsfwMedia.into()),
        ),
        Verdict::Fosnr(_)
        | Verdict::Shown {
            label_interstitial: None | Some(_),
            media: None,
            engagement: None | Some(_),
        } => (vf_pb::action::Kind::Allow(true), None),
    };
    (vf_pb::Action { kind: Some(kind) }, filtered_reason)
}

pub(crate) fn verdict_action(verdict: &Verdict) -> VerdictAction {
    match verdict {
        Verdict::Withheld(decided) => decided.value.kind().verdict_action(),
        Verdict::Fosnr(decided) => decided.value.kind().verdict_action(),
        Verdict::Shown {
            label_interstitial: None,
            media: None,
            engagement: None,
        } => VerdictAction::Allow,
        Verdict::Shown {
            label_interstitial: None,
            media: Some(_),
            engagement: None,
        } => VerdictAction::Interstitial,
        Verdict::Shown {
            label_interstitial: None,
            media: None,
            engagement: Some(_),
        } => VerdictAction::LimitedEngagement,
        Verdict::Shown { .. } => VerdictAction::TweetInterstitial,
    }
}

pub(crate) fn decided_rows(
    verdict: &Verdict,
) -> impl Iterator<Item = (&'static str, VerdictAction)> {
    verdict
        .decided()
        .map(|(kind, by)| (by, kind.verdict_action()))
}

pub(crate) fn decided_by(verdict: &Verdict) -> Option<&'static str> {
    decided_rows(verdict).next().map(|(rule, _)| rule)
}

pub(crate) fn filter_tweets_result(evaluated: &PostEvaluation) -> vf_pb::TweetVisibilityResult {
    let (action, filtered_reason) = proto_action(evaluated.evaluation.verdict());
    vf_pb::TweetVisibilityResult {
        tweet_id: evaluated.tweet_id.0,
        action: Some(action),
        filtered_reason,
    }
}

#[expect(
    clippy::expect_used,
    reason = "constant Thrift structs always serialize into an in-memory buffer"
)]
fn static_compact(state: &TweetFieldsResultState) -> Box<[u8]> {
    xai_x_thrift::serialize_compact(state)
        .expect("static TweetFieldsResultState compact encoding succeeds")
        .into_boxed_slice()
}

struct StaticOutcomes {
    allow: Box<[u8]>,
    not_found: Box<[u8]>,
    deleted: Box<[u8]>,
    bounce_deleted: Box<[u8]>,
    nsfw_interstitial: Box<[u8]>,
    drop_bounced: Box<[u8]>,
    drop_author_blocks_viewer: Box<[u8]>,
    drop_author_protected: Box<[u8]>,
    drop_author_suspended: Box<[u8]>,
    rerender_deactivated: Box<[u8]>,
    rerender_inactive: Box<[u8]>,
    rerender_unspecified: Box<[u8]>,
}

static STATIC_OUTCOMES: LazyLock<StaticOutcomes> = LazyLock::new(|| {
    let policies = LimitedActionsPolicies::default();
    let level = SafetyLevel::TimelineHomeHydration;
    #[expect(
        clippy::expect_used,
        reason = "Complete, NotFound and Deleted evaluations always produce a TweetFieldsResultState"
    )]
    let from_eval = |evaluation: &Evaluation| {
        let state = evaluate_tweets_state(evaluation, level, &policies)
            .expect("static Evaluation produces a TweetFieldsResultState");
        static_compact(&state)
    };
    let complete = |verdict: Verdict| {
        from_eval(&Evaluation::Complete {
            verdict,
            fail_open_defaults: Hydrators::empty(),
        })
    };
    let drop_legacy = |reason: FilteredReason| {
        complete(Verdict::Withheld(Decided {
            value: Withholding::Drop(DropReason::Legacy(reason)),
            id: RuleId::FilterAll,
            by: "",
        }))
    };
    let rerender = |reason: RerenderReason| static_compact(&rerendered_state(reason));
    StaticOutcomes {
        allow: complete(Verdict::Shown {
            label_interstitial: None,
            media: None,
            engagement: None,
        }),
        not_found: from_eval(&Evaluation::NotFound(Lookup::Tweet)),
        deleted: from_eval(&Evaluation::Deleted(Deletion::Deleted)),
        bounce_deleted: from_eval(&Evaluation::Deleted(Deletion::BounceDeleted)),
        nsfw_interstitial: complete(Verdict::Shown {
            label_interstitial: None,
            media: Some(Decided {
                value: MediaRestriction::NsfwInterstitial,
                id: RuleId::FilterAll,
                by: "",
            }),
            engagement: None,
        }),
        drop_bounced: drop_legacy(FilteredReason::TweetIsBounced),
        drop_author_blocks_viewer: drop_legacy(FilteredReason::AuthorBlockViewer),
        drop_author_protected: drop_legacy(FilteredReason::AuthorIsProtected),
        drop_author_suspended: drop_legacy(FilteredReason::AuthorIsSuspended),
        rerender_deactivated: rerender(RerenderReason::AuthorDeactivated),
        rerender_inactive: rerender(RerenderReason::AuthorInactive),
        rerender_unspecified: rerender(RerenderReason::Unspecified),
    }
});

fn static_outcome(bytes: &'static [u8]) -> TweetEvaluationOutcome {
    TweetEvaluationOutcome::ResultStateThriftCompact(Bytes::from_static(bytes))
}

pub(crate) fn evaluate_tweets_outcome(
    evaluation: Option<&Evaluation>,
    level: SafetyLevel,
    policies: &LimitedActionsPolicies,
) -> TweetEvaluationOutcome {
    let Some(evaluation) = evaluation else {
        return TweetEvaluationOutcome::Failed(vf_pb::Failed {});
    };
    match evaluation {
        Evaluation::Complete {
            verdict:
                Verdict::Shown {
                    label_interstitial: None,
                    media: None,
                    engagement: None,
                },
            ..
        } => static_outcome(&STATIC_OUTCOMES.allow),
        Evaluation::Complete {
            verdict:
                Verdict::Shown {
                    label_interstitial: None,
                    media:
                        Some(Decided {
                            value: MediaRestriction::NsfwInterstitial,
                            ..
                        }),
                    engagement: None,
                },
            ..
        } => static_outcome(&STATIC_OUTCOMES.nsfw_interstitial),
        Evaluation::Complete {
            verdict:
                Verdict::Withheld(Decided {
                    value: Withholding::Drop(DropReason::Legacy(legacy)),
                    ..
                }),
            ..
        } => match legacy {
            FilteredReason::TweetIsBounced => static_outcome(&STATIC_OUTCOMES.drop_bounced),
            FilteredReason::AuthorBlockViewer => {
                static_outcome(&STATIC_OUTCOMES.drop_author_blocks_viewer)
            }
            FilteredReason::AuthorIsProtected => {
                static_outcome(&STATIC_OUTCOMES.drop_author_protected)
            }
            FilteredReason::AuthorIsSuspended => {
                static_outcome(&STATIC_OUTCOMES.drop_author_suspended)
            }
            FilteredReason::ContainNsfwMedia
            | FilteredReason::PossiblyUndesirable
            | FilteredReason::UnspecifiedReason
            | FilteredReason::AuthorAccountIsInactive
            | FilteredReason::AuthorIsUnsafe
            | FilteredReason::ReportedTweet
            | FilteredReason::TweetMatchesViewerMutedKeyword(_)
            | FilteredReason::SafetyResult(_)
            | FilteredReason::AuthorIsDeactivated
            | FilteredReason::ViewerMutesAuthor
            | FilteredReason::TweetIsNullcast
            | FilteredReason::ExclusiveTweet
            | FilteredReason::ViewerBlocksAuthor => {
                encoded_outcome(evaluate_tweets_state(evaluation, level, policies))
            }
        },
        Evaluation::NotFound(_) => static_outcome(&STATIC_OUTCOMES.not_found),
        Evaluation::Deleted(Deletion::Deleted) => static_outcome(&STATIC_OUTCOMES.deleted),
        Evaluation::Deleted(Deletion::BounceDeleted) => {
            static_outcome(&STATIC_OUTCOMES.bounce_deleted)
        }
        Evaluation::Partial { .. } | Evaluation::Failed(_) => {
            TweetEvaluationOutcome::Failed(vf_pb::Failed {})
        }
        Evaluation::Complete { .. } => {
            encoded_outcome(evaluate_tweets_state(evaluation, level, policies))
        }
    }
}

pub(crate) fn rerendered_outcome(rerendered: &Rerendered) -> TweetEvaluationOutcome {
    let bytes: &'static [u8] = match rerendered.reason {
        RerenderReason::AuthorDeactivated => &STATIC_OUTCOMES.rerender_deactivated,
        RerenderReason::AuthorInactive => &STATIC_OUTCOMES.rerender_inactive,
        RerenderReason::AuthorSuspended => &STATIC_OUTCOMES.drop_author_suspended,
        RerenderReason::AuthorBlocksViewer => &STATIC_OUTCOMES.drop_author_blocks_viewer,
        RerenderReason::AuthorProtected => &STATIC_OUTCOMES.drop_author_protected,
        RerenderReason::Unspecified => &STATIC_OUTCOMES.rerender_unspecified,
    };
    static_outcome(bytes)
}

fn encoded_outcome(state: Option<TweetFieldsResultState>) -> TweetEvaluationOutcome {
    match state.map(|state| xai_x_thrift::serialize_compact(&state)) {
        Some(Ok(bytes)) => TweetEvaluationOutcome::ResultStateThriftCompact(bytes.into()),
        Some(Err(_)) | None => TweetEvaluationOutcome::Failed(vf_pb::Failed {}),
    }
}

pub(crate) fn evaluate_tweets_state(
    evaluation: &Evaluation,
    level: SafetyLevel,
    policies: &LimitedActionsPolicies,
) -> Option<TweetFieldsResultState> {
    match evaluation {
        Evaluation::Complete { verdict, .. } => Some(thrift_result_state(verdict, level, policies)),
        Evaluation::NotFound(_) => Some(TweetFieldsResultState::NotFound(
            TweetFieldsResultNotFound::new(false, false, None),
        )),
        Evaluation::Deleted(deletion) => Some(TweetFieldsResultState::NotFound(
            TweetFieldsResultNotFound::new(true, *deletion == Deletion::BounceDeleted, None),
        )),
        Evaluation::Partial { .. } | Evaluation::Failed(_) => None,
    }
}

pub(crate) fn notification_result(
    evaluation: Option<&Evaluation>,
) -> (
    vf_pb::NotificationVisibilityResult,
    (&'static str, &'static str),
) {
    use vf_pb::notification_visibility_result::Outcome;
    let dropped = |reason: NotificationDropReason| {
        (
            Outcome::Dropped(vf_pb::Dropped {
                reason: Some(reason.into()),
            }),
            ("dropped", notification_reason_label(reason)),
        )
    };
    let (outcome, labels) = match evaluation {
        Some(
            Evaluation::Complete {
                verdict,
                fail_open_defaults,
            }
            | Evaluation::Partial {
                verdict,
                fail_open_defaults,
            },
        ) if fail_open_defaults.is_empty() => match verdict {
            Verdict::Withheld(Decided { id, .. }) => dropped(notification_drop_reason(*id)),
            Verdict::Fosnr(_) | Verdict::Shown { .. } => {
                (Outcome::Allowed(vf_pb::Allowed {}), ("allowed", "none"))
            }
        },
        Some(Evaluation::NotFound(Lookup::Author | Lookup::SharedAuthor)) => {
            dropped(NotificationDropReason::ActorNotFound)
        }
        Some(
            Evaluation::NotFound(Lookup::Tweet | Lookup::SharedTweet) | Evaluation::Deleted(_),
        ) => dropped(NotificationDropReason::PostNotFound),
        Some(Evaluation::Complete { .. } | Evaluation::Partial { .. } | Evaluation::Failed(_))
        | None => (Outcome::Failed(vf_pb::Failed {}), ("failed", "none")),
    };
    (
        vf_pb::NotificationVisibilityResult {
            outcome: Some(outcome),
        },
        labels,
    )
}

const NOTIFICATION_DROP_REASONS: [(RuleId, NotificationDropReason); 5] = [
    (
        RuleId::SuspendedAuthor,
        NotificationDropReason::ActorSuspended,
    ),
    (
        RuleId::ProtectedAuthor,
        NotificationDropReason::ActorProtected,
    ),
    (
        RuleId::ViewerBlocksAuthor,
        NotificationDropReason::RecipientBlocksActor,
    ),
    (
        RuleId::ViewerMutesAuthor,
        NotificationDropReason::RecipientMutesActor,
    ),
    (RuleId::MutedKeyword, NotificationDropReason::MutedKeyword),
];

fn notification_drop_reason(rule: RuleId) -> NotificationDropReason {
    NOTIFICATION_DROP_REASONS
        .iter()
        .find(|&&(id, _)| id == rule)
        .map_or(NotificationDropReason::Unspecified, |&(_, reason)| reason)
}

pub(crate) fn notification_reason_label(reason: NotificationDropReason) -> &'static str {
    match reason {
        NotificationDropReason::Unspecified => "unspecified",
        NotificationDropReason::ActorNotFound => "actor_not_found",
        NotificationDropReason::ActorSuspended => "actor_suspended",
        NotificationDropReason::ActorProtected => "actor_protected",
        NotificationDropReason::RecipientBlocksActor => "recipient_blocks_actor",
        NotificationDropReason::RecipientMutesActor => "recipient_mutes_actor",
        NotificationDropReason::PostNotFound => "post_not_found",
        NotificationDropReason::MutedKeyword => "muted_keyword",
    }
}

pub(crate) fn search_result(evaluation: &Evaluation) -> vf_pb::SearchVisibilityResult {
    use vf_pb::search_visibility_result::Outcome;
    let dropped = |reason: SearchDropReason| {
        Outcome::Dropped(vf_pb::SearchDropped {
            reason: Some(reason.into()),
        })
    };
    let outcome = match evaluation {
        Evaluation::Complete { verdict, .. } => match verdict {
            Verdict::Withheld(Decided { id, .. }) => dropped(search_drop_reason(*id)),
            Verdict::Fosnr(_) | Verdict::Shown { .. } => Outcome::Allowed(vf_pb::Allowed {}),
        },
        Evaluation::NotFound(Lookup::Tweet | Lookup::SharedTweet) | Evaluation::Deleted(_) => {
            Outcome::NotFound(vf_pb::NotFound {})
        }
        Evaluation::NotFound(Lookup::Author | Lookup::SharedAuthor) => {
            dropped(SearchDropReason::AuthorInactive)
        }
        Evaluation::Partial { .. } | Evaluation::Failed(_) => Outcome::Failed(vf_pb::Failed {}),
    };
    vf_pb::SearchVisibilityResult {
        outcome: Some(outcome),
    }
}

const SEARCH_DROP_REASONS: [(RuleId, SearchDropReason); 41] = [
    (RuleId::SuspendedAuthor, SearchDropReason::AuthorInactive),
    (RuleId::DeactivatedAuthor, SearchDropReason::AuthorInactive),
    (RuleId::ErasedAuthor, SearchDropReason::AuthorInactive),
    (RuleId::OffboardedAuthor, SearchDropReason::AuthorInactive),
    (RuleId::ProtectedAuthor, SearchDropReason::AuthorProtected),
    (
        RuleId::SearchViewerBlocksAuthor,
        SearchDropReason::ViewerBlocksAuthor,
    ),
    (
        RuleId::SearchViewerMutesAuthor,
        SearchDropReason::ViewerMutesAuthor,
    ),
    (
        RuleId::SafeSearchNsfwAdminAuthor,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwUserAuthor,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwHighPrecisionUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwHighRecallUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwAvatarUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwBannerUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwTextUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchAbusiveHighRecallUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNotGraduatedUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchDownrankSpamReplyUserLabel,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwAdminTweetFlag,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwUserTweetFlag,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwHighPrecision,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwHighRecall,
        SearchDropReason::SafeSearch,
    ),
    (RuleId::SafeSearchNsfwText, SearchDropReason::SafeSearch),
    (
        RuleId::SafeSearchNsfwTextHighPrecision,
        SearchDropReason::SafeSearch,
    ),
    (RuleId::SafeSearchNsfwVideo, SearchDropReason::SafeSearch),
    (
        RuleId::SafeSearchNsfwCardImage,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchNsfwReportedHeuristics,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchGoreAndViolenceHighPrecision,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchGoreAndViolenceReportedHeuristics,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchGoreAndViolenceTopicHighRecall,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchGoreAndViolence,
        SearchDropReason::SafeSearch,
    ),
    (RuleId::SafeSearchAbusive, SearchDropReason::SafeSearch),
    (
        RuleId::SafeSearchBystanderAbusive,
        SearchDropReason::SafeSearch,
    ),
    (
        RuleId::SafeSearchDownrankSpamReply,
        SearchDropReason::SafeSearch,
    ),
    (RuleId::SafeSearchUntrustedUrl, SearchDropReason::SafeSearch),
    (RuleId::Spam, SearchDropReason::Spam),
    (RuleId::SpamHighRecall, SearchDropReason::Spam),
    (RuleId::SmyteSpamTweet, SearchDropReason::Spam),
    (RuleId::CopypastaSpamAllViewers, SearchDropReason::Spam),
    (RuleId::CopypastaSpamNonFollower, SearchDropReason::Spam),
    (RuleId::LegalTakedown, SearchDropReason::Takedown),
    (RuleId::LocalLawsTakedown, SearchDropReason::Takedown),
];

fn search_drop_reason(rule: RuleId) -> SearchDropReason {
    SEARCH_DROP_REASONS
        .iter()
        .find(|&&(id, _)| id == rule)
        .map_or(SearchDropReason::Unspecified, |&(_, reason)| reason)
}

pub(crate) fn search_reason_label(reason: SearchDropReason) -> &'static str {
    match reason {
        SearchDropReason::Unspecified => "unspecified",
        SearchDropReason::AuthorInactive => "author_inactive",
        SearchDropReason::AuthorProtected => "author_protected",
        SearchDropReason::ViewerBlocksAuthor => "viewer_blocks_author",
        SearchDropReason::ViewerMutesAuthor => "viewer_mutes_author",
        SearchDropReason::SafeSearch => "safe_search",
        SearchDropReason::Spam => "spam",
        SearchDropReason::Takedown => "takedown",
    }
}

#[cfg(test)]
mod tests;
