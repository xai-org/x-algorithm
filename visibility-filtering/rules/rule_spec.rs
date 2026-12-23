use crate::hydration::{Hydrator, Hydrators};
use crate::models::{
    AuthorMediaWarningReason, DropReason, EmergencyCopy, FosnrReason, LabelInterstitial,
    LimitedEngagementReason, MediaInterstitial, MediaRestriction, Notice, NsfwViewerDropReason,
    PublicInterest, SafetyLabelMap, SafetyLabelType, TombstoneReason, Withholding,
};
use crate::rules::RuleContext;
use crate::rules::action_kind::ActionKind;
use rule::{NamedCond, RuleCond};
use std::ops::Not;
#[cfg(test)]
use xai_safety_label_store::types::label_meta;
use xai_visibility_filtering::models::{FilteredReason, SafetyResult, SafetyResultReason};
use xai_x_thrift::action::{AppealablePolicy, InterstitialAction, InterstitialReason};
use xai_x_thrift::safety_result::SafetyResultReason as ThriftSafetyResultReason;

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::EnumString, strum::VariantArray,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum RuleId {
    FilterAll,

    SuspendedAuthor,
    DeactivatedAuthor,
    ErasedAuthor,
    OffboardedAuthor,
    ProtectedAuthor,
    ViewerBlocksAuthor,
    ViewerMutesAuthor,
    ReplyViewerBlocksAuthor,
    ReplyViewerMutesAuthor,
    ViewerMutesRetweets,
    QuotedViewerMutesAuthorNotFollowing,
    QuotedAuthorBlocksQuotingAuthor,
    ProtectedQuotedAuthor,
    DeactivatedViewer,
    SuspendedViewer,
    NoConfirmedEmail,
    NoConfirmedPhone,
    NoDefaultProfileImage,
    NoNewUsers,
    NoNotFollowedBy,
    OnlyPeopleIFollow,
    OnlyPeopleIFollowOutsideCommunity,
    MutedKeyword,
    MutedKeywordHomeTimeline,
    MutedKeywordTweetReplies,
    RestrictedKeyword,

    Pdna,
    Bounce,
    BounceQuoted,
    Spam,
    ForEmergencyUseOnly,
    PublicInterest,
    FosnrHatefulConduct,
    FosnrViolentSpeech,
    FosnrAbuse,
    FosnrCivicIntegrity,
    FosnrAbuseInsults,
    FosnrAbuseInsultsNonAuthor,
    FosnrAbuseInsultsNonFollower,
    FosnrAbuseInsultsFollower,
    FosnrAuthor,
    FosnrFallback,
    NullcastedTweet,
    StaleTweet,
    LegalTakedown,
    LocalLawsTakedown,
    RegulatedGoodsGambling,
    ArticleTweetContent,
    ProtectedCommunityTweet,
    HiddenCommunityTweet,
    AuthorRemovedCommunityTweet,
    OuterCommunityTweet,

    SensitiveViewerLoggedOut,
    SensitiveViewerUnderage,
    SensitiveViewerNoStatedAge,
    NsfwViewerUnderage,
    NsfwViewerNoStatedAge,
    GraphicViewerUnderage,
    GraphicViewerNoStatedAge,
    NsfwSensitiveViewerTweet,
    NsfwSensitiveViewerUser,

    ExclusiveTweet,
    ExclusiveReply,
    AllExclusiveTweets,
    AuthorBlocksViewerExclusiveContent,
    RootAuthorBlocksViewerExclusiveContent,
    CreatorTweetNsfw,
    TrustedFriendsTweet,
    AllTrustedFriendsTweets,

    NsfwHighPrecision,
    GoreAndViolenceHighPrecision,
    GoreAndViolenceIgnoringSettings,
    NsfwCardImage,
    NsfwAdmin,
    NsfwUser,
    NsfwAccount,

    OriginalTweetAdultMediaPropagation,
    OriginalTweetGoreMediaPropagation,
    ProtectedOriginalAuthor,

    DmcaMedia,
    GeoRestrictedMedia,
    NsfwUserAuthor,
    NsfwAdminAuthor,
    NsfwUserTweetFlag,
    NsfwAdminTweetFlag,
    NsfwHighRecall,
    DoNotAmplify,
    MaliciousUrl,
    SpamHighRecall,
    BrazilElectionLegal,
    Abusive,
    LowQuality,
    DuplicateContent,
    SmyteSpamTweet,
    GoreAndViolence,
    GoreAndViolenceTopicHighRecall,
    BystanderAbusive,
    DuplicateMentionUqf,
    AbusiveUqf,
    UntrustedUrlUqf,
    DownrankSpamReplyUqf,
    SpamHighRecallOon,
    RiskyHighVizReplyOon,
    RiskyHighVizReplyWithNsfwHp,

    NsfwHighRecallUserLabel,
    NsfwHighPrecisionUserLabel,
    NsfwAvatarImageUserLabel,
    NsfwBannerImageUserLabel,
    NsfwNearPerfectUserLabel,
    SpamHighRecallUserLabel,
    CompromisedUserLabel,
    ReadOnlyUserLabel,
    ImpersonationHighPrecisionUserLabel,
    AbusiveHighRecallUserLabel,
    DoNotAmplifyUserLabel,
    NotGraduatedUserLabel,
    AgathaSpamTopUserUserLabel,
    EngagementSpammerUserLabel,
    BlinkWorstUserLabel,
    DownrankSpamReplyUserLabel,
    SearchBlacklistUserLabel,
    DelayedRemediationUserLabel,
    EgregiousNsfwUserLabel,
    SpammyUserModelHighPrecisionUserLabel,

    SearchViewerBlocksAuthor,
    SearchViewerMutesAuthor,
    SafeSearchNsfwAdminAuthor,
    SafeSearchNsfwUserAuthor,
    SafeSearchNsfwHighPrecisionUserLabel,
    SafeSearchNsfwHighRecallUserLabel,
    SafeSearchNsfwAvatarUserLabel,
    SafeSearchNsfwBannerUserLabel,
    SafeSearchNsfwTextUserLabel,
    SafeSearchAbusiveHighRecallUserLabel,
    SafeSearchNotGraduatedUserLabel,
    SafeSearchDownrankSpamReplyUserLabel,
    HrcjNsfwAuthor,
    HrcjGermanyUnderageNsfwAuthor,

    RiskyHighVizReply,
    HighProactiveTosScore,
    CopypastaSpamAllViewers,
    CopypastaSpamNonFollower,
    SearchBlacklistTweet,
    SearchBlacklistHighRecallTweet,
    SafeSearchNsfwAdminTweetFlag,
    SafeSearchNsfwUserTweetFlag,
    SafeSearchNsfwHighPrecision,
    SafeSearchNsfwHighRecall,
    SafeSearchNsfwText,
    SafeSearchNsfwTextHighPrecision,
    SafeSearchNsfwVideo,
    SafeSearchNsfwCardImage,
    SafeSearchNsfwReportedHeuristics,
    SafeSearchGoreAndViolenceHighPrecision,
    SafeSearchGoreAndViolenceReportedHeuristics,
    SafeSearchGoreAndViolenceTopicHighRecall,
    SafeSearchGoreAndViolence,
    SafeSearchAbusive,
    SafeSearchBystanderAbusive,
    SafeSearchDownrankSpamReply,
    SafeSearchUntrustedUrl,
    SearchNsfaViewerUnderage,
    HrcjNsfwTweet,
    HrcjGermanyUnderageNsfwTweet,

    BlockedViewer,
    LimitRepliesByInvitation,
    LimitRepliesCommunity,
    LimitRepliesFollowers,
    LimitRepliesSubscribers,
    LimitRepliesVerified,
    LimitRepliesMyNetwork,
    LimitRepliesCo,
    CommunityTweetViewerRemoved,
    DynamicProductAd,
    LocalTweet,
    ReadOnlyViewer,

    NotFound,
    LookupFailed,
}

pub(super) mod compiled;
pub(super) mod conditions;
#[cfg(test)]
pub(super) mod laws;
pub(super) mod observed;
mod predicates;
pub(super) mod rule;

pub use predicates::Predicate;
pub(in crate::rules) use predicates::*;

#[cfg(test)]
impl RuleId {
    pub(crate) fn of_rule_name(name: &str) -> Option<Self> {
        name.split('/').next()?.parse().ok()
    }
}

pub(super) fn rule_name(id: RuleId, action: &ActionSpec) -> String {
    let id: &str = id.into();
    let (kind, reason, prompt) = match action {
        ActionSpec::Drop(reason) => ("drop", Some(<&str>::from(reason).to_owned()), None),
        ActionSpec::Tombstone(reason) => ("tombstone", Some(<&str>::from(reason).to_owned()), None),
        ActionSpec::MediaRestriction(MediaRestrictionSpec::MediaInterstitial {
            reason,
            prompt,
        }) => {
            let prompt = prompt.map(|prompt| match prompt {
                InterstitialAction::AGE_VERIFICATION_PROMPT => "age_prompt".to_owned(),
                prompt => prompt.0.to_string(),
            });
            ("blur", Some(<&str>::from(reason).to_owned()), prompt)
        }
        ActionSpec::MediaRestriction(MediaRestrictionSpec::NsfwInterstitial) => {
            ("legacy_interstitial", None, None)
        }
        ActionSpec::LimitedEngagement(reason) => (
            "limited_engagement",
            Some(<&str>::from(reason).to_owned()),
            None,
        ),
        ActionSpec::SoftIntervention(notice) => (
            "soft_intervention",
            Some(appealable_policy_name(notice.policy)),
            None,
        ),
        ActionSpec::SoftInterventionAbusiveQuality(_) => {
            ("soft_intervention_abusive_quality", None, None)
        }
        ActionSpec::FosnrInterstitial(notice) => (
            "fosnr_interstitial",
            Some(appealable_policy_name(notice.policy)),
            None,
        ),
        ActionSpec::Appealable(_) => ("appealable", None, None),
        ActionSpec::LabelInterstitial(LabelInterstitialSpec::AuthorMediaWarning(reason)) => (
            "author_warning",
            Some(<&str>::from(reason).to_owned()),
            None,
        ),
        ActionSpec::LabelInterstitial(LabelInterstitialSpec::MutedKeywordTweetReplies)
        | ActionSpec::ViewerInterstitial(_) => ("interstitial", None, None),
        ActionSpec::LabelInterstitial(_) => ("label_interstitial", None, None),
    };
    let keeps_reason = matches!(action, ActionSpec::SoftIntervention(_));
    let squashed = |name: &str| name.replace('_', "");
    let reason = reason.filter(|reason| keeps_reason || !squashed(id).contains(&squashed(reason)));
    let mut name = format!("{id}/{kind}");
    for part in [reason, prompt].into_iter().flatten() {
        name.push('/');
        name.push_str(&part);
    }
    name
}

fn appealable_policy_name(policy: AppealablePolicy) -> String {
    match policy {
        AppealablePolicy::ABUSE => "abuse".to_owned(),
        AppealablePolicy::HATEFUL_CONDUCT => "hateful_conduct".to_owned(),
        AppealablePolicy::VIOLENT_SPEECH => "violent_speech".to_owned(),
        AppealablePolicy::CIVIC_INTEGRITY => "civic_integrity".to_owned(),
        policy => policy.0.to_string(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FosnrNotice {
    pub(super) label: SafetyLabelType,
    pub(super) policy: AppealablePolicy,
    pub(super) level: i8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LabelInterstitialSpec {
        PublicInterest,
        EmergencyDynamic,
        Fosnr(FosnrNotice),
        AuthorMediaWarning(AuthorMediaWarningReason),
        MutedKeywordTweetReplies,
}

impl LabelInterstitialSpec {
        pub(super) const fn labels(self) -> &'static [SafetyLabelType] {
        match self {
            Self::PublicInterest => &PUBLIC_INTEREST_LABELS,
            Self::EmergencyDynamic => &[SafetyLabelType::FOR_EMERGENCY_USE_ONLY],
            Self::Fosnr(_) | Self::AuthorMediaWarning(_) | Self::MutedKeywordTweetReplies => &[],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewerInterstitialReason {
    ViewerBlocksAuthor,
    ViewerMutesAuthor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(super) enum BlurReason {
    Sensitive,
    Nudity,
    Violence,
    SensitiveUser,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MediaRestrictionSpec {
    MediaInterstitial {
        reason: BlurReason,
        prompt: Option<InterstitialAction>,
    },
    NsfwInterstitial,
}

impl MediaRestrictionSpec {
    fn into_restriction(self) -> MediaRestriction {
        match self {
            Self::MediaInterstitial { reason, prompt } => {
                let reason = match reason {
                    BlurReason::Sensitive => InterstitialReason::Sensitive(true),
                    BlurReason::Nudity => InterstitialReason::Nudity(true),
                    BlurReason::Violence => InterstitialReason::Violence(true),
                    BlurReason::SensitiveUser => InterstitialReason::SensitiveUser(true),
                };
                MediaRestriction::MediaInterstitial(MediaInterstitial { reason, prompt })
            }
            Self::NsfwInterstitial => MediaRestriction::NsfwInterstitial,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ActionSpec {
    Drop(DropAs),
    Tombstone(TombstoneReason),
    MediaRestriction(MediaRestrictionSpec),
    SoftIntervention(FosnrNotice),
    SoftInterventionAbusiveQuality(FosnrNotice),
    FosnrInterstitial(FosnrNotice),
    LimitedEngagement(LimitedEngagementReason),
        Appealable(&'static [FosnrNotice]),
    LabelInterstitial(LabelInterstitialSpec),
    ViewerInterstitial(ViewerInterstitialReason),
}

pub(super) type RuleAction = ActionSpec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(super) enum DropAs {
    #[strum(serialize = "unspecified")]
    UnspecifiedReason,
    #[strum(serialize = "undesirable")]
    PossiblyUndesirable,
    #[strum(serialize = "nsfw_media")]
    ContainNsfwMedia,
    #[strum(serialize = "inactive")]
    AuthorAccountIsInactive,
    #[strum(serialize = "suspended")]
    AuthorIsSuspended,
    #[strum(serialize = "deactivated")]
    AuthorIsDeactivated,
    #[strum(serialize = "protected")]
    AuthorIsProtected,
    AuthorBlockViewer,
    ViewerBlocksAuthor,
    ViewerMutesAuthor,
    #[strum(serialize = "bounced")]
    TweetIsBounced,
    #[strum(serialize = "nullcast")]
    TweetIsNullcast,
    ExclusiveTweet,
    #[strum(serialize = "safety_result")]
    NsfwHighPrecisionSafetyResult,
    #[strum(serialize = "logged_out")]
    NsfwViewerLoggedOut,
    #[strum(serialize = "underage")]
    NsfwViewerIsUnderage,
    #[strum(serialize = "no_stated_age")]
    NsfwViewerHasNoStatedAge,
    LocalLawsWithheld,
    TrustedFriendsTweet,
}

impl DropAs {
    pub(in crate::rules) const fn reason(self) -> DropReason {
        let legacy = match self {
            DropAs::UnspecifiedReason => FilteredReason::UnspecifiedReason,
            DropAs::PossiblyUndesirable => FilteredReason::PossiblyUndesirable,
            DropAs::ContainNsfwMedia => FilteredReason::ContainNsfwMedia,
            DropAs::AuthorAccountIsInactive => FilteredReason::AuthorAccountIsInactive,
            DropAs::AuthorIsSuspended => FilteredReason::AuthorIsSuspended,
            DropAs::AuthorIsDeactivated => FilteredReason::AuthorIsDeactivated,
            DropAs::AuthorIsProtected => FilteredReason::AuthorIsProtected,
            DropAs::AuthorBlockViewer => FilteredReason::AuthorBlockViewer,
            DropAs::ViewerBlocksAuthor => FilteredReason::ViewerBlocksAuthor,
            DropAs::ViewerMutesAuthor => FilteredReason::ViewerMutesAuthor,
            DropAs::TweetIsBounced => FilteredReason::TweetIsBounced,
            DropAs::TweetIsNullcast => FilteredReason::TweetIsNullcast,
            DropAs::ExclusiveTweet => FilteredReason::ExclusiveTweet,
            DropAs::NsfwHighPrecisionSafetyResult => FilteredReason::SafetyResult(SafetyResult {
                reason: Some(SafetyResultReason::NsfwHighPrecision),
                action: xai_visibility_filtering::models::Action::Drop(
                    xai_visibility_filtering::models::DropReason {},
                ),
            }),
            DropAs::NsfwViewerLoggedOut => {
                return DropReason::NsfwViewer(NsfwViewerDropReason::LoggedOut);
            }
            DropAs::NsfwViewerIsUnderage => {
                return DropReason::NsfwViewer(NsfwViewerDropReason::IsUnderage);
            }
            DropAs::NsfwViewerHasNoStatedAge => {
                return DropReason::NsfwViewer(NsfwViewerDropReason::HasNoStatedAge);
            }
            DropAs::LocalLawsWithheld => return DropReason::LocalLawsWithheld,
            DropAs::TrustedFriendsTweet => return DropReason::TrustedFriendsTweet,
        };
        DropReason::Legacy(legacy)
    }
}

pub(super) const fn drop_post(reason: DropAs) -> ActionSpec {
    ActionSpec::Drop(reason)
}

pub(super) const fn tombstone(reason: TombstoneReason) -> ActionSpec {
    ActionSpec::Tombstone(reason)
}

pub(super) const fn limit(reason: LimitedEngagementReason) -> ActionSpec {
    ActionSpec::LimitedEngagement(reason)
}

pub(super) const fn soft_intervention(
    label: SafetyLabelType,
    policy: AppealablePolicy,
    level: i8,
) -> ActionSpec {
    ActionSpec::SoftIntervention(FosnrNotice {
        label,
        policy,
        level,
    })
}

pub(super) const fn soft_intervention_abusive_quality(
    label: SafetyLabelType,
    policy: AppealablePolicy,
    level: i8,
) -> ActionSpec {
    ActionSpec::SoftInterventionAbusiveQuality(FosnrNotice {
        label,
        policy,
        level,
    })
}

pub(super) const fn fosnr_interstitial(
    label: SafetyLabelType,
    policy: AppealablePolicy,
    level: i8,
) -> ActionSpec {
    ActionSpec::FosnrInterstitial(FosnrNotice {
        label,
        policy,
        level,
    })
}

pub(super) const fn appealable(violations: &'static [FosnrNotice]) -> ActionSpec {
    ActionSpec::Appealable(violations)
}

pub(super) const fn label_interstitial(spec: LabelInterstitialSpec) -> ActionSpec {
    ActionSpec::LabelInterstitial(spec)
}

pub(super) const fn fosnr_label_interstitial(
    label: SafetyLabelType,
    policy: AppealablePolicy,
    level: i8,
) -> ActionSpec {
    ActionSpec::LabelInterstitial(LabelInterstitialSpec::Fosnr(FosnrNotice {
        label,
        policy,
        level,
    }))
}

pub(super) const fn author_media_warning(reason: AuthorMediaWarningReason) -> ActionSpec {
    ActionSpec::LabelInterstitial(LabelInterstitialSpec::AuthorMediaWarning(reason))
}

pub(super) const fn viewer_interstitial(reason: ViewerInterstitialReason) -> ActionSpec {
    ActionSpec::ViewerInterstitial(reason)
}

pub(super) const fn blur(reason: BlurReason) -> ActionSpec {
    media_interstitial(reason, None)
}

pub(super) const fn blur_with_age_prompt(reason: BlurReason) -> ActionSpec {
    media_interstitial(reason, Some(InterstitialAction::AGE_VERIFICATION_PROMPT))
}

const fn media_interstitial(reason: BlurReason, prompt: Option<InterstitialAction>) -> ActionSpec {
    ActionSpec::MediaRestriction(MediaRestrictionSpec::MediaInterstitial { reason, prompt })
}

pub(super) const fn legacy_nsfw_interstitial() -> ActionSpec {
    ActionSpec::MediaRestriction(MediaRestrictionSpec::NsfwInterstitial)
}

#[cfg(test)]
impl FosnrNotice {
    fn spelled(self) -> String {
        format!(
            "{} {:?} level {}",
            spelled_label(self.label),
            self.policy,
            self.level
        )
    }
}

#[cfg(test)]
impl ActionSpec {
    pub(super) fn spelled(&self) -> String {
        match self {
            ActionSpec::Drop(reason) => format!("{:?}", reason.reason()),
            ActionSpec::Tombstone(reason) => format!("{reason:?}"),
            ActionSpec::MediaRestriction(spec) => format!("{:?}", spec.into_restriction()),
            ActionSpec::SoftIntervention(notice)
            | ActionSpec::SoftInterventionAbusiveQuality(notice)
            | ActionSpec::FosnrInterstitial(notice) => notice.spelled(),
            ActionSpec::LimitedEngagement(reason) => format!("{reason:?}"),
            ActionSpec::Appealable(notices) => notices
                .iter()
                .map(|notice| notice.spelled())
                .collect::<Vec<_>>()
                .join(", "),
            ActionSpec::LabelInterstitial(LabelInterstitialSpec::Fosnr(notice)) => {
                format!("Fosnr({})", notice.spelled())
            }
            ActionSpec::LabelInterstitial(
                kind @ (LabelInterstitialSpec::PublicInterest
                | LabelInterstitialSpec::EmergencyDynamic
                | LabelInterstitialSpec::AuthorMediaWarning(_)
                | LabelInterstitialSpec::MutedKeywordTweetReplies),
            ) => format!("{kind:?}"),
            ActionSpec::ViewerInterstitial(reason) => format!("{reason:?}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Contribution {
    Withholding(Withholding),
    Media(MediaRestriction),
    Engagement(LimitedEngagementReason),
    Notice(Notice),
    LabelInterstitial(LabelInterstitial),
}

impl ActionSpec {
    pub(super) const fn requirements(&self) -> Hydrators {
        match self {
            Self::SoftIntervention(_)
            | Self::SoftInterventionAbusiveQuality(_)
            | Self::FosnrInterstitial(_)
            | Self::Appealable(_)
            | Self::LabelInterstitial(
                LabelInterstitialSpec::PublicInterest
                | LabelInterstitialSpec::EmergencyDynamic
                | LabelInterstitialSpec::Fosnr(_),
            ) => Hydrators::of(Hydrator::TweetSafetyLabels),
            Self::LabelInterstitial(LabelInterstitialSpec::MutedKeywordTweetReplies) => {
                Hydrators::of(Hydrator::Tweet)
                    .with(Hydrator::ViewerMutedKeywords)
                    .with(Hydrator::Follows)
            }
            Self::LabelInterstitial(LabelInterstitialSpec::AuthorMediaWarning(_))
            | Self::Drop(_)
            | Self::Tombstone(_)
            | Self::MediaRestriction(_)
            | Self::LimitedEngagement(_)
            | Self::ViewerInterstitial(_) => Hydrators::empty(),
        }
    }

    pub(super) const fn is_user_only(&self) -> bool {
        matches!(
            self,
            Self::Drop(_)
                | Self::Tombstone(_)
                | Self::MediaRestriction(_)
                | Self::LimitedEngagement(_)
                | Self::ViewerInterstitial(_)
        )
    }

        #[inline]
    pub(super) fn complete(&self, context: &RuleContext<'_>) -> Option<Contribution> {
        let required = self.requirements();
        let ctx = context.narrow(required);
        match self {
            Self::Drop(reason) => Some(Contribution::Withholding(Withholding::Drop(
                reason.reason(),
            ))),
            Self::Tombstone(reason) => {
                Some(Contribution::Withholding(Withholding::Tombstone(*reason)))
            }
            Self::MediaRestriction(spec) => Some(Contribution::Media(spec.into_restriction())),
            Self::LimitedEngagement(reason) => Some(Contribution::Engagement(*reason)),
            Self::SoftIntervention(notice) => ctx.post(Hydrator::TweetSafetyLabels).map(|post| {
                Contribution::Notice(Notice::SoftIntervention(fosnr_reason(
                    *notice,
                    &post.safety_labels,
                )))
            }),
            Self::SoftInterventionAbusiveQuality(notice) => {
                ctx.post(Hydrator::TweetSafetyLabels).map(|post| {
                    Contribution::Notice(Notice::SoftInterventionAbusiveQuality(fosnr_reason(
                        *notice,
                        &post.safety_labels,
                    )))
                })
            }
            Self::FosnrInterstitial(notice) => ctx.post(Hydrator::TweetSafetyLabels).map(|post| {
                Contribution::Notice(Notice::Interstitial(fosnr_reason(
                    *notice,
                    &post.safety_labels,
                )))
            }),
            Self::Appealable(violations) => ctx
                .post(Hydrator::TweetSafetyLabels)
                .and_then(|post| appeal(violations, &post.safety_labels))
                .map(Contribution::Notice),
            Self::LabelInterstitial(LabelInterstitialSpec::AuthorMediaWarning(reason)) => Some(
                Contribution::LabelInterstitial(LabelInterstitial::AuthorMediaWarning(*reason)),
            ),
            Self::LabelInterstitial(LabelInterstitialSpec::PublicInterest) => ctx
                .post(Hydrator::TweetSafetyLabels)
                .and_then(|post| public_interest(&post.safety_labels))
                .map(Contribution::LabelInterstitial),
            Self::LabelInterstitial(LabelInterstitialSpec::EmergencyDynamic) => ctx
                .post(Hydrator::TweetSafetyLabels)
                .and_then(|post| emergency_dynamic(&post.safety_labels))
                .map(Contribution::LabelInterstitial),
            Self::LabelInterstitial(LabelInterstitialSpec::Fosnr(notice)) => {
                ctx.post(Hydrator::TweetSafetyLabels).map(|post| {
                    Contribution::LabelInterstitial(LabelInterstitial::Fosnr(fosnr_reason(
                        *notice,
                        &post.safety_labels,
                    )))
                })
            }
            Self::LabelInterstitial(LabelInterstitialSpec::MutedKeywordTweetReplies) => ctx
                .post(Hydrator::Tweet)
                .zip(ctx.viewer_profile(Hydrator::ViewerMutedKeywords))
                .and_then(|(post, profile)| {
                    let text = &post.tweet_features.text;
                    profile
                        .reply_muted_keywords
                        .matched_from_anyone(text)
                        .or_else(|| {
                            (!ctx.edge(Hydrator::Follows))
                                .then(|| {
                                    profile
                                        .reply_muted_keywords
                                        .matched_excluding_followed(text)
                                })
                                .flatten()
                        })
                        .map(|keyword| LabelInterstitial::MatchesMutedKeyword(keyword.to_owned()))
                })
                .map(Contribution::LabelInterstitial),
            Self::ViewerInterstitial(reason) => {
                Some(Contribution::LabelInterstitial(match reason {
                    ViewerInterstitialReason::ViewerBlocksAuthor => {
                        LabelInterstitial::ViewerBlocksAuthor
                    }
                    ViewerInterstitialReason::ViewerMutesAuthor => {
                        LabelInterstitial::ViewerMutesAuthor
                    }
                }))
            }
        }
    }

    pub(super) fn safety_label_reads(
        &self,
        labels: &mut Vec<SafetyLabelType>,
        metadata: &mut Vec<SafetyLabelType>,
    ) {
        match self {
            Self::SoftIntervention(FosnrNotice { label, .. })
            | Self::SoftInterventionAbusiveQuality(FosnrNotice { label, .. })
            | Self::FosnrInterstitial(FosnrNotice { label, .. })
            | Self::LabelInterstitial(LabelInterstitialSpec::Fosnr(FosnrNotice {
                label, ..
            })) => {
                metadata.push(*label);
                labels.push(SafetyLabelType::FOSNR_APPEAL_SUBMITTED);
            }
            Self::Appealable(violations) => {
                for FosnrNotice { label, .. } in *violations {
                    metadata.push(*label);
                }
                labels.push(SafetyLabelType::FOSNR_APPEAL_SUBMITTED);
            }
            Self::LabelInterstitial(
                spec @ (LabelInterstitialSpec::PublicInterest
                | LabelInterstitialSpec::EmergencyDynamic),
            ) => {
                metadata.extend(spec.labels().iter().copied());
            }
            Self::LabelInterstitial(
                LabelInterstitialSpec::AuthorMediaWarning(_)
                | LabelInterstitialSpec::MutedKeywordTweetReplies,
            )
            | Self::Drop(_)
            | Self::Tombstone(_)
            | Self::MediaRestriction(_)
            | Self::LimitedEngagement(_)
            | Self::ViewerInterstitial(_) => {}
        }
    }

    pub(super) const fn kind(&self) -> ActionKind {
        match self {
            Self::Appealable(_) => ActionKind::Appealable,
            Self::Drop(_) => ActionKind::Drop,
            Self::Tombstone(_) => ActionKind::Tombstone,
            Self::FosnrInterstitial(_) => ActionKind::FosnrInterstitial,
            Self::LabelInterstitial(_) | Self::ViewerInterstitial(_) => {
                ActionKind::LabelInterstitial
            }
            Self::MediaRestriction(_) => ActionKind::MediaRestriction,
            Self::SoftIntervention(notice) if notice.level == 3 => {
                ActionKind::FosnrSoftIntervention
            }
            Self::SoftInterventionAbusiveQuality(_) => ActionKind::FosnrSoftIntervention,
            Self::SoftIntervention(_) => ActionKind::SoftIntervention,
            Self::LimitedEngagement(_) => ActionKind::LimitedEngagement,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Truth {
    True,
    False,
    Unknown { default: bool, failed: Hydrators },
}

impl Truth {
    #[inline]
    pub(crate) fn resolves_true(self) -> bool {
        matches!(self, Truth::True | Truth::Unknown { default: true, .. })
    }

    #[inline]
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Truth::False, _) | (_, Truth::False) => Truth::False,
            (Truth::True, other) | (other, Truth::True) => other,
            (
                Truth::Unknown {
                    default: a,
                    failed: x,
                },
                Truth::Unknown {
                    default: b,
                    failed: y,
                },
            ) => Truth::Unknown {
                default: a && b,
                failed: x.union(y),
            },
        }
    }

    #[inline]
    fn or(self, other: Self) -> Self {
        match (self, other) {
            (Truth::True, _) | (_, Truth::True) => Truth::True,
            (Truth::False, other) | (other, Truth::False) => other,
            (
                Truth::Unknown {
                    default: a,
                    failed: x,
                },
                Truth::Unknown {
                    default: b,
                    failed: y,
                },
            ) => Truth::Unknown {
                default: a || b,
                failed: x.union(y),
            },
        }
    }
}

impl Not for Truth {
    type Output = Self;

    #[inline]
    fn not(self) -> Self {
        match self {
            Truth::True => Truth::False,
            Truth::False => Truth::True,
            Truth::Unknown { default, failed } => Truth::Unknown {
                default: !default,
                failed,
            },
        }
    }
}

fn appeal(notices: &[FosnrNotice], labels: &SafetyLabelMap) -> Option<Notice> {
    let notice = notices
        .iter()
        .find(|notice| labels.has_label(notice.label))?;
    Some(Notice::Appealable(fosnr_reason(*notice, labels)))
}

fn fosnr_reason(notice: FosnrNotice, labels: &SafetyLabelMap) -> FosnrReason {
    FosnrReason {
        policy: notice.policy,
        level: notice.level,
        proactive: !labels.is_by_agent(notice.label),
        appeal_submitted: labels.has_label(SafetyLabelType::FOSNR_APPEAL_SUBMITTED),
    }
}

const PUBLIC_INTEREST_LABELS: [SafetyLabelType; 6] = [
    SafetyLabelType::LOW_QUALITY,
    SafetyLabelType::MISINFO_CIVIC,
    SafetyLabelType::MISINFO_GENERIC,
    SafetyLabelType::MISINFO_MEDICAL,
    SafetyLabelType::MISINFO_CRISIS,
    SafetyLabelType::IPI_DEVELOPMENT_ONLY,
];

macro_rules! named {
    ($($ident:ident),+ $(,)?) => {
        [$((stringify!($ident), ThriftSafetyResultReason::$ident)),+]
    };
}

const PUBLIC_INTEREST_REASONS: [(&str, ThriftSafetyResultReason); 30] = named![
    EPISODIC,
    ABUSE_EPISODIC_ENCOURAGE_SELF_HARM,
    ABUSE_EPISODIC_HATEFUL_CONDUCT,
    ABUSE_GLORIFICATION_OF_VIOLENCE,
    ABUSE_GRATUITOUS_GORE,
    ABUSE_MOB_HARASSMENT,
    ABUSE_MOMENT_OF_DEATH_OR_DECEASED_USER,
    ABUSE_PRIVATE_INFORMATION,
    ABUSE_RIGHT_TO_PRIVACY,
    ABUSE_THREAT_TO_EXPOSE,
    ABUSE_VIOLENT_SEXUAL_CONDUCT,
    ABUSE_VIOLENT_THREAT_HATEFUL_CONDUCT,
    ABUSE_VIOLENT_THREAT_OR_BOUNTY,
    ONE_OFF,
    VOTING_MISINFORMATION,
    HACKED_MATERIALS,
    SCAMS,
    PLATFORM_MANIPULATION,
    MISINFO_CIVIC,
    MISINFO_CRISIS,
    MISINFO_GENERIC,
    MISINFO_MEDICAL,
    DEVELOPMENT_ONLY_PUBLIC_INTEREST,
    NSFW_HIGH_PRECISION,
    GORE_AND_VIOLENCE_HIGH_PRECISION,
    FOSNR_SYNTHETIC_AND_MANIPULATED_MEDIA,
    FOSNR_CIVIC_INTEGRITY,
    FOSNR_ABUSE,
    FOSNR_HATEFUL_CONDUCT,
    FOSNR_VIOLENT_SPEECH,
];

fn spells(source: &str, ident: &str) -> bool {
    source
        .chars()
        .map(|letter| letter.to_ascii_uppercase())
        .eq(ident.chars().filter(|&letter| letter != '_'))
}

fn public_interest(labels: &SafetyLabelMap) -> Option<LabelInterstitial> {
    let label = *LabelInterstitialSpec::PublicInterest
        .labels()
        .iter()
        .find(|&&label| labels.has_label(label))?;
    let source = labels.source(label);
    let misinfo = |reason| PublicInterest {
        reason,
        limit: source.and_then(LimitedEngagementReason::from_misinfo_source),
    };
    let notice = match label {
        SafetyLabelType::LOW_QUALITY => PublicInterest {
            reason: source
                .and_then(|source| {
                    PUBLIC_INTEREST_REASONS
                        .into_iter()
                        .find(|(ident, _)| spells(source, ident))
                })
                .map_or(ThriftSafetyResultReason::ONE_OFF, |(_, reason)| reason),
            limit: Some(LimitedEngagementReason::NonCompliant),
        },
        SafetyLabelType::MISINFO_CIVIC => misinfo(ThriftSafetyResultReason::MISINFO_CIVIC),
        SafetyLabelType::MISINFO_GENERIC => misinfo(ThriftSafetyResultReason::MISINFO_GENERIC),
        SafetyLabelType::MISINFO_MEDICAL => misinfo(ThriftSafetyResultReason::MISINFO_MEDICAL),
        SafetyLabelType::MISINFO_CRISIS => misinfo(ThriftSafetyResultReason::MISINFO_CRISIS),
        _ => PublicInterest {
            reason: ThriftSafetyResultReason::DEVELOPMENT_ONLY_PUBLIC_INTEREST,
            limit: Some(LimitedEngagementReason::NonCompliant),
        },
    };
    Some(LabelInterstitial::PublicInterest(notice))
}

fn emergency_dynamic(labels: &SafetyLabelMap) -> Option<LabelInterstitial> {
    let source = labels.source(SafetyLabelType::FOR_EMERGENCY_USE_ONLY)?;
    let names_a_system = ["bot_id_", "Abuse", "hse"]
        .iter()
        .any(|prefix| source.starts_with(prefix))
        || [
            "A",
            "B",
            "AB",
            "OneOff",
            "VotingMisinformation",
            "HackedMaterials",
            "Scams",
            "PlatformManipulation",
        ]
        .contains(&source);
    if names_a_system {
        return None;
    }
    let (copy, link) = source
        .split_once('|')
        .map_or((source, None), |(copy, link)| {
            (copy, Some(link).filter(|link| !link.is_empty()))
        });
    Some(LabelInterstitial::EmergencyDynamic(Box::new(
        EmergencyCopy {
            copy: copy.to_owned(),
            link: link.map(str::to_owned),
        },
    )))
}

#[cfg(test)]
mod tests {
    use super::leaves::*;
    use super::*;
    use crate::models::{PostCandidate, ViewerFeatures};
    use crate::rules::fixtures::{candidate, viewer};
    use crate::rules::test_context;

    #[test]
    fn created_after_is_strict_at_the_unix_millisecond_boundary() {
        const CUTOFF_MS: u64 = 1705536000000;
        const AT_CUTOFF: u64 = (CUTOFF_MS - 1288834974657) << 22;
        let viewer = ViewerFeatures::default();
        for (tweet_id, expected) in [
            (AT_CUTOFF - 1, false),
            (AT_CUTOFF, false),
            (AT_CUTOFF + (1 << 22) - 1, false),
            (AT_CUTOFF + (1 << 22), true),
            (0, false),
        ] {
            let mut candidate = PostCandidate::default();
            candidate.post.tweet_id = tweet_id;
            let context = test_context(&viewer, &candidate);
            assert_eq!(
                Predicate::Post(TweetCreatedAfter(CUTOFF_MS)).holds(&context),
                expected,
                "{tweet_id}"
            );
        }
    }

    #[test]
    fn a_fosnr_label_an_agent_applied_reads_from_proto_as_not_proactive() {
        use crate::models::{Evaluation, Placement};
        use crate::rules::fixtures::{AUTHOR_ID, appealed};
        use crate::rules::{RuleEngine, SafetyLevel};
        use xai_safety_label_store_proto as sls_pb;

        let labels = sls_pb::SafetyLabelMap {
            labels: std::collections::HashMap::from([(
                i32::from(SafetyLabelType::FOSNR_VIOLENT_SPEECH),
                sls_pb::SafetyLabel {
                    safety_label_source: Some(sls_pb::safety_label::SafetyLabelSource::ToolAction(
                        sls_pb::ToolAction {
                            agent_tool: 1,
                            actor_ldap: "agent".to_owned(),
                        },
                    )),
                    ..sls_pb::SafetyLabel::default()
                },
            )]),
        };
        let mut post = candidate().build();
        post.post.safety_labels = SafetyLabelMap::from_proto_label_types(&labels);

        assert_eq!(
            RuleEngine::for_tests().evaluate(
                SafetyLevel::TimelineHomeHydration,
                &viewer(AUTHOR_ID),
                &post,
                Placement::Standalone,
            ),
            Evaluation::complete(appealed(
                AppealablePolicy::VIOLENT_SPEECH,
                3,
                false,
                false,
                "fosnr_author/appealable",
            ))
        );
    }
}
