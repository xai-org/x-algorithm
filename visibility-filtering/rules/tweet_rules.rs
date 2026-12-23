use crate::models::{
    AuthorMediaWarningReason, ClientSwitch, LimitedEngagementReason, RuleSwitch, SafetyLabelType,
    TombstoneReason, VerifyBlurSupport,
};
use crate::params::CountryList;
use crate::rules::rule_spec::conditions::*;
use crate::rules::rule_spec::leaves::*;
use crate::rules::rule_spec::rule::Audience::{Everyone, NonAuthors, NonFollowers, OnlyAuthor};
use crate::rules::rule_spec::rule::{all, any, Rule};
use crate::rules::rule_spec::*;
use xai_core_entities::entities::ConversationControlArm;
use xai_x_thrift::action::AppealablePolicy;

struct FosnrL3 {
    drop: Rule,
    label_interstitial: Rule,
    fosnr_interstitial: Rule,
    soft_intervention: Rule,
}

const fn fosnr_l3<const LABEL: i32>(id: RuleId, policy: AppealablePolicy) -> FosnrL3 {
    let label = SafetyLabelType(LABEL);
    let label_interstitial = Rule {
        id,
        audience: NonFollowers,
        when: all![
            TweetHasLabel(SafetyLabelType(LABEL)),
            ClientHas(ClientSwitch::FosnrRules)
        ],
        action: fosnr_label_interstitial(label, policy, 3),
    };
    FosnrL3 {
        drop: Rule {
            id,
            audience: NonAuthors,
            when: all![TweetHasLabel(SafetyLabelType(LABEL))],
            action: drop_post(DropAs::PossiblyUndesirable),
        },
        label_interstitial,
        fosnr_interstitial: label_interstitial.with_action(fosnr_interstitial(label, policy, 3)),
        soft_intervention: Rule {
            id,
            audience: NonAuthors,
            when: all![
                TweetHasLabel(SafetyLabelType(LABEL)),
                ViewerFollowsAuthor,
                ClientHas(ClientSwitch::FosnrRules)
            ],
            action: soft_intervention(label, policy, 3),
        },
    }
}

const fn uqf_label_drop<const LABEL: i32>(id: RuleId) -> Rule {
    Rule {
        id,
        audience: NonFollowers,
        when: all![TweetHasLabel(SafetyLabelType(LABEL)), ViewerHasUqfEnabled],
        action: drop_post(DropAs::UnspecifiedReason),
    }
}

pub(super) const FILTER_ALL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::FilterAll,
    audience: Everyone,
    when: all![],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const ONLY_PEOPLE_I_FOLLOW_OUTSIDE_COMMUNITY_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::OnlyPeopleIFollowOutsideCommunity,
    audience: NonFollowers,
    when: all![ViewerMentionFilterIsFollowing, !TweetIsCommunityTweet],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const MUTED_KEYWORD_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::MutedKeyword,
    audience: NonAuthors,
    when: any![
        ViewerHasMatchingMutedKeyword,
        all![
            ViewerHasMatchingMutedKeywordExcludingFollowed,
            !ViewerFollowsAuthor
        ]
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const MUTED_KEYWORD_HOME_TIMELINE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::MutedKeywordHomeTimeline,
    audience: NonAuthors,
    when: all![ViewerHasMatchingMutedKeywordForHomeTimeline],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const PDNA_DROP_SAFETY_RESULT: Rule = Rule {
    id: RuleId::Pdna,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::PDNA)],
    action: drop_post(DropAs::NsfwHighPrecisionSafetyResult),
};

pub(super) const PDNA_TOMBSTONE_UNSPECIFIED: Rule =
    PDNA_DROP_SAFETY_RESULT.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const BOUNCE_DROP_BOUNCED: Rule = Rule {
    id: RuleId::Bounce,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::BOUNCE)],
    action: drop_post(DropAs::TweetIsBounced),
};

pub(super) const BOUNCE_TOMBSTONE_BOUNCED: Rule =
    BOUNCE_DROP_BOUNCED.with_action(tombstone(TombstoneReason::Bounced));

pub(super) const BOUNCE_QUOTED_TOMBSTONE_BOUNCED: Rule = Rule {
    id: RuleId::BounceQuoted,
    audience: Everyone,
    when: all![IsQuotedInnerTweet, TweetHasLabel(SafetyLabelType::BOUNCE)],
    action: tombstone(TombstoneReason::Bounced),
};

pub(super) const SPAM_DROP_UNDESIRABLE: Rule = Rule {
    id: RuleId::Spam,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::SPAM)],
    action: drop_post(DropAs::PossiblyUndesirable),
};

pub(super) const SPAM_TOMBSTONE_UNSPECIFIED: Rule =
    SPAM_DROP_UNDESIRABLE.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const FOR_EMERGENCY_USE_ONLY_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::ForEmergencyUseOnly,
    audience: Everyone,
    when: all![TweetHasLabel(SafetyLabelType::FOR_EMERGENCY_USE_ONLY)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const FOR_EMERGENCY_USE_ONLY_LABEL_INTERSTITIAL: Rule =
    FOR_EMERGENCY_USE_ONLY_DROP_UNSPECIFIED
        .with_action(label_interstitial(LabelInterstitialSpec::EmergencyDynamic));

pub(super) const PUBLIC_INTEREST_LABEL_INTERSTITIAL: Rule = Rule {
    id: RuleId::PublicInterest,
    audience: Everyone,
    when: PUBLIC_INTEREST_CONDITION,
    action: label_interstitial(LabelInterstitialSpec::PublicInterest),
};

pub(super) const PUBLIC_INTEREST_DROP_UNSPECIFIED: Rule =
    PUBLIC_INTEREST_LABEL_INTERSTITIAL.with_action(drop_post(DropAs::UnspecifiedReason));

pub(super) const FOSNR_AUTHOR_VIOLATIONS: [FosnrNotice; 5] = [
    FosnrNotice {
        label: SafetyLabelType::FOSNR_ABUSE,
        policy: AppealablePolicy::ABUSE,
        level: 3,
    },
    FosnrNotice {
        label: SafetyLabelType::FOSNR_CIVIC_INTEGRITY,
        policy: AppealablePolicy::CIVIC_INTEGRITY,
        level: 3,
    },
    FosnrNotice {
        label: SafetyLabelType::FOSNR_HATEFUL_CONDUCT,
        policy: AppealablePolicy::HATEFUL_CONDUCT,
        level: 3,
    },
    FosnrNotice {
        label: SafetyLabelType::FOSNR_VIOLENT_SPEECH,
        policy: AppealablePolicy::VIOLENT_SPEECH,
        level: 3,
    },
    FosnrNotice {
        label: SafetyLabelType::FOSNR_ABUSE_INSULTS,
        policy: AppealablePolicy::ABUSE,
        level: 1,
    },
];

const FOSNR_HATEFUL_CONDUCT: FosnrL3 = fosnr_l3::<{ SafetyLabelType::FOSNR_HATEFUL_CONDUCT.0 }>(
    RuleId::FosnrHatefulConduct,
    AppealablePolicy::HATEFUL_CONDUCT,
);
pub(super) const FOSNR_HATEFUL_CONDUCT_DROP_UNDESIRABLE: Rule = FOSNR_HATEFUL_CONDUCT.drop;
pub(super) const FOSNR_HATEFUL_CONDUCT_LABEL_INTERSTITIAL: Rule =
    FOSNR_HATEFUL_CONDUCT.label_interstitial;
pub(super) const FOSNR_HATEFUL_CONDUCT_FOSNR_INTERSTITIAL: Rule =
    FOSNR_HATEFUL_CONDUCT.fosnr_interstitial;
pub(super) const FOSNR_HATEFUL_CONDUCT_SOFT_INTERVENTION_HATEFUL_CONDUCT: Rule =
    FOSNR_HATEFUL_CONDUCT.soft_intervention;

const FOSNR_VIOLENT_SPEECH: FosnrL3 = fosnr_l3::<{ SafetyLabelType::FOSNR_VIOLENT_SPEECH.0 }>(
    RuleId::FosnrViolentSpeech,
    AppealablePolicy::VIOLENT_SPEECH,
);
pub(super) const FOSNR_VIOLENT_SPEECH_DROP_UNDESIRABLE: Rule = FOSNR_VIOLENT_SPEECH.drop;
pub(super) const FOSNR_VIOLENT_SPEECH_LABEL_INTERSTITIAL: Rule =
    FOSNR_VIOLENT_SPEECH.label_interstitial;
pub(super) const FOSNR_VIOLENT_SPEECH_FOSNR_INTERSTITIAL: Rule =
    FOSNR_VIOLENT_SPEECH.fosnr_interstitial;
pub(super) const FOSNR_VIOLENT_SPEECH_SOFT_INTERVENTION_VIOLENT_SPEECH: Rule =
    FOSNR_VIOLENT_SPEECH.soft_intervention;

const FOSNR_ABUSE: FosnrL3 =
    fosnr_l3::<{ SafetyLabelType::FOSNR_ABUSE.0 }>(RuleId::FosnrAbuse, AppealablePolicy::ABUSE);
pub(super) const FOSNR_ABUSE_DROP_UNDESIRABLE: Rule = FOSNR_ABUSE.drop;
pub(super) const FOSNR_ABUSE_LABEL_INTERSTITIAL: Rule = FOSNR_ABUSE.label_interstitial;
pub(super) const FOSNR_ABUSE_FOSNR_INTERSTITIAL: Rule = FOSNR_ABUSE.fosnr_interstitial;
pub(super) const FOSNR_ABUSE_SOFT_INTERVENTION_ABUSE: Rule = FOSNR_ABUSE.soft_intervention;

const FOSNR_CIVIC_INTEGRITY: FosnrL3 = fosnr_l3::<{ SafetyLabelType::FOSNR_CIVIC_INTEGRITY.0 }>(
    RuleId::FosnrCivicIntegrity,
    AppealablePolicy::CIVIC_INTEGRITY,
);
pub(super) const FOSNR_CIVIC_INTEGRITY_DROP_UNDESIRABLE: Rule = FOSNR_CIVIC_INTEGRITY.drop;
pub(super) const FOSNR_CIVIC_INTEGRITY_LABEL_INTERSTITIAL: Rule =
    FOSNR_CIVIC_INTEGRITY.label_interstitial;
pub(super) const FOSNR_CIVIC_INTEGRITY_FOSNR_INTERSTITIAL: Rule =
    FOSNR_CIVIC_INTEGRITY.fosnr_interstitial;
pub(super) const FOSNR_CIVIC_INTEGRITY_SOFT_INTERVENTION_CIVIC_INTEGRITY: Rule =
    FOSNR_CIVIC_INTEGRITY.soft_intervention;

pub(super) const FOSNR_ABUSE_INSULTS_DROP_UNDESIRABLE: Rule = Rule {
    id: RuleId::FosnrAbuseInsults,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::FOSNR_ABUSE_INSULTS)],
    action: drop_post(DropAs::PossiblyUndesirable),
};

pub(super) const FOSNR_ABUSE_INSULTS_SOFT_INTERVENTION_ABUSE: Rule = Rule {
    id: RuleId::FosnrAbuseInsults,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::FOSNR_ABUSE_INSULTS),
        ClientHas(ClientSwitch::FosnrRules)
    ],
    action: soft_intervention(
        SafetyLabelType::FOSNR_ABUSE_INSULTS,
        AppealablePolicy::ABUSE,
        1,
    ),
};

pub(super) const FOSNR_ABUSE_INSULTS_NON_AUTHOR_DROP_UNDESIRABLE: Rule =
    FOSNR_ABUSE_INSULTS_SOFT_INTERVENTION_ABUSE
        .with_id(RuleId::FosnrAbuseInsultsNonAuthor)
        .with_action(drop_post(DropAs::PossiblyUndesirable));

pub(super) const FOSNR_ABUSE_INSULTS_NON_FOLLOWER_DROP_UNDESIRABLE: Rule =
    FOSNR_ABUSE_INSULTS_NON_AUTHOR_DROP_UNDESIRABLE
        .with_id(RuleId::FosnrAbuseInsultsNonFollower)
        .with_audience(NonFollowers);

pub(super) const FOSNR_ABUSE_INSULTS_NON_FOLLOWER_SOFT_INTERVENTION_ABUSIVE_QUALITY: Rule =
    FOSNR_ABUSE_INSULTS_NON_FOLLOWER_DROP_UNDESIRABLE.with_action(
        soft_intervention_abusive_quality(
            SafetyLabelType::FOSNR_ABUSE_INSULTS,
            AppealablePolicy::ABUSE,
            1,
        ),
    );

pub(super) const FOSNR_ABUSE_INSULTS_FOLLOWER_SOFT_INTERVENTION_ABUSE: Rule = Rule {
    id: RuleId::FosnrAbuseInsultsFollower,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::FOSNR_ABUSE_INSULTS),
        ViewerFollowsAuthor,
        ClientHas(ClientSwitch::FosnrRules)
    ],
    action: soft_intervention(
        SafetyLabelType::FOSNR_ABUSE_INSULTS,
        AppealablePolicy::ABUSE,
        1,
    ),
};

pub(super) const FOSNR_AUTHOR_APPEALABLE: Rule = Rule {
    id: RuleId::FosnrAuthor,
    audience: OnlyAuthor,
    when: all![ClientHas(ClientSwitch::FosnrRules), HAS_FOSNR_LABEL],
    action: appealable(&FOSNR_AUTHOR_VIOLATIONS),
};

pub(super) const FOSNR_FALLBACK_DROP_UNDESIRABLE: Rule = Rule {
    id: RuleId::FosnrFallback,
    audience: Everyone,
    when: all![ClientHas(ClientSwitch::FosnrFallbackDrops), HAS_FOSNR_LABEL],
    action: drop_post(DropAs::PossiblyUndesirable),
};

pub(super) const NULLCASTED_TWEET_DROP: Rule = Rule {
    id: RuleId::NullcastedTweet,
    audience: Everyone,
    when: all![TweetIsNullcast, !TweetIsRetweet, !TweetIsCommunityTweet],
    action: drop_post(DropAs::TweetIsNullcast),
};

pub(super) const STALE_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::StaleTweet,
    audience: Everyone,
    when: all![
        TweetIsSupersededEdit,
        !IsQuotedInnerTweet,
        !TweetIsRetweet,
        !IsSourceTweet
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const STALE_TWEET_LIMITED_ENGAGEMENT: Rule = Rule {
    id: RuleId::StaleTweet,
    audience: Everyone,
    when: all![
        TweetIsSupersededEdit,
        ClientHas(ClientSwitch::StaleTweetLimits)
    ],
    action: limit(LimitedEngagementReason::StaleTweet),
};

pub(super) const LEGAL_TAKEDOWN_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::LegalTakedown,
    audience: NonAuthors,
    when: all![TweetLegalTakedownInRequestCountry],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const LEGAL_TAKEDOWN_TOMBSTONE_LEGAL_DEMANDS_WITHHELD_MEDIA: Rule =
    LEGAL_TAKEDOWN_DROP_UNSPECIFIED
        .with_action(tombstone(TombstoneReason::LegalDemandsWithheldMedia));

pub(super) const LEGAL_TAKEDOWN_TOMBSTONE_LEGAL_DEMANDS_WITHHELD_POST: Rule =
    LEGAL_TAKEDOWN_DROP_UNSPECIFIED
        .with_action(tombstone(TombstoneReason::LegalDemandsWithheldPost));

pub(super) const LOCAL_LAWS_TAKEDOWN_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::LocalLawsTakedown,
    audience: NonAuthors,
    when: all![TweetLocalLawsTakedownInRequestCountry],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const LOCAL_LAWS_TAKEDOWN_TOMBSTONE_LOCAL_LAWS_WITHHELD_MEDIA: Rule =
    LOCAL_LAWS_TAKEDOWN_DROP_UNSPECIFIED
        .with_action(tombstone(TombstoneReason::LocalLawsWithheldMedia));

pub(super) const LOCAL_LAWS_TAKEDOWN_TOMBSTONE_LOCAL_LAWS_WITHHELD_POST: Rule =
    LOCAL_LAWS_TAKEDOWN_DROP_UNSPECIFIED
        .with_action(tombstone(TombstoneReason::LocalLawsWithheldPost));

pub(super) const REGULATED_GOODS_GAMBLING_DROP_LOCAL_LAWS_WITHHELD: Rule = Rule {
    id: RuleId::RegulatedGoodsGambling,
    audience: NonAuthors,
    when: all![
        RuleSwitchEnabled(RuleSwitch::RegulatedGoodsGambling),
        TweetHasLabel(SafetyLabelType::REGULATED_GOODS_GAMBLING)
    ],
    action: drop_post(DropAs::LocalLawsWithheld),
};

pub(super) const REGULATED_GOODS_GAMBLING_TOMBSTONE_LOCAL_LAWS_WITHHELD_MEDIA: Rule =
    REGULATED_GOODS_GAMBLING_DROP_LOCAL_LAWS_WITHHELD
        .with_action(tombstone(TombstoneReason::LocalLawsWithheldMedia));

pub(super) const REGULATED_GOODS_GAMBLING_TOMBSTONE_LOCAL_LAWS_WITHHELD_POST: Rule =
    REGULATED_GOODS_GAMBLING_DROP_LOCAL_LAWS_WITHHELD
        .with_action(tombstone(TombstoneReason::LocalLawsWithheldPost));

pub(super) const ARTICLE_TWEET_CONTENT_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::ArticleTweetContent,
    audience: Everyone,
    when: all![TweetHasArticle, !TweetArticleIsPublished],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const ARTICLE_TWEET_CONTENT_TOMBSTONE_UNSPECIFIED: Rule =
    ARTICLE_TWEET_CONTENT_DROP_UNSPECIFIED.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const PROTECTED_COMMUNITY_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::ProtectedCommunityTweet,
    audience: NonAuthors,
    when: all![TweetIsCommunityTweet, AuthorIsProtected],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const PROTECTED_COMMUNITY_TWEET_TOMBSTONE_UNSPECIFIED: Rule =
    PROTECTED_COMMUNITY_TWEET_DROP_UNSPECIFIED.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const HIDDEN_COMMUNITY_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::HiddenCommunityTweet,
    audience: NonAuthors,
    when: all![
        TweetIsCommunityTweet,
        TweetCommunityTweetIsHidden,
        !ViewerIsCommunityModerator
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const HIDDEN_COMMUNITY_TWEET_TOMBSTONE_COMMUNITY_TWEET_HIDDEN: Rule =
    HIDDEN_COMMUNITY_TWEET_DROP_UNSPECIFIED
        .with_action(tombstone(TombstoneReason::CommunityTweetHidden));

pub(super) const AUTHOR_REMOVED_COMMUNITY_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::AuthorRemovedCommunityTweet,
    audience: NonAuthors,
    when: all![
        TweetIsCommunityTweet,
        TweetCommunityTweetAuthorIsRemoved,
        !ViewerIsCommunityModerator
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const AUTHOR_REMOVED_COMMUNITY_TWEET_TOMBSTONE_UNSPECIFIED: Rule =
    AUTHOR_REMOVED_COMMUNITY_TWEET_DROP_UNSPECIFIED
        .with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const OUTER_COMMUNITY_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::OuterCommunityTweet,
    audience: Everyone,
    when: all![TweetIsCommunityTweet, !IsQuotedInnerTweet, TweetIsNullcast],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SENSITIVE_VIEWER_LOGGED_OUT_DROP_MEDIA_LABEL: Rule = Rule {
    id: RuleId::SensitiveViewerLoggedOut,
    audience: NonAuthors,
    when: all![ViewerLoggedOut, TweetHasMedia, HAS_NSFW_MEDIA_LABEL],
    action: drop_post(DropAs::NsfwViewerLoggedOut),
};

pub(super) const SENSITIVE_VIEWER_LOGGED_OUT_DROP_NSFW_FLAG: Rule = Rule {
    id: RuleId::SensitiveViewerLoggedOut,
    audience: NonAuthors,
    when: all![
        ViewerLoggedOut,
        TweetHasMedia,
        !TweetIsRetweet,
        IS_NSFW_FLAGGED
    ],
    action: drop_post(DropAs::NsfwViewerLoggedOut),
};

pub(super) const SENSITIVE_VIEWER_LOGGED_OUT_DROP_TEXT_OR_CARD_LABEL: Rule = Rule {
    id: RuleId::SensitiveViewerLoggedOut,
    audience: NonAuthors,
    when: all![ViewerLoggedOut, HAS_NSFW_TEXT_OR_CARD_LABEL],
    action: drop_post(DropAs::NsfwViewerLoggedOut),
};

pub(super) const SENSITIVE_VIEWER_LOGGED_OUT_TOMBSTONE_NSFW_LOGGED_OUT_MEDIA_LABEL: Rule =
    SENSITIVE_VIEWER_LOGGED_OUT_DROP_MEDIA_LABEL
        .with_action(tombstone(TombstoneReason::NsfwLoggedOut));

pub(super) const SENSITIVE_VIEWER_LOGGED_OUT_TOMBSTONE_NSFW_LOGGED_OUT_NSFW_FLAG: Rule =
    SENSITIVE_VIEWER_LOGGED_OUT_DROP_NSFW_FLAG
        .with_action(tombstone(TombstoneReason::NsfwLoggedOut));

pub(super) const SENSITIVE_VIEWER_LOGGED_OUT_TOMBSTONE_NSFW_LOGGED_OUT_TEXT_OR_CARD_LABEL: Rule =
    SENSITIVE_VIEWER_LOGGED_OUT_DROP_TEXT_OR_CARD_LABEL
        .with_action(tombstone(TombstoneReason::NsfwLoggedOut));

pub(super) const SENSITIVE_VIEWER_UNDERAGE_DROP_MEDIA_LABEL: Rule = Rule {
    id: RuleId::SensitiveViewerUnderage,
    audience: NonAuthors,
    when: all![ViewerUnderage, TweetHasMedia, HAS_NSFW_MEDIA_LABEL],
    action: drop_post(DropAs::NsfwViewerIsUnderage),
};

pub(super) const SENSITIVE_VIEWER_UNDERAGE_DROP_NSFW_FLAG: Rule = Rule {
    id: RuleId::SensitiveViewerUnderage,
    audience: NonAuthors,
    when: all![
        ViewerUnderage,
        TweetHasMedia,
        !TweetIsRetweet,
        IS_NSFW_FLAGGED
    ],
    action: drop_post(DropAs::NsfwViewerIsUnderage),
};

pub(super) const SENSITIVE_VIEWER_UNDERAGE_DROP_TEXT_OR_CARD_LABEL: Rule = Rule {
    id: RuleId::SensitiveViewerUnderage,
    audience: NonAuthors,
    when: all![ViewerUnderage, HAS_NSFW_TEXT_OR_CARD_LABEL],
    action: drop_post(DropAs::NsfwViewerIsUnderage),
};

pub(super) const SENSITIVE_VIEWER_UNDERAGE_TOMBSTONE_MEDIA_LABEL: Rule =
    SENSITIVE_VIEWER_UNDERAGE_DROP_MEDIA_LABEL
        .with_action(tombstone(TombstoneReason::NsfwViewerIsUnderage));

pub(super) const SENSITIVE_VIEWER_UNDERAGE_TOMBSTONE_NSFW_FLAG: Rule =
    SENSITIVE_VIEWER_UNDERAGE_DROP_NSFW_FLAG
        .with_action(tombstone(TombstoneReason::NsfwViewerIsUnderage));

pub(super) const SENSITIVE_VIEWER_UNDERAGE_TOMBSTONE_TEXT_OR_CARD_LABEL: Rule =
    SENSITIVE_VIEWER_UNDERAGE_DROP_TEXT_OR_CARD_LABEL
        .with_action(tombstone(TombstoneReason::NsfwViewerIsUnderage));

pub(super) const SENSITIVE_VIEWER_NO_STATED_AGE_DROP_MEDIA_LABEL: Rule = Rule {
    id: RuleId::SensitiveViewerNoStatedAge,
    audience: NonAuthors,
    when: all![
        ViewerNoStatedAge,
        ViewerAccountOrRequestCountryIn(CountryList::NsfwGating),
        TweetHasMedia,
        HAS_NSFW_MEDIA_LABEL
    ],
    action: drop_post(DropAs::NsfwViewerHasNoStatedAge),
};

pub(super) const SENSITIVE_VIEWER_NO_STATED_AGE_DROP_NSFW_FLAG: Rule = Rule {
    id: RuleId::SensitiveViewerNoStatedAge,
    audience: NonAuthors,
    when: all![
        ViewerNoStatedAge,
        ViewerAccountOrRequestCountryIn(CountryList::NsfwGating),
        TweetHasMedia,
        !TweetIsRetweet,
        IS_NSFW_FLAGGED
    ],
    action: drop_post(DropAs::NsfwViewerHasNoStatedAge),
};

pub(super) const SENSITIVE_VIEWER_NO_STATED_AGE_DROP_TEXT_OR_CARD_LABEL: Rule = Rule {
    id: RuleId::SensitiveViewerNoStatedAge,
    audience: NonAuthors,
    when: all![
        ViewerNoStatedAge,
        ViewerAccountOrRequestCountryIn(CountryList::NsfwGating),
        HAS_NSFW_TEXT_OR_CARD_LABEL
    ],
    action: drop_post(DropAs::NsfwViewerHasNoStatedAge),
};

pub(super) const SENSITIVE_VIEWER_NO_STATED_AGE_TOMBSTONE_MEDIA_LABEL: Rule =
    SENSITIVE_VIEWER_NO_STATED_AGE_DROP_MEDIA_LABEL
        .with_action(tombstone(TombstoneReason::NsfwViewerHasNoStatedAge));

pub(super) const SENSITIVE_VIEWER_NO_STATED_AGE_TOMBSTONE_NSFW_FLAG: Rule =
    SENSITIVE_VIEWER_NO_STATED_AGE_DROP_NSFW_FLAG
        .with_action(tombstone(TombstoneReason::NsfwViewerHasNoStatedAge));

pub(super) const SENSITIVE_VIEWER_NO_STATED_AGE_TOMBSTONE_TEXT_OR_CARD_LABEL: Rule =
    SENSITIVE_VIEWER_NO_STATED_AGE_DROP_TEXT_OR_CARD_LABEL
        .with_action(tombstone(TombstoneReason::NsfwViewerHasNoStatedAge));

pub(super) const NSFW_SENSITIVE_VIEWER_TWEET_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwSensitiveViewerTweet,
    audience: NonAuthors,
    when: all![!ViewerAllowsSensitiveMedia, IS_NSFW_SENSITIVE_TWEET],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const NSFW_SENSITIVE_VIEWER_USER_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwSensitiveViewerUser,
    audience: NonAuthors,
    when: all![!ViewerAllowsSensitiveMedia, IS_NSFW_SENSITIVE_AUTHOR],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const EXCLUSIVE_TWEET_DROP_LOGGED_OUT: Rule = Rule {
    id: RuleId::ExclusiveTweet,
    audience: Everyone,
    when: all![TweetHasExclusiveContent, ViewerLoggedOut],
    action: drop_post(DropAs::ExclusiveTweet),
};

pub(super) const EXCLUSIVE_TWEET_DROP_RETWEET: Rule = Rule {
    id: RuleId::ExclusiveTweet,
    audience: Everyone,
    when: all![
        TweetHasExclusiveContent,
        !ViewerIsConversationAuthor,
        !ViewerSuperFollowsAuthor,
        TweetIsRetweet
    ],
    action: drop_post(DropAs::ExclusiveTweet),
};

pub(super) const EXCLUSIVE_TWEET_DROP_NON_SUPER_FOLLOWER: Rule = Rule {
    id: RuleId::ExclusiveTweet,
    audience: NonAuthors,
    when: all![
        TweetHasExclusiveContent,
        !ViewerIsConversationAuthor,
        !ViewerSuperFollowsAuthor
    ],
    action: drop_post(DropAs::ExclusiveTweet),
};

pub(super) const EXCLUSIVE_TWEET_TOMBSTONE_LOGGED_OUT: Rule =
    EXCLUSIVE_TWEET_DROP_LOGGED_OUT.with_action(tombstone(TombstoneReason::ExclusiveTweet));

pub(super) const EXCLUSIVE_TWEET_TOMBSTONE_RETWEET: Rule =
    EXCLUSIVE_TWEET_DROP_RETWEET.with_action(tombstone(TombstoneReason::ExclusiveTweet));

pub(super) const EXCLUSIVE_TWEET_TOMBSTONE_NON_SUPER_FOLLOWER: Rule =
    EXCLUSIVE_TWEET_DROP_NON_SUPER_FOLLOWER.with_action(tombstone(TombstoneReason::ExclusiveTweet));

pub(super) const ALL_EXCLUSIVE_TWEETS_DROP: Rule = Rule {
    id: RuleId::AllExclusiveTweets,
    audience: Everyone,
    when: all![TweetHasExclusiveContent],
    action: drop_post(DropAs::ExclusiveTweet),
};

pub(super) const AUTHOR_BLOCKS_VIEWER_EXCLUSIVE_CONTENT_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::AuthorBlocksViewerExclusiveContent,
    audience: NonAuthors,
    when: all![ViewerIsBlockedByAuthor, TweetHasExclusiveContent],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const CREATOR_TWEET_NSFW_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::CreatorTweetNsfw,
    audience: NonAuthors,
    when: all![
        TweetHasMedia,
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        TweetHasExclusiveContent
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const TRUSTED_FRIENDS_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::TrustedFriendsTweet,
    audience: NonAuthors,
    when: all![
        TweetIsTrustedFriendsTweet,
        !ViewerIsTrustedFriendsListMemberOrOwner
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const TRUSTED_FRIENDS_TWEET_TOMBSTONE_UNSPECIFIED: Rule =
    TRUSTED_FRIENDS_TWEET_DROP_UNSPECIFIED.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const ALL_TRUSTED_FRIENDS_TWEETS_DROP: Rule = Rule {
    id: RuleId::AllTrustedFriendsTweets,
    audience: Everyone,
    when: all![TweetIsTrustedFriendsTweet],
    action: drop_post(DropAs::TrustedFriendsTweet),
};

const NSFW_HIGH_PRECISION_CHANGED_AT: u64 = 1705536000000;

pub(super) const NSFW_HIGH_PRECISION_BLUR_NUDITY: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        TweetCreatedAfter(NSFW_HIGH_PRECISION_CHANGED_AT),
        !ViewerAllowsSensitiveMedia
    ],
    action: blur(BlurReason::Nudity),
};

pub(super) const NSFW_HIGH_PRECISION_BLUR_SENSITIVE: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        !TweetCreatedAfter(NSFW_HIGH_PRECISION_CHANGED_AT),
        !ViewerAllowsSensitiveMedia
    ],
    action: blur(BlurReason::Sensitive),
};

pub(super) const NSFW_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION)],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const NSFW_HIGH_PRECISION_TOMBSTONE_LOCAL_REGULATIONS: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        RequestCountryIn(CountryList::LocalRegulations)
    ],
    action: tombstone(TombstoneReason::LocalRegulations),
};

pub(super) const NSFW_HIGH_PRECISION_TOMBSTONE_AGE_VERIFICATION: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Unsupported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES
    ],
    action: tombstone(TombstoneReason::SensitiveViewerAgeVerification),
};

pub(super) const NSFW_HIGH_PRECISION_TOMBSTONE_UPDATE_APP_IOS: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::IosNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppIos),
};

pub(super) const NSFW_HIGH_PRECISION_TOMBSTONE_UPDATE_APP_ANDROID: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::AndroidNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppAndroid),
};

pub(super) const NSFW_HIGH_PRECISION_BLUR_SENSITIVE_AGE_PROMPT: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        !TweetCreatedAfter(NSFW_HIGH_PRECISION_CHANGED_AT),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: blur_with_age_prompt(BlurReason::Sensitive),
};

pub(super) const NSFW_HIGH_PRECISION_BLUR_SENSITIVE_ALL_USERS: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: Everyone,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        !TweetCreatedAfter(NSFW_HIGH_PRECISION_CHANGED_AT),
        !ViewerAllowsSensitiveMedia,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: blur(BlurReason::Sensitive),
};

pub(super) const NSFW_HIGH_PRECISION_BLUR_NUDITY_AGE_PROMPT: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        TweetCreatedAfter(NSFW_HIGH_PRECISION_CHANGED_AT),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: blur_with_age_prompt(BlurReason::Nudity),
};

pub(super) const NSFW_HIGH_PRECISION_BLUR_NUDITY_ALL_USERS: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: Everyone,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        TweetCreatedAfter(NSFW_HIGH_PRECISION_CHANGED_AT),
        !ViewerAllowsSensitiveMedia,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: blur(BlurReason::Nudity),
};

pub(super) const NSFW_HIGH_PRECISION_LEGACY_INTERSTITIAL: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: Everyone,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        !ClientHas(ClientSwitch::ModernBlur)
    ],
    action: legacy_nsfw_interstitial(),
};

pub(super) const NSFW_HIGH_PRECISION_AUTHOR_WARNING_NUDITY: Rule = Rule {
    id: RuleId::NsfwHighPrecision,
    audience: OnlyAuthor,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION),
        !IS_NSFW_FLAGGED,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: author_media_warning(AuthorMediaWarningReason::Nudity),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_BLUR: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        !ViewerAllowsSensitiveMedia
    ],
    action: blur(BlurReason::Violence),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: NonAuthors,
    when: all![TweetHasLabel(
        SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION
    )],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_TOMBSTONE_UPDATE_APP_IOS: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::IosNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppIos),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_TOMBSTONE_UPDATE_APP_ANDROID: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::AndroidNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppAndroid),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_BLUR_ALL_USERS: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: Everyone,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        !ViewerAllowsSensitiveMedia,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: blur(BlurReason::Violence),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_LEGACY_INTERSTITIAL: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: Everyone,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        !ClientHas(ClientSwitch::ModernBlur)
    ],
    action: legacy_nsfw_interstitial(),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_AUTHOR_WARNING: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: OnlyAuthor,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        !IS_NSFW_FLAGGED,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: author_media_warning(AuthorMediaWarningReason::Violence),
};

pub(super) const GORE_AND_VIOLENCE_HIGH_PRECISION_BLUR_AGE_PROMPT: Rule = Rule {
    id: RuleId::GoreAndViolenceHighPrecision,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: blur_with_age_prompt(BlurReason::Violence),
};

pub(super) const GORE_AND_VIOLENCE_IGNORING_SETTINGS_BLUR: Rule = Rule {
    id: RuleId::GoreAndViolenceIgnoringSettings,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
        ClientHas(ClientSwitch::GoreBlurIgnoresSettings)
    ],
    action: blur(BlurReason::Violence),
};

pub(super) const NSFW_CARD_IMAGE_BLUR_SENSITIVE: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        !ViewerAllowsSensitiveMedia
    ],
    action: blur(BlurReason::Sensitive),
};

pub(super) const NSFW_CARD_IMAGE_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE)],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const NSFW_CARD_IMAGE_TOMBSTONE_AGE_VERIFICATION: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Unsupported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: tombstone(TombstoneReason::SensitiveViewerAgeVerification),
};

pub(super) const NSFW_CARD_IMAGE_TOMBSTONE_UPDATE_APP_IOS: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::IosNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppIos),
};

pub(super) const NSFW_CARD_IMAGE_TOMBSTONE_UPDATE_APP_ANDROID: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::AndroidNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppAndroid),
};

pub(super) const NSFW_CARD_IMAGE_BLUR_SENSITIVE_AGE_PROMPT: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: blur_with_age_prompt(BlurReason::Sensitive),
};

pub(super) const NSFW_CARD_IMAGE_BLUR_SENSITIVE_ALL_USERS: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: Everyone,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        !ViewerAllowsSensitiveMedia,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: blur(BlurReason::Sensitive),
};

pub(super) const NSFW_CARD_IMAGE_LEGACY_INTERSTITIAL: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: Everyone,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        !ClientHas(ClientSwitch::ModernBlur)
    ],
    action: legacy_nsfw_interstitial(),
};

pub(super) const NSFW_CARD_IMAGE_AUTHOR_WARNING_NUDITY: Rule = Rule {
    id: RuleId::NsfwCardImage,
    audience: OnlyAuthor,
    when: all![
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE),
        !IS_NSFW_FLAGGED,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: author_media_warning(AuthorMediaWarningReason::Nudity),
};

pub(super) const NSFW_ADMIN_BLUR_SENSITIVE: Rule = Rule {
    id: RuleId::NsfwAdmin,
    audience: NonAuthors,
    when: all![IS_NSFW_ADMIN, TweetHasMedia, !ViewerAllowsSensitiveMedia],
    action: blur(BlurReason::Sensitive),
};

pub(super) const NSFW_ADMIN_BLUR_SENSITIVE_AGE_PROMPT: Rule = Rule {
    id: RuleId::NsfwAdmin,
    audience: NonAuthors,
    when: all![
        TweetNsfwAdminFlag,
        TweetHasMedia,
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: blur_with_age_prompt(BlurReason::Sensitive),
};

pub(super) const NSFW_ADMIN_BLUR_SENSITIVE_ALL_USERS: Rule = Rule {
    id: RuleId::NsfwAdmin,
    audience: Everyone,
    when: all![
        TweetNsfwAdminFlag,
        TweetHasMedia,
        !ViewerAllowsSensitiveMedia,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: blur(BlurReason::Sensitive),
};

pub(super) const NSFW_USER_BLUR_SENSITIVE_USER: Rule = Rule {
    id: RuleId::NsfwUser,
    audience: NonAuthors,
    when: all![IS_NSFW_USER, TweetHasMedia, !ViewerAllowsSensitiveMedia],
    action: blur(BlurReason::SensitiveUser),
};

pub(super) const NSFW_USER_BLUR_SENSITIVE_USER_AGE_PROMPT: Rule = Rule {
    id: RuleId::NsfwUser,
    audience: NonAuthors,
    when: all![
        TweetNsfwUserFlag,
        TweetHasMedia,
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: blur_with_age_prompt(BlurReason::SensitiveUser),
};

pub(super) const NSFW_USER_BLUR_SENSITIVE_USER_ALL_USERS: Rule = Rule {
    id: RuleId::NsfwUser,
    audience: Everyone,
    when: all![
        TweetNsfwUserFlag,
        TweetHasMedia,
        !ViewerAllowsSensitiveMedia,
        ClientHas(ClientSwitch::ModernBlur)
    ],
    action: blur(BlurReason::SensitiveUser),
};

pub(super) const NSFW_ACCOUNT_TOMBSTONE_AGE_VERIFICATION: Rule = Rule {
    id: RuleId::NsfwAccount,
    audience: NonAuthors,
    when: all![
        TWEET_IS_NSFW_FLAGGED,
        TweetHasMedia,
        ClientVerifyBlurSupportIs(VerifyBlurSupport::Unsupported),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: tombstone(TombstoneReason::SensitiveViewerAgeVerification),
};

pub(super) const NSFW_ACCOUNT_TOMBSTONE_UPDATE_APP_IOS: Rule = Rule {
    id: RuleId::NsfwAccount,
    audience: NonAuthors,
    when: all![
        TWEET_IS_NSFW_FLAGGED,
        TweetHasMedia,
        ClientVerifyBlurSupportIs(VerifyBlurSupport::IosNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppIos),
};

pub(super) const NSFW_ACCOUNT_TOMBSTONE_UPDATE_APP_ANDROID: Rule = Rule {
    id: RuleId::NsfwAccount,
    audience: NonAuthors,
    when: all![
        TWEET_IS_NSFW_FLAGGED,
        TweetHasMedia,
        ClientVerifyBlurSupportIs(VerifyBlurSupport::AndroidNeedsUpdate),
        VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES
    ],
    action: tombstone(TombstoneReason::UpdateAppAndroid),
};

pub(super) const NSFW_ACCOUNT_LEGACY_INTERSTITIAL: Rule = Rule {
    id: RuleId::NsfwAccount,
    audience: Everyone,
    when: all![
        TWEET_IS_NSFW_FLAGGED,
        TweetHasMedia,
        !ViewerAllowsSensitiveMedia,
        !ClientHas(ClientSwitch::ModernBlur)
    ],
    action: legacy_nsfw_interstitial(),
};

pub(super) const ORIGINAL_TWEET_ADULT_MEDIA_PROPAGATION_BLUR_SENSITIVE: Rule = Rule {
    id: RuleId::OriginalTweetAdultMediaPropagation,
    audience: Everyone,
    when: all![ReactedToPostHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION)],
    action: blur(BlurReason::Sensitive),
};

pub(super) const ORIGINAL_TWEET_GORE_MEDIA_PROPAGATION_BLUR_VIOLENCE: Rule = Rule {
    id: RuleId::OriginalTweetGoreMediaPropagation,
    audience: Everyone,
    when: all![ReactedToPostHasLabel(
        SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION
    )],
    action: blur(BlurReason::Violence),
};

pub(super) const PROTECTED_ORIGINAL_AUTHOR_DROP: Rule = Rule {
    id: RuleId::ProtectedOriginalAuthor,
    audience: Everyone,
    when: all![ReactedToAuthorIsProtected],
    action: drop_post(DropAs::AuthorIsProtected),
};

pub(super) const DMCA_MEDIA_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::DmcaMedia,
    audience: Everyone,
    when: all![TweetHasDmcaMedia],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const GEO_RESTRICTED_MEDIA_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::GeoRestrictedMedia,
    audience: NonAuthors,
    when: all![TweetMediaGeoRestrictedInRequestCountry],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NSFW_USER_TWEET_FLAG_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwUserTweetFlag,
    audience: Everyone,
    when: all![TweetNsfwUserFlag],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const NSFW_ADMIN_TWEET_FLAG_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwAdminTweetFlag,
    audience: Everyone,
    when: all![TweetNsfwAdminFlag],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const NSFW_HIGH_RECALL_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwHighRecall,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::NSFW_HIGH_RECALL)],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const DO_NOT_AMPLIFY_DROP_UNDESIRABLE: Rule = Rule {
    id: RuleId::DoNotAmplify,
    audience: NonFollowers,
    when: all![TweetHasLabel(SafetyLabelType::DO_NOT_AMPLIFY)],
    action: drop_post(DropAs::PossiblyUndesirable),
};

pub(super) const MALICIOUS_URL_DROP_UNDESIRABLE: Rule = Rule {
    id: RuleId::MaliciousUrl,
    audience: NonFollowers,
    when: all![TweetHasLabel(SafetyLabelType::MALICIOUS_URL)],
    action: drop_post(DropAs::PossiblyUndesirable),
};

pub(super) const SPAM_HIGH_RECALL_DROP_UNDESIRABLE: Rule = Rule {
    id: RuleId::SpamHighRecall,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::SPAM_HIGH_RECALL)],
    action: drop_post(DropAs::PossiblyUndesirable),
};

pub(super) const SPAM_HIGH_RECALL_TOMBSTONE_UNSPECIFIED: Rule =
    SPAM_HIGH_RECALL_DROP_UNDESIRABLE.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const BRAZIL_ELECTION_LEGAL_DROP_UNDESIRABLE: Rule = Rule {
    id: RuleId::BrazilElectionLegal,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::BRAZIL_ELECTION_LEGAL),
        RequestCountryIs("br")
    ],
    action: drop_post(DropAs::PossiblyUndesirable),
};

pub(super) const BRAZIL_ELECTION_LEGAL_TOMBSTONE_UNSPECIFIED: Rule =
    BRAZIL_ELECTION_LEGAL_DROP_UNDESIRABLE.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const ABUSIVE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::Abusive,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::ABUSIVE)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const LOW_QUALITY_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::LowQuality,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::LOW_QUALITY),
        !TweetCreatedAfter(PUBLIC_INTEREST_LABELS_START)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const LOW_QUALITY_TOMBSTONE_UNSPECIFIED: Rule =
    LOW_QUALITY_DROP_UNSPECIFIED.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const DUPLICATE_CONTENT_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::DuplicateContent,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::DUPLICATE_CONTENT)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const DUPLICATE_CONTENT_TOMBSTONE_UNSPECIFIED: Rule =
    DUPLICATE_CONTENT_DROP_UNSPECIFIED.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const SMYTE_SPAM_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SmyteSpamTweet,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::SMYTE_SPAM_TWEET)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SMYTE_SPAM_TWEET_TOMBSTONE_UNSPECIFIED: Rule =
    SMYTE_SPAM_TWEET_DROP_UNSPECIFIED.with_action(tombstone(TombstoneReason::Unspecified));

const GORE_AND_VIOLENCE_DEPRECATED_AT: u64 = 1568246400000;

pub(super) const GORE_AND_VIOLENCE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::GoreAndViolence,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE),
        !TweetCreatedAfter(GORE_AND_VIOLENCE_DEPRECATED_AT)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::GoreAndViolenceTopicHighRecall,
    audience: NonAuthors,
    when: all![TweetHasLabel(
        SafetyLabelType::GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL
    )],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const BYSTANDER_ABUSIVE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::BystanderAbusive,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::BYSTANDER_ABUSIVE)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const DUPLICATE_MENTION_UQF_DROP_UNSPECIFIED: Rule =
    uqf_label_drop::<{ SafetyLabelType::DUPLICATE_MENTION.0 }>(RuleId::DuplicateMentionUqf);

pub(super) const ABUSIVE_UQF_DROP_UNSPECIFIED: Rule =
    uqf_label_drop::<{ SafetyLabelType::ABUSIVE.0 }>(RuleId::AbusiveUqf);

pub(super) const UNTRUSTED_URL_UQF_DROP_UNSPECIFIED: Rule =
    uqf_label_drop::<{ SafetyLabelType::UNTRUSTED_URL.0 }>(RuleId::UntrustedUrlUqf);

pub(super) const DOWNRANK_SPAM_REPLY_UQF_DROP_UNSPECIFIED: Rule =
    uqf_label_drop::<{ SafetyLabelType::DOWNRANK_SPAM_REPLY.0 }>(RuleId::DownrankSpamReplyUqf);

pub(super) const SPAM_HIGH_RECALL_OON_DROP_UNDESIRABLE: Rule = SPAM_HIGH_RECALL_DROP_UNDESIRABLE
    .with_id(RuleId::SpamHighRecallOon)
    .with_audience(NonFollowers);

pub(super) const RISKY_HIGH_VIZ_REPLY_OON_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::RiskyHighVizReplyOon,
    audience: NonFollowers,
    when: all![TweetHasLabel(SafetyLabelType::RISKY_HIGH_VIZ_REPLY)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const BLOCKED_VIEWER_LIMITED_ENGAGEMENT: Rule = Rule {
    id: RuleId::BlockedViewer,
    audience: NonAuthors,
    when: all![ViewerIsBlockedByAuthor],
    action: limit(LimitedEngagementReason::BlockedViewer),
};

pub(super) const BLOCKED_VIEWER_LIMITED_ENGAGEMENT_ROOT_AUTHOR_BLOCKED_VIEWER: Rule = Rule {
    id: RuleId::BlockedViewer,
    audience: Everyone,
    when: all![ViewerIsBlockedByConversationRootAuthor],
    action: limit(LimitedEngagementReason::RootAuthorBlockedViewer),
};

pub(super) const LIMIT_REPLIES_BY_INVITATION_LIMITED_ENGAGEMENT_CONVERSATION_CONTROL: Rule = Rule {
    id: RuleId::LimitRepliesByInvitation,
    audience: Everyone,
    when: all![
        TweetHasConversationControl(ConversationControlArm::ByInvitation),
        !ViewerLoggedOut,
        !TweetIsRetweet,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED
    ],
    action: limit(LimitedEngagementReason::ConversationControl),
};

pub(super) const LIMIT_REPLIES_COMMUNITY_LIMITED_ENGAGEMENT_CONVERSATION_CONTROL: Rule = Rule {
    id: RuleId::LimitRepliesCommunity,
    audience: Everyone,
    when: all![
        TweetHasConversationControl(ConversationControlArm::Community),
        !ViewerLoggedOut,
        !TweetIsRetweet,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
        !ViewerIsFollowedByConversationRootAuthor
    ],
    action: limit(LimitedEngagementReason::ConversationControl),
};

pub(super) const LIMIT_REPLIES_FOLLOWERS_LIMITED_ENGAGEMENT_CONVERSATION_CONTROL: Rule = Rule {
    id: RuleId::LimitRepliesFollowers,
    audience: Everyone,
    when: all![
        TweetHasConversationControl(ConversationControlArm::Followers),
        !ViewerLoggedOut,
        !TweetIsRetweet,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
        !ViewerFollowsConversationRootAuthor
    ],
    action: limit(LimitedEngagementReason::ConversationControl),
};

pub(super) const LIMIT_REPLIES_SUBSCRIBERS_LIMITED_ENGAGEMENT_CONVERSATION_CONTROL: Rule = Rule {
    id: RuleId::LimitRepliesSubscribers,
    audience: Everyone,
    when: all![
        TweetHasConversationControl(ConversationControlArm::Subscribers),
        !ViewerLoggedOut,
        !TweetIsRetweet,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
        !ViewerSuperFollowsConversationRootAuthor
    ],
    action: limit(LimitedEngagementReason::ConversationControl),
};

pub(super) const LIMIT_REPLIES_VERIFIED_LIMITED_ENGAGEMENT_CONVERSATION_CONTROL: Rule = Rule {
    id: RuleId::LimitRepliesVerified,
    audience: Everyone,
    when: all![
        TweetHasConversationControl(ConversationControlArm::Verified),
        !ViewerLoggedOut,
        !TweetIsRetweet,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
        !ViewerHasVerifiedBadge
    ],
    action: limit(LimitedEngagementReason::ConversationControl),
};

pub(super) const LIMIT_REPLIES_MY_NETWORK_LIMITED_ENGAGEMENT_CONVERSATION_CONTROL: Rule = Rule {
    id: RuleId::LimitRepliesMyNetwork,
    audience: Everyone,
    when: all![
        TweetHasConversationControl(ConversationControlArm::MyNetwork),
        !ViewerLoggedOut,
        !TweetIsRetweet,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
        !ViewerIsInConversationRootAuthorNetwork
    ],
    action: limit(LimitedEngagementReason::ConversationControl),
};

pub(super) const LIMIT_REPLIES_CO_LIMITED_ENGAGEMENT_CONVERSATION_CONTROL: Rule = Rule {
    id: RuleId::LimitRepliesCo,
    audience: Everyone,
    when: all![
        TweetHasConversationControl(ConversationControlArm::Co),
        !ViewerLoggedOut,
        !TweetIsRetweet,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
        !ViewerIsInAllowedCountry
    ],
    action: limit(LimitedEngagementReason::ConversationControl),
};

pub(super) const COMMUNITY_TWEET_VIEWER_REMOVED_LIMITED_ENGAGEMENT: Rule = Rule {
    id: RuleId::CommunityTweetViewerRemoved,
    audience: Everyone,
    when: all![
        TweetIsCommunityTweet,
        ViewerIsRemovedFromCommunity,
        ClientHas(ClientSwitch::CommunityViewerRemovedLimits)
    ],
    action: limit(LimitedEngagementReason::CommunityTweetViewerRemoved),
};

pub(super) const DYNAMIC_PRODUCT_AD_LIMITED_ENGAGEMENT: Rule = Rule {
    id: RuleId::DynamicProductAd,
    audience: Everyone,
    when: all![TweetHasLabel(SafetyLabelType::DYNAMIC_PRODUCT_AD)],
    action: limit(LimitedEngagementReason::DynamicProductAd),
};

pub(super) const DYNAMIC_PRODUCT_AD_DROP_UNSPECIFIED: Rule =
    DYNAMIC_PRODUCT_AD_LIMITED_ENGAGEMENT.with_action(drop_post(DropAs::UnspecifiedReason));

pub(super) const LOCAL_TWEET_LIMITED_ENGAGEMENT: Rule = Rule {
    id: RuleId::LocalTweet,
    audience: Everyone,
    when: all![
        TweetHasNarrowcastPlace,
        !ViewerLoggedOut,
        VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
        ViewerIsOutsideNarrowcastPlace
    ],
    action: limit(LimitedEngagementReason::LocalTweet),
};

pub(super) const READ_ONLY_VIEWER_LIMITED_ENGAGEMENT: Rule = Rule {
    id: RuleId::ReadOnlyViewer,
    audience: Everyone,
    when: all![ViewerReadOnly],
    action: limit(LimitedEngagementReason::ReadonlyViewer),
};

pub(super) const EXCLUSIVE_REPLY_DROP_EXCLUSIVE_TWEET_LOGGED_OUT: Rule = Rule {
    id: RuleId::ExclusiveReply,
    audience: Everyone,
    when: all![TweetHasExclusiveContent, TweetIsReply, ViewerLoggedOut],
    action: drop_post(DropAs::ExclusiveTweet),
};

pub(super) const EXCLUSIVE_REPLY_DROP_EXCLUSIVE_TWEET_NON_SUPER_FOLLOWER: Rule = Rule {
    id: RuleId::ExclusiveReply,
    audience: NonAuthors,
    when: all![
        TweetHasExclusiveContent,
        TweetIsReply,
        !ViewerIsConversationAuthor,
        !ViewerSuperFollowsAuthor
    ],
    action: drop_post(DropAs::ExclusiveTweet),
};

pub(super) const ROOT_AUTHOR_BLOCKS_VIEWER_EXCLUSIVE_CONTENT_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::RootAuthorBlocksViewerExclusiveContent,
    audience: NonAuthors,
    when: all![
        ViewerIsBlockedByConversationRootAuthor,
        TweetHasExclusiveContent
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NSFW_VIEWER_UNDERAGE_TOMBSTONE_MEDIA_LABEL: Rule = Rule {
    id: RuleId::NsfwViewerUnderage,
    audience: NonAuthors,
    when: all![ViewerUnderage, TweetHasMedia, HAS_NSFW_ONLY_MEDIA_LABEL],
    action: tombstone(TombstoneReason::NsfwViewerIsUnderage),
};

pub(super) const NSFW_VIEWER_UNDERAGE_TOMBSTONE_NSFW_FLAG: Rule =
    SENSITIVE_VIEWER_UNDERAGE_TOMBSTONE_NSFW_FLAG.with_id(RuleId::NsfwViewerUnderage);

pub(super) const NSFW_VIEWER_UNDERAGE_TOMBSTONE_TEXT_OR_CARD_LABEL: Rule =
    SENSITIVE_VIEWER_UNDERAGE_TOMBSTONE_TEXT_OR_CARD_LABEL.with_id(RuleId::NsfwViewerUnderage);

pub(super) const NSFW_VIEWER_NO_STATED_AGE_TOMBSTONE_MEDIA_LABEL: Rule = Rule {
    id: RuleId::NsfwViewerNoStatedAge,
    audience: NonAuthors,
    when: all![
        ViewerNoStatedAge,
        ViewerAccountOrRequestCountryIn(CountryList::NsfwGating),
        TweetHasMedia,
        HAS_NSFW_ONLY_MEDIA_LABEL
    ],
    action: tombstone(TombstoneReason::NsfwViewerHasNoStatedAge),
};

pub(super) const NSFW_VIEWER_NO_STATED_AGE_TOMBSTONE_NSFW_FLAG: Rule =
    SENSITIVE_VIEWER_NO_STATED_AGE_TOMBSTONE_NSFW_FLAG.with_id(RuleId::NsfwViewerNoStatedAge);

pub(super) const NSFW_VIEWER_NO_STATED_AGE_TOMBSTONE_TEXT_OR_CARD_LABEL: Rule =
    SENSITIVE_VIEWER_NO_STATED_AGE_TOMBSTONE_TEXT_OR_CARD_LABEL
        .with_id(RuleId::NsfwViewerNoStatedAge);

pub(super) const GRAPHIC_VIEWER_UNDERAGE_TOMBSTONE_GRAPHIC_UNDERAGE: Rule = Rule {
    id: RuleId::GraphicViewerUnderage,
    audience: NonAuthors,
    when: all![
        ViewerUnderage,
        TweetHasMedia,
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION)
    ],
    action: tombstone(TombstoneReason::GraphicViewerIsUnderage),
};

pub(super) const GRAPHIC_VIEWER_NO_STATED_AGE_TOMBSTONE_GRAPHIC_NO_STATED_AGE: Rule = Rule {
    id: RuleId::GraphicViewerNoStatedAge,
    audience: NonAuthors,
    when: all![
        ViewerNoStatedAge,
        ViewerAccountOrRequestCountryIn(CountryList::NsfwGating),
        TweetHasMedia,
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION)
    ],
    action: tombstone(TombstoneReason::GraphicViewerHasNoStatedAge),
};

pub(super) const RISKY_HIGH_VIZ_REPLY_WITH_NSFW_HP_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::RiskyHighVizReplyWithNsfwHp,
    audience: NonAuthors,
    when: all![
        TweetHasLabel(SafetyLabelType::RISKY_HIGH_VIZ_REPLY),
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const RESTRICTED_KEYWORD_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::RestrictedKeyword,
    audience: NonAuthors,
    when: all![ViewerHasMatchingRestrictedKeyword],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const MUTED_KEYWORD_TWEET_REPLIES_INTERSTITIAL: Rule = Rule {
    id: RuleId::MutedKeywordTweetReplies,
    audience: NonAuthors,
    when: any![
        ViewerHasMatchingReplyMutedKeyword,
        all![
            ViewerHasMatchingReplyMutedKeywordExcludingFollowed,
            !ViewerFollowsAuthor
        ]
    ],
    action: label_interstitial(LabelInterstitialSpec::MutedKeywordTweetReplies),
};
