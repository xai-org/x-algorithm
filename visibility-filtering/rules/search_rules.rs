use crate::models::{AuthorLabel, SafetyLabelType};
use crate::rules::rule_spec::conditions::{HAS_HRCJ_NSFW_AUTHOR_LABEL, HAS_HRCJ_NSFW_TWEET_LABEL};
use crate::rules::rule_spec::leaves::*;
use crate::rules::rule_spec::rule::Audience::{self, Everyone, NonAuthors, NonFollowers};
use crate::rules::rule_spec::rule::{all, any, Rule};
use crate::rules::rule_spec::*;

const fn safe_search_author_label_drop<const LABEL: u8>(
    id: RuleId,
    audience: Audience,
    reason: DropAs,
) -> Rule {
    Rule {
        id,
        audience,
        when: all![
            ViewerOptInSafeSearch,
            AuthorHasLabel(AuthorLabel::from_index::<LABEL>())
        ],
        action: drop_post(reason),
    }
}

const fn safe_search_tweet_label_drop<const LABEL: i32>(id: RuleId, reason: DropAs) -> Rule {
    Rule {
        id,
        audience: NonAuthors,
        when: all![ViewerOptInSafeSearch, TweetHasLabel(SafetyLabelType(LABEL))],
        action: drop_post(reason),
    }
}

pub(super) const SEARCH_VIEWER_BLOCKS_AUTHOR_DROP: Rule = Rule {
    id: RuleId::SearchViewerBlocksAuthor,
    audience: Everyone,
    when: all![
        !ViewerLoggedOut,
        ViewerOptInHideBlockedAndMuted,
        ViewerBlocksAuthor
    ],
    action: drop_post(DropAs::ViewerBlocksAuthor),
};

pub(super) const SEARCH_VIEWER_MUTES_AUTHOR_DROP: Rule = Rule {
    id: RuleId::SearchViewerMutesAuthor,
    audience: Everyone,
    when: all![
        !ViewerLoggedOut,
        ViewerOptInHideBlockedAndMuted,
        ViewerMutesAuthor
    ],
    action: drop_post(DropAs::ViewerMutesAuthor),
};

pub(super) const SEARCH_BLACKLIST_USER_LABEL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SearchBlacklistUserLabel,
    audience: NonAuthors,
    when: all![
        !SearchQueryScopedToAuthor,
        AuthorHasLabel(AuthorLabel::SearchBlacklist)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const DELAYED_REMEDIATION_USER_LABEL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::DelayedRemediationUserLabel,
    audience: NonAuthors,
    when: all![AuthorHasLabel(AuthorLabel::DelayedRemediation)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const EGREGIOUS_NSFW_USER_LABEL_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::EgregiousNsfwUserLabel,
    audience: NonAuthors,
    when: all![AuthorHasLabel(AuthorLabel::EgregiousNsfw)],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SPAMMY_USER_MODEL_HIGH_PRECISION_USER_LABEL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SpammyUserModelHighPrecisionUserLabel,
    audience: NonFollowers,
    when: all![
        !SearchQueryScopedToAuthor,
        AuthorHasLabel(AuthorLabel::SpammyUserModelHighPrecision)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_NSFW_ADMIN_AUTHOR_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwAdminAuthor,
    audience: NonAuthors,
    when: all![ViewerOptInSafeSearch, AuthorIsNsfwAdmin],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_USER_AUTHOR_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwUserAuthor,
    audience: NonAuthors,
    when: all![ViewerOptInSafeSearch, AuthorIsNsfwUser],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_HIGH_PRECISION_USER_LABEL_DROP_NSFW_MEDIA: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::NsfwHighPrecision as u8 }>(
        RuleId::SafeSearchNsfwHighPrecisionUserLabel,
        NonAuthors,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_HIGH_RECALL_USER_LABEL_DROP_NSFW_MEDIA: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::NsfwHighRecall as u8 }>(
        RuleId::SafeSearchNsfwHighRecallUserLabel,
        NonAuthors,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_AVATAR_USER_LABEL_DROP_NSFW_MEDIA: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::NsfwAvatarImage as u8 }>(
        RuleId::SafeSearchNsfwAvatarUserLabel,
        NonAuthors,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_BANNER_USER_LABEL_DROP_NSFW_MEDIA: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::NsfwBannerImage as u8 }>(
        RuleId::SafeSearchNsfwBannerUserLabel,
        NonAuthors,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_TEXT_USER_LABEL_DROP_NSFW_MEDIA: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::NsfwText as u8 }>(
        RuleId::SafeSearchNsfwTextUserLabel,
        NonAuthors,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_ABUSIVE_HIGH_RECALL_USER_LABEL_DROP_UNSPECIFIED: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::AbusiveHighRecall as u8 }>(
        RuleId::SafeSearchAbusiveHighRecallUserLabel,
        NonFollowers,
        DropAs::UnspecifiedReason,
    );

pub(super) const SAFE_SEARCH_NOT_GRADUATED_USER_LABEL_DROP_UNSPECIFIED: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::NotGraduated as u8 }>(
        RuleId::SafeSearchNotGraduatedUserLabel,
        NonFollowers,
        DropAs::UnspecifiedReason,
    );

pub(super) const SAFE_SEARCH_DOWNRANK_SPAM_REPLY_USER_LABEL_DROP_UNSPECIFIED: Rule =
    safe_search_author_label_drop::<{ AuthorLabel::DownrankSpamReply as u8 }>(
        RuleId::SafeSearchDownrankSpamReplyUserLabel,
        NonAuthors,
        DropAs::UnspecifiedReason,
    );

pub(super) const RISKY_HIGH_VIZ_REPLY_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::RiskyHighVizReply,
    audience: NonAuthors,
    when: all![TweetHasLabel(SafetyLabelType::RISKY_HIGH_VIZ_REPLY)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const COPYPASTA_SPAM_ALL_VIEWERS_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::CopypastaSpamAllViewers,
    audience: Everyone,
    when: all![
        !SearchQueryScopedToAuthor,
        TweetHasLabel(SafetyLabelType::COPYPASTA_SPAM)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const COPYPASTA_SPAM_NON_FOLLOWER_DROP_UNSPECIFIED: Rule =
    COPYPASTA_SPAM_ALL_VIEWERS_DROP_UNSPECIFIED
        .with_id(RuleId::CopypastaSpamNonFollower)
        .with_audience(NonFollowers);

pub(super) const SEARCH_BLACKLIST_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SearchBlacklistTweet,
    audience: NonAuthors,
    when: all![
        !SearchQueryScopedToAuthor,
        TweetHasLabel(SafetyLabelType::SEARCH_BLACKLIST)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SEARCH_BLACKLIST_HIGH_RECALL_TWEET_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SearchBlacklistHighRecallTweet,
    audience: NonAuthors,
    when: all![
        !SearchQueryScopedToAuthor,
        TweetHasLabel(SafetyLabelType::SEARCH_BLACKLIST_HIGH_RECALL)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_NSFW_ADMIN_TWEET_FLAG_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwAdminTweetFlag,
    audience: NonAuthors,
    when: all![ViewerOptInSafeSearch, TweetNsfwAdminFlag],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_USER_TWEET_FLAG_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwUserTweetFlag,
    audience: NonAuthors,
    when: all![ViewerOptInSafeSearch, TweetNsfwUserFlag],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::NSFW_HIGH_PRECISION.0 }>(
        RuleId::SafeSearchNsfwHighPrecision,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_HIGH_RECALL_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::NSFW_HIGH_RECALL.0 }>(
        RuleId::SafeSearchNsfwHighRecall,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_TEXT_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::NSFW_TEXT.0 }>(
        RuleId::SafeSearchNsfwText,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_TEXT_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::NSFW_TEXT_HIGH_PRECISION.0 }>(
        RuleId::SafeSearchNsfwTextHighPrecision,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_VIDEO_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::NSFW_VIDEO.0 }>(
        RuleId::SafeSearchNsfwVideo,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_CARD_IMAGE_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::NSFW_CARD_IMAGE.0 }>(
        RuleId::SafeSearchNsfwCardImage,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_NSFW_REPORTED_HEURISTICS_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::NSFW_REPORTED_HEURISTICS.0 }>(
        RuleId::SafeSearchNsfwReportedHeuristics,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION.0 }>(
        RuleId::SafeSearchGoreAndViolenceHighPrecision,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_REPORTED_HEURISTICS_DROP_NSFW_MEDIA: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::GORE_AND_VIOLENCE_REPORTED_HEURISTICS.0 }>(
        RuleId::SafeSearchGoreAndViolenceReportedHeuristics,
        DropAs::ContainNsfwMedia,
    );

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL_DROP_UNSPECIFIED: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL.0 }>(
        RuleId::SafeSearchGoreAndViolenceTopicHighRecall,
        DropAs::UnspecifiedReason,
    );

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_DROP_UNSPECIFIED: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::GORE_AND_VIOLENCE.0 }>(
        RuleId::SafeSearchGoreAndViolence,
        DropAs::UnspecifiedReason,
    );

pub(super) const SAFE_SEARCH_ABUSIVE_DROP_UNSPECIFIED: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::ABUSIVE.0 }>(
        RuleId::SafeSearchAbusive,
        DropAs::UnspecifiedReason,
    );

pub(super) const SAFE_SEARCH_BYSTANDER_ABUSIVE_DROP_UNSPECIFIED: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::BYSTANDER_ABUSIVE.0 }>(
        RuleId::SafeSearchBystanderAbusive,
        DropAs::UnspecifiedReason,
    );

pub(super) const SAFE_SEARCH_DOWNRANK_SPAM_REPLY_DROP_UNSPECIFIED: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::DOWNRANK_SPAM_REPLY.0 }>(
        RuleId::SafeSearchDownrankSpamReply,
        DropAs::UnspecifiedReason,
    );

pub(super) const SAFE_SEARCH_UNTRUSTED_URL_DROP_UNSPECIFIED: Rule =
    safe_search_tweet_label_drop::<{ SafetyLabelType::UNTRUSTED_URL.0 }>(
        RuleId::SafeSearchUntrustedUrl,
        DropAs::UnspecifiedReason,
    );

pub(super) const SEARCH_NSFA_VIEWER_UNDERAGE_DROP: Rule = Rule {
    id: RuleId::SearchNsfaViewerUnderage,
    audience: NonAuthors,
    when: all![
        ViewerUnderage,
        any![
            TweetHasLabel(SafetyLabelType::GROK_NSFA),
            TweetHasLabel(SafetyLabelType::SOFT_NSFW)
        ]
    ],
    action: drop_post(DropAs::NsfwViewerIsUnderage),
};

pub(super) const HIGH_PROACTIVE_TOS_SCORE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::HighProactiveTosScore,
    audience: NonFollowers,
    when: all![
        !SearchQueryScopedToAuthor,
        TweetHasLabel(SafetyLabelType::HIGH_PROACTIVE_TOS_SCORE)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const HRCJ_NSFW_AUTHOR_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::HrcjNsfwAuthor,
    audience: NonAuthors,
    when: all![ViewerInHrcj, HAS_HRCJ_NSFW_AUTHOR_LABEL],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const HRCJ_GERMANY_UNDERAGE_NSFW_AUTHOR_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::HrcjGermanyUnderageNsfwAuthor,
    audience: NonAuthors,
    when: all![
        ViewerRequestAndAccountCountryIs("de"),
        any![ViewerUnderage, ViewerNoStatedAge],
        HAS_HRCJ_NSFW_AUTHOR_LABEL
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const HRCJ_NSFW_TWEET_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::HrcjNsfwTweet,
    audience: Everyone,
    when: all![ViewerInHrcj, HAS_HRCJ_NSFW_TWEET_LABEL],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const HRCJ_GERMANY_UNDERAGE_NSFW_TWEET_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::HrcjGermanyUnderageNsfwTweet,
    audience: Everyone,
    when: all![
        ViewerRequestAndAccountCountryIs("de"),
        any![ViewerUnderage, ViewerNoStatedAge],
        HAS_HRCJ_NSFW_TWEET_LABEL
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};
