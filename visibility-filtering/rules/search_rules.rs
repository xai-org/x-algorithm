use crate::models::{AuthorLabel, SafetyLabelType};
use crate::rules::rule_spec::conditions::SAFE_SEARCH_ACTIVE;
use crate::rules::rule_spec::leaves::*;
use crate::rules::rule_spec::rule::Audience::{Everyone, NonAuthors, NonFollowers};
use crate::rules::rule_spec::rule::{all, Rule, UserRule};
use crate::rules::rule_spec::*;

pub(super) const SEARCH_VIEWER_BLOCKS_AUTHOR_DROP: UserRule = Rule {
    id: RuleId::SearchViewerBlocksAuthor,
    audience: Everyone,
    when: all![
        !ViewerLoggedOut,
        ViewerOptInHideBlockedAndMuted,
        ViewerBlocksAuthor
    ],
    action: drop_post(DropAs::ViewerBlocksAuthor),
};

pub(super) const SEARCH_VIEWER_MUTES_AUTHOR_DROP: UserRule = Rule {
    id: RuleId::SearchViewerMutesAuthor,
    audience: Everyone,
    when: all![
        !ViewerLoggedOut,
        ViewerOptInHideBlockedAndMuted,
        ViewerMutesAuthor
    ],
    action: drop_post(DropAs::ViewerMutesAuthor),
};

pub(super) const SEARCH_BLACKLIST_USER_LABEL_DROP_UNSPECIFIED: UserRule = Rule {
    id: RuleId::SearchBlacklistUserLabel,
    audience: NonAuthors,
    when: all![
        !SearchQueryScopedToAuthor,
        AuthorHasLabel(AuthorLabel::SearchBlacklist)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const DELAYED_REMEDIATION_USER_LABEL_DROP_UNSPECIFIED: UserRule = Rule {
    id: RuleId::DelayedRemediationUserLabel,
    audience: NonAuthors,
    when: all![AuthorHasLabel(AuthorLabel::DelayedRemediation)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const EGREGIOUS_NSFW_USER_LABEL_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::EgregiousNsfwUserLabel,
    audience: NonAuthors,
    when: all![AuthorHasLabel(AuthorLabel::EgregiousNsfw)],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SPAMMY_USER_MODEL_HIGH_PRECISION_USER_LABEL_DROP_UNSPECIFIED: UserRule = Rule {
    id: RuleId::SpammyUserModelHighPrecisionUserLabel,
    audience: NonFollowers,
    when: all![
        !SearchQueryScopedToAuthor,
        AuthorHasLabel(AuthorLabel::SpammyUserModelHighPrecision)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_NSFW_ADMIN_AUTHOR_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::SafeSearchNsfwAdminAuthor,
    audience: NonAuthors,
    when: all![SAFE_SEARCH_ACTIVE, AuthorIsNsfwAdmin],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_USER_AUTHOR_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::SafeSearchNsfwUserAuthor,
    audience: NonAuthors,
    when: all![SAFE_SEARCH_ACTIVE, AuthorIsNsfwUser],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_HIGH_PRECISION_USER_LABEL_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::SafeSearchNsfwHighPrecisionUserLabel,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        AuthorHasLabel(AuthorLabel::NsfwHighPrecision)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_HIGH_RECALL_USER_LABEL_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::SafeSearchNsfwHighRecallUserLabel,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        AuthorHasLabel(AuthorLabel::NsfwHighRecall)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_AVATAR_USER_LABEL_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::SafeSearchNsfwAvatarUserLabel,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        AuthorHasLabel(AuthorLabel::NsfwAvatarImage)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_BANNER_USER_LABEL_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::SafeSearchNsfwBannerUserLabel,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        AuthorHasLabel(AuthorLabel::NsfwBannerImage)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_TEXT_USER_LABEL_DROP_NSFW_MEDIA: UserRule = Rule {
    id: RuleId::SafeSearchNsfwTextUserLabel,
    audience: NonAuthors,
    when: all![SAFE_SEARCH_ACTIVE, AuthorHasLabel(AuthorLabel::NsfwText)],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_ABUSIVE_HIGH_RECALL_USER_LABEL_DROP_UNSPECIFIED: UserRule = Rule {
    id: RuleId::SafeSearchAbusiveHighRecallUserLabel,
    audience: NonFollowers,
    when: all![
        SAFE_SEARCH_ACTIVE,
        AuthorHasLabel(AuthorLabel::AbusiveHighRecall)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_NOT_GRADUATED_USER_LABEL_DROP_UNSPECIFIED: UserRule = Rule {
    id: RuleId::SafeSearchNotGraduatedUserLabel,
    audience: NonFollowers,
    when: all![
        SAFE_SEARCH_ACTIVE,
        AuthorHasLabel(AuthorLabel::NotGraduated)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_DOWNRANK_SPAM_REPLY_USER_LABEL_DROP_UNSPECIFIED: UserRule = Rule {
    id: RuleId::SafeSearchDownrankSpamReplyUserLabel,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        AuthorHasLabel(AuthorLabel::DownrankSpamReply)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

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

pub(super) const COPYPASTA_SPAM_NON_FOLLOWER_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::CopypastaSpamNonFollower,
    audience: NonFollowers,
    when: all![
        !SearchQueryScopedToAuthor,
        TweetHasLabel(SafetyLabelType::COPYPASTA_SPAM)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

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
    when: all![SAFE_SEARCH_ACTIVE, TweetNsfwAdminFlag],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_USER_TWEET_FLAG_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwUserTweetFlag,
    audience: NonAuthors,
    when: all![SAFE_SEARCH_ACTIVE, TweetNsfwUserFlag],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwHighPrecision,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_PRECISION)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_HIGH_RECALL_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwHighRecall,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::NSFW_HIGH_RECALL)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_TEXT_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwText,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::NSFW_TEXT)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_TEXT_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwTextHighPrecision,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::NSFW_TEXT_HIGH_PRECISION)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_VIDEO_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwVideo,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::NSFW_VIDEO)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_CARD_IMAGE_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwCardImage,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::NSFW_CARD_IMAGE)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_NSFW_REPORTED_HEURISTICS_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchNsfwReportedHeuristics,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::NSFW_REPORTED_HEURISTICS)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_HIGH_PRECISION_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchGoreAndViolenceHighPrecision,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_REPORTED_HEURISTICS_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::SafeSearchGoreAndViolenceReportedHeuristics,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_REPORTED_HEURISTICS)
    ],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SafeSearchGoreAndViolenceTopicHighRecall,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_GORE_AND_VIOLENCE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SafeSearchGoreAndViolence,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::GORE_AND_VIOLENCE)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_ABUSIVE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SafeSearchAbusive,
    audience: NonAuthors,
    when: all![SAFE_SEARCH_ACTIVE, TweetHasLabel(SafetyLabelType::ABUSIVE)],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_BYSTANDER_ABUSIVE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SafeSearchBystanderAbusive,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::BYSTANDER_ABUSIVE)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_DOWNRANK_SPAM_REPLY_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SafeSearchDownrankSpamReply,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::DOWNRANK_SPAM_REPLY)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SAFE_SEARCH_UNTRUSTED_URL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SafeSearchUntrustedUrl,
    audience: NonAuthors,
    when: all![
        SAFE_SEARCH_ACTIVE,
        TweetHasLabel(SafetyLabelType::UNTRUSTED_URL)
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};
