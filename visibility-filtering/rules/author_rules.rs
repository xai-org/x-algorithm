use crate::models::{AuthorLabel, TombstoneReason};
use crate::rules::rule_spec::leaves::*;
use crate::rules::rule_spec::rule::Audience::{self, Everyone, NonAuthors, NonFollowers};
use crate::rules::rule_spec::rule::{all, Rule};
use crate::rules::rule_spec::*;

const fn author_label_drop<const LABEL: u8>(id: RuleId, audience: Audience) -> Rule {
    Rule {
        id,
        audience,
        when: all![AuthorHasLabel(AuthorLabel::from_index::<LABEL>())],
        action: drop_post(DropAs::UnspecifiedReason),
    }
}

pub(super) const SUSPENDED_AUTHOR_DROP: Rule = Rule {
    id: RuleId::SuspendedAuthor,
    audience: NonAuthors,
    when: all![AuthorIsSuspended],
    action: drop_post(DropAs::AuthorIsSuspended),
};

pub(super) const SUSPENDED_AUTHOR_TOMBSTONE: Rule = SUSPENDED_AUTHOR_DROP
    .with_audience(Everyone)
    .with_action(tombstone(TombstoneReason::SuspendedAuthor));

pub(super) const DEACTIVATED_AUTHOR_DROP: Rule = Rule {
    id: RuleId::DeactivatedAuthor,
    audience: NonAuthors,
    when: all![AuthorIsDeactivated],
    action: drop_post(DropAs::AuthorIsDeactivated),
};

pub(super) const DEACTIVATED_AUTHOR_TOMBSTONE: Rule = DEACTIVATED_AUTHOR_DROP
    .with_audience(Everyone)
    .with_action(tombstone(TombstoneReason::DeactivatedAuthor));

pub(super) const ERASED_AUTHOR_DROP_INACTIVE: Rule = Rule {
    id: RuleId::ErasedAuthor,
    audience: NonAuthors,
    when: all![AuthorIsErased],
    action: drop_post(DropAs::AuthorAccountIsInactive),
};

pub(super) const ERASED_AUTHOR_TOMBSTONE_DEACTIVATED_AUTHOR: Rule =
    ERASED_AUTHOR_DROP_INACTIVE.with_action(tombstone(TombstoneReason::DeactivatedAuthor));

pub(super) const ERASED_AUTHOR_TOMBSTONE_UNSPECIFIED: Rule =
    ERASED_AUTHOR_DROP_INACTIVE.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const OFFBOARDED_AUTHOR_DROP_INACTIVE: Rule = Rule {
    id: RuleId::OffboardedAuthor,
    audience: NonAuthors,
    when: all![AuthorIsOffboarded],
    action: drop_post(DropAs::AuthorAccountIsInactive),
};

pub(super) const OFFBOARDED_AUTHOR_TOMBSTONE_UNSPECIFIED: Rule =
    OFFBOARDED_AUTHOR_DROP_INACTIVE.with_action(tombstone(TombstoneReason::Unspecified));

pub(super) const PROTECTED_AUTHOR_DROP: Rule = Rule {
    id: RuleId::ProtectedAuthor,
    audience: NonFollowers,
    when: all![AuthorIsProtected],
    action: drop_post(DropAs::AuthorIsProtected),
};

pub(super) const PROTECTED_AUTHOR_TOMBSTONE: Rule =
    PROTECTED_AUTHOR_DROP.with_action(tombstone(TombstoneReason::ProtectedAuthor));

pub(super) const VIEWER_BLOCKS_AUTHOR_DROP: Rule = Rule {
    id: RuleId::ViewerBlocksAuthor,
    audience: NonAuthors,
    when: all![!ViewerLoggedOut, ViewerBlocksAuthor],
    action: drop_post(DropAs::ViewerBlocksAuthor),
};

pub(super) const VIEWER_BLOCKS_AUTHOR_INTERSTITIAL: Rule = Rule {
    id: RuleId::ViewerBlocksAuthor,
    audience: NonAuthors,
    when: all![!ViewerLoggedOut, IsQuotedInnerTweet, ViewerBlocksAuthor],
    action: viewer_interstitial(ViewerInterstitialReason::ViewerBlocksAuthor),
};

pub(super) const REPLY_VIEWER_BLOCKS_AUTHOR_INTERSTITIAL: Rule = VIEWER_BLOCKS_AUTHOR_DROP
    .with_id(RuleId::ReplyViewerBlocksAuthor)
    .with_action(viewer_interstitial(
        ViewerInterstitialReason::ViewerBlocksAuthor,
    ));

pub(super) const VIEWER_MUTES_AUTHOR_DROP: Rule = Rule {
    id: RuleId::ViewerMutesAuthor,
    audience: NonAuthors,
    when: all![!ViewerLoggedOut, ViewerMutesAuthor],
    action: drop_post(DropAs::ViewerMutesAuthor),
};

pub(super) const VIEWER_MUTES_AUTHOR_INTERSTITIAL: Rule = Rule {
    id: RuleId::ViewerMutesAuthor,
    audience: NonFollowers,
    when: all![!ViewerLoggedOut, IsQuotedInnerTweet, ViewerMutesAuthor],
    action: viewer_interstitial(ViewerInterstitialReason::ViewerMutesAuthor),
};

pub(super) const REPLY_VIEWER_MUTES_AUTHOR_INTERSTITIAL: Rule = VIEWER_MUTES_AUTHOR_DROP
    .with_id(RuleId::ReplyViewerMutesAuthor)
    .with_action(viewer_interstitial(
        ViewerInterstitialReason::ViewerMutesAuthor,
    ));

pub(super) const VIEWER_MUTES_RETWEETS_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::ViewerMutesRetweets,
    audience: Everyone,
    when: all![
        !ViewerLoggedOut,
        TweetIsRetweet,
        ViewerMutesRetweetsFromAuthor
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const QUOTED_VIEWER_MUTES_AUTHOR_NOT_FOLLOWING_DROP: Rule = Rule {
    id: RuleId::QuotedViewerMutesAuthorNotFollowing,
    audience: NonAuthors,
    when: all![!ViewerLoggedOut, ViewerMutesAuthor, !ViewerFollowsAuthor],
    action: drop_post(DropAs::ViewerMutesAuthor),
};

pub(super) const QUOTED_AUTHOR_BLOCKS_QUOTING_AUTHOR_DROP_AUTHOR_BLOCK_VIEWER: Rule = Rule {
    id: RuleId::QuotedAuthorBlocksQuotingAuthor,
    audience: Everyone,
    when: all![!IsSelfQuote, AuthorBlocksOuterAuthor],
    action: drop_post(DropAs::AuthorBlockViewer),
};

pub(super) const PROTECTED_QUOTED_AUTHOR_DROP: Rule = Rule {
    id: RuleId::ProtectedQuotedAuthor,
    audience: Everyone,
    when: all![!IsSelfQuote, !OuterAuthorFollowsAuthor, AuthorIsProtected],
    action: drop_post(DropAs::AuthorIsProtected),
};

pub(super) const DEACTIVATED_VIEWER_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::DeactivatedViewer,
    audience: NonAuthors,
    when: all![ViewerIsDeactivated],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const SUSPENDED_VIEWER_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::SuspendedViewer,
    audience: NonAuthors,
    when: all![ViewerIsSuspended],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NO_CONFIRMED_EMAIL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::NoConfirmedEmail,
    audience: NonFollowers,
    when: all![ViewerFiltersNoConfirmedEmail, !AuthorHasConfirmedEmail],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NO_CONFIRMED_PHONE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::NoConfirmedPhone,
    audience: NonFollowers,
    when: all![ViewerFiltersNoConfirmedPhone, !AuthorHasVerifiedPhone],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NO_DEFAULT_PROFILE_IMAGE_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::NoDefaultProfileImage,
    audience: NonFollowers,
    when: all![
        ViewerFiltersDefaultProfileImage,
        AuthorHasDefaultProfileImage
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NO_NEW_USERS_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::NoNewUsers,
    audience: NonFollowers,
    when: all![ViewerFiltersNewUsers, AuthorIsNewAccount],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NO_NOT_FOLLOWED_BY_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::NoNotFollowedBy,
    audience: NonFollowers,
    when: all![ViewerFiltersNotFollowedBy, !AuthorFollowsViewer],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const ONLY_PEOPLE_I_FOLLOW_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::OnlyPeopleIFollow,
    audience: NonFollowers,
    when: all![ViewerMentionFilterIsFollowing],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const NSFW_USER_AUTHOR_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwUserAuthor,
    audience: NonAuthors,
    when: all![AuthorIsNsfwUser],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const NSFW_ADMIN_AUTHOR_DROP_NSFW_MEDIA: Rule = Rule {
    id: RuleId::NsfwAdminAuthor,
    audience: NonAuthors,
    when: all![AuthorIsNsfwAdmin],
    action: drop_post(DropAs::ContainNsfwMedia),
};

pub(super) const NSFW_HIGH_RECALL_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::NsfwHighRecall as u8 }>(
        RuleId::NsfwHighRecallUserLabel,
        NonAuthors,
    );

pub(super) const NSFW_HIGH_PRECISION_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::NsfwHighPrecision as u8 }>(
        RuleId::NsfwHighPrecisionUserLabel,
        NonAuthors,
    );

pub(super) const NSFW_AVATAR_IMAGE_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::NsfwAvatarImage as u8 }>(
        RuleId::NsfwAvatarImageUserLabel,
        NonAuthors,
    );

pub(super) const NSFW_BANNER_IMAGE_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::NsfwBannerImage as u8 }>(
        RuleId::NsfwBannerImageUserLabel,
        NonAuthors,
    );

pub(super) const NSFW_NEAR_PERFECT_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::NsfwNearPerfect as u8 }>(
        RuleId::NsfwNearPerfectUserLabel,
        NonAuthors,
    );

pub(super) const SPAM_HIGH_RECALL_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::SpamHighRecall as u8 }>(
        RuleId::SpamHighRecallUserLabel,
        NonAuthors,
    );

pub(super) const COMPROMISED_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::Compromised as u8 }>(
        RuleId::CompromisedUserLabel,
        NonAuthors,
    );

pub(super) const READ_ONLY_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::ReadOnly as u8 }>(RuleId::ReadOnlyUserLabel, NonAuthors);

pub(super) const IMPERSONATION_HIGH_PRECISION_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::ImpersonationHighPrecision as u8 }>(
        RuleId::ImpersonationHighPrecisionUserLabel,
        NonAuthors,
    );

pub(super) const ABUSIVE_HIGH_RECALL_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::AbusiveHighRecall as u8 }>(
        RuleId::AbusiveHighRecallUserLabel,
        NonFollowers,
    );

pub(super) const DO_NOT_AMPLIFY_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::DoNotAmplify as u8 }>(
        RuleId::DoNotAmplifyUserLabel,
        NonFollowers,
    );

pub(super) const NOT_GRADUATED_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::NotGraduated as u8 }>(
        RuleId::NotGraduatedUserLabel,
        NonFollowers,
    );

pub(super) const AGATHA_SPAM_TOP_USER_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::AgathaSpamTopUser as u8 }>(
        RuleId::AgathaSpamTopUserUserLabel,
        NonFollowers,
    );

pub(super) const ENGAGEMENT_SPAMMER_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::EngagementSpammer as u8 }>(
        RuleId::EngagementSpammerUserLabel,
        NonFollowers,
    );

pub(super) const BLINK_WORST_USER_LABEL_DROP_UNSPECIFIED: Rule = Rule {
    id: RuleId::BlinkWorstUserLabel,
    audience: NonFollowers,
    when: all![
        AuthorHasLabel(AuthorLabel::BlinkWorst),
        ViewerHasUqfEnabled,
        !ViewerHasBlinkLabel
    ],
    action: drop_post(DropAs::UnspecifiedReason),
};

pub(super) const DOWNRANK_SPAM_REPLY_USER_LABEL_DROP_UNSPECIFIED: Rule =
    author_label_drop::<{ AuthorLabel::DownrankSpamReply as u8 }>(
        RuleId::DownrankSpamReplyUserLabel,
        NonFollowers,
    );
