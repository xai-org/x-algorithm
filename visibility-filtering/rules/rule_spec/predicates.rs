use super::{RuleCond, Truth};
use crate::hydration::{Hydrator, Hydrators};
use crate::models::region::allows_country;
use crate::models::{
    tweet_timestamp_ms, ArticleLifecycle, AuthorLabel, ClientSwitch, Placement, RuleSwitch,
    SafetyLabelType, SearchQueryScope, VerifyBlurSupport, Viewer, ViewerProfile,
};
use crate::params::CountryList;
use crate::rules::RuleContext;
use xai_core_entities::entities::ConversationControlArm;
#[cfg(test)]
use xai_safety_label_store::types::label_meta;

#[cfg(test)]
pub(in crate::rules) fn spelled_label(label: SafetyLabelType) -> String {
    label_meta(label).map_or_else(|| format!("{label:?}"), |meta| meta.ident.to_owned())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Predicate {
    User(UserLeaf),
    Post(PostLeaf),
}

pub(crate) const HRCJ_COUNTRIES: [&str; 18] = [
    "ae", "bh", "eg", "id", "in", "jp", "kr", "kw", "lk", "my", "om", "ph", "qa", "sa", "sg", "th",
    "tr", "vn",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum UserLeaf {
    ViewerLoggedOut,
    IsQuotedInnerTweet,
    IsSourceTweet,
    RequestCountryIn(CountryList),
    RequestCountryIs(&'static str),
    ClientVerifyBlurSupportIs(VerifyBlurSupport),
    ClientHas(ClientSwitch),
    RuleSwitchEnabled(RuleSwitch),
    ViewerOptInSafeSearch,
    ViewerOptInHideBlockedAndMuted,
    SearchQueryScopedToAuthor,

    ViewerUnderage,
    ViewerNoStatedAge,
    ViewerAllowsSensitiveMedia,
    ViewerAccountOrRequestCountryIn(CountryList),
    ViewerInHrcj,
    ViewerRequestAndAccountCountryIs(&'static str),
    ViewerHasVerifiedBadge,
    ViewerReadOnly,
    ViewerIsSuspended,
    ViewerIsDeactivated,
    ViewerHasUqfEnabled,
    ViewerMentionFilterIsFollowing,
    ViewerHasBlinkLabel,
    ViewerFiltersNoConfirmedEmail,
    ViewerFiltersNoConfirmedPhone,
    ViewerFiltersDefaultProfileImage,
    ViewerFiltersNewUsers,
    ViewerFiltersNotFollowedBy,

    ViewerIsAuthor,
    IsSelfQuote,
    AuthorIsSuspended,
    AuthorIsDeactivated,
    AuthorIsErased,
    AuthorIsOffboarded,
    AuthorIsProtected,
    AuthorIsNsfwUser,
    AuthorIsNsfwAdmin,
    AuthorHasLabel(AuthorLabel),
    AuthorHasDefaultProfileImage,
    AuthorIsNewAccount,
    AuthorHasConfirmedEmail,
    AuthorHasVerifiedPhone,

    ViewerFollowsAuthor,
    ViewerBlocksAuthor,
    ViewerMutesAuthor,
    ViewerIsBlockedByAuthor,
    AuthorFollowsViewer,

    AuthorBlocksOuterAuthor,
    OuterAuthorFollowsAuthor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum PostLeaf {
    TweetCreatedAfter(u64),
    TweetIsRetweet,
    TweetIsReply,
    TweetHasLabel(SafetyLabelType),

    TweetNsfwUserFlag,
    TweetNsfwAdminFlag,
    TweetHasDmcaMedia,
    TweetLegalTakedownInRequestCountry,
    TweetLocalLawsTakedownInRequestCountry,
    TweetMediaGeoRestrictedInRequestCountry,
    TweetIsNullcast,
    TweetIsCommunityTweet,
    TweetHasExclusiveContent,
    TweetIsTrustedFriendsTweet,
    TweetHasArticle,
    TweetHasNarrowcastPlace,
    ViewerIsConversationAuthor,

    TweetHasConversationControl(ConversationControlArm),
    ViewerIsConversationRootAuthor,
    ViewerIsInvitedToConversation,

    TweetCommunityTweetIsHidden,
    TweetCommunityTweetAuthorIsRemoved,
    ViewerIsCommunityModerator,
    ViewerIsRemovedFromCommunity,

    TweetArticleIsPublished,
    ReactedToPostHasLabel(SafetyLabelType),
    ReactedToAuthorIsProtected,

    TweetHasMedia,
    TweetIsSupersededEdit,
    ViewerAgeVerified,
    ViewerSuperFollowsAuthor,
    ViewerIsInConversationRootAuthorNetwork,
    ViewerIsBlockedByConversationRootAuthor,
    ViewerHasMatchingMutedKeyword,
    ViewerHasMatchingMutedKeywordExcludingFollowed,
    ViewerHasMatchingMutedKeywordForHomeTimeline,
    ViewerHasMatchingReplyMutedKeyword,
    ViewerHasMatchingReplyMutedKeywordExcludingFollowed,
    ViewerHasMatchingRestrictedKeyword,
    ViewerIsInAllowedCountry,
    ViewerMutesRetweetsFromAuthor,
    ViewerIsFollowedByConversationRootAuthor,
    ViewerFollowsConversationRootAuthor,
    ViewerSuperFollowsConversationRootAuthor,
    ViewerIsTrustedFriendsListMemberOrOwner,
    ViewerIsOutsideNarrowcastPlace,
}

pub(in crate::rules) mod leaves {
    pub(in crate::rules) use super::PostLeaf::*;
    pub(in crate::rules) use super::UserLeaf::*;
}

impl UserLeaf {
    pub(in crate::rules) const fn leaf(self) -> RuleCond {
        RuleCond::Leaf(Predicate::User(self))
    }

    pub(in crate::rules) const fn requirements(self) -> Hydrators {
        use Hydrator as H;
        match self {
            Self::ViewerLoggedOut
            | Self::IsQuotedInnerTweet
            | Self::IsSourceTweet
            | Self::RequestCountryIn(_)
            | Self::RequestCountryIs(_)
            | Self::ClientVerifyBlurSupportIs(_)
            | Self::ClientHas(_)
            | Self::RuleSwitchEnabled(_)
            | Self::ViewerOptInSafeSearch
            | Self::ViewerOptInHideBlockedAndMuted
            | Self::SearchQueryScopedToAuthor
            | Self::ViewerIsAuthor
            | Self::IsSelfQuote => Hydrators::empty(),
            Self::ViewerUnderage | Self::ViewerNoStatedAge => {
                Hydrators::of(H::ViewerExtendedProfile)
            }
            Self::ViewerAllowsSensitiveMedia
            | Self::ViewerAccountOrRequestCountryIn(_)
            | Self::ViewerInHrcj
            | Self::ViewerRequestAndAccountCountryIs(_)
            | Self::ViewerMentionFilterIsFollowing => Hydrators::of(H::ViewerAccount),
            Self::ViewerHasVerifiedBadge
            | Self::ViewerReadOnly
            | Self::ViewerIsSuspended
            | Self::ViewerIsDeactivated
            | Self::ViewerHasUqfEnabled => Hydrators::of(H::ViewerSafety),
            Self::ViewerHasBlinkLabel => Hydrators::of(H::ViewerLabels),
            Self::ViewerFiltersNoConfirmedEmail
            | Self::ViewerFiltersNoConfirmedPhone
            | Self::ViewerFiltersDefaultProfileImage
            | Self::ViewerFiltersNewUsers
            | Self::ViewerFiltersNotFollowedBy => Hydrators::of(H::ViewerNotificationFilters),
            Self::AuthorIsSuspended
            | Self::AuthorIsDeactivated
            | Self::AuthorIsErased
            | Self::AuthorIsOffboarded
            | Self::AuthorIsProtected
            | Self::AuthorIsNsfwUser
            | Self::AuthorIsNsfwAdmin => Hydrators::of(H::AuthorSafety),
            Self::AuthorHasLabel(_) => Hydrators::of(H::AuthorLabels),
            Self::AuthorHasDefaultProfileImage | Self::AuthorIsNewAccount => {
                Hydrators::of(H::AuthorProfile)
            }
            Self::AuthorHasConfirmedEmail => Hydrators::of(H::AuthorConfirmedEmail),
            Self::AuthorHasVerifiedPhone => Hydrators::of(H::AuthorVerifiedPhone),
            Self::ViewerFollowsAuthor => Hydrators::of(H::Follows),
            Self::ViewerBlocksAuthor => Hydrators::of(H::Blocks),
            Self::ViewerMutesAuthor => Hydrators::of(H::Mutes),
            Self::ViewerIsBlockedByAuthor => Hydrators::of(H::BlockedByAuthor),
            Self::AuthorFollowsViewer => Hydrators::of(H::AuthorFollowsViewer),
            Self::AuthorBlocksOuterAuthor => Hydrators::of(H::AuthorBlocksOuterAuthor),
            Self::OuterAuthorFollowsAuthor => Hydrators::of(H::OuterAuthorFollowsAuthor),
        }
    }

    #[inline]
    fn holds(self, ctx: &RuleContext<'_>) -> bool {
        use Hydrator as H;
        let account = || ctx.viewer_profile(H::ViewerAccount);
        let extended = || ctx.viewer_profile(H::ViewerExtendedProfile);
        let safety = || ctx.viewer_profile(H::ViewerSafety);
        let filters = || ctx.viewer_profile(H::ViewerNotificationFilters);
        let matching_country = || {
            account()
                .and_then(|profile| profile.account_country_code.as_deref())
                .filter(|&code| ctx.request_country() == Some(code))
        };
        match self {
            Self::ViewerLoggedOut => ctx.viewer_id().is_none(),
            Self::IsQuotedInnerTweet => {
                matches!(ctx.placement(), Placement::InnerQuoted { .. })
            }
            Self::IsSourceTweet => ctx.placement() == Placement::RetweetSource,
            Self::RequestCountryIn(list) => ctx.request_country_in(list),
            Self::RequestCountryIs(country) => ctx.request_country() == Some(country),
            Self::ClientVerifyBlurSupportIs(support) => {
                ctx.client_capability().verify_blur_support == Some(support)
            }
            Self::ClientHas(switch) => ctx.client_capability().has(switch),
            Self::RuleSwitchEnabled(switch) => ctx.rule_switches().contains(switch),
            Self::ViewerOptInSafeSearch => ctx.search().preferences.safe_search,
            Self::ViewerOptInHideBlockedAndMuted => ctx.search().preferences.hide_blocked_and_muted,
            Self::SearchQueryScopedToAuthor => {
                ctx.search().query_scope == SearchQueryScope::FromAuthor
            }

            Self::ViewerUnderage => extended().is_some_and(ViewerProfile::is_underage),
            Self::ViewerNoStatedAge => extended().is_some_and(ViewerProfile::has_no_stated_age),
            Self::ViewerAllowsSensitiveMedia => {
                account().is_some_and(|profile| profile.allows_sensitive_media)
            }
            Self::ViewerAccountOrRequestCountryIn(list) => ctx.account_or_request_country_in(list),
            Self::ViewerInHrcj => {
                matching_country().is_some_and(|code| HRCJ_COUNTRIES.contains(&code))
            }
            Self::ViewerRequestAndAccountCountryIs(country) => matching_country() == Some(country),
            Self::ViewerHasVerifiedBadge => {
                safety().is_some_and(|profile| profile.has_verified_badge)
            }
            Self::ViewerReadOnly => safety().is_some_and(|profile| profile.is_read_only),
            Self::ViewerIsSuspended => safety().is_some_and(|profile| profile.is_suspended),
            Self::ViewerIsDeactivated => safety().is_some_and(|profile| profile.is_deactivated),
            Self::ViewerHasUqfEnabled => safety().is_some_and(|profile| profile.has_uqf_enabled),
            Self::ViewerMentionFilterIsFollowing => {
                account().is_some_and(|profile| profile.mention_filter_is_following)
            }
            Self::ViewerHasBlinkLabel => ctx
                .viewer_profile(H::ViewerLabels)
                .is_some_and(|profile| profile.has_blink_label),
            Self::ViewerFiltersNoConfirmedEmail => {
                filters().is_some_and(|p| p.notification_filters.no_confirmed_email)
            }
            Self::ViewerFiltersNoConfirmedPhone => {
                filters().is_some_and(|p| p.notification_filters.no_confirmed_phone)
            }
            Self::ViewerFiltersDefaultProfileImage => {
                filters().is_some_and(|p| p.notification_filters.default_profile_image)
            }
            Self::ViewerFiltersNewUsers => {
                filters().is_some_and(|p| p.notification_filters.new_users)
            }
            Self::ViewerFiltersNotFollowedBy => {
                filters().is_some_and(|p| p.notification_filters.not_followed_by)
            }

            Self::ViewerIsAuthor => ctx.viewer_id() == Some(ctx.author_id()),
            Self::IsSelfQuote => ctx
                .quote()
                .is_some_and(|quote| quote.link.quoting_author == ctx.author_id()),
            Self::AuthorIsSuspended => ctx.author(H::AuthorSafety).features.is_suspended,
            Self::AuthorIsDeactivated => ctx.author(H::AuthorSafety).features.is_deactivated,
            Self::AuthorIsErased => ctx.author(H::AuthorSafety).features.is_erased,
            Self::AuthorIsOffboarded => ctx.author(H::AuthorSafety).features.is_offboarded,
            Self::AuthorIsProtected => ctx.author(H::AuthorSafety).features.is_protected,
            Self::AuthorIsNsfwUser => ctx.author(H::AuthorSafety).features.is_nsfw_user,
            Self::AuthorIsNsfwAdmin => ctx.author(H::AuthorSafety).features.is_nsfw_admin,
            Self::AuthorHasLabel(label) => ctx.author(H::AuthorLabels).labels.has_label(label),
            Self::AuthorHasDefaultProfileImage => {
                ctx.author(H::AuthorProfile)
                    .profile
                    .has_default_profile_image
            }
            Self::AuthorIsNewAccount => ctx.author(H::AuthorProfile).profile.is_new_account,
            Self::AuthorHasConfirmedEmail => {
                !ctx.author(H::AuthorConfirmedEmail).lacks_confirmed_email
            }
            Self::AuthorHasVerifiedPhone => {
                !ctx.author(H::AuthorVerifiedPhone).lacks_verified_phone
            }

            Self::ViewerFollowsAuthor => ctx.edge(H::Follows),
            Self::ViewerBlocksAuthor => ctx.edge(H::Blocks),
            Self::ViewerMutesAuthor => ctx.edge(H::Mutes),
            Self::ViewerIsBlockedByAuthor => ctx.edge(H::BlockedByAuthor),
            Self::AuthorFollowsViewer => ctx.edge(H::AuthorFollowsViewer),

            Self::AuthorBlocksOuterAuthor => ctx.pair_edge(H::AuthorBlocksOuterAuthor),
            Self::OuterAuthorFollowsAuthor => ctx.pair_edge(H::OuterAuthorFollowsAuthor),
        }
    }

    #[cfg(test)]
    fn payload(self) -> Option<String> {
        Some(match self {
            Self::RequestCountryIn(list) | Self::ViewerAccountOrRequestCountryIn(list) => {
                format!("{list:?}")
            }
            Self::RequestCountryIs(country) | Self::ViewerRequestAndAccountCountryIs(country) => {
                country.to_owned()
            }
            Self::ClientVerifyBlurSupportIs(support) => format!("{support:?}"),
            Self::ClientHas(switch) => <&str>::from(switch).to_owned(),
            Self::RuleSwitchEnabled(switch) => <&str>::from(switch).to_owned(),
            Self::AuthorHasLabel(label) => format!("{label:?}"),
            Self::ViewerLoggedOut
            | Self::IsQuotedInnerTweet
            | Self::IsSourceTweet
            | Self::ViewerOptInSafeSearch
            | Self::ViewerOptInHideBlockedAndMuted
            | Self::SearchQueryScopedToAuthor
            | Self::ViewerUnderage
            | Self::ViewerNoStatedAge
            | Self::ViewerAllowsSensitiveMedia
            | Self::ViewerInHrcj
            | Self::ViewerHasVerifiedBadge
            | Self::ViewerReadOnly
            | Self::ViewerIsSuspended
            | Self::ViewerIsDeactivated
            | Self::ViewerHasUqfEnabled
            | Self::ViewerMentionFilterIsFollowing
            | Self::ViewerHasBlinkLabel
            | Self::ViewerFiltersNoConfirmedEmail
            | Self::ViewerFiltersNoConfirmedPhone
            | Self::ViewerFiltersDefaultProfileImage
            | Self::ViewerFiltersNewUsers
            | Self::ViewerFiltersNotFollowedBy
            | Self::ViewerIsAuthor
            | Self::IsSelfQuote
            | Self::AuthorIsSuspended
            | Self::AuthorIsDeactivated
            | Self::AuthorIsErased
            | Self::AuthorIsOffboarded
            | Self::AuthorIsProtected
            | Self::AuthorIsNsfwUser
            | Self::AuthorIsNsfwAdmin
            | Self::AuthorHasDefaultProfileImage
            | Self::AuthorIsNewAccount
            | Self::AuthorHasConfirmedEmail
            | Self::AuthorHasVerifiedPhone
            | Self::ViewerFollowsAuthor
            | Self::ViewerBlocksAuthor
            | Self::ViewerMutesAuthor
            | Self::ViewerIsBlockedByAuthor
            | Self::AuthorFollowsViewer
            | Self::AuthorBlocksOuterAuthor
            | Self::OuterAuthorFollowsAuthor => return None,
        })
    }
}

impl PostLeaf {
    pub(in crate::rules) const fn leaf(self) -> RuleCond {
        RuleCond::Leaf(Predicate::Post(self))
    }

    pub(in crate::rules) const fn reads_media_restrictions(self) -> bool {
        match self {
            Self::TweetHasDmcaMedia | Self::TweetMediaGeoRestrictedInRequestCountry => true,
            Self::TweetCreatedAfter(_)
            | Self::TweetIsRetweet
            | Self::TweetIsReply
            | Self::TweetHasLabel(_)
            | Self::TweetNsfwUserFlag
            | Self::TweetNsfwAdminFlag
            | Self::TweetLegalTakedownInRequestCountry
            | Self::TweetLocalLawsTakedownInRequestCountry
            | Self::TweetIsNullcast
            | Self::TweetIsCommunityTweet
            | Self::TweetHasExclusiveContent
            | Self::TweetIsTrustedFriendsTweet
            | Self::TweetHasArticle
            | Self::TweetHasNarrowcastPlace
            | Self::ViewerIsConversationAuthor
            | Self::TweetHasConversationControl(_)
            | Self::ViewerIsConversationRootAuthor
            | Self::ViewerIsInvitedToConversation
            | Self::TweetCommunityTweetIsHidden
            | Self::TweetCommunityTweetAuthorIsRemoved
            | Self::ViewerIsCommunityModerator
            | Self::ViewerIsRemovedFromCommunity
            | Self::TweetArticleIsPublished
            | Self::ReactedToPostHasLabel(_)
            | Self::ReactedToAuthorIsProtected
            | Self::TweetHasMedia
            | Self::TweetIsSupersededEdit
            | Self::ViewerAgeVerified
            | Self::ViewerSuperFollowsAuthor
            | Self::ViewerIsInConversationRootAuthorNetwork
            | Self::ViewerIsBlockedByConversationRootAuthor
            | Self::ViewerHasMatchingMutedKeyword
            | Self::ViewerHasMatchingMutedKeywordExcludingFollowed
            | Self::ViewerHasMatchingMutedKeywordForHomeTimeline
            | Self::ViewerHasMatchingReplyMutedKeyword
            | Self::ViewerHasMatchingReplyMutedKeywordExcludingFollowed
            | Self::ViewerHasMatchingRestrictedKeyword
            | Self::ViewerIsInAllowedCountry
            | Self::ViewerMutesRetweetsFromAuthor
            | Self::ViewerIsFollowedByConversationRootAuthor
            | Self::ViewerFollowsConversationRootAuthor
            | Self::ViewerSuperFollowsConversationRootAuthor
            | Self::ViewerIsTrustedFriendsListMemberOrOwner
            | Self::ViewerIsOutsideNarrowcastPlace => false,
        }
    }

    pub(in crate::rules) const fn requirements(self) -> Hydrators {
        use Hydrator as H;
        match self {
            Self::TweetCreatedAfter(_) => Hydrators::empty(),
            Self::TweetIsRetweet | Self::TweetIsReply => Hydrators::of(H::PureCore),
            Self::TweetHasLabel(_) => Hydrators::of(H::TweetSafetyLabels),
            Self::TweetNsfwUserFlag
            | Self::TweetNsfwAdminFlag
            | Self::TweetHasDmcaMedia
            | Self::TweetLegalTakedownInRequestCountry
            | Self::TweetLocalLawsTakedownInRequestCountry
            | Self::TweetMediaGeoRestrictedInRequestCountry
            | Self::TweetIsNullcast
            | Self::TweetIsCommunityTweet
            | Self::TweetHasExclusiveContent
            | Self::TweetIsTrustedFriendsTweet
            | Self::TweetHasArticle
            | Self::TweetHasNarrowcastPlace
            | Self::ViewerIsConversationAuthor
            | Self::TweetIsSupersededEdit => Hydrators::of(H::Tweet),
            Self::TweetHasConversationControl(_)
            | Self::ViewerIsConversationRootAuthor
            | Self::ViewerIsInvitedToConversation => Hydrators::of(H::ConversationControl),
            Self::TweetCommunityTweetIsHidden | Self::TweetCommunityTweetAuthorIsRemoved => {
                Hydrators::of(H::CommunityModeration)
            }
            Self::ViewerIsCommunityModerator => Hydrators::of(H::CommunityModerator),
            Self::ViewerIsRemovedFromCommunity => Hydrators::of(H::CommunityViewerRemoved),
            Self::TweetArticleIsPublished => Hydrators::of(H::ArticleLifecycle),
            Self::ReactedToPostHasLabel(_) => Hydrators::of(H::ReactedToPostSafetyLabels),
            Self::ReactedToAuthorIsProtected => Hydrators::of(H::ReactedToAuthorSafety),
            Self::TweetHasMedia => Hydrators::of(H::Tweet).with(H::ArticleMedia),
            Self::ViewerAgeVerified => Hydrators::of(H::ViewerSafety).with(H::ViewerLabels),
            Self::ViewerSuperFollowsAuthor => {
                Hydrators::of(H::Tweet).with(H::SuperFollowsExclusive)
            }
            Self::ViewerIsInConversationRootAuthorNetwork => {
                Hydrators::of(H::RootFollowsViewer).with(H::RootFollowsViewerSecondDegree)
            }
            Self::ViewerIsBlockedByConversationRootAuthor => {
                Hydrators::BLOCKED_BY_CONVERSATION_ROOT_AUTHOR
            }
            Self::ViewerHasMatchingMutedKeyword
            | Self::ViewerHasMatchingMutedKeywordExcludingFollowed
            | Self::ViewerHasMatchingMutedKeywordForHomeTimeline
            | Self::ViewerHasMatchingReplyMutedKeyword
            | Self::ViewerHasMatchingReplyMutedKeywordExcludingFollowed
            | Self::ViewerHasMatchingRestrictedKeyword => {
                Hydrators::of(H::Tweet).with(H::ViewerMutedKeywords)
            }
            Self::ViewerIsInAllowedCountry => {
                Hydrators::of(H::ConversationControl).with(H::ViewerCountry)
            }
            Self::ViewerMutesRetweetsFromAuthor => Hydrators::of(H::MuteRetweets),
            Self::ViewerIsFollowedByConversationRootAuthor => Hydrators::of(H::RootFollowsViewer),
            Self::ViewerFollowsConversationRootAuthor => Hydrators::of(H::ViewerFollowsRoot),
            Self::ViewerSuperFollowsConversationRootAuthor => Hydrators::of(H::SuperFollowsRoot),
            Self::ViewerIsTrustedFriendsListMemberOrOwner => Hydrators::of(H::TrustedFriends),
            Self::ViewerIsOutsideNarrowcastPlace => Hydrators::of(H::OutsideNarrowcastPlace),
        }
    }

    #[inline]
    fn holds(self, ctx: &RuleContext<'_>) -> bool {
        use Hydrator as H;
        let tweet = || ctx.post(H::Tweet).map(|post| &post.tweet_features);
        let control = || {
            ctx.post(H::ConversationControl)?
                .conversation_control
                .as_ref()
                .map(|features| &features.control)
        };
        match self {
            Self::TweetCreatedAfter(unix_ms) => ctx
                .tweet_id()
                .is_some_and(|id| tweet_timestamp_ms(id) > unix_ms),
            Self::TweetIsRetweet => ctx
                .post(H::PureCore)
                .and_then(|p| p.source_tweet_id)
                .is_some(),
            Self::TweetIsReply => ctx.post(H::PureCore).is_some_and(|p| p.is_reply),
            Self::TweetHasLabel(label) => ctx
                .post(H::TweetSafetyLabels)
                .is_some_and(|post| post.safety_labels.has_label(label)),

            Self::TweetNsfwUserFlag => tweet().is_some_and(|tweet| tweet.nsfw.user),
            Self::TweetNsfwAdminFlag => tweet().is_some_and(|tweet| tweet.nsfw.admin),
            Self::TweetHasDmcaMedia => tweet().is_some_and(|tweet| tweet.has_dmca_media()),
            Self::TweetLegalTakedownInRequestCountry => {
                tweet().is_some_and(|tweet| tweet.legal_takedown_in(ctx.request_country()))
            }
            Self::TweetLocalLawsTakedownInRequestCountry => {
                tweet().is_some_and(|tweet| tweet.local_laws_takedown_in(ctx.request_country()))
            }
            Self::TweetMediaGeoRestrictedInRequestCountry => {
                tweet().is_some_and(|tweet| tweet.media_restricted_in(ctx.request_country()))
            }
            Self::TweetIsNullcast => tweet().is_some_and(|tweet| tweet.is_nullcast),
            Self::TweetIsCommunityTweet => {
                tweet().is_some_and(|tweet| tweet.community_id.is_some())
            }
            Self::TweetHasExclusiveContent => {
                tweet().is_some_and(|tweet| tweet.exclusive_conversation_author_id.is_some())
            }
            Self::TweetIsTrustedFriendsTweet => {
                tweet().is_some_and(|tweet| tweet.trusted_friends_list_id.is_some())
            }
            Self::TweetHasArticle => tweet().is_some_and(|tweet| tweet.article_id.is_some()),
            Self::TweetHasNarrowcastPlace => {
                tweet().is_some_and(|tweet| tweet.narrowcast_place_id.is_some())
            }
            Self::ViewerIsConversationAuthor => tweet().is_some_and(|tweet| {
                tweet
                    .exclusive_conversation_author_id
                    .is_some_and(|author| ctx.viewer_id() == Some(author))
            }),

            Self::TweetHasConversationControl(arm) => {
                control().is_some_and(|control| control.arm == arm)
            }
            Self::ViewerIsConversationRootAuthor => {
                control()
                    .zip(ctx.viewer_id())
                    .is_some_and(|(control, viewer_id)| {
                        viewer_id == control.conversation_tweet_author_id
                    })
            }
            Self::ViewerIsInvitedToConversation => control()
                .zip(ctx.viewer_id())
                .is_some_and(|(control, viewer_id)| control.invited_user_ids.contains(&viewer_id)),

            Self::TweetCommunityTweetIsHidden => ctx
                .post(H::CommunityModeration)
                .is_some_and(|post| post.community_moderation.is_hidden),
            Self::TweetCommunityTweetAuthorIsRemoved => ctx
                .post(H::CommunityModeration)
                .is_some_and(|post| post.community_moderation.is_author_removed),
            Self::ViewerIsCommunityModerator => {
                ctx.viewer_id().is_some()
                    && ctx
                        .post(H::CommunityModerator)
                        .and_then(|post| post.viewer_is_community_moderator)
                        .unwrap_or(true)
            }
            Self::ViewerIsRemovedFromCommunity => ctx
                .post(H::CommunityViewerRemoved)
                .is_some_and(|post| post.viewer_is_removed_from_community),

            Self::TweetArticleIsPublished => {
                ctx.post(H::ArticleLifecycle)
                    .and_then(|post| post.article_lifecycle)
                    == Some(ArticleLifecycle::Published)
            }
            Self::ReactedToPostHasLabel(label) => ctx
                .post(H::ReactedToPostSafetyLabels)
                .is_some_and(|post| post.reacted_to_post_safety_labels.has_label(label)),
            Self::ReactedToAuthorIsProtected => ctx
                .post(H::ReactedToAuthorSafety)
                .is_some_and(|post| post.reacted_to_author_is_protected),

            Self::TweetHasMedia => {
                tweet().is_some_and(|tweet| tweet.has_media())
                    || ctx
                        .post(H::ArticleMedia)
                        .is_some_and(|post| post.article_has_media)
            }
            Self::TweetIsSupersededEdit => tweet()
                .zip(ctx.tweet_id())
                .is_some_and(|(tweet, tweet_id)| tweet.is_superseded_edit(tweet_id)),
            Self::ViewerAgeVerified => {
                matches!(
                    ctx.viewer(H::ViewerLabels),
                    Viewer::LoggedIn {
                        has_age_verified_18_label: true,
                        ..
                    }
                ) || ctx
                    .viewer_profile(H::ViewerSafety)
                    .is_some_and(|profile| profile.has_idv_premium)
            }
            Self::ViewerSuperFollowsAuthor => {
                tweet().is_some_and(|tweet| tweet.exclusive_conversation_author_id.is_some())
                    && ctx.edge(H::SuperFollowsExclusive)
            }
            Self::ViewerIsInConversationRootAuthorNetwork => {
                ctx.edge(H::RootFollowsViewer) || ctx.edge(H::RootFollowsViewerSecondDegree)
            }
            Self::ViewerIsBlockedByConversationRootAuthor => ctx
                .post_for(Hydrators::BLOCKED_BY_CONVERSATION_ROOT_AUTHOR)
                .is_some_and(|post| post.conversation_root_author_blocks_viewer),
            Self::ViewerHasMatchingMutedKeyword => tweet()
                .zip(ctx.viewer_profile(H::ViewerMutedKeywords))
                .is_some_and(|(tweet, profile)| {
                    profile
                        .notification_muted_keywords
                        .mutes_from_anyone(&tweet.text)
                }),
            Self::ViewerHasMatchingMutedKeywordExcludingFollowed => tweet()
                .zip(ctx.viewer_profile(H::ViewerMutedKeywords))
                .is_some_and(|(tweet, profile)| {
                    profile
                        .notification_muted_keywords
                        .mutes_excluding_followed(&tweet.text)
                }),
            Self::ViewerHasMatchingMutedKeywordForHomeTimeline => tweet()
                .zip(ctx.viewer_profile(H::ViewerMutedKeywords))
                .is_some_and(|(tweet, profile)| {
                    profile.home_timeline_muted_keywords.mutes(&tweet.text)
                }),
            Self::ViewerHasMatchingReplyMutedKeyword => tweet()
                .zip(ctx.viewer_profile(H::ViewerMutedKeywords))
                .is_some_and(|(tweet, profile)| {
                    profile
                        .reply_muted_keywords
                        .matched_from_anyone(&tweet.text)
                        .is_some()
                }),
            Self::ViewerHasMatchingReplyMutedKeywordExcludingFollowed => tweet()
                .zip(ctx.viewer_profile(H::ViewerMutedKeywords))
                .is_some_and(|(tweet, profile)| {
                    profile
                        .reply_muted_keywords
                        .matched_excluding_followed(&tweet.text)
                        .is_some()
                }),
            Self::ViewerHasMatchingRestrictedKeyword => tweet()
                .zip(ctx.viewer_profile(H::ViewerMutedKeywords))
                .is_some_and(|(tweet, profile)| profile.restricted_keywords.matches(&tweet.text)),
            Self::ViewerIsInAllowedCountry => control()
                .zip(
                    ctx.post(H::ViewerCountry)
                        .and_then(|post| post.conversation_control.as_ref())
                        .and_then(|features| features.viewer_country.as_deref()),
                )
                .is_some_and(|(control, country)| {
                    allows_country(&control.allowed_country_codes, country)
                }),
            Self::ViewerMutesRetweetsFromAuthor => ctx.edge(H::MuteRetweets),
            Self::ViewerIsFollowedByConversationRootAuthor => ctx.edge(H::RootFollowsViewer),
            Self::ViewerFollowsConversationRootAuthor => ctx.edge(H::ViewerFollowsRoot),
            Self::ViewerSuperFollowsConversationRootAuthor => ctx.edge(H::SuperFollowsRoot),
            Self::ViewerIsTrustedFriendsListMemberOrOwner => ctx.edge(H::TrustedFriends),
            Self::ViewerIsOutsideNarrowcastPlace => ctx.edge(H::OutsideNarrowcastPlace),
        }
    }

    #[cfg(test)]
    fn payload(self) -> Option<String> {
        Some(match self {
            Self::TweetCreatedAfter(unix_ms) => unix_ms.to_string(),
            Self::TweetHasLabel(label) | Self::ReactedToPostHasLabel(label) => spelled_label(label),
            Self::TweetHasConversationControl(arm) => format!("{arm:?}"),
            Self::TweetIsRetweet
            | Self::TweetIsReply
            | Self::TweetNsfwUserFlag
            | Self::TweetNsfwAdminFlag
            | Self::TweetHasDmcaMedia
            | Self::TweetLegalTakedownInRequestCountry
            | Self::TweetLocalLawsTakedownInRequestCountry
            | Self::TweetMediaGeoRestrictedInRequestCountry
            | Self::TweetIsNullcast
            | Self::TweetIsCommunityTweet
            | Self::TweetHasExclusiveContent
            | Self::TweetIsTrustedFriendsTweet
            | Self::TweetHasArticle
            | Self::TweetHasNarrowcastPlace
            | Self::ViewerIsConversationAuthor
            | Self::ViewerIsConversationRootAuthor
            | Self::ViewerIsInvitedToConversation
            | Self::TweetCommunityTweetIsHidden
            | Self::TweetCommunityTweetAuthorIsRemoved
            | Self::ViewerIsCommunityModerator
            | Self::ViewerIsRemovedFromCommunity
            | Self::TweetArticleIsPublished
            | Self::ReactedToAuthorIsProtected
            | Self::TweetHasMedia
            | Self::TweetIsSupersededEdit
            | Self::ViewerAgeVerified
            | Self::ViewerSuperFollowsAuthor
            | Self::ViewerIsInConversationRootAuthorNetwork
            | Self::ViewerIsBlockedByConversationRootAuthor
            | Self::ViewerHasMatchingMutedKeyword
            | Self::ViewerHasMatchingMutedKeywordExcludingFollowed
            | Self::ViewerHasMatchingMutedKeywordForHomeTimeline
            | Self::ViewerHasMatchingReplyMutedKeyword
            | Self::ViewerHasMatchingReplyMutedKeywordExcludingFollowed
            | Self::ViewerHasMatchingRestrictedKeyword
            | Self::ViewerIsInAllowedCountry
            | Self::ViewerMutesRetweetsFromAuthor
            | Self::ViewerIsFollowedByConversationRootAuthor
            | Self::ViewerFollowsConversationRootAuthor
            | Self::ViewerSuperFollowsConversationRootAuthor
            | Self::ViewerIsTrustedFriendsListMemberOrOwner
            | Self::ViewerIsOutsideNarrowcastPlace => return None,
        })
    }
}

impl Predicate {
    pub(in crate::rules) const fn requirements(self) -> Hydrators {
        match self {
            Self::User(leaf) => leaf.requirements(),
            Self::Post(leaf) => leaf.requirements(),
        }
    }

    pub(in crate::rules) const fn is_user_only(self) -> bool {
        matches!(self, Self::User(_))
    }

    #[cfg(test)]
    pub(in crate::rules) fn spelled(self) -> String {
        let (name, payload): (&str, Option<String>) = match self {
            Self::User(leaf) => (leaf.into(), leaf.payload()),
            Self::Post(leaf) => (leaf.into(), leaf.payload()),
        };
        match payload {
            Some(payload) => format!("{name}({payload})"),
            None => name.to_owned(),
        }
    }

    #[cfg(test)]
    pub(super) fn holds(self, context: &RuleContext<'_>) -> bool {
        truth_of(self, context).resolves_true()
    }
}

#[inline]
pub(in crate::rules) fn truth_of(predicate: Predicate, context: &RuleContext<'_>) -> Truth {
    let required = predicate.requirements();
    let narrowed = context.narrow(required);
    let value = match predicate {
        Predicate::User(leaf) => leaf.holds(&narrowed),
        Predicate::Post(leaf) => leaf.holds(&narrowed),
    };
    let failed = context.failed().intersection(required);
    match (failed.is_empty(), value) {
        (false, default) => Truth::Unknown { default, failed },
        (true, true) => Truth::True,
        (true, false) => Truth::False,
    }
}
