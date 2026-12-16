use super::predicates::{PostLeaf, Predicate, UserLeaf};
use super::rule::{Rule, RuleCond};
use crate::hydration::{Hydrator, Hydrators};
use crate::models::{
    AuthorLabel, ClientSwitch, EdgeSet, Placement, PostEntity, RuleSwitch, SafetyLabelType,
    UserEntity, VerifyBlurSupport, Viewer, ViewerFeatures,
};
use crate::params::{CountryList, ViewerCountryMatch};
use crate::rules::action_kind::ActionKind;

const fn bit(index: u32) -> u64 {
    1u64 << index
}

const VIEWER_LOGGED_OUT: u64 = bit(0);
const VIEWER_UNDERAGE: u64 = bit(1);
const VIEWER_NO_STATED_AGE: u64 = bit(2);
const VIEWER_ALLOWS_SENSITIVE: u64 = bit(3);
const VIEWER_AGE_VERIFIED: u64 = bit(4);
const VIEWER_READ_ONLY: u64 = bit(5);
const VIEWER_IS_SUSPENDED: u64 = bit(6);
const VIEWER_IS_DEACTIVATED: u64 = bit(7);
const VIEWER_HAS_UQF: u64 = bit(8);
const VIEWER_MENTION_FOLLOWING: u64 = bit(9);
const VIEWER_HAS_VERIFIED_BADGE: u64 = bit(10);
const CLIENT_MODERN_BLUR: u64 = bit(11);
const CLIENT_FOSNR_RULES: u64 = bit(12);
const CLIENT_FOSNR_FALLBACK: u64 = bit(13);
const CLIENT_GORE_IGNORES_SETTINGS: u64 = bit(14);
const CLIENT_STALE_LIMITS: u64 = bit(15);
const CLIENT_COMMUNITY_REMOVED_LIMITS: u64 = bit(16);
const VERIFY_BLUR_SUPPORTED: u64 = bit(17);
const VERIFY_BLUR_UNSUPPORTED: u64 = bit(18);
const VERIFY_BLUR_IOS: u64 = bit(19);
const VERIFY_BLUR_ANDROID: u64 = bit(20);
const COUNTRY_AGE_VERIFICATION: u64 = bit(21);
const COUNTRY_TOMBSTONE: u64 = bit(22);
const COUNTRY_LOCAL_REGS: u64 = bit(23);
const COUNTRY_NSFW_GATING: u64 = bit(24);
const SWITCH_GAMBLING: u64 = bit(25);
const VIEWER_HAS_NOTIF_FILTERS: u64 = bit(26);

const REQUEST_FACT_MASK: u64 = (1u64 << 27) - 1;

const VIEWER_IS_AUTHOR: u64 = bit(27);
const VIEWER_FOLLOWS_AUTHOR: u64 = bit(28);
const VIEWER_BLOCKS_AUTHOR: u64 = bit(29);
const VIEWER_MUTES_AUTHOR: u64 = bit(30);
const VIEWER_BLOCKED_BY_AUTHOR: u64 = bit(31);
const AUTHOR_FOLLOWS_VIEWER: u64 = bit(32);
const AUTHOR_SUSPENDED: u64 = bit(33);
const AUTHOR_DEACTIVATED: u64 = bit(34);
const AUTHOR_ERASED: u64 = bit(35);
const AUTHOR_OFFBOARDED: u64 = bit(36);
const AUTHOR_PROTECTED: u64 = bit(37);
const AUTHOR_NSFW_USER: u64 = bit(38);
const AUTHOR_NSFW_ADMIN: u64 = bit(39);
const AUTHOR_HAS_ANY_LABEL: u64 = bit(40);
const AUTHOR_HAS_ANY_LABEL_OR_NSFW: u64 = bit(41);

const POST_HAS_ANY_LABEL: u64 = bit(42);
const POST_HAS_MEDIA: u64 = bit(43);
const POST_NSFW_USER: u64 = bit(44);
const POST_NSFW_ADMIN: u64 = bit(45);
const ANY_NSFW_FLAG: u64 = bit(46);
const POST_HAS_NSFW_LABEL_OR_FLAG: u64 = bit(47);
const POST_IS_RETWEET: u64 = bit(48);
const POST_IS_COMMUNITY: u64 = bit(49);
const POST_HAS_EXCLUSIVE: u64 = bit(50);
const POST_IS_TRUSTED_FRIENDS: u64 = bit(51);
const POST_HAS_ARTICLE: u64 = bit(52);
const POST_HAS_NARROWCAST: u64 = bit(53);
const POST_HAS_CONVO_CONTROL: u64 = bit(54);
const POST_IS_SUPERSEDED_EDIT: u64 = bit(55);
const POST_HAS_TAKEDOWN: u64 = bit(56);
const POST_HAS_DMCA_MEDIA: u64 = bit(57);
const POST_HAS_GEO_MEDIA: u64 = bit(58);
const POST_IS_NULLCAST: u64 = bit(59);
const POST_HAS_REACTED_TO_LABEL: u64 = bit(60);
const POST_REACTED_TO_PROTECTED: u64 = bit(61);
const POST_ROOT_BLOCKS_VIEWER: u64 = bit(62);
const IS_QUOTED_INNER: u64 = bit(63);

const POST_FACT_MASK: u64 = !((1u64 << 42) - 1) & !IS_QUOTED_INNER;

#[derive(Clone, Copy)]
pub(in crate::rules) struct RuleGuard {
    pub(in crate::rules) requirements: Hydrators,
    pub(in crate::rules) required_tweet_label: Option<SafetyLabelType>,
    pub(in crate::rules) required_author_label: Option<AuthorLabel>,
    pub(in crate::rules) kind: ActionKind,
        pub(in crate::rules) exact: bool,
}

impl RuleGuard {
    pub(in crate::rules) fn compile(rule: &Rule) -> ((u64, u64), Self) {
        let acc = compile_cond(rule.audience.condition(), true).and(compile_cond(rule.when, true));
        let (mask, expected, required_tweet_label, required_author_label, exact) =
            if acc.unsatisfiable || (acc.must_hold & acc.must_not_hold) != 0 {
                (0, 0, None, None, false)
            } else {
                (
                    acc.must_hold | acc.must_not_hold,
                    acc.must_hold,
                    acc.required_tweet_label,
                    acc.required_author_label,
                    acc.exact,
                )
            };
        (
            (mask, expected),
            Self {
                requirements: rule.requirements(),
                required_tweet_label,
                required_author_label,
                kind: rule.action.kind(),
                exact,
            },
        )
    }

    #[inline]
    pub(in crate::rules) fn rejects_labels(
        &self,
        author: &UserEntity,
        post: Option<&PostEntity>,
    ) -> bool {
        if let Some(label) = self.required_tweet_label
            && !post.is_some_and(|p| p.safety_labels.has_label(label))
        {
            return true;
        }
        if let Some(label) = self.required_author_label
            && !author.labels.has_label(label)
        {
            return true;
        }
        false
    }
}

#[derive(Clone, Copy)]
struct GuardAcc {
    must_hold: u64,
    must_not_hold: u64,
    required_tweet_label: Option<SafetyLabelType>,
    required_author_label: Option<AuthorLabel>,
    unsatisfiable: bool,
    exact: bool,
}

impl GuardAcc {
    const TAUTOLOGY: Self = Self {
        must_hold: 0,
        must_not_hold: 0,
        required_tweet_label: None,
        required_author_label: None,
        unsatisfiable: false,
        exact: true,
    };

    const UNSATISFIABLE: Self = Self {
        must_hold: 0,
        must_not_hold: 0,
        required_tweet_label: None,
        required_author_label: None,
        unsatisfiable: true,
        exact: false,
    };

    fn and(self, other: Self) -> Self {
        if self.unsatisfiable || other.unsatisfiable {
            return Self::UNSATISFIABLE;
        }
        let tweet_conflict = self.required_tweet_label.is_some()
            && other.required_tweet_label.is_some()
            && self.required_tweet_label != other.required_tweet_label;
        let author_conflict = self.required_author_label.is_some()
            && other.required_author_label.is_some()
            && self.required_author_label != other.required_author_label;
        Self {
            must_hold: self.must_hold | other.must_hold,
            must_not_hold: self.must_not_hold | other.must_not_hold,
            required_tweet_label: self.required_tweet_label.or(other.required_tweet_label),
            required_author_label: self.required_author_label.or(other.required_author_label),
            unsatisfiable: false,
            exact: self.exact && other.exact && !tweet_conflict && !author_conflict,
        }
    }

    fn or(self, other: Self) -> Self {
        if self.unsatisfiable {
            return other;
        }
        if other.unsatisfiable {
            return self;
        }
        Self {
            must_hold: self.must_hold & other.must_hold,
            must_not_hold: self.must_not_hold & other.must_not_hold,
            required_tweet_label: if self.required_tweet_label == other.required_tweet_label {
                self.required_tweet_label
            } else {
                None
            },
            required_author_label: if self.required_author_label == other.required_author_label {
                self.required_author_label
            } else {
                None
            },
            unsatisfiable: false,
            exact: false,
        }
    }
}

fn compile_cond(condition: RuleCond, positive: bool) -> GuardAcc {
    match condition {
        RuleCond::Leaf(predicate) => compile_leaf(predicate, positive),
        RuleCond::Not(child) => compile_cond(*child, !positive),
        RuleCond::Named(named) => compile_cond(named.condition, positive),
        RuleCond::All(children) if positive => {
            children.iter().fold(GuardAcc::TAUTOLOGY, |acc, &c| {
                acc.and(compile_cond(c, true))
            })
        }
        RuleCond::Any(children) if !positive => {
            children.iter().fold(GuardAcc::TAUTOLOGY, |acc, &c| {
                acc.and(compile_cond(c, false))
            })
        }
        RuleCond::Any(children) => children.iter().fold(GuardAcc::UNSATISFIABLE, |acc, &c| {
            acc.or(compile_cond(c, true))
        }),
        RuleCond::All(children) => children.iter().fold(GuardAcc::UNSATISFIABLE, |acc, &c| {
            acc.or(compile_cond(c, false))
        }),
    }
}

fn compile_leaf(predicate: Predicate, positive: bool) -> GuardAcc {
    let (exact, implied, tweet_label, author_label) = match predicate {
        Predicate::User(leaf) => match leaf {
            UserLeaf::ViewerLoggedOut => (VIEWER_LOGGED_OUT, 0, None, None),
            UserLeaf::IsQuotedInnerTweet => (IS_QUOTED_INNER, 0, None, None),
            UserLeaf::RequestCountryIn(CountryList::AgeVerification) => {
                (COUNTRY_AGE_VERIFICATION, 0, None, None)
            }
            UserLeaf::RequestCountryIn(CountryList::Tombstone) => {
                (COUNTRY_TOMBSTONE, 0, None, None)
            }
            UserLeaf::RequestCountryIn(CountryList::LocalRegulations) => {
                (COUNTRY_LOCAL_REGS, 0, None, None)
            }
            UserLeaf::RequestCountryIn(CountryList::NsfwGating) => (0, 0, None, None),
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported) => {
                (VERIFY_BLUR_SUPPORTED, 0, None, None)
            }
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::Unsupported) => {
                (VERIFY_BLUR_UNSUPPORTED, 0, None, None)
            }
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::IosNeedsUpdate) => {
                (VERIFY_BLUR_IOS, 0, None, None)
            }
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::AndroidNeedsUpdate) => {
                (VERIFY_BLUR_ANDROID, 0, None, None)
            }
            UserLeaf::ClientHas(ClientSwitch::ModernBlur) => (CLIENT_MODERN_BLUR, 0, None, None),
            UserLeaf::ClientHas(ClientSwitch::FosnrRules) => (CLIENT_FOSNR_RULES, 0, None, None),
            UserLeaf::ClientHas(ClientSwitch::FosnrFallbackDrops) => {
                (CLIENT_FOSNR_FALLBACK, 0, None, None)
            }
            UserLeaf::ClientHas(ClientSwitch::GoreBlurIgnoresSettings) => {
                (CLIENT_GORE_IGNORES_SETTINGS, 0, None, None)
            }
            UserLeaf::ClientHas(ClientSwitch::StaleTweetLimits) => {
                (CLIENT_STALE_LIMITS, 0, None, None)
            }
            UserLeaf::ClientHas(ClientSwitch::CommunityViewerRemovedLimits) => {
                (CLIENT_COMMUNITY_REMOVED_LIMITS, 0, None, None)
            }
            UserLeaf::RuleSwitchEnabled(RuleSwitch::RegulatedGoodsGambling) => {
                (SWITCH_GAMBLING, 0, None, None)
            }
            #[cfg(test)]
            UserLeaf::RuleSwitchEnabled(RuleSwitch::TestOn) => (0, 0, None, None),
            UserLeaf::ViewerUnderage => (VIEWER_UNDERAGE, 0, None, None),
            UserLeaf::ViewerNoStatedAge => (VIEWER_NO_STATED_AGE, 0, None, None),
            UserLeaf::ViewerAllowsSensitiveMedia => (VIEWER_ALLOWS_SENSITIVE, 0, None, None),
            UserLeaf::ViewerAccountOrRequestCountryIn(CountryList::NsfwGating) => {
                (COUNTRY_NSFW_GATING, 0, None, None)
            }
            UserLeaf::ViewerAccountOrRequestCountryIn(
                CountryList::AgeVerification
                | CountryList::Tombstone
                | CountryList::LocalRegulations,
            ) => (0, 0, None, None),
            UserLeaf::ViewerHasVerifiedBadge => (VIEWER_HAS_VERIFIED_BADGE, 0, None, None),
            UserLeaf::ViewerReadOnly => (VIEWER_READ_ONLY, 0, None, None),
            UserLeaf::ViewerIsSuspended => (VIEWER_IS_SUSPENDED, 0, None, None),
            UserLeaf::ViewerIsDeactivated => (VIEWER_IS_DEACTIVATED, 0, None, None),
            UserLeaf::ViewerHasUqfEnabled => (VIEWER_HAS_UQF, 0, None, None),
            UserLeaf::ViewerMentionFilterIsFollowing => (VIEWER_MENTION_FOLLOWING, 0, None, None),
            UserLeaf::ViewerFiltersNoConfirmedEmail
            | UserLeaf::ViewerFiltersNoConfirmedPhone
            | UserLeaf::ViewerFiltersDefaultProfileImage
            | UserLeaf::ViewerFiltersNewUsers
            | UserLeaf::ViewerFiltersNotFollowedBy => (0, VIEWER_HAS_NOTIF_FILTERS, None, None),
            UserLeaf::ViewerIsAuthor => (VIEWER_IS_AUTHOR, 0, None, None),
            UserLeaf::AuthorIsSuspended => (AUTHOR_SUSPENDED, 0, None, None),
            UserLeaf::AuthorIsDeactivated => (AUTHOR_DEACTIVATED, 0, None, None),
            UserLeaf::AuthorIsErased => (AUTHOR_ERASED, 0, None, None),
            UserLeaf::AuthorIsOffboarded => (AUTHOR_OFFBOARDED, 0, None, None),
            UserLeaf::AuthorIsProtected => (AUTHOR_PROTECTED, 0, None, None),
            UserLeaf::AuthorIsNsfwUser => (
                AUTHOR_NSFW_USER,
                ANY_NSFW_FLAG | AUTHOR_HAS_ANY_LABEL_OR_NSFW,
                None,
                None,
            ),
            UserLeaf::AuthorIsNsfwAdmin => (
                AUTHOR_NSFW_ADMIN,
                ANY_NSFW_FLAG | AUTHOR_HAS_ANY_LABEL_OR_NSFW,
                None,
                None,
            ),
            UserLeaf::AuthorHasLabel(label) => (
                0,
                AUTHOR_HAS_ANY_LABEL | AUTHOR_HAS_ANY_LABEL_OR_NSFW,
                None,
                Some(label),
            ),
            UserLeaf::ViewerFollowsAuthor => (VIEWER_FOLLOWS_AUTHOR, 0, None, None),
            UserLeaf::ViewerBlocksAuthor => (VIEWER_BLOCKS_AUTHOR, 0, None, None),
            UserLeaf::ViewerMutesAuthor => (VIEWER_MUTES_AUTHOR, 0, None, None),
            UserLeaf::ViewerIsBlockedByAuthor => (VIEWER_BLOCKED_BY_AUTHOR, 0, None, None),
            UserLeaf::AuthorFollowsViewer => (AUTHOR_FOLLOWS_VIEWER, 0, None, None),
            UserLeaf::IsSourceTweet
            | UserLeaf::RequestCountryIs(_)
            | UserLeaf::ViewerOptInSafeSearch
            | UserLeaf::ViewerOptInHideBlockedAndMuted
            | UserLeaf::SearchQueryScopedToAuthor
            | UserLeaf::ViewerHasBlinkLabel
            | UserLeaf::IsSelfQuote
            | UserLeaf::AuthorHasDefaultProfileImage
            | UserLeaf::AuthorIsNewAccount
            | UserLeaf::AuthorHasConfirmedEmail
            | UserLeaf::AuthorHasVerifiedPhone
            | UserLeaf::AuthorBlocksOuterAuthor
            | UserLeaf::OuterAuthorFollowsAuthor => (0, 0, None, None),
        },
        Predicate::Post(leaf) => match leaf {
            PostLeaf::TweetIsRetweet => (POST_IS_RETWEET, 0, None, None),
            PostLeaf::TweetHasLabel(label) => (
                0,
                POST_HAS_ANY_LABEL | POST_HAS_NSFW_LABEL_OR_FLAG,
                Some(label),
                None,
            ),
            PostLeaf::TweetNsfwUserFlag => (
                POST_NSFW_USER,
                ANY_NSFW_FLAG | POST_HAS_NSFW_LABEL_OR_FLAG,
                None,
                None,
            ),
            PostLeaf::TweetNsfwAdminFlag => (
                POST_NSFW_ADMIN,
                ANY_NSFW_FLAG | POST_HAS_NSFW_LABEL_OR_FLAG,
                None,
                None,
            ),
            PostLeaf::TweetHasDmcaMedia => (POST_HAS_DMCA_MEDIA, 0, None, None),
            PostLeaf::TweetLegalTakedownInRequestCountry
            | PostLeaf::TweetLocalLawsTakedownInRequestCountry => {
                (0, POST_HAS_TAKEDOWN, None, None)
            }
            PostLeaf::TweetMediaGeoRestrictedInRequestCountry => {
                (0, POST_HAS_GEO_MEDIA, None, None)
            }
            PostLeaf::TweetIsNullcast => (POST_IS_NULLCAST, 0, None, None),
            PostLeaf::TweetIsCommunityTweet => (POST_IS_COMMUNITY, 0, None, None),
            PostLeaf::TweetHasExclusiveContent => (POST_HAS_EXCLUSIVE, 0, None, None),
            PostLeaf::TweetIsTrustedFriendsTweet => (POST_IS_TRUSTED_FRIENDS, 0, None, None),
            PostLeaf::TweetHasArticle => (POST_HAS_ARTICLE, 0, None, None),
            PostLeaf::TweetHasNarrowcastPlace => (POST_HAS_NARROWCAST, 0, None, None),
            PostLeaf::TweetHasConversationControl(_)
            | PostLeaf::ViewerIsConversationRootAuthor
            | PostLeaf::ViewerIsInvitedToConversation => (0, POST_HAS_CONVO_CONTROL, None, None),
            PostLeaf::ReactedToPostHasLabel(_) => (0, POST_HAS_REACTED_TO_LABEL, None, None),
            PostLeaf::ReactedToAuthorIsProtected => (POST_REACTED_TO_PROTECTED, 0, None, None),
            PostLeaf::TweetHasMedia => (POST_HAS_MEDIA, 0, None, None),
            PostLeaf::TweetIsSupersededEdit => (POST_IS_SUPERSEDED_EDIT, 0, None, None),
            PostLeaf::ViewerAgeVerified => (VIEWER_AGE_VERIFIED, 0, None, None),
            PostLeaf::ViewerIsBlockedByConversationRootAuthor => {
                (POST_ROOT_BLOCKS_VIEWER, 0, None, None)
            }
            PostLeaf::TweetCreatedAfter(_)
            | PostLeaf::ViewerIsConversationAuthor
            | PostLeaf::TweetCommunityTweetIsHidden
            | PostLeaf::TweetCommunityTweetAuthorIsRemoved
            | PostLeaf::ViewerIsCommunityModerator
            | PostLeaf::ViewerIsRemovedFromCommunity
            | PostLeaf::TweetArticleIsPublished
            | PostLeaf::ViewerSuperFollowsAuthor
            | PostLeaf::ViewerIsInConversationRootAuthorNetwork
            | PostLeaf::ViewerHasMatchingMutedKeyword
            | PostLeaf::ViewerHasMatchingMutedKeywordExcludingFollowed
            | PostLeaf::ViewerIsInAllowedCountry
            | PostLeaf::ViewerMutesRetweetsFromAuthor
            | PostLeaf::ViewerIsFollowedByConversationRootAuthor
            | PostLeaf::ViewerFollowsConversationRootAuthor
            | PostLeaf::ViewerSuperFollowsConversationRootAuthor
            | PostLeaf::ViewerIsTrustedFriendsListMemberOrOwner
            | PostLeaf::ViewerIsOutsideNarrowcastPlace => (0, 0, None, None),
        },
    };
    if positive {
        GuardAcc {
            must_hold: exact | implied,
            must_not_hold: 0,
            required_tweet_label: tweet_label,
            required_author_label: author_label,
            unsatisfiable: false,
            exact: exact != 0 || tweet_label.is_some() || author_label.is_some(),
        }
    } else {
        GuardAcc {
            must_hold: 0,
            must_not_hold: exact,
            required_tweet_label: None,
            required_author_label: None,
            unsatisfiable: false,
            exact: exact != 0,
        }
    }
}

#[inline]
fn flag(cond: bool, mask: u64) -> u64 {
    if cond { mask } else { 0 }
}

#[inline]
pub(in crate::rules) fn request_facts(
    viewer: &ViewerFeatures,
    countries: ViewerCountryMatch,
    used_mask: u64,
) -> u64 {
    let wanted = used_mask & REQUEST_FACT_MASK;
    if wanted == 0 {
        return 0;
    }
    let mut bits = 0u64;
    let cap = viewer.facts.client_capability();
    match &viewer.viewer {
        Viewer::LoggedOut => bits |= VIEWER_LOGGED_OUT,
        Viewer::LoggedIn {
            profile,
            has_age_verified_18_label,
            ..
        } => {
            bits |= flag(profile.is_underage(), VIEWER_UNDERAGE);
            bits |= flag(profile.has_no_stated_age(), VIEWER_NO_STATED_AGE);
            bits |= flag(profile.allows_sensitive_media, VIEWER_ALLOWS_SENSITIVE);
            bits |= flag(
                *has_age_verified_18_label || profile.has_idv_premium,
                VIEWER_AGE_VERIFIED,
            );
            bits |= flag(profile.is_read_only, VIEWER_READ_ONLY);
            bits |= flag(profile.is_suspended, VIEWER_IS_SUSPENDED);
            bits |= flag(profile.is_deactivated, VIEWER_IS_DEACTIVATED);
            bits |= flag(profile.has_uqf_enabled, VIEWER_HAS_UQF);
            bits |= flag(
                profile.mention_filter_is_following,
                VIEWER_MENTION_FOLLOWING,
            );
            bits |= flag(profile.has_verified_badge, VIEWER_HAS_VERIFIED_BADGE);
            let filters = profile.notification_filters;
            bits |= flag(
                filters.no_confirmed_email
                    || filters.no_confirmed_phone
                    || filters.default_profile_image
                    || filters.new_users
                    || filters.not_followed_by,
                VIEWER_HAS_NOTIF_FILTERS,
            );
        }
    }
    bits |= flag(cap.has(ClientSwitch::ModernBlur), CLIENT_MODERN_BLUR);
    bits |= flag(cap.has(ClientSwitch::FosnrRules), CLIENT_FOSNR_RULES);
    bits |= flag(
        cap.has(ClientSwitch::FosnrFallbackDrops),
        CLIENT_FOSNR_FALLBACK,
    );
    bits |= flag(
        cap.has(ClientSwitch::GoreBlurIgnoresSettings),
        CLIENT_GORE_IGNORES_SETTINGS,
    );
    bits |= flag(cap.has(ClientSwitch::StaleTweetLimits), CLIENT_STALE_LIMITS);
    bits |= flag(
        cap.has(ClientSwitch::CommunityViewerRemovedLimits),
        CLIENT_COMMUNITY_REMOVED_LIMITS,
    );
    match cap.verify_blur_support {
        Some(VerifyBlurSupport::Supported) => bits |= VERIFY_BLUR_SUPPORTED,
        Some(VerifyBlurSupport::Unsupported) => bits |= VERIFY_BLUR_UNSUPPORTED,
        Some(VerifyBlurSupport::IosNeedsUpdate) => bits |= VERIFY_BLUR_IOS,
        Some(VerifyBlurSupport::AndroidNeedsUpdate) => bits |= VERIFY_BLUR_ANDROID,
        None => {}
    }
    bits |= flag(
        countries.request.contains(CountryList::AgeVerification),
        COUNTRY_AGE_VERIFICATION,
    );
    bits |= flag(
        countries.request.contains(CountryList::Tombstone),
        COUNTRY_TOMBSTONE,
    );
    bits |= flag(
        countries.request.contains(CountryList::LocalRegulations),
        COUNTRY_LOCAL_REGS,
    );
    bits |= flag(
        countries
            .account_or_request
            .contains(CountryList::NsfwGating),
        COUNTRY_NSFW_GATING,
    );
    bits |= flag(
        viewer
            .facts
            .rule_switches()
            .contains(RuleSwitch::RegulatedGoodsGambling),
        SWITCH_GAMBLING,
    );
    bits & wanted
}

#[inline]
pub(in crate::rules) fn candidate_facts(
    viewer_id: Option<u64>,
    author: &UserEntity,
    edges: EdgeSet,
    post: Option<&PostEntity>,
    placement: Placement,
    used_mask: u64,
) -> u64 {
    let wanted = used_mask & !REQUEST_FACT_MASK;
    if wanted == 0 {
        return 0;
    }
    let mut bits = 0u64;
    let af = author.features;
    bits |= flag(viewer_id == Some(author.id), VIEWER_IS_AUTHOR);
    bits |= flag(edges.contains(Hydrator::Follows), VIEWER_FOLLOWS_AUTHOR);
    bits |= flag(edges.contains(Hydrator::Blocks), VIEWER_BLOCKS_AUTHOR);
    bits |= flag(edges.contains(Hydrator::Mutes), VIEWER_MUTES_AUTHOR);
    bits |= flag(
        edges.contains(Hydrator::BlockedByAuthor),
        VIEWER_BLOCKED_BY_AUTHOR,
    );
    bits |= flag(
        edges.contains(Hydrator::AuthorFollowsViewer),
        AUTHOR_FOLLOWS_VIEWER,
    );
    bits |= flag(af.is_suspended, AUTHOR_SUSPENDED);
    bits |= flag(af.is_deactivated, AUTHOR_DEACTIVATED);
    bits |= flag(af.is_erased, AUTHOR_ERASED);
    bits |= flag(af.is_offboarded, AUTHOR_OFFBOARDED);
    bits |= flag(af.is_protected, AUTHOR_PROTECTED);
    bits |= flag(af.is_nsfw_user, AUTHOR_NSFW_USER);
    bits |= flag(af.is_nsfw_admin, AUTHOR_NSFW_ADMIN);
    let author_has_label = !author.labels.is_empty();
    bits |= flag(author_has_label, AUTHOR_HAS_ANY_LABEL);
    bits |= flag(
        author_has_label || af.is_nsfw_user || af.is_nsfw_admin,
        AUTHOR_HAS_ANY_LABEL_OR_NSFW,
    );
    bits |= flag(
        matches!(placement, Placement::InnerQuoted { .. }),
        IS_QUOTED_INNER,
    );

    if wanted & POST_FACT_MASK != 0 {
        let mut any_nsfw = af.is_nsfw_user || af.is_nsfw_admin;
        if let Some(post) = post {
            let tf = &post.tweet_features;
            let post_has_label = !post.safety_labels.is_empty();
            bits |= flag(post_has_label, POST_HAS_ANY_LABEL);
            bits |= flag(tf.has_media() || post.article_has_media, POST_HAS_MEDIA);
            bits |= flag(tf.nsfw.user, POST_NSFW_USER);
            bits |= flag(tf.nsfw.admin, POST_NSFW_ADMIN);
            any_nsfw |= tf.nsfw.user || tf.nsfw.admin;
            bits |= flag(
                post_has_label || tf.nsfw.user || tf.nsfw.admin,
                POST_HAS_NSFW_LABEL_OR_FLAG,
            );
            bits |= flag(post.source_tweet_id.is_some(), POST_IS_RETWEET);
            bits |= flag(tf.community_id.is_some(), POST_IS_COMMUNITY);
            bits |= flag(
                tf.exclusive_conversation_author_id.is_some(),
                POST_HAS_EXCLUSIVE,
            );
            bits |= flag(
                tf.trusted_friends_list_id.is_some(),
                POST_IS_TRUSTED_FRIENDS,
            );
            bits |= flag(tf.article_id.is_some(), POST_HAS_ARTICLE);
            bits |= flag(tf.narrowcast_place_id.is_some(), POST_HAS_NARROWCAST);
            bits |= flag(post.conversation_control.is_some(), POST_HAS_CONVO_CONTROL);
            bits |= flag(
                tf.is_superseded_edit(post.tweet_id),
                POST_IS_SUPERSEDED_EDIT,
            );
            bits |= flag(!tf.takedown_reasons.is_empty(), POST_HAS_TAKEDOWN);
            bits |= flag(tf.has_dmca_media(), POST_HAS_DMCA_MEDIA);
            bits |= flag(
                !tf.media.geo_allow_list.is_empty() || !tf.media.geo_deny_list.is_empty(),
                POST_HAS_GEO_MEDIA,
            );
            bits |= flag(tf.is_nullcast, POST_IS_NULLCAST);
            bits |= flag(
                !post.reacted_to_post_safety_labels.is_empty(),
                POST_HAS_REACTED_TO_LABEL,
            );
            bits |= flag(
                post.reacted_to_author_is_protected,
                POST_REACTED_TO_PROTECTED,
            );
            bits |= flag(
                post.conversation_root_author_blocks_viewer,
                POST_ROOT_BLOCKS_VIEWER,
            );
        }
        bits |= flag(any_nsfw, ANY_NSFW_FLAG);
    }
    bits & wanted
}
