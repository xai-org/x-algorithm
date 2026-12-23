use super::predicates::{HRCJ_COUNTRIES, PostLeaf, Predicate, UserLeaf};
use super::rule::{Rule, RuleCond};
use crate::hydration::{Hydrator, Hydrators};
use crate::models::{
    AuthorLabel, ClientSwitch, EdgeSet, Placement, PostEntity, Quote, RuleSwitch, SafetyLabelType,
    SearchQueryScope, UserEntity, VerifyBlurSupport, Viewer, ViewerFeatures,
};
use crate::params::{CountryList, ViewerCountryMatch};
use crate::rules::action_kind::ActionKind;

const COUNTRY_BR: &str = "br";
const COUNTRY_DE: &str = "de";

const fn bit(index: u32) -> u64 {
    1u64 << index
}

const REQ_VIEWER_LOGGED_OUT: u64 = bit(0);
const REQ_VIEWER_UNDERAGE: u64 = bit(1);
const REQ_VIEWER_NO_STATED_AGE: u64 = bit(2);
const REQ_VIEWER_UNDERAGE_OR_NO_STATED_AGE: u64 = bit(3);
const REQ_VIEWER_ALLOWS_SENSITIVE: u64 = bit(4);
const REQ_VIEWER_AGE_VERIFIED: u64 = bit(5);
const REQ_VIEWER_READ_ONLY: u64 = bit(6);
const REQ_VIEWER_IS_SUSPENDED: u64 = bit(7);
const REQ_VIEWER_IS_DEACTIVATED: u64 = bit(8);
const REQ_VIEWER_HAS_UQF: u64 = bit(9);
const REQ_VIEWER_MENTION_FOLLOWING: u64 = bit(10);
const REQ_VIEWER_HAS_VERIFIED_BADGE: u64 = bit(11);
const REQ_VIEWER_HAS_BLINK_LABEL: u64 = bit(12);
const REQ_CLIENT_MODERN_BLUR: u64 = bit(13);
const REQ_CLIENT_FOSNR_RULES: u64 = bit(14);
const REQ_CLIENT_FOSNR_FALLBACK: u64 = bit(15);
const REQ_CLIENT_GORE_IGNORES_SETTINGS: u64 = bit(16);
const REQ_CLIENT_STALE_LIMITS: u64 = bit(17);
const REQ_CLIENT_COMMUNITY_REMOVED_LIMITS: u64 = bit(18);
const REQ_VERIFY_BLUR_SUPPORTED: u64 = bit(19);
const REQ_VERIFY_BLUR_UNSUPPORTED: u64 = bit(20);
const REQ_VERIFY_BLUR_IOS: u64 = bit(21);
const REQ_VERIFY_BLUR_ANDROID: u64 = bit(22);
const REQ_COUNTRY_AGE_VERIFICATION: u64 = bit(23);
const REQ_COUNTRY_TOMBSTONE: u64 = bit(24);
const REQ_COUNTRY_LOCAL_REGS: u64 = bit(25);
const REQ_COUNTRY_NSFW_GATING: u64 = bit(26);
const REQ_COUNTRY_BR: u64 = bit(27);
const REQ_VIEWER_IN_HRCJ: u64 = bit(28);
const REQ_VIEWER_BOTH_COUNTRIES_DE: u64 = bit(29);
const REQ_SWITCH_GAMBLING: u64 = bit(30);
const REQ_VIEWER_OPT_IN_SAFE_SEARCH: u64 = bit(31);
const REQ_VIEWER_OPT_IN_HIDE_BLOCKED_AND_MUTED: u64 = bit(32);
const REQ_SEARCH_QUERY_SCOPED_TO_AUTHOR: u64 = bit(33);
const REQ_VIEWER_FILTERS_NO_CONFIRMED_EMAIL: u64 = bit(34);
const REQ_VIEWER_FILTERS_NO_CONFIRMED_PHONE: u64 = bit(35);
const REQ_VIEWER_FILTERS_DEFAULT_PROFILE_IMAGE: u64 = bit(36);
const REQ_VIEWER_FILTERS_NEW_USERS: u64 = bit(37);
const REQ_VIEWER_FILTERS_NOT_FOLLOWED_BY: u64 = bit(38);
const REQ_VIEWER_HAS_NOTIF_MUTED_KEYWORDS: u64 = bit(39);
const REQ_VIEWER_HAS_HOME_MUTED_KEYWORDS: u64 = bit(40);
const REQ_VIEWER_HAS_REPLY_MUTED_KEYWORDS: u64 = bit(41);
const REQ_VIEWER_HAS_RESTRICTED_KEYWORDS: u64 = bit(42);

const CAND_VIEWER_IS_AUTHOR: u64 = bit(0);
const CAND_VIEWER_FOLLOWS_AUTHOR: u64 = bit(1);
const CAND_VIEWER_BLOCKS_AUTHOR: u64 = bit(2);
const CAND_VIEWER_MUTES_AUTHOR: u64 = bit(3);
const CAND_VIEWER_BLOCKED_BY_AUTHOR: u64 = bit(4);
const CAND_AUTHOR_FOLLOWS_VIEWER: u64 = bit(5);
const CAND_AUTHOR_SUSPENDED: u64 = bit(6);
const CAND_AUTHOR_DEACTIVATED: u64 = bit(7);
const CAND_AUTHOR_ERASED: u64 = bit(8);
const CAND_AUTHOR_OFFBOARDED: u64 = bit(9);
const CAND_AUTHOR_PROTECTED: u64 = bit(10);
const CAND_AUTHOR_NSFW_USER: u64 = bit(11);
const CAND_AUTHOR_NSFW_ADMIN: u64 = bit(12);
const CAND_AUTHOR_HAS_ANY_LABEL: u64 = bit(13);
const CAND_AUTHOR_HAS_ANY_LABEL_OR_NSFW: u64 = bit(14);
const CAND_IS_QUOTED_INNER: u64 = bit(15);
const CAND_IS_SOURCE_TWEET: u64 = bit(16);
const CAND_IS_SELF_QUOTE: u64 = bit(17);
const CAND_AUTHOR_BLOCKS_OUTER: u64 = bit(18);
const CAND_OUTER_FOLLOWS_AUTHOR: u64 = bit(19);
const CAND_AUTHOR_DEFAULT_PROFILE_IMAGE: u64 = bit(20);
const CAND_AUTHOR_IS_NEW_ACCOUNT: u64 = bit(21);
const CAND_AUTHOR_HAS_CONFIRMED_EMAIL: u64 = bit(22);
const CAND_AUTHOR_HAS_VERIFIED_PHONE: u64 = bit(23);

const CAND_POST_HAS_ANY_LABEL: u64 = bit(24);
const CAND_POST_HAS_MEDIA: u64 = bit(25);
const CAND_POST_NSFW_USER: u64 = bit(26);
const CAND_POST_NSFW_ADMIN: u64 = bit(27);
const CAND_ANY_NSFW_FLAG: u64 = bit(28);
const CAND_POST_HAS_NSFW_LABEL_OR_FLAG: u64 = bit(29);
const CAND_POST_IS_RETWEET: u64 = bit(30);
const CAND_POST_IS_REPLY: u64 = bit(31);
const CAND_POST_IS_COMMUNITY: u64 = bit(32);
const CAND_POST_HAS_EXCLUSIVE: u64 = bit(33);
const CAND_POST_IS_TRUSTED_FRIENDS: u64 = bit(34);
const CAND_POST_HAS_ARTICLE: u64 = bit(35);
const CAND_POST_HAS_NARROWCAST: u64 = bit(36);
const CAND_POST_HAS_CONVO_CONTROL: u64 = bit(37);
const CAND_POST_IS_SUPERSEDED_EDIT: u64 = bit(38);
const CAND_POST_HAS_TAKEDOWN: u64 = bit(39);
const CAND_POST_HAS_DMCA_MEDIA: u64 = bit(40);
const CAND_POST_HAS_GEO_MEDIA: u64 = bit(41);
const CAND_POST_IS_NULLCAST: u64 = bit(42);
const CAND_POST_HAS_REACTED_TO_LABEL: u64 = bit(43);
const CAND_POST_REACTED_TO_PROTECTED: u64 = bit(44);
const CAND_POST_ROOT_BLOCKS_VIEWER: u64 = bit(45);

const QUOTE_FACT_MASK: u64 =
    CAND_IS_SELF_QUOTE | CAND_AUTHOR_BLOCKS_OUTER | CAND_OUTER_FOLLOWS_AUTHOR;
const ACTOR_PROFILE_FACT_MASK: u64 = CAND_AUTHOR_DEFAULT_PROFILE_IMAGE
    | CAND_AUTHOR_IS_NEW_ACCOUNT
    | CAND_AUTHOR_HAS_CONFIRMED_EMAIL
    | CAND_AUTHOR_HAS_VERIFIED_PHONE;
const POST_FACT_MASK: u64 = !((1u64 << 24) - 1);

#[derive(Clone, Copy)]
pub(in crate::rules) struct FactMask {
    pub(in crate::rules) mask: u64,
    pub(in crate::rules) expected: u64,
}

impl FactMask {
    const ZERO: Self = Self {
        mask: 0,
        expected: 0,
    };

    #[inline]
    pub(in crate::rules) const fn matches(self, facts: u64) -> bool {
        ((facts ^ self.expected) & self.mask) == 0
    }
}

#[derive(Clone, Copy)]
pub(in crate::rules) struct RuleGuard {
    pub(in crate::rules) requirements: Hydrators,
    pub(in crate::rules) required_tweet_label: Option<SafetyLabelType>,
    pub(in crate::rules) required_author_label: Option<AuthorLabel>,
    pub(in crate::rules) kind: ActionKind,
    pub(in crate::rules) exact: bool,
}

impl RuleGuard {
    pub(in crate::rules) fn compile(rule: &Rule) -> (FactMask, FactMask, Self) {
        let acc = compile_cond(rule.audience.condition(), true).and(compile_cond(rule.when, true));
        let conflicting = acc.unsatisfiable
            || (acc.req_must_hold & acc.req_must_not_hold) != 0
            || (acc.cand_must_hold & acc.cand_must_not_hold) != 0;
        if conflicting {
            return (
                FactMask::ZERO,
                FactMask::ZERO,
                Self {
                    requirements: rule.requirements(),
                    required_tweet_label: None,
                    required_author_label: None,
                    kind: rule.action.kind(),
                    exact: false,
                },
            );
        }
        (
            FactMask {
                mask: acc.req_must_hold | acc.req_must_not_hold,
                expected: acc.req_must_hold,
            },
            FactMask {
                mask: acc.cand_must_hold | acc.cand_must_not_hold,
                expected: acc.cand_must_hold,
            },
            Self {
                requirements: rule.requirements(),
                required_tweet_label: acc.required_tweet_label,
                required_author_label: acc.required_author_label,
                kind: rule.action.kind(),
                exact: acc.exact,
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
    req_must_hold: u64,
    req_must_not_hold: u64,
    cand_must_hold: u64,
    cand_must_not_hold: u64,
    required_tweet_label: Option<SafetyLabelType>,
    required_author_label: Option<AuthorLabel>,
    unsatisfiable: bool,
    exact: bool,
}

impl GuardAcc {
    const TAUTOLOGY: Self = Self {
        req_must_hold: 0,
        req_must_not_hold: 0,
        cand_must_hold: 0,
        cand_must_not_hold: 0,
        required_tweet_label: None,
        required_author_label: None,
        unsatisfiable: false,
        exact: true,
    };

    const UNSATISFIABLE: Self = Self {
        req_must_hold: 0,
        req_must_not_hold: 0,
        cand_must_hold: 0,
        cand_must_not_hold: 0,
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
            req_must_hold: self.req_must_hold | other.req_must_hold,
            req_must_not_hold: self.req_must_not_hold | other.req_must_not_hold,
            cand_must_hold: self.cand_must_hold | other.cand_must_hold,
            cand_must_not_hold: self.cand_must_not_hold | other.cand_must_not_hold,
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
            req_must_hold: self.req_must_hold & other.req_must_hold,
            req_must_not_hold: self.req_must_not_hold & other.req_must_not_hold,
            cand_must_hold: self.cand_must_hold & other.cand_must_hold,
            cand_must_not_hold: self.cand_must_not_hold & other.cand_must_not_hold,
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

#[derive(Clone, Copy)]
struct LeafBits {
    req_exact: u64,
    req_implied: u64,
    cand_exact: u64,
    cand_implied: u64,
    tweet_label: Option<SafetyLabelType>,
    author_label: Option<AuthorLabel>,
}

impl LeafBits {
    const NONE: Self = Self {
        req_exact: 0,
        req_implied: 0,
        cand_exact: 0,
        cand_implied: 0,
        tweet_label: None,
        author_label: None,
    };

    const fn req(req_exact: u64) -> Self {
        Self {
            req_exact,
            ..Self::NONE
        }
    }

    const fn req_with(req_exact: u64, req_implied: u64) -> Self {
        Self {
            req_exact,
            req_implied,
            ..Self::NONE
        }
    }

    const fn req_implied(req_implied: u64) -> Self {
        Self {
            req_implied,
            ..Self::NONE
        }
    }

    const fn cand(cand_exact: u64) -> Self {
        Self {
            cand_exact,
            ..Self::NONE
        }
    }

    const fn cand_with(cand_exact: u64, cand_implied: u64) -> Self {
        Self {
            cand_exact,
            cand_implied,
            ..Self::NONE
        }
    }

    const fn cand_implied(cand_implied: u64) -> Self {
        Self {
            cand_implied,
            ..Self::NONE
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
    let bits = match predicate {
        Predicate::User(leaf) => match leaf {
            UserLeaf::ViewerLoggedOut => LeafBits::req(REQ_VIEWER_LOGGED_OUT),
            UserLeaf::IsQuotedInnerTweet => LeafBits::cand(CAND_IS_QUOTED_INNER),
            UserLeaf::IsSourceTweet => LeafBits::cand(CAND_IS_SOURCE_TWEET),
            UserLeaf::RequestCountryIn(CountryList::AgeVerification) => {
                LeafBits::req(REQ_COUNTRY_AGE_VERIFICATION)
            }
            UserLeaf::RequestCountryIn(CountryList::Tombstone) => {
                LeafBits::req(REQ_COUNTRY_TOMBSTONE)
            }
            UserLeaf::RequestCountryIn(CountryList::LocalRegulations) => {
                LeafBits::req(REQ_COUNTRY_LOCAL_REGS)
            }
            UserLeaf::RequestCountryIn(CountryList::NsfwGating) => LeafBits::NONE,
            UserLeaf::RequestCountryIs(COUNTRY_BR) => LeafBits::req(REQ_COUNTRY_BR),
            UserLeaf::RequestCountryIs(_) => LeafBits::NONE,
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::Supported) => {
                LeafBits::req(REQ_VERIFY_BLUR_SUPPORTED)
            }
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::Unsupported) => {
                LeafBits::req(REQ_VERIFY_BLUR_UNSUPPORTED)
            }
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::IosNeedsUpdate) => {
                LeafBits::req(REQ_VERIFY_BLUR_IOS)
            }
            UserLeaf::ClientVerifyBlurSupportIs(VerifyBlurSupport::AndroidNeedsUpdate) => {
                LeafBits::req(REQ_VERIFY_BLUR_ANDROID)
            }
            UserLeaf::ClientHas(ClientSwitch::ModernBlur) => LeafBits::req(REQ_CLIENT_MODERN_BLUR),
            UserLeaf::ClientHas(ClientSwitch::FosnrRules) => LeafBits::req(REQ_CLIENT_FOSNR_RULES),
            UserLeaf::ClientHas(ClientSwitch::FosnrFallbackDrops) => {
                LeafBits::req(REQ_CLIENT_FOSNR_FALLBACK)
            }
            UserLeaf::ClientHas(ClientSwitch::GoreBlurIgnoresSettings) => {
                LeafBits::req(REQ_CLIENT_GORE_IGNORES_SETTINGS)
            }
            UserLeaf::ClientHas(ClientSwitch::StaleTweetLimits) => {
                LeafBits::req(REQ_CLIENT_STALE_LIMITS)
            }
            UserLeaf::ClientHas(ClientSwitch::CommunityViewerRemovedLimits) => {
                LeafBits::req(REQ_CLIENT_COMMUNITY_REMOVED_LIMITS)
            }
            UserLeaf::RuleSwitchEnabled(RuleSwitch::RegulatedGoodsGambling) => {
                LeafBits::req(REQ_SWITCH_GAMBLING)
            }
            #[cfg(test)]
            UserLeaf::RuleSwitchEnabled(RuleSwitch::TestOn) => LeafBits::NONE,
            UserLeaf::ViewerOptInSafeSearch => LeafBits::req(REQ_VIEWER_OPT_IN_SAFE_SEARCH),
            UserLeaf::ViewerOptInHideBlockedAndMuted => {
                LeafBits::req(REQ_VIEWER_OPT_IN_HIDE_BLOCKED_AND_MUTED)
            }
            UserLeaf::SearchQueryScopedToAuthor => LeafBits::req(REQ_SEARCH_QUERY_SCOPED_TO_AUTHOR),
            UserLeaf::ViewerUnderage => {
                LeafBits::req_with(REQ_VIEWER_UNDERAGE, REQ_VIEWER_UNDERAGE_OR_NO_STATED_AGE)
            }
            UserLeaf::ViewerNoStatedAge => LeafBits::req_with(
                REQ_VIEWER_NO_STATED_AGE,
                REQ_VIEWER_UNDERAGE_OR_NO_STATED_AGE,
            ),
            UserLeaf::ViewerAllowsSensitiveMedia => LeafBits::req(REQ_VIEWER_ALLOWS_SENSITIVE),
            UserLeaf::ViewerAccountOrRequestCountryIn(CountryList::NsfwGating) => {
                LeafBits::req(REQ_COUNTRY_NSFW_GATING)
            }
            UserLeaf::ViewerAccountOrRequestCountryIn(
                CountryList::AgeVerification
                | CountryList::Tombstone
                | CountryList::LocalRegulations,
            ) => LeafBits::NONE,
            UserLeaf::ViewerInHrcj => LeafBits::req(REQ_VIEWER_IN_HRCJ),
            UserLeaf::ViewerRequestAndAccountCountryIs(COUNTRY_DE) => {
                LeafBits::req(REQ_VIEWER_BOTH_COUNTRIES_DE)
            }
            UserLeaf::ViewerRequestAndAccountCountryIs(_) => LeafBits::NONE,
            UserLeaf::ViewerHasVerifiedBadge => LeafBits::req(REQ_VIEWER_HAS_VERIFIED_BADGE),
            UserLeaf::ViewerReadOnly => LeafBits::req(REQ_VIEWER_READ_ONLY),
            UserLeaf::ViewerIsSuspended => LeafBits::req(REQ_VIEWER_IS_SUSPENDED),
            UserLeaf::ViewerIsDeactivated => LeafBits::req(REQ_VIEWER_IS_DEACTIVATED),
            UserLeaf::ViewerHasUqfEnabled => LeafBits::req(REQ_VIEWER_HAS_UQF),
            UserLeaf::ViewerMentionFilterIsFollowing => LeafBits::req(REQ_VIEWER_MENTION_FOLLOWING),
            UserLeaf::ViewerHasBlinkLabel => LeafBits::req(REQ_VIEWER_HAS_BLINK_LABEL),
            UserLeaf::ViewerFiltersNoConfirmedEmail => {
                LeafBits::req(REQ_VIEWER_FILTERS_NO_CONFIRMED_EMAIL)
            }
            UserLeaf::ViewerFiltersNoConfirmedPhone => {
                LeafBits::req(REQ_VIEWER_FILTERS_NO_CONFIRMED_PHONE)
            }
            UserLeaf::ViewerFiltersDefaultProfileImage => {
                LeafBits::req(REQ_VIEWER_FILTERS_DEFAULT_PROFILE_IMAGE)
            }
            UserLeaf::ViewerFiltersNewUsers => LeafBits::req(REQ_VIEWER_FILTERS_NEW_USERS),
            UserLeaf::ViewerFiltersNotFollowedBy => {
                LeafBits::req(REQ_VIEWER_FILTERS_NOT_FOLLOWED_BY)
            }
            UserLeaf::ViewerIsAuthor => LeafBits::cand(CAND_VIEWER_IS_AUTHOR),
            UserLeaf::IsSelfQuote => LeafBits::cand(CAND_IS_SELF_QUOTE),
            UserLeaf::AuthorIsSuspended => LeafBits::cand(CAND_AUTHOR_SUSPENDED),
            UserLeaf::AuthorIsDeactivated => LeafBits::cand(CAND_AUTHOR_DEACTIVATED),
            UserLeaf::AuthorIsErased => LeafBits::cand(CAND_AUTHOR_ERASED),
            UserLeaf::AuthorIsOffboarded => LeafBits::cand(CAND_AUTHOR_OFFBOARDED),
            UserLeaf::AuthorIsProtected => LeafBits::cand(CAND_AUTHOR_PROTECTED),
            UserLeaf::AuthorIsNsfwUser => LeafBits::cand_with(
                CAND_AUTHOR_NSFW_USER,
                CAND_ANY_NSFW_FLAG | CAND_AUTHOR_HAS_ANY_LABEL_OR_NSFW,
            ),
            UserLeaf::AuthorIsNsfwAdmin => LeafBits::cand_with(
                CAND_AUTHOR_NSFW_ADMIN,
                CAND_ANY_NSFW_FLAG | CAND_AUTHOR_HAS_ANY_LABEL_OR_NSFW,
            ),
            UserLeaf::AuthorHasLabel(label) => LeafBits {
                cand_implied: CAND_AUTHOR_HAS_ANY_LABEL | CAND_AUTHOR_HAS_ANY_LABEL_OR_NSFW,
                author_label: Some(label),
                ..LeafBits::NONE
            },
            UserLeaf::AuthorHasDefaultProfileImage => {
                LeafBits::cand(CAND_AUTHOR_DEFAULT_PROFILE_IMAGE)
            }
            UserLeaf::AuthorIsNewAccount => LeafBits::cand(CAND_AUTHOR_IS_NEW_ACCOUNT),
            UserLeaf::AuthorHasConfirmedEmail => LeafBits::cand(CAND_AUTHOR_HAS_CONFIRMED_EMAIL),
            UserLeaf::AuthorHasVerifiedPhone => LeafBits::cand(CAND_AUTHOR_HAS_VERIFIED_PHONE),
            UserLeaf::ViewerFollowsAuthor => LeafBits::cand(CAND_VIEWER_FOLLOWS_AUTHOR),
            UserLeaf::ViewerBlocksAuthor => LeafBits::cand(CAND_VIEWER_BLOCKS_AUTHOR),
            UserLeaf::ViewerMutesAuthor => LeafBits::cand(CAND_VIEWER_MUTES_AUTHOR),
            UserLeaf::ViewerIsBlockedByAuthor => LeafBits::cand(CAND_VIEWER_BLOCKED_BY_AUTHOR),
            UserLeaf::AuthorFollowsViewer => LeafBits::cand(CAND_AUTHOR_FOLLOWS_VIEWER),
            UserLeaf::AuthorBlocksOuterAuthor => LeafBits::cand(CAND_AUTHOR_BLOCKS_OUTER),
            UserLeaf::OuterAuthorFollowsAuthor => LeafBits::cand(CAND_OUTER_FOLLOWS_AUTHOR),
        },
        Predicate::Post(leaf) => match leaf {
            PostLeaf::TweetIsRetweet => LeafBits::cand(CAND_POST_IS_RETWEET),
            PostLeaf::TweetIsReply => LeafBits::cand(CAND_POST_IS_REPLY),
            PostLeaf::TweetHasLabel(label) => LeafBits {
                cand_implied: CAND_POST_HAS_ANY_LABEL | CAND_POST_HAS_NSFW_LABEL_OR_FLAG,
                tweet_label: Some(label),
                ..LeafBits::NONE
            },
            PostLeaf::TweetNsfwUserFlag => LeafBits::cand_with(
                CAND_POST_NSFW_USER,
                CAND_ANY_NSFW_FLAG | CAND_POST_HAS_NSFW_LABEL_OR_FLAG,
            ),
            PostLeaf::TweetNsfwAdminFlag => LeafBits::cand_with(
                CAND_POST_NSFW_ADMIN,
                CAND_ANY_NSFW_FLAG | CAND_POST_HAS_NSFW_LABEL_OR_FLAG,
            ),
            PostLeaf::TweetHasDmcaMedia => LeafBits::cand(CAND_POST_HAS_DMCA_MEDIA),
            PostLeaf::TweetLegalTakedownInRequestCountry
            | PostLeaf::TweetLocalLawsTakedownInRequestCountry => {
                LeafBits::cand_implied(CAND_POST_HAS_TAKEDOWN)
            }
            PostLeaf::TweetMediaGeoRestrictedInRequestCountry => {
                LeafBits::cand_implied(CAND_POST_HAS_GEO_MEDIA)
            }
            PostLeaf::TweetIsNullcast => LeafBits::cand(CAND_POST_IS_NULLCAST),
            PostLeaf::TweetIsCommunityTweet => LeafBits::cand(CAND_POST_IS_COMMUNITY),
            PostLeaf::TweetHasExclusiveContent => LeafBits::cand(CAND_POST_HAS_EXCLUSIVE),
            PostLeaf::TweetIsTrustedFriendsTweet => LeafBits::cand(CAND_POST_IS_TRUSTED_FRIENDS),
            PostLeaf::TweetHasArticle => LeafBits::cand(CAND_POST_HAS_ARTICLE),
            PostLeaf::TweetHasNarrowcastPlace => LeafBits::cand(CAND_POST_HAS_NARROWCAST),
            PostLeaf::TweetHasConversationControl(_)
            | PostLeaf::ViewerIsConversationRootAuthor
            | PostLeaf::ViewerIsInvitedToConversation => {
                LeafBits::cand_implied(CAND_POST_HAS_CONVO_CONTROL)
            }
            PostLeaf::ReactedToPostHasLabel(_) => {
                LeafBits::cand_implied(CAND_POST_HAS_REACTED_TO_LABEL)
            }
            PostLeaf::ReactedToAuthorIsProtected => LeafBits::cand(CAND_POST_REACTED_TO_PROTECTED),
            PostLeaf::TweetHasMedia => LeafBits::cand(CAND_POST_HAS_MEDIA),
            PostLeaf::TweetIsSupersededEdit => LeafBits::cand(CAND_POST_IS_SUPERSEDED_EDIT),
            PostLeaf::ViewerAgeVerified => LeafBits::req(REQ_VIEWER_AGE_VERIFIED),
            PostLeaf::ViewerIsBlockedByConversationRootAuthor => {
                LeafBits::cand(CAND_POST_ROOT_BLOCKS_VIEWER)
            }
            PostLeaf::ViewerHasMatchingMutedKeyword
            | PostLeaf::ViewerHasMatchingMutedKeywordExcludingFollowed => {
                LeafBits::req_implied(REQ_VIEWER_HAS_NOTIF_MUTED_KEYWORDS)
            }
            PostLeaf::ViewerHasMatchingMutedKeywordForHomeTimeline => {
                LeafBits::req_implied(REQ_VIEWER_HAS_HOME_MUTED_KEYWORDS)
            }
            PostLeaf::ViewerHasMatchingReplyMutedKeyword
            | PostLeaf::ViewerHasMatchingReplyMutedKeywordExcludingFollowed => {
                LeafBits::req_implied(REQ_VIEWER_HAS_REPLY_MUTED_KEYWORDS)
            }
            PostLeaf::ViewerHasMatchingRestrictedKeyword => {
                LeafBits::req_implied(REQ_VIEWER_HAS_RESTRICTED_KEYWORDS)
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
            | PostLeaf::ViewerIsInAllowedCountry
            | PostLeaf::ViewerMutesRetweetsFromAuthor
            | PostLeaf::ViewerIsFollowedByConversationRootAuthor
            | PostLeaf::ViewerFollowsConversationRootAuthor
            | PostLeaf::ViewerSuperFollowsConversationRootAuthor
            | PostLeaf::ViewerIsTrustedFriendsListMemberOrOwner
            | PostLeaf::ViewerIsOutsideNarrowcastPlace => LeafBits::NONE,
        },
    };
    if positive {
        GuardAcc {
            req_must_hold: bits.req_exact | bits.req_implied,
            req_must_not_hold: 0,
            cand_must_hold: bits.cand_exact | bits.cand_implied,
            cand_must_not_hold: 0,
            required_tweet_label: bits.tweet_label,
            required_author_label: bits.author_label,
            unsatisfiable: false,
            exact: bits.req_exact != 0
                || bits.cand_exact != 0
                || bits.tweet_label.is_some()
                || bits.author_label.is_some(),
        }
    } else {
        GuardAcc {
            req_must_hold: 0,
            req_must_not_hold: bits.req_exact,
            cand_must_hold: 0,
            cand_must_not_hold: bits.cand_exact,
            required_tweet_label: None,
            required_author_label: None,
            unsatisfiable: false,
            exact: bits.req_exact != 0 || bits.cand_exact != 0,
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
    used_request_mask: u64,
) -> u64 {
    if used_request_mask == 0 {
        return 0;
    }
    let mut bits = 0u64;
    let cap = viewer.facts.client_capability();
    let request_country = viewer.facts.request_country();
    match &viewer.viewer {
        Viewer::LoggedOut => bits |= REQ_VIEWER_LOGGED_OUT,
        Viewer::LoggedIn {
            profile,
            has_age_verified_18_label,
            ..
        } => {
            let underage = profile.is_underage();
            let no_stated_age = profile.has_no_stated_age();
            bits |= flag(underage, REQ_VIEWER_UNDERAGE);
            bits |= flag(no_stated_age, REQ_VIEWER_NO_STATED_AGE);
            bits |= flag(
                underage || no_stated_age,
                REQ_VIEWER_UNDERAGE_OR_NO_STATED_AGE,
            );
            bits |= flag(profile.allows_sensitive_media, REQ_VIEWER_ALLOWS_SENSITIVE);
            bits |= flag(
                *has_age_verified_18_label || profile.has_idv_premium,
                REQ_VIEWER_AGE_VERIFIED,
            );
            bits |= flag(profile.is_read_only, REQ_VIEWER_READ_ONLY);
            bits |= flag(profile.is_suspended, REQ_VIEWER_IS_SUSPENDED);
            bits |= flag(profile.is_deactivated, REQ_VIEWER_IS_DEACTIVATED);
            bits |= flag(profile.has_uqf_enabled, REQ_VIEWER_HAS_UQF);
            bits |= flag(
                profile.mention_filter_is_following,
                REQ_VIEWER_MENTION_FOLLOWING,
            );
            bits |= flag(profile.has_verified_badge, REQ_VIEWER_HAS_VERIFIED_BADGE);
            bits |= flag(profile.has_blink_label, REQ_VIEWER_HAS_BLINK_LABEL);
            let filters = profile.notification_filters;
            bits |= flag(
                filters.no_confirmed_email,
                REQ_VIEWER_FILTERS_NO_CONFIRMED_EMAIL,
            );
            bits |= flag(
                filters.no_confirmed_phone,
                REQ_VIEWER_FILTERS_NO_CONFIRMED_PHONE,
            );
            bits |= flag(
                filters.default_profile_image,
                REQ_VIEWER_FILTERS_DEFAULT_PROFILE_IMAGE,
            );
            bits |= flag(filters.new_users, REQ_VIEWER_FILTERS_NEW_USERS);
            bits |= flag(filters.not_followed_by, REQ_VIEWER_FILTERS_NOT_FOLLOWED_BY);
            bits |= flag(
                !profile.notification_muted_keywords.is_empty(),
                REQ_VIEWER_HAS_NOTIF_MUTED_KEYWORDS,
            );
            bits |= flag(
                !profile.home_timeline_muted_keywords.is_empty(),
                REQ_VIEWER_HAS_HOME_MUTED_KEYWORDS,
            );
            bits |= flag(
                !profile.reply_muted_keywords.is_empty(),
                REQ_VIEWER_HAS_REPLY_MUTED_KEYWORDS,
            );
            bits |= flag(
                !profile.restricted_keywords.is_empty(),
                REQ_VIEWER_HAS_RESTRICTED_KEYWORDS,
            );
            if let Some(code) = profile
                .account_country_code
                .as_deref()
                .filter(|&code| request_country == Some(code))
            {
                bits |= flag(HRCJ_COUNTRIES.contains(&code), REQ_VIEWER_IN_HRCJ);
                bits |= flag(code == COUNTRY_DE, REQ_VIEWER_BOTH_COUNTRIES_DE);
            }
        }
    }
    bits |= flag(cap.has(ClientSwitch::ModernBlur), REQ_CLIENT_MODERN_BLUR);
    bits |= flag(cap.has(ClientSwitch::FosnrRules), REQ_CLIENT_FOSNR_RULES);
    bits |= flag(
        cap.has(ClientSwitch::FosnrFallbackDrops),
        REQ_CLIENT_FOSNR_FALLBACK,
    );
    bits |= flag(
        cap.has(ClientSwitch::GoreBlurIgnoresSettings),
        REQ_CLIENT_GORE_IGNORES_SETTINGS,
    );
    bits |= flag(
        cap.has(ClientSwitch::StaleTweetLimits),
        REQ_CLIENT_STALE_LIMITS,
    );
    bits |= flag(
        cap.has(ClientSwitch::CommunityViewerRemovedLimits),
        REQ_CLIENT_COMMUNITY_REMOVED_LIMITS,
    );
    match cap.verify_blur_support {
        Some(VerifyBlurSupport::Supported) => bits |= REQ_VERIFY_BLUR_SUPPORTED,
        Some(VerifyBlurSupport::Unsupported) => bits |= REQ_VERIFY_BLUR_UNSUPPORTED,
        Some(VerifyBlurSupport::IosNeedsUpdate) => bits |= REQ_VERIFY_BLUR_IOS,
        Some(VerifyBlurSupport::AndroidNeedsUpdate) => bits |= REQ_VERIFY_BLUR_ANDROID,
        None => {}
    }
    bits |= flag(
        countries.request.contains(CountryList::AgeVerification),
        REQ_COUNTRY_AGE_VERIFICATION,
    );
    bits |= flag(
        countries.request.contains(CountryList::Tombstone),
        REQ_COUNTRY_TOMBSTONE,
    );
    bits |= flag(
        countries.request.contains(CountryList::LocalRegulations),
        REQ_COUNTRY_LOCAL_REGS,
    );
    bits |= flag(
        countries
            .account_or_request
            .contains(CountryList::NsfwGating),
        REQ_COUNTRY_NSFW_GATING,
    );
    bits |= flag(request_country == Some(COUNTRY_BR), REQ_COUNTRY_BR);
    bits |= flag(
        viewer
            .facts
            .rule_switches()
            .contains(RuleSwitch::RegulatedGoodsGambling),
        REQ_SWITCH_GAMBLING,
    );
    let search = viewer.facts.search();
    bits |= flag(
        search.preferences.safe_search,
        REQ_VIEWER_OPT_IN_SAFE_SEARCH,
    );
    bits |= flag(
        search.preferences.hide_blocked_and_muted,
        REQ_VIEWER_OPT_IN_HIDE_BLOCKED_AND_MUTED,
    );
    bits |= flag(
        search.query_scope == SearchQueryScope::FromAuthor,
        REQ_SEARCH_QUERY_SCOPED_TO_AUTHOR,
    );
    bits & used_request_mask
}

#[inline]
pub(in crate::rules) fn candidate_facts(
    viewer_id: Option<u64>,
    author: &UserEntity,
    edges: EdgeSet,
    quote: Option<Quote>,
    post: Option<&PostEntity>,
    placement: Placement,
    used_candidate_mask: u64,
) -> u64 {
    if used_candidate_mask == 0 {
        return 0;
    }
    let mut bits = 0u64;
    let af = author.features;
    bits |= flag(viewer_id == Some(author.id), CAND_VIEWER_IS_AUTHOR);
    bits |= flag(
        edges.contains(Hydrator::Follows),
        CAND_VIEWER_FOLLOWS_AUTHOR,
    );
    bits |= flag(edges.contains(Hydrator::Blocks), CAND_VIEWER_BLOCKS_AUTHOR);
    bits |= flag(edges.contains(Hydrator::Mutes), CAND_VIEWER_MUTES_AUTHOR);
    bits |= flag(
        edges.contains(Hydrator::BlockedByAuthor),
        CAND_VIEWER_BLOCKED_BY_AUTHOR,
    );
    bits |= flag(
        edges.contains(Hydrator::AuthorFollowsViewer),
        CAND_AUTHOR_FOLLOWS_VIEWER,
    );
    bits |= flag(af.is_suspended, CAND_AUTHOR_SUSPENDED);
    bits |= flag(af.is_deactivated, CAND_AUTHOR_DEACTIVATED);
    bits |= flag(af.is_erased, CAND_AUTHOR_ERASED);
    bits |= flag(af.is_offboarded, CAND_AUTHOR_OFFBOARDED);
    bits |= flag(af.is_protected, CAND_AUTHOR_PROTECTED);
    bits |= flag(af.is_nsfw_user, CAND_AUTHOR_NSFW_USER);
    bits |= flag(af.is_nsfw_admin, CAND_AUTHOR_NSFW_ADMIN);
    let author_has_label = !author.labels.is_empty();
    bits |= flag(author_has_label, CAND_AUTHOR_HAS_ANY_LABEL);
    bits |= flag(
        author_has_label || af.is_nsfw_user || af.is_nsfw_admin,
        CAND_AUTHOR_HAS_ANY_LABEL_OR_NSFW,
    );
    bits |= flag(
        matches!(placement, Placement::InnerQuoted { .. }),
        CAND_IS_QUOTED_INNER,
    );
    bits |= flag(placement == Placement::RetweetSource, CAND_IS_SOURCE_TWEET);

    if used_candidate_mask & QUOTE_FACT_MASK != 0
        && let Some(quote) = quote
    {
        bits |= flag(quote.link.quoting_author == author.id, CAND_IS_SELF_QUOTE);
        bits |= flag(
            quote.pair_edges.contains(Hydrator::AuthorBlocksOuterAuthor),
            CAND_AUTHOR_BLOCKS_OUTER,
        );
        bits |= flag(
            quote
                .pair_edges
                .contains(Hydrator::OuterAuthorFollowsAuthor),
            CAND_OUTER_FOLLOWS_AUTHOR,
        );
    }

    if used_candidate_mask & ACTOR_PROFILE_FACT_MASK != 0 {
        bits |= flag(
            author.profile.has_default_profile_image,
            CAND_AUTHOR_DEFAULT_PROFILE_IMAGE,
        );
        bits |= flag(author.profile.is_new_account, CAND_AUTHOR_IS_NEW_ACCOUNT);
        bits |= flag(
            !author.lacks_confirmed_email,
            CAND_AUTHOR_HAS_CONFIRMED_EMAIL,
        );
        bits |= flag(!author.lacks_verified_phone, CAND_AUTHOR_HAS_VERIFIED_PHONE);
    }

    if used_candidate_mask & POST_FACT_MASK != 0 {
        let mut any_nsfw = af.is_nsfw_user || af.is_nsfw_admin;
        if let Some(post) = post {
            let tf = &post.tweet_features;
            let post_has_label = !post.safety_labels.is_empty();
            bits |= flag(post_has_label, CAND_POST_HAS_ANY_LABEL);
            bits |= flag(
                tf.has_media() || post.article_has_media,
                CAND_POST_HAS_MEDIA,
            );
            bits |= flag(tf.nsfw.user, CAND_POST_NSFW_USER);
            bits |= flag(tf.nsfw.admin, CAND_POST_NSFW_ADMIN);
            any_nsfw |= tf.nsfw.user || tf.nsfw.admin;
            bits |= flag(
                post_has_label || tf.nsfw.user || tf.nsfw.admin,
                CAND_POST_HAS_NSFW_LABEL_OR_FLAG,
            );
            bits |= flag(post.source_tweet_id.is_some(), CAND_POST_IS_RETWEET);
            bits |= flag(post.is_reply, CAND_POST_IS_REPLY);
            bits |= flag(tf.community_id.is_some(), CAND_POST_IS_COMMUNITY);
            bits |= flag(
                tf.exclusive_conversation_author_id.is_some(),
                CAND_POST_HAS_EXCLUSIVE,
            );
            bits |= flag(
                tf.trusted_friends_list_id.is_some(),
                CAND_POST_IS_TRUSTED_FRIENDS,
            );
            bits |= flag(tf.article_id.is_some(), CAND_POST_HAS_ARTICLE);
            bits |= flag(tf.narrowcast_place_id.is_some(), CAND_POST_HAS_NARROWCAST);
            bits |= flag(
                post.conversation_control.is_some(),
                CAND_POST_HAS_CONVO_CONTROL,
            );
            bits |= flag(
                tf.is_superseded_edit(post.tweet_id),
                CAND_POST_IS_SUPERSEDED_EDIT,
            );
            bits |= flag(!tf.takedown_reasons.is_empty(), CAND_POST_HAS_TAKEDOWN);
            bits |= flag(tf.has_dmca_media(), CAND_POST_HAS_DMCA_MEDIA);
            bits |= flag(
                !tf.media.geo_allow_list.is_empty() || !tf.media.geo_deny_list.is_empty(),
                CAND_POST_HAS_GEO_MEDIA,
            );
            bits |= flag(tf.is_nullcast, CAND_POST_IS_NULLCAST);
            bits |= flag(
                !post.reacted_to_post_safety_labels.is_empty(),
                CAND_POST_HAS_REACTED_TO_LABEL,
            );
            bits |= flag(
                post.reacted_to_author_is_protected,
                CAND_POST_REACTED_TO_PROTECTED,
            );
            bits |= flag(
                post.conversation_root_author_blocks_viewer,
                CAND_POST_ROOT_BLOCKS_VIEWER,
            );
        }
        bits |= flag(any_nsfw, CAND_ANY_NSFW_FLAG);
    }
    bits & used_candidate_mask
}
