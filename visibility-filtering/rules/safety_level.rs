use crate::hydration::{AuthorNotFound, RequestRows};
use crate::models::{Deletion, NotificationKind, Placement, TombstoneReason};
#[cfg(test)]
use crate::rules::levels::RuleRow;
use crate::rules::levels::{self, LevelRules, RuleGroups};
use crate::rules::RuleId;
#[cfg(test)]
use std::iter::once;
use strum::VariantArray;
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::safety_level::SafetyLevel as ThriftLevel;

#[derive(Clone, Copy)]
pub(crate) enum Judged {
    Actor,
    ActorOnRecipientPost(RuleGroups),
    ActorPost(RuleGroups),
}

pub(crate) const fn judged_notification(kind: NotificationKind) -> Judged {
    match kind {
        NotificationKind::Follow
        | NotificationKind::FollowRequestAccepted
        | NotificationKind::ContactJoined
        | NotificationKind::AddedToList
        | NotificationKind::ListSubscription => Judged::Actor,
        NotificationKind::Like | NotificationKind::Repost => {
            Judged::ActorOnRecipientPost(levels::NOTIFICATIONS_WRITER_V2_RETWEET_SOURCE)
        }
        NotificationKind::Mention => Judged::ActorPost(levels::NOTIFICATIONS_WRITER_V2_MENTION),
        NotificationKind::Reply => Judged::ActorPost(levels::NOTIFICATIONS_WRITER_V2_REPLY),
        NotificationKind::MediaTagged => {
            Judged::ActorPost(levels::NOTIFICATIONS_WRITER_V2_MEDIA_TAGGED)
        }
        NotificationKind::Quote => Judged::ActorPost(levels::NOTIFICATIONS_WRITER_V2_QUOTE),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum Rpc {
    FilterTweets,
    EvaluateTweets,
    FilterSearch,
}

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::VariantArray,
)]
#[strum(serialize_all = "snake_case")]
pub enum SafetyLevel {
    FilterAll,
    TimelineHome,
    TimelineHomeRecommendations,
    TimelineHomeHydration,
    TimelineHomePromotedHydration,
    TweetDetail,
    DesTweetDetail,
    ConversationFocalTweet,
    ExploreNsfwRecommendations,
    SearchHydration,
    ConversationReply,
    ImmersiveExpandedRecommendations,
    QuotedTweetRules,
    NotificationsFollow,
    NotificationsWriterV2,
    SearchTop,
    SearchLatest,
    SearchPhoto,
    SearchVideo,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum WireLevel {
    FilterTweets(vf_pb::SafetyLevel),
    EvaluateTweets(i32),
    FilterSearch(i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LevelError {
    Unknown,
    NotServed,
}

pub(crate) enum LevelSpec {
    Posts(PostLevel),
    QuotePass {
        rules: RuleGroups,
    },
    Notifications {
        thrift: ThriftLevel,
        rules: RuleGroups,
    },
}

pub(crate) struct PostLevel {
    proto: Option<vf_pb::SafetyLevel>,
    evaluate_tweets: Option<ThriftLevel>,
    filter_search: Option<ThriftLevel>,
    rules: RuleGroups,
    unspecified_drop_is_exact: bool,
    quote_entries: QuoteEntries,
    deleted_tweet_tombstone: DeletedTweetTombstone,
    tweetypie_visibility_policy: Option<TweetypieVisibilityPolicy>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeletedTweetTombstone {
    None,
    BounceAndQuoted,
    All,
}

impl DeletedTweetTombstone {
    const fn tombstones(self, deletion: Deletion, placement: Placement) -> bool {
        match (self, deletion, placement) {
            (Self::All, _, _)
            | (Self::BounceAndQuoted, Deletion::BounceDeleted, _)
            | (Self::BounceAndQuoted, Deletion::Deleted, Placement::InnerQuoted { .. }) => true,
            (
                Self::BounceAndQuoted,
                Deletion::Deleted,
                Placement::Standalone | Placement::RetweetSource,
            )
            | (Self::None, _, _) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TweetypieVisibilityPolicy {
    UserVisible,
    NoFiltering,
}

#[derive(Clone, Copy)]
pub(crate) enum QuoteEntries {
    NotJudged,
    Judged,
    JudgedWithQuotePass {
        rerenders: &'static [(RuleId, Option<RerenderReason>)],
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RerenderReason {
    AuthorDeactivated,
    AuthorInactive,
    AuthorSuspended,
    AuthorBlocksViewer,
    AuthorProtected,
    Unspecified,
    Tombstone(TombstoneReason),
}

static TIMELINE_HOME_HYDRATION_QUOTE_RERENDERS: [(RuleId, Option<RerenderReason>); 8] = [
    (
        RuleId::DeactivatedAuthor,
        Some(RerenderReason::AuthorDeactivated),
    ),
    (
        RuleId::ErasedAuthor,
        Some(RerenderReason::AuthorDeactivated),
    ),
    (
        RuleId::OffboardedAuthor,
        Some(RerenderReason::AuthorInactive),
    ),
    (
        RuleId::SuspendedAuthor,
        Some(RerenderReason::AuthorSuspended),
    ),
    (
        RuleId::QuotedAuthorBlocksQuotingAuthor,
        Some(RerenderReason::AuthorBlocksViewer),
    ),
    (
        RuleId::ViewerBlocksAuthor,
        Some(RerenderReason::Unspecified),
    ),
    (
        RuleId::QuotedViewerMutesAuthorNotFollowing,
        Some(RerenderReason::Unspecified),
    ),
    (
        RuleId::ProtectedQuotedAuthor,
        Some(RerenderReason::AuthorProtected),
    ),
];

static CONVERSATION_FOCAL_TWEET_QUOTE_RERENDERS: [(RuleId, Option<RerenderReason>); 8] = [
    (
        RuleId::DeactivatedAuthor,
        Some(RerenderReason::Tombstone(
            TombstoneReason::DeactivatedAuthor,
        )),
    ),
    (
        RuleId::ErasedAuthor,
        Some(RerenderReason::Tombstone(
            TombstoneReason::DeactivatedAuthor,
        )),
    ),
    (
        RuleId::OffboardedAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::Unspecified)),
    ),
    (
        RuleId::SuspendedAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::SuspendedAuthor)),
    ),
    (
        RuleId::QuotedAuthorBlocksQuotingAuthor,
        Some(RerenderReason::AuthorBlocksViewer),
    ),
    (RuleId::ViewerBlocksAuthor, None),
    (RuleId::QuotedViewerMutesAuthorNotFollowing, None),
    (
        RuleId::ProtectedQuotedAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::ProtectedAuthor)),
    ),
];

static CONVERSATION_REPLY_QUOTE_RERENDERS: [(RuleId, Option<RerenderReason>); 8] = [
    (
        RuleId::DeactivatedAuthor,
        Some(RerenderReason::Tombstone(
            TombstoneReason::DeactivatedAuthor,
        )),
    ),
    (
        RuleId::ErasedAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::Unspecified)),
    ),
    (
        RuleId::OffboardedAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::Unspecified)),
    ),
    (
        RuleId::SuspendedAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::SuspendedAuthor)),
    ),
    (
        RuleId::QuotedAuthorBlocksQuotingAuthor,
        Some(RerenderReason::Tombstone(
            TombstoneReason::AuthorBlocksViewer,
        )),
    ),
    (
        RuleId::ViewerBlocksAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::Unspecified)),
    ),
    (
        RuleId::QuotedViewerMutesAuthorNotFollowing,
        Some(RerenderReason::Tombstone(TombstoneReason::Unspecified)),
    ),
    (
        RuleId::ProtectedQuotedAuthor,
        Some(RerenderReason::Tombstone(TombstoneReason::ProtectedAuthor)),
    ),
];

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Judging {
    Level,
    PostKind(NotificationKind),
    RetweetSource,
}

impl SafetyLevel {
    pub(crate) const fn spec(self) -> LevelSpec {
        match self {
            SafetyLevel::FilterAll => LevelSpec::Posts(PostLevel {
                proto: Some(vf_pb::SafetyLevel::FilterAll),
                evaluate_tweets: Some(ThriftLevel::FILTER_ALL),
                filter_search: None,
                rules: levels::FILTER_ALL,
                unspecified_drop_is_exact: true,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
            SafetyLevel::TimelineHome => LevelSpec::Posts(PostLevel {
                proto: Some(vf_pb::SafetyLevel::TimelineHome),
                evaluate_tweets: Some(ThriftLevel::TIMELINE_HOME),
                filter_search: None,
                rules: levels::TIMELINE_HOME,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
            SafetyLevel::TimelineHomeRecommendations => LevelSpec::Posts(PostLevel {
                proto: Some(vf_pb::SafetyLevel::TimelineHomeRecommendations),
                evaluate_tweets: Some(ThriftLevel::TIMELINE_HOME_RECOMMENDATIONS),
                filter_search: None,
                rules: levels::TIMELINE_HOME_RECOMMENDATIONS,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
            SafetyLevel::TimelineHomeHydration => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::TIMELINE_HOME_HYDRATION),
                filter_search: None,
                rules: levels::TIMELINE_HOME_HYDRATION,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::JudgedWithQuotePass {
                    rerenders: &TIMELINE_HOME_HYDRATION_QUOTE_RERENDERS,
                },
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::UserVisible),
            }),
            SafetyLevel::TimelineHomePromotedHydration => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::TIMELINE_HOME_PROMOTED_HYDRATION),
                filter_search: None,
                rules: levels::TIMELINE_HOME_PROMOTED_HYDRATION,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::Judged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::NoFiltering),
            }),
            SafetyLevel::TweetDetail => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::TWEET_DETAIL),
                filter_search: None,
                rules: levels::TWEET_DETAIL,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::JudgedWithQuotePass {
                    rerenders: &TIMELINE_HOME_HYDRATION_QUOTE_RERENDERS,
                },
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::UserVisible),
            }),
            SafetyLevel::DesTweetDetail => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::DES_TWEET_DETAIL),
                filter_search: None,
                rules: levels::DES_TWEET_DETAIL,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::JudgedWithQuotePass {
                    rerenders: &TIMELINE_HOME_HYDRATION_QUOTE_RERENDERS,
                },
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::UserVisible),
            }),
            SafetyLevel::ConversationFocalTweet => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::CONVERSATION_FOCAL_TWEET),
                filter_search: None,
                rules: levels::CONVERSATION_FOCAL_TWEET,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::JudgedWithQuotePass {
                    rerenders: &CONVERSATION_FOCAL_TWEET_QUOTE_RERENDERS,
                },
                deleted_tweet_tombstone: DeletedTweetTombstone::BounceAndQuoted,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::UserVisible),
            }),
            SafetyLevel::ExploreNsfwRecommendations => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::EXPLORE_NSFW_RECOMMENDATIONS),
                filter_search: None,
                rules: levels::EXPLORE_NSFW_RECOMMENDATIONS,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::JudgedWithQuotePass {
                    rerenders: &TIMELINE_HOME_HYDRATION_QUOTE_RERENDERS,
                },
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::UserVisible),
            }),
            SafetyLevel::SearchHydration => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::SEARCH_HYDRATION),
                filter_search: None,
                rules: levels::SEARCH_HYDRATION,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::JudgedWithQuotePass {
                    rerenders: &TIMELINE_HOME_HYDRATION_QUOTE_RERENDERS,
                },
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::UserVisible),
            }),
            SafetyLevel::ConversationReply => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: Some(ThriftLevel::CONVERSATION_REPLY),
                filter_search: None,
                rules: levels::CONVERSATION_REPLY,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::JudgedWithQuotePass {
                    rerenders: &CONVERSATION_REPLY_QUOTE_RERENDERS,
                },
                deleted_tweet_tombstone: DeletedTweetTombstone::All,
                tweetypie_visibility_policy: Some(TweetypieVisibilityPolicy::UserVisible),
            }),
            SafetyLevel::ImmersiveExpandedRecommendations => LevelSpec::Posts(PostLevel {
                proto: Some(vf_pb::SafetyLevel::ImmersiveExpandedRecommendations),
                evaluate_tweets: None,
                filter_search: None,
                rules: levels::IMMERSIVE_EXPANDED_RECOMMENDATIONS,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
            SafetyLevel::QuotedTweetRules => LevelSpec::QuotePass {
                rules: levels::QUOTED_TWEET_RULES,
            },
            SafetyLevel::NotificationsFollow => LevelSpec::Notifications {
                thrift: ThriftLevel::NOTIFICATIONS_FOLLOW,
                rules: levels::NOTIFICATIONS_FOLLOW,
            },
            SafetyLevel::NotificationsWriterV2 => LevelSpec::Notifications {
                thrift: ThriftLevel::NOTIFICATIONS_WRITER_V2,
                rules: levels::NOTIFICATIONS_WRITER_V2,
            },
            SafetyLevel::SearchTop => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: None,
                filter_search: Some(ThriftLevel::SEARCH_TOP),
                rules: levels::SEARCH_TOP,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
            SafetyLevel::SearchLatest => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: None,
                filter_search: Some(ThriftLevel::SEARCH_LATEST),
                rules: levels::SEARCH_LATEST,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
            SafetyLevel::SearchPhoto => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: None,
                filter_search: Some(ThriftLevel::SEARCH_PHOTO),
                rules: levels::SEARCH_PHOTO,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
            SafetyLevel::SearchVideo => LevelSpec::Posts(PostLevel {
                proto: None,
                evaluate_tweets: None,
                filter_search: Some(ThriftLevel::SEARCH_VIDEO),
                rules: levels::SEARCH_VIDEO,
                unspecified_drop_is_exact: false,
                quote_entries: QuoteEntries::NotJudged,
                deleted_tweet_tombstone: DeletedTweetTombstone::None,
                tweetypie_visibility_policy: None,
            }),
        }
    }

    pub(crate) fn parse(wire: WireLevel) -> Result<Self, LevelError> {
        match wire {
            WireLevel::FilterTweets(proto) => Self::served_where(|spec| match spec {
                LevelSpec::Posts(post) => post.proto == Some(proto),
                LevelSpec::QuotePass { .. } | LevelSpec::Notifications { .. } => false,
            }),
            WireLevel::EvaluateTweets(number) => {
                let number = known_thrift(number)?;
                Self::served_where(|spec| match spec {
                    LevelSpec::Posts(post) => post.evaluate_tweets == Some(number),
                    LevelSpec::QuotePass { .. } | LevelSpec::Notifications { .. } => false,
                })
            }
            WireLevel::FilterSearch(number) => {
                let number = known_thrift(number)?;
                Self::served_where(|spec| match spec {
                    LevelSpec::Posts(post) => post.filter_search == Some(number),
                    LevelSpec::QuotePass { .. } | LevelSpec::Notifications { .. } => false,
                })
            }
        }
    }

    pub(crate) fn notification_level(number: i32) -> Result<Self, LevelError> {
        let number = known_thrift(number)?;
        Self::served_where(|spec| match spec {
            LevelSpec::Notifications { thrift, .. } => *thrift == number,
            LevelSpec::Posts(_) | LevelSpec::QuotePass { .. } => false,
        })
    }

    pub(crate) fn judges(self, kind: NotificationKind) -> bool {
        matches!(self.spec(), LevelSpec::Notifications { thrift, .. } if thrift == kind.level())
    }

    pub(super) fn post_kinds(self) -> impl Iterator<Item = (NotificationKind, RuleGroups)> {
        NotificationKind::VARIANTS
            .iter()
            .copied()
            .filter(move |&kind| self.judges(kind))
            .filter_map(|kind| match judged_notification(kind) {
                Judged::ActorPost(rules) => Some((kind, rules)),
                Judged::Actor | Judged::ActorOnRecipientPost(_) => None,
            })
    }

    pub(super) fn retweet_source_rules(self) -> Option<RuleGroups> {
        NotificationKind::VARIANTS
            .iter()
            .filter(|&&kind| self.judges(kind))
            .find_map(|&kind| match judged_notification(kind) {
                Judged::ActorOnRecipientPost(rules) => Some(rules),
                Judged::Actor | Judged::ActorPost(_) => None,
            })
    }

    #[cfg(test)]
    pub(super) fn judged_lists(self) -> impl Iterator<Item = (Judging, Vec<RuleRow>)> {
        once((Judging::Level, self.spec().rules().rows()))
            .chain(
                self.post_kinds()
                    .map(|(kind, rules)| (Judging::PostKind(kind), levels::flatten(rules))),
            )
            .chain(
                self.retweet_source_rules()
                    .map(|rules| (Judging::RetweetSource, levels::flatten(rules))),
            )
    }

    #[cfg(test)]
    pub(crate) fn wired_rule_ids(self) -> Vec<RuleId> {
        self.judged_lists()
            .flat_map(|(_, rows)| rows.into_iter().map(|row| row.rule.id))
            .collect()
    }

    fn served_where(serves: impl Fn(&LevelSpec) -> bool) -> Result<Self, LevelError> {
        Self::VARIANTS
            .iter()
            .copied()
            .find(|variant| serves(&variant.spec()))
            .ok_or(LevelError::NotServed)
    }

    pub(crate) fn is_carried_by(self, rpc: Rpc) -> bool {
        match (rpc, self.spec()) {
            (Rpc::FilterTweets, LevelSpec::Posts(post)) => post.proto.is_some(),
            (Rpc::EvaluateTweets, LevelSpec::Posts(post)) => post.evaluate_tweets.is_some(),
            (Rpc::FilterSearch, LevelSpec::Posts(post)) => post.filter_search.is_some(),
            (_, LevelSpec::QuotePass { .. } | LevelSpec::Notifications { .. }) => false,
        }
    }
}

impl LevelSpec {
    pub(super) const fn rules(&self) -> LevelRules {
        match self {
            Self::Posts(post) => LevelRules::Post(post.rules),
            Self::QuotePass { rules } | Self::Notifications { rules, .. } => {
                LevelRules::UserOnly(rules)
            }
        }
    }

    pub(crate) const fn rows(&self) -> RequestRows {
        match self {
            Self::Posts(_) | Self::QuotePass { .. } => RequestRows::Posts,
            Self::Notifications { .. } => RequestRows::Users,
        }
    }

    pub(crate) const fn author_not_found(&self) -> AuthorNotFound {
        match self {
            Self::Posts(_) | Self::Notifications { .. } => AuthorNotFound::Unresolves,
            Self::QuotePass { .. } => AuthorNotFound::ReadsErased,
        }
    }

    pub(crate) const fn unspecified_drop_is_exact(&self) -> bool {
        match self {
            Self::Posts(post) => post.unspecified_drop_is_exact,
            Self::QuotePass { .. } | Self::Notifications { .. } => false,
        }
    }

    pub(crate) const fn quote_entries(&self) -> QuoteEntries {
        match self {
            Self::Posts(post) => post.quote_entries,
            Self::QuotePass { .. } | Self::Notifications { .. } => QuoteEntries::NotJudged,
        }
    }

    pub(crate) const fn filter_tweets_proto(&self) -> Option<vf_pb::SafetyLevel> {
        match self {
            Self::Posts(post) => post.proto,
            Self::QuotePass { .. } | Self::Notifications { .. } => None,
        }
    }

    pub(crate) const fn evaluate_tweets_thrift(&self) -> Option<ThriftLevel> {
        match self {
            Self::Posts(post) => post.evaluate_tweets,
            Self::QuotePass { .. } | Self::Notifications { .. } => None,
        }
    }

    pub(crate) const fn filter_search_thrift(&self) -> Option<ThriftLevel> {
        match self {
            Self::Posts(post) => post.filter_search,
            Self::QuotePass { .. } | Self::Notifications { .. } => None,
        }
    }

    pub(crate) const fn tombstones_deleted_tweet(
        &self,
        deletion: Deletion,
        placement: Placement,
    ) -> bool {
        let policy = match self {
            Self::Posts(post) => post.deleted_tweet_tombstone,
            Self::QuotePass { .. } | Self::Notifications { .. } => DeletedTweetTombstone::None,
        };
        policy.tombstones(deletion, placement)
    }

    pub(crate) const fn tweetypie_visibility_policy(&self) -> Option<TweetypieVisibilityPolicy> {
        match self {
            Self::Posts(post) => post.tweetypie_visibility_policy,
            Self::QuotePass { .. } | Self::Notifications { .. } => None,
        }
    }
}

fn known_thrift(number: i32) -> Result<ThriftLevel, LevelError> {
    let thrift = ThriftLevel(number);
    if ThriftLevel::ENUM_VALUES.contains(&thrift) {
        Ok(thrift)
    } else {
        Err(LevelError::Unknown)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_filter_tweets_proto_level_round_trips_through_spec() {
        let protos: Vec<_> = (0..=255)
            .filter_map(|number| vf_pb::SafetyLevel::try_from(number).ok())
            .collect();
        assert!(!protos.is_empty());
        for proto in protos {
            let level = SafetyLevel::parse(WireLevel::FilterTweets(proto))
                .unwrap_or_else(|err| panic!("{proto:?} not served: {err:?}"));
            assert_eq!(level.spec().filter_tweets_proto(), Some(proto));
        }
        for &level in SafetyLevel::VARIANTS {
            if let Some(proto) = level.spec().filter_tweets_proto() {
                assert_eq!(
                    SafetyLevel::parse(WireLevel::FilterTweets(proto)),
                    Ok(level)
                );
            }
        }
    }

    #[test]
    fn every_thrift_ingress_round_trips_through_spec_and_rejects_unknown_numbers() {
        for &level in SafetyLevel::VARIANTS {
            let spec = level.spec();
            if let Some(thrift) = spec.evaluate_tweets_thrift() {
                assert!(ThriftLevel::ENUM_VALUES.contains(&thrift), "{level:?}");
                assert_eq!(
                    SafetyLevel::parse(WireLevel::EvaluateTweets(thrift.0)),
                    Ok(level),
                    "{level:?}"
                );
            }
            if let Some(thrift) = spec.filter_search_thrift() {
                assert!(ThriftLevel::ENUM_VALUES.contains(&thrift), "{level:?}");
                assert_eq!(
                    SafetyLevel::parse(WireLevel::FilterSearch(thrift.0)),
                    Ok(level),
                    "{level:?}"
                );
            }
            if let LevelSpec::Notifications { thrift, .. } = spec {
                assert!(ThriftLevel::ENUM_VALUES.contains(&thrift), "{level:?}");
                assert_eq!(
                    SafetyLevel::notification_level(thrift.0),
                    Ok(level),
                    "{level:?}"
                );
            }
            assert!(
                !(spec.evaluate_tweets_thrift().is_some() && spec.filter_search_thrift().is_some()),
                "{level:?} cannot carry both EvaluateTweets and FilterSearch"
            );
            assert!(
                spec.tweetypie_visibility_policy().is_none()
                    || spec.evaluate_tweets_thrift().is_some(),
                "{level:?} sets tweetypie_visibility_policy without an EvaluateTweets Thrift ID"
            );
        }

        let unknown = 99_999;
        assert_eq!(
            SafetyLevel::parse(WireLevel::EvaluateTweets(unknown)),
            Err(LevelError::Unknown)
        );
        assert_eq!(
            SafetyLevel::parse(WireLevel::FilterSearch(unknown)),
            Err(LevelError::Unknown)
        );
        assert_eq!(
            SafetyLevel::notification_level(unknown),
            Err(LevelError::Unknown)
        );
    }

    fn wire_ids(spec: &LevelSpec) -> (Option<vf_pb::SafetyLevel>, Option<i32>) {
        match spec {
            LevelSpec::Posts(post) => (
                post.proto,
                post.evaluate_tweets
                    .or(post.filter_search)
                    .map(|thrift| thrift.0),
            ),
            LevelSpec::QuotePass { .. } => (None, None),
            LevelSpec::Notifications { thrift, .. } => (None, Some(thrift.0)),
        }
    }

    #[test]
    fn each_level_has_rules_an_ingress_and_wire_ids_of_its_own() {
        for &level in SafetyLevel::VARIANTS {
            let spec = level.spec();
            let rows = spec.rules().rows();
            assert!(!rows.is_empty(), "{level:?} wires no rule");
            let (proto, thrift) = wire_ids(&spec);
            if let LevelSpec::Posts(_) = spec {
                assert!(
                    proto.is_some() || thrift.is_some(),
                    "{level:?} has no ingress"
                );
            }
            for &other in SafetyLevel::VARIANTS
                .iter()
                .filter(|&&other| other != level)
            {
                let (other_proto, other_thrift) = wire_ids(&other.spec());
                assert!(
                    proto.is_none() || proto != other_proto,
                    "{level:?} and {other:?} share a proto level"
                );
                assert!(
                    thrift.is_none() || thrift != other_thrift,
                    "{level:?} and {other:?} share a Thrift level"
                );
            }
        }
    }

    #[test]
    fn each_level_that_judges_quote_entries_rerenders_every_quoted_tweet_rule() {
        let mut rules: Vec<&str> = crate::rules::RuleEngine::for_tests()
            .wired_rule_names(SafetyLevel::QuotedTweetRules)
            .into_iter()
            .map(|name| RuleId::of_rule_name(name).unwrap().into())
            .collect();
        rules.sort_unstable();
        for &level in SafetyLevel::VARIANTS {
            let QuoteEntries::JudgedWithQuotePass { rerenders } = level.spec().quote_entries()
            else {
                continue;
            };
            let mut rows: Vec<&str> = rerenders.iter().map(|&(rule, _)| rule.into()).collect();
            rows.sort_unstable();
            assert_eq!(rows, rules, "{level:?}");
        }
    }

    #[test]
    fn each_kind_names_a_served_level() {
        for &kind in NotificationKind::VARIANTS {
            let judging = SafetyLevel::VARIANTS
                .iter()
                .filter(|level| level.judges(kind));
            assert_eq!(judging.count(), 1, "{kind:?}");
        }
    }
}
