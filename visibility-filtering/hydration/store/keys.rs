use super::conversation_root::ConversationRootAuthor;
use super::{RequestRow, Store};
use crate::hydration::hydrator::UserPair;
use crate::hydration::inventory::Answer;
use crate::hydration::relation::Related;
use crate::hydration::sources::source;
use crate::hydration::{Cause, Hydrator, RequestRows};
use crate::models::{AuthorId, ClientSwitch, RetweetMerge, TweetFeatures, TweetId};
use std::num::NonZeroU64;
use xai_core_entities::entities::{ConversationControl, ConversationControlArm};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PairKey {
    Asked(UserPair),
    Unasked,
    InputFailed,
}

fn arm_starts_conversation_root_select(arm: ConversationControlArm) -> bool {
    matches!(
        arm,
        ConversationControlArm::Community
            | ConversationControlArm::MyNetwork
            | ConversationControlArm::Subscribers
            | ConversationControlArm::Followers
    )
}

fn lists_countries(control: &ConversationControl) -> bool {
    control.arm == ConversationControlArm::Co && !control.allowed_country_codes.is_empty()
}

impl Store {
    fn tweet_features(&self, row: &RequestRow) -> Option<&TweetFeatures> {
        self.request_fetcher::<source::TesTweetForVisibility>()
            .get(row.tweet_id?.0)
    }

    fn missing_quote_inner(&self, row: &RequestRow) -> Option<TweetId> {
        let tweet_id = row.tweet_id?;
        (self.existence_miss(Hydrator::PureCore, tweet_id.0) == Some(Cause::NotFound))
            .then_some(tweet_id)
    }

    pub(super) fn conversation_root_to_fetch(&self, row: &RequestRow) -> Option<TweetId> {
        match self.conversation_root_author(row)? {
            ConversationRootAuthor::RootPost(root) => Some(root),
            ConversationRootAuthor::PureCore(_)
            | ConversationRootAuthor::ConversationControl(_)
            | ConversationRootAuthor::RootPureCoreFailed
            | ConversationRootAuthor::Unresolved => None,
        }
    }

    fn author_or_user_key(&self, node: Hydrator, row: &RequestRow) -> Option<u64> {
        match self.request_rows {
            RequestRows::Users => row.tweet_id.is_none().then_some(row.author?.get()),
            RequestRows::Posts | RequestRows::ActorPosts => {
                let tweet_id = row.tweet_id?;
                if self.spec(node).quote_only_viewer_edge && !self.quotes.is_inner(tweet_id) {
                    return None;
                }
                row.author.map(AuthorId::get)
            }
        }
    }

    pub(super) fn row_key(&self, node: Hydrator, row: &RequestRow) -> Option<u64> {
        use Hydrator as H;
        match node {
            H::PureCore | H::Tweet | H::ConversationControl | H::TweetSafetyLabels => {
                row.tweet_id.map(|id| id.0)
            }
            H::ViewerProfile | H::ViewerLabels | H::ViewerNotificationFilters => {
                self.facts.viewer_id()
            }
            H::AuthorSafety
            | H::AuthorLabels
            | H::AuthorProfile
            | H::Follows
            | H::Blocks
            | H::Mutes
            | H::BlockedByAuthor
            | H::AuthorFollowsViewer => self.author_or_user_key(node, row),
            H::AuthorConfirmedEmail => self
                .author_or_user_key(node, row)
                .filter(|_| self.viewer_filters(|f| f.no_confirmed_email)),
            H::AuthorVerifiedPhone => self
                .author_or_user_key(node, row)
                .filter(|_| self.viewer_filters(|f| f.no_confirmed_phone)),
            H::MuteRetweets => self
                .source_tweet_id(row.tweet_id?)
                .and(row.author)
                .map(AuthorId::get),
            H::BlockedByReplyRoot => match self.conversation_root_author(row)? {
                ConversationRootAuthor::PureCore(author) => Some(author.get()),
                ConversationRootAuthor::ConversationControl(_)
                | ConversationRootAuthor::RootPost(_)
                | ConversationRootAuthor::RootPureCoreFailed
                | ConversationRootAuthor::Unresolved => None,
            },
            H::SuperFollowsExclusive => self.tweet_features(row)?.exclusive_conversation_author_id,
            H::ArticleLifecycle => self.tweet_features(row)?.article_id.map(NonZeroU64::get),
            H::ArticleMedia => {
                let tweet = self.tweet_features(row)?;
                tweet
                    .article_id
                    .filter(|_| !tweet.has_media())
                    .map(NonZeroU64::get)
            }
            H::RootFollowsViewer => self
                .control(row)
                .filter(|c| {
                    matches!(
                        c.arm,
                        ConversationControlArm::Community | ConversationControlArm::MyNetwork
                    )
                })
                .map(|c| c.conversation_tweet_author_id),
            H::SuperFollowsRoot => self
                .control(row)
                .filter(|c| c.arm == ConversationControlArm::Subscribers)
                .map(|c| c.conversation_tweet_author_id),
            H::ViewerFollowsRoot => self
                .control(row)
                .filter(|c| c.arm == ConversationControlArm::Followers)
                .map(|c| c.conversation_tweet_author_id),
            H::BlockedByConversationRoot => {
                let control = self.control(row)?;
                if arm_starts_conversation_root_select(control.arm) {
                    return Some(control.conversation_tweet_author_id);
                }
                match self.conversation_root_author(row)? {
                    ConversationRootAuthor::ConversationControl(author) => Some(author.get()),
                    ConversationRootAuthor::PureCore(_)
                    | ConversationRootAuthor::RootPost(_)
                    | ConversationRootAuthor::RootPureCoreFailed
                    | ConversationRootAuthor::Unresolved => None,
                }
            }
            H::ViewerCountry => self
                .facts
                .viewer_id()
                .filter(|_| self.control(row).is_some_and(lists_countries)),
            H::RootFollowsViewerSecondDegree => self
                .control(row)
                .and_then(|control| self.root_not_following_viewer(control)),
            H::CommunityModeration => self.community_post(row).map(|post| post.tweet_id),
            H::CommunityModerator => self
                .community_post(row)
                .filter(|post| {
                    self.request_fetcher::<source::CommunityModeration>()
                        .get(post.tweet_id)
                        .is_some_and(|moderation| moderation.is_moderated())
                })
                .map(|post| post.community_id),
            H::CommunityViewerRemoved => self
                .tweet_features(row)?
                .community_id
                .filter(|_| {
                    self.facts
                        .client_capability()
                        .has(ClientSwitch::CommunityViewerRemovedLimits)
                })
                .map(NonZeroU64::get),
            H::TrustedFriends => self.tweet_features(row)?.trusted_friends_list_id,
            H::OutsideNarrowcastPlace => self.tweet_features(row)?.narrowcast_place_id,
            H::QuotedTweet => self
                .quotes
                .outers_of(self.missing_quote_inner(row)?)
                .find_map(|outer| self.quote_carrier_for_lookup(outer))
                .map(|carrier| carrier.0),
            H::TweetState => {
                let tweet_id = row.tweet_id?;
                let missing = self.retweet_merge == RetweetMerge::Merged
                    && self.requested_tweet_ids.contains(&tweet_id)
                    && self.existence_miss(Hydrator::Tweet, tweet_id.0) == Some(Cause::NotFound);
                missing.then_some(tweet_id.0)
            }
            H::ConversationRootPost
            | H::BlockedByConversationRootPost
            | H::ReactedToPostSafetyLabels
            | H::ReactedToAuthorSafety
            | H::AuthorBlocksOuterAuthor
            | H::OuterAuthorFollowsAuthor => None,
        }
    }

    pub(super) fn quote_pair_key(
        &self,
        node: Hydrator,
        parent: &RequestRow,
        outer: TweetId,
    ) -> PairKey {
        if node == Hydrator::AuthorBlocksOuterAuthor {
            self.quote_pair(parent, outer, |quoted, quoting| {
                PairKey::Asked(UserPair {
                    source: quoted.get(),
                    destination: quoting.get(),
                })
            })
        } else if node == Hydrator::OuterAuthorFollowsAuthor {
            self.quote_pair(parent, outer, |quoted, quoting| {
                let authors = self.request_fetcher::<source::GizmoduckAuthor>();
                if authors.answer(quoted.get()) == Answer::NotFound {
                    return PairKey::Unasked;
                }
                match authors
                    .get(quoted.get())
                    .filter(|_| !authors.is_incomplete(quoted.get()))
                {
                    None => PairKey::InputFailed,
                    Some(author) if author.features.is_protected => PairKey::Asked(UserPair {
                        source: quoting.get(),
                        destination: quoted.get(),
                    }),
                    Some(_) => PairKey::Unasked,
                }
            })
        } else {
            PairKey::Unasked
        }
    }

    pub(super) fn related_key(&self, node: Hydrator, related: Related) -> Option<u64> {
        if matches!(
            node,
            Hydrator::ConversationRootPost | Hydrator::ReactedToPostSafetyLabels
        ) {
            Some(related.tweet_id.0)
        } else if node == Hydrator::ReactedToAuthorSafety {
            related.author.map(AuthorId::get)
        } else if node == Hydrator::BlockedByConversationRootPost {
            self.fetcher_of::<source::TesPureCoreData>(self.owner(Hydrator::ConversationRootPost))
                .get(related.tweet_id.0)
                .map(|core| core.author_id.get())
        } else {
            None
        }
    }

    pub(super) fn node_keys(&self, node: Hydrator, each: impl FnMut(u64)) {
        if matches!(
            node,
            Hydrator::ViewerProfile | Hydrator::ViewerLabels | Hydrator::ViewerNotificationFilters
        ) {
            self.facts.viewer_id().into_iter().for_each(each);
        } else if node == Hydrator::QuotedTweet {
            self.rows
                .iter()
                .filter_map(|row| self.missing_quote_inner(row))
                .flat_map(|inner| self.quotes.outers_of(inner))
                .filter_map(|outer| self.quote_carrier_for_lookup(outer))
                .map(|carrier| carrier.0)
                .for_each(each);
        } else if node.is_quote_pair_edge() {
        } else if let Some(relation) = node.relation() {
            self.related_posts(relation)
                .filter_map(|related| self.related_key(node, related))
                .for_each(each);
        } else {
            self.rows
                .iter()
                .filter_map(|row| self.row_key(node, row))
                .for_each(each);
        }
    }
}
