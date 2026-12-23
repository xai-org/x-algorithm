use crate::clients::socialgraph_client::{EdgeDirection, Graph};
use crate::hydration::fetcher::{FetcherId, Owner};
use crate::hydration::inventory::{Stake, Tier};
use crate::hydration::relation::Relation;
use crate::hydration::sources::Source;
use strum::VariantArray;
use xai_core_entities::gizmoduck_client::QueryFields;

const ACTORS: &str = "actor_profile";
const VIEWER_EDGES: &str = "viewer_author_edges";

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
#[strum(serialize_all = "snake_case")]
#[repr(u8)]
pub enum Hydrator {
    PureCore,
    Tweet,
    ConversationControl,
    TweetSafetyLabels,
    ViewerAccount,
    ViewerExtendedProfile,
    ViewerSafety,
    ViewerLabels,
    AuthorSafety,
    AuthorLabels,
    Blocks,
    Mutes,
    Follows,
    MuteRetweets,
    BlockedByAuthor,
    BlockedByReplyRoot,
    SuperFollowsExclusive,
    RootFollowsViewer,
    RootFollowsViewerSecondDegree,
    SuperFollowsRoot,
    ViewerFollowsRoot,
    BlockedByConversationRoot,
    ConversationRootPost,
    BlockedByConversationRootPost,
    ViewerCountry,
    CommunityModeration,
    CommunityModerator,
    CommunityViewerRemoved,
    ArticleLifecycle,
    ArticleMedia,
    TrustedFriends,
    OutsideNarrowcastPlace,
    QuotedTweet,
    AuthorBlocksOuterAuthor,
    OuterAuthorFollowsAuthor,
    ReactedToPostSafetyLabels,
    ReactedToAuthorSafety,
    ViewerNotificationFilters,
    ViewerMutedKeywords,
    AuthorProfile,
    AuthorFollowsViewer,
    AuthorConfirmedEmail,
    AuthorVerifiedPhone,
    TweetState,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RequestRows {
    #[default]
    Posts,
    Users,
    ActorPosts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hydration) enum Names {
    Post,
    Author,
    Viewer,
    Related,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Hydrators(u64);

impl Hydrators {
    pub const fn empty() -> Self {
        Self(0)
    }

    #[cfg(test)]
    pub fn all() -> Self {
        Self(u64::MAX >> (u64::BITS as usize - <Hydrator as strum::VariantArray>::VARIANTS.len()))
    }

    pub const fn of(hydrator: Hydrator) -> Self {
        Self(1 << hydrator as u8)
    }

    pub const fn with(self, hydrator: Hydrator) -> Self {
        self.union(Self::of(hydrator))
    }

    #[cfg(test)]
    pub const fn without(self, hydrator: Hydrator) -> Self {
        Self(self.0 & !Self::of(hydrator).0)
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, hydrator: Hydrator) -> bool {
        self.0 & Self::of(hydrator).0 != 0
    }

    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    Column(Source),
    Fields(Source, &'static [QueryFields]),
    Edge(Edge),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, VariantArray)]
#[repr(u8)]
pub(crate) enum Edge {
    Follows,
    Blocks,
    Mutes,
    MuteRetweets,
    BlockedBy,
    SuperFollows,
    FollowedBy,
    SecondDegree,
    TrustedFriends,
    OutsidePlace,
}

impl Edge {
    pub(super) const fn flock(self) -> Option<(Graph, EdgeDirection)> {
        use EdgeDirection::{Forward, Reverse};
        match self {
            Edge::Follows => Some((Graph::Follows, Forward)),
            Edge::Blocks => Some((Graph::Blocks, Forward)),
            Edge::Mutes => Some((Graph::Mutes, Forward)),
            Edge::MuteRetweets => Some((Graph::MuteRetweets, Forward)),
            Edge::BlockedBy => Some((Graph::Blocks, Reverse)),
            Edge::SuperFollows => Some((Graph::SuperFollows, Forward)),
            Edge::FollowedBy => Some((Graph::Follows, Reverse)),
            Edge::SecondDegree | Edge::TrustedFriends | Edge::OutsidePlace => None,
        }
    }

    const fn source(self) -> Source {
        match self {
            Edge::SecondDegree => Source::Wingman,
            Edge::TrustedFriends => Source::TrustedFriends,
            Edge::OutsidePlace => Source::UserLocation,
            Edge::Follows
            | Edge::Blocks
            | Edge::Mutes
            | Edge::MuteRetweets
            | Edge::BlockedBy
            | Edge::SuperFollows
            | Edge::FollowedBy => Source::Flock,
        }
    }

        pub(super) const fn answered_from_the_viewer_by(source: Source) -> Option<Edge> {
        let mut rest = Edge::VARIANTS;
        while let [edge, tail @ ..] = rest {
            if edge.flock().is_none() && edge.source() as u8 == source as u8 {
                return Some(*edge);
            }
            rest = tail;
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct UserPair {
    pub(crate) source: u64,
    pub(crate) destination: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct EdgeKey {
    pub(super) edge: Edge,
    pub(super) pair: UserPair,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct NodeSpec {
    pub(super) part: Part,
    pub(super) call: &'static str,
    pub(super) declared: Stake,
    pub(super) key_label: &'static str,
    pub(super) input: Option<Hydrator>,
    pub(super) also_reads: Hydrators,
    pub(super) names: Names,
    pub(super) needs_viewer: bool,
    pub(super) relation: Option<Relation>,
    pub(super) is_quote_pair: bool,
    pub(super) quote_only_viewer_edge: bool,
}

impl NodeSpec {
    const fn new(part: Part, call: &'static str, declared: Stake, key_label: &'static str) -> Self {
        Self {
            part,
            call,
            declared,
            key_label,
            input: None,
            also_reads: Hydrators::empty(),
            names: Names::Related,
            needs_viewer: false,
            relation: None,
            is_quote_pair: false,
            quote_only_viewer_edge: false,
        }
    }

    const fn after(mut self, input: Hydrator) -> Self {
        self.input = Some(input);
        self
    }

    const fn also(mut self, reads: Hydrators) -> Self {
        self.also_reads = reads;
        self
    }

    const fn names(mut self, names: Names) -> Self {
        self.names = names;
        self
    }

    const fn viewer(mut self) -> Self {
        self.needs_viewer = true;
        self
    }

    const fn relation(mut self, relation: Relation) -> Self {
        self.relation = Some(relation);
        self
    }

    const fn quote_pair(mut self) -> Self {
        self.relation = Some(Relation::QuoteOuter);
        self.is_quote_pair = true;
        self
    }

    const fn author_keyed(self) -> Self {
        self.after(Hydrator::PureCore)
            .also(Hydrators::of(Hydrator::QuotedTweet))
            .names(Names::Author)
    }

    pub(super) const fn source(self) -> Source {
        match self.part {
            Part::Column(source) | Part::Fields(source, _) => source,
            Part::Edge(edge) => edge.source(),
        }
    }

    pub(super) const fn label(self) -> (&'static str, &'static str) {
        (self.source().backend_label(), self.call)
    }

    pub(super) const fn stake(self) -> Stake {
        let names_the_row = matches!(self.names, Names::Post | Names::Author);
        if self.source().decides_existence() && names_the_row {
            Stake::Exists
        } else {
            self.declared
        }
    }

    const fn is_viewer_edge(self) -> bool {
        matches!(self.part, Part::Edge(_)) && !self.is_quote_pair
    }

    pub(super) const fn fetcher(self) -> FetcherId {
        let owner = match (self.quote_only_viewer_edge, self.relation) {
            (true, _) => Owner::Related(Relation::QuoteOuter),
            (false, Some(relation)) if !self.is_viewer_edge() => Owner::Related(relation),
            (false, Some(_) | None) => Owner::Request,
        };
        FetcherId {
            source: self.source(),
            owner,
        }
    }

    pub(super) const fn key_reads(self) -> Hydrators {
        match self.input {
            Some(input) => self.also_reads.with(input),
            None => self.also_reads,
        }
    }

    pub(super) const fn keys_user_rows(self) -> bool {
        let after_at_most_the_viewer = match self.input {
            None => true,
            Some(input) => matches!(input.spec().names, Names::Viewer),
        };
        after_at_most_the_viewer && matches!(self.names, Names::Author | Names::Viewer)
    }

    pub(super) const fn keys_only_user_rows(self) -> bool {
        self.keys_user_rows() && matches!(self.names, Names::Author)
    }
}

impl Hydrator {
    pub(super) const fn spec(self) -> NodeSpec {
        use Edge as E;
        use Hydrator as H;
        use QueryFields as Q;
        use Source as S;
        use Stake::{Absent, BestEffort, MustHave};
        const fn col(s: Source, call: &'static str, stake: Stake, key: &'static str) -> NodeSpec {
            NodeSpec::new(Part::Column(s), call, stake, key)
        }
        const fn fields(
            s: Source,
            f: &'static [QueryFields],
            call: &'static str,
            stake: Stake,
            key: &'static str,
        ) -> NodeSpec {
            NodeSpec::new(Part::Fields(s, f), call, stake, key)
        }
        const fn edge(e: Edge, call: &'static str, stake: Stake, key: &'static str) -> NodeSpec {
            NodeSpec::new(Part::Edge(e), call, stake, key)
        }
        const fn viewer_field(f: &'static [QueryFields]) -> NodeSpec {
            fields(S::GizmoduckViewer, f, "viewer_profile", MustHave, "viewer")
                .names(Names::Viewer)
                .viewer()
        }
        const ROOT_EDGES: &str = "conversation_root_author_edges";

        match self {
            H::PureCore => col(
                S::TesPureCoreData,
                "tweet_pure_core_data",
                MustHave,
                "tweets",
            )
            .names(Names::Post),
            H::Tweet => col(
                S::TesTweetForVisibility,
                "tweet_for_visibility",
                MustHave,
                "tweets",
            )
            .names(Names::Post),
            H::ConversationControl => col(
                S::TesConversationControl,
                "tweet_conversation_control",
                BestEffort,
                "tweets",
            )
            .names(Names::Post)
            .viewer(),
            H::TweetSafetyLabels => {
                col(S::SafetyLabels, "tweet_safety_labels", MustHave, "tweets").names(Names::Post)
            }
            H::ViewerAccount => viewer_field(&[Q::ACCOUNT]),
            H::ViewerExtendedProfile => viewer_field(&[Q::EXTENDED_PROFILE]),
            H::ViewerSafety => viewer_field(&[Q::SAFETY]),
            H::ViewerLabels => viewer_field(&[Q::LABELS]),
            H::AuthorSafety => fields(
                S::GizmoduckAuthor,
                &[Q::SAFETY],
                "author_profile",
                MustHave,
                "author",
            )
            .author_keyed(),
            H::AuthorLabels => fields(
                S::GizmoduckAuthor,
                &[Q::LABELS],
                "author_profile",
                MustHave,
                "author",
            )
            .author_keyed(),
            H::Follows => edge(E::Follows, VIEWER_EDGES, BestEffort, "author").author_keyed(),
            H::Blocks => edge(E::Blocks, VIEWER_EDGES, MustHave, "author").author_keyed(),
            H::Mutes => edge(E::Mutes, VIEWER_EDGES, MustHave, "author").author_keyed(),
            H::MuteRetweets => {
                edge(E::MuteRetweets, VIEWER_EDGES, MustHave, "retweeter").after(H::PureCore)
            }
            H::BlockedByAuthor => {
                edge(E::BlockedBy, VIEWER_EDGES, BestEffort, "author").author_keyed()
            }
            H::BlockedByReplyRoot => {
                edge(E::BlockedBy, VIEWER_EDGES, BestEffort, "reply_root").after(H::PureCore)
            }
            H::SuperFollowsExclusive => edge(
                E::SuperFollows,
                "exclusive_super_follow",
                MustHave,
                "exclusive_author",
            )
            .after(H::Tweet),
            H::RootFollowsViewer => edge(
                E::FollowedBy,
                ROOT_EDGES,
                BestEffort,
                "root:Community|MyNetwork",
            )
            .after(H::ConversationControl),
            H::RootFollowsViewerSecondDegree => edge(
                E::SecondDegree,
                "conversation_root_author_second_degree",
                Absent(Tier::BestEffort),
                "root:MyNetwork:not_followed",
            )
            .after(H::RootFollowsViewer)
            .also(Hydrators::of(H::ConversationControl)),
            H::SuperFollowsRoot => {
                edge(E::SuperFollows, ROOT_EDGES, BestEffort, "root:Subscribers")
                    .after(H::ConversationControl)
            }
            H::ViewerFollowsRoot => edge(E::Follows, ROOT_EDGES, BestEffort, "root:Followers")
                .after(H::ConversationControl),
            H::BlockedByConversationRoot => {
                edge(E::BlockedBy, ROOT_EDGES, BestEffort, "control_root_author")
                    .after(H::ConversationControl)
                    .also(Hydrators::of(H::PureCore))
            }
            H::ConversationRootPost => col(
                S::TesPureCoreData,
                "conversation_root_pure_core_data",
                BestEffort,
                "related_tweet",
            )
            .relation(Relation::ConversationRoot),
            H::BlockedByConversationRootPost => edge(
                E::BlockedBy,
                "conversation_root_author_blocked_by",
                BestEffort,
                "conversation_root_post_author",
            )
            .after(H::ConversationRootPost)
            .relation(Relation::ConversationRoot),
            H::ViewerCountry => col(
                S::ViewerCountry,
                "viewer_country",
                BestEffort,
                "viewer:co_allowed_list",
            )
            .after(H::ConversationControl)
            .names(Names::Viewer)
            .viewer(),
            H::CommunityModeration => col(
                S::CommunityModeration,
                "community_moderation",
                MustHave,
                "community_post",
            )
            .after(H::Tweet)
            .also(Hydrators::of(H::PureCore)),
            H::CommunityModerator => col(
                S::CommunityModerator,
                "community_moderator",
                MustHave,
                "moderated_community",
            )
            .after(H::CommunityModeration)
            .viewer(),
            H::CommunityViewerRemoved => col(
                S::CommunityViewerRemoved,
                "community_viewer_removed",
                BestEffort,
                "tweet_community",
            )
            .after(H::Tweet)
            .viewer(),
            H::ArticleLifecycle => col(
                S::ArticleLifecycle,
                "article_lifecycle",
                MustHave,
                "article",
            )
            .after(H::Tweet),
            H::ArticleMedia => col(
                S::ArticleMedia,
                "article_media",
                Absent(Tier::MustHave),
                "article:no_media",
            )
            .after(H::Tweet)
            .also(
                Hydrators::of(H::PureCore)
                    .with(H::TweetSafetyLabels)
                    .with(H::AuthorSafety),
            ),
            H::TrustedFriends => edge(
                E::TrustedFriends,
                "trusted_friends_membership",
                Absent(Tier::MustHave),
                "trusted_friends_list",
            )
            .after(H::Tweet),
            H::OutsideNarrowcastPlace => edge(
                E::OutsidePlace,
                "viewer_location",
                BestEffort,
                "narrowcast_place",
            )
            .after(H::Tweet),
            H::AuthorBlocksOuterAuthor => edge(
                E::Blocks,
                "quote_author_edges",
                MustHave,
                "quoted_author>quoting_author",
            )
            .after(H::PureCore)
            .also(Hydrators::of(H::QuotedTweet))
            .quote_pair(),
            H::OuterAuthorFollowsAuthor => edge(
                E::Follows,
                "quote_follow_edges",
                BestEffort,
                "quoting_author>protected_quoted_author",
            )
            .after(H::AuthorSafety)
            .also(Hydrators::of(H::PureCore).with(H::QuotedTweet))
            .quote_pair(),
            H::QuotedTweet => col(
                S::TesQuotedTweet,
                "quoted_tweet",
                BestEffort,
                "outer_of_missing_quote",
            )
            .after(H::PureCore),
            H::ReactedToPostSafetyLabels => col(
                S::SafetyLabels,
                "reacted_to_safety_labels",
                BestEffort,
                "related_tweet",
            )
            .relation(Relation::ReactedTo),
            H::ReactedToAuthorSafety => fields(
                S::GizmoduckAuthor,
                &[Q::SAFETY],
                "reacted_to_author_profile",
                BestEffort,
                "related_author",
            )
            .relation(Relation::ReactedTo),
            H::ViewerNotificationFilters => viewer_field(&[Q::MUTE_SETTINGS]),
            H::ViewerMutedKeywords => viewer_field(&[Q::MUTE_SETTINGS, Q::EXTENDED_ACCOUNT]),
            H::AuthorProfile => fields(S::GizmoduckActor, &[Q::PROFILE], ACTORS, MustHave, "users")
                .names(Names::Author),
            H::AuthorFollowsViewer => edge(
                E::FollowedBy,
                "author_follows_viewer",
                MustHave,
                "users:viewer_filters_not_followed_by",
            )
            .after(H::ViewerNotificationFilters)
            .names(Names::Author),
            H::AuthorConfirmedEmail => col(
                S::ActorEmails,
                "actor_emails",
                MustHave,
                "users:viewer_filters_no_confirmed_email",
            )
            .after(H::ViewerNotificationFilters)
            .names(Names::Author),
            H::AuthorVerifiedPhone => col(
                S::ActorPhones,
                "actor_phones",
                MustHave,
                "users:viewer_filters_no_confirmed_phone",
            )
            .after(H::ViewerNotificationFilters)
            .names(Names::Author),
            H::TweetState => col(
                S::TesTweetState,
                "tweet_state",
                Absent(Tier::BestEffort),
                "missing_request_tweet",
            )
            .after(H::Tweet)
            .names(Names::Post),
        }
    }

    pub(super) const fn spec_at(self, rows: RequestRows) -> NodeSpec {
        let mut spec = self.spec();
        if matches!(rows, RequestRows::Users)
            && matches!(
                self,
                Hydrator::AuthorSafety
                    | Hydrator::AuthorLabels
                    | Hydrator::Follows
                    | Hydrator::Blocks
                    | Hydrator::Mutes
                    | Hydrator::BlockedByAuthor
            )
        {
            spec.key_label = "users";
            spec.input = None;
            spec.also_reads = Hydrators::empty();
        } else if matches!(rows, RequestRows::ActorPosts) {
            if matches!(self, Hydrator::AuthorProfile) {
                spec.key_label = "author";
                spec.input = Some(Hydrator::PureCore);
                spec.also_reads = Hydrators::of(Hydrator::QuotedTweet);
            } else if matches!(self, Hydrator::AuthorFollowsViewer) {
                spec.call = VIEWER_EDGES;
                spec.key_label = "author:viewer_filters_not_followed_by";
                spec.input = Some(Hydrator::PureCore);
                spec.also_reads = Hydrators::of(Hydrator::ViewerNotificationFilters);
            } else if matches!(self, Hydrator::AuthorConfirmedEmail) {
                spec.key_label = "author:viewer_filters_no_confirmed_email";
                spec.input = Some(Hydrator::PureCore);
                spec.also_reads = Hydrators::of(Hydrator::ViewerNotificationFilters);
            } else if matches!(self, Hydrator::AuthorVerifiedPhone) {
                spec.key_label = "author:viewer_filters_no_confirmed_phone";
                spec.input = Some(Hydrator::PureCore);
                spec.also_reads = Hydrators::of(Hydrator::ViewerNotificationFilters);
            }
        }
        match (rows, spec.part, spec.fetcher().owner) {
            (
                RequestRows::Users | RequestRows::ActorPosts,
                Part::Fields(Source::GizmoduckAuthor, fields),
                Owner::Request,
            ) => NodeSpec {
                part: Part::Fields(Source::GizmoduckActor, fields),
                call: ACTORS,
                ..spec
            },
            (RequestRows::Posts | RequestRows::Users | RequestRows::ActorPosts, _, _) => spec,
        }
    }

    pub(super) const fn spec_for(self, rows: RequestRows, quote_only: Hydrators) -> NodeSpec {
        const QUOTE_VIEWER_AND_BLOCK_EDGES: &str = "quote_viewer_and_block_edges";
        let mut spec = self.spec_at(rows);
        if !quote_only.contains(self) {
            return spec;
        }
        spec.declared = match spec.declared {
            Stake::MustHave => Stake::BestEffort,
            Stake::Absent(Tier::MustHave) => Stake::Absent(Tier::BestEffort),
            Stake::Exists | Stake::BestEffort | Stake::Absent(Tier::BestEffort) => spec.declared,
        };
        if matches!(self, Hydrator::Blocks | Hydrator::Mutes) {
            spec.key_label = "quoted_author";
            spec.call = QUOTE_VIEWER_AND_BLOCK_EDGES;
            spec.quote_only_viewer_edge = true;
        } else if matches!(self, Hydrator::AuthorBlocksOuterAuthor) {
            spec.call = QUOTE_VIEWER_AND_BLOCK_EDGES;
        }
        spec
    }

    pub(crate) const fn base_key_deps(
        self,
        rows: RequestRows,
    ) -> (Option<Hydrator>, Hydrators, &'static str) {
        let spec = self.spec_at(rows);
        (spec.input, spec.key_reads(), spec.key_label)
    }

    #[cfg(test)]
    pub(crate) const fn gates_on_viewer_filters_not_followed_by(self, rows: RequestRows) -> bool {
        matches!(self, Hydrator::AuthorFollowsViewer)
            && self
                .spec_at(rows)
                .key_reads()
                .contains(Hydrator::ViewerNotificationFilters)
    }

    pub(crate) const fn is_best_effort(self) -> bool {
        matches!(self.spec().declared.tier(), Tier::BestEffort)
    }

    pub(crate) const fn available_before_follows(self) -> bool {
        if matches!(self, Hydrator::Follows) || self.relation().is_some() {
            return false;
        }
        matches!(
            self.input_at(RequestRows::Posts),
            None | Some(Hydrator::PureCore)
        )
    }

    pub(crate) const fn relation(self) -> Option<Relation> {
        self.spec().relation
    }

    pub(crate) const fn input_at(self, rows: RequestRows) -> Option<Hydrator> {
        let input = self.spec_at(rows).input;
        match (input, self.relation()) {
            (None, Some(relation)) => relation.input(),
            _ => input,
        }
    }

    pub(super) const fn precedes_author(self, rows: RequestRows) -> bool {
        matches!(self.input_at(rows), None | Some(Hydrator::Tweet))
    }

    pub(super) const fn reads_at(self, rows: RequestRows) -> Hydrators {
        let reads = self.spec_at(rows).key_reads();
        match self.relation() {
            Some(relation) => reads.union(relation.reads()),
            None => reads,
        }
    }

    const fn closed_over_at(self, rows: RequestRows) -> Hydrators {
        let inputs = match self.input_at(rows) {
            Some(input) => Hydrators::of(input),
            None => Hydrators::empty(),
        };
        match self.relation() {
            Some(_) => inputs.union(self.reads_at(rows)),
            None => inputs,
        }
    }

    pub(super) const fn edge(self) -> Option<Edge> {
        match self.spec().part {
            Part::Edge(edge) => Some(edge),
            Part::Column(_) | Part::Fields(..) => None,
        }
    }

    pub(super) const fn is_quote_pair_edge(self) -> bool {
        self.is_edge() && self.spec().is_quote_pair
    }

    pub(crate) const fn is_viewer_edge(self) -> bool {
        self.spec().is_viewer_edge()
    }

    pub(super) const fn is_edge(self) -> bool {
        self.edge().is_some()
    }

    pub(crate) const fn needs_viewer(self) -> bool {
        let spec = self.spec();
        let joins_for_viewer = match self.relation() {
            Some(relation) => relation.needs_viewer(),
            None => false,
        };
        self.is_viewer_edge() || spec.needs_viewer || joins_for_viewer
    }
}

const MUST_HAVE: Hydrators = {
    let mut must_have = Hydrators::empty();
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        if !node.is_best_effort() {
            must_have = must_have.with(*node);
        }
        rest = tail;
    }
    must_have
};

const NEEDS_VIEWER: Hydrators = {
    let mut needs_viewer = Hydrators::empty();
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        if node.needs_viewer() {
            needs_viewer = needs_viewer.with(*node);
        }
        rest = tail;
    }
    needs_viewer
};

impl Hydrators {
    pub(crate) const VIEWER_GIZMODUCK: Self = Self::of(Hydrator::ViewerAccount)
        .with(Hydrator::ViewerExtendedProfile)
        .with(Hydrator::ViewerSafety)
        .with(Hydrator::ViewerLabels)
        .with(Hydrator::ViewerNotificationFilters)
        .with(Hydrator::ViewerMutedKeywords);

    pub(crate) const VIEWER_AGE_VERIFICATION: Self = Self::of(Hydrator::ViewerLabels)
        .with(Hydrator::ViewerSafety)
        .with(Hydrator::ViewerExtendedProfile);

    pub(crate) const BLOCKED_BY_CONVERSATION_ROOT_AUTHOR: Self =
        Self::of(Hydrator::BlockedByReplyRoot)
            .with(Hydrator::BlockedByConversationRoot)
            .with(Hydrator::BlockedByConversationRootPost);

    pub(crate) const fn must_have(self) -> Self {
        self.intersection(MUST_HAVE)
    }

    pub(crate) const fn has_must_have(self) -> bool {
        !self.must_have().is_empty()
    }

    pub(crate) const fn without_viewer(self) -> Self {
        self.difference(NEEDS_VIEWER)
    }
}

const fn inputs_precede_nodes() -> bool {
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        let inputs = node
            .closed_over_at(RequestRows::Posts)
            .union(node.closed_over_at(RequestRows::Users))
            .union(node.closed_over_at(RequestRows::ActorPosts));
        let mut others = Hydrator::VARIANTS;
        while let [other, others_tail @ ..] = others {
            if inputs.contains(*other) && *other as u8 >= *node as u8 {
                return false;
            }
            others = others_tail;
        }
        rest = tail;
    }
    true
}

const fn best_effort_inputs_key_only_best_effort_nodes() -> bool {
    const ALL_ROWS: [RequestRows; 3] = [
        RequestRows::Posts,
        RequestRows::Users,
        RequestRows::ActorPosts,
    ];
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        let mut rows = ALL_ROWS.as_slice();
        while let [row, rows_tail @ ..] = rows {
            if let Some(input) = node.input_at(*row)
                && input.is_best_effort()
                && !node.is_best_effort()
            {
                return false;
            }
            rows = rows_tail;
        }
        rest = tail;
    }
    true
}

const fn quote_only_overrides_preserve_reads() -> bool {
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        let overridden = node.spec_for(RequestRows::Posts, Hydrators::of(*node));
        let base = node.spec_at(RequestRows::Posts);
        if overridden.key_reads().0 != base.key_reads().0 {
            return false;
        }
        rest = tail;
    }
    true
}

const fn stakes_fit_their_nodes() -> bool {
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        let spec = node.spec();
        let derives_exists = matches!(spec.stake(), Stake::Exists)
            || matches!(node.spec_at(RequestRows::Users).stake(), Stake::Exists)
            || matches!(node.spec_at(RequestRows::ActorPosts).stake(), Stake::Exists);
        let fits = !matches!(spec.declared, Stake::Exists)
            && (!derives_exists || matches!(spec.declared, Stake::MustHave))
            && (node.relation().is_none() || !derives_exists);
        if !fits {
            return false;
        }
        rest = tail;
    }
    true
}

const fn follows_demand_inputs_are_acyclic() -> bool {
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        if node.available_before_follows()
            && Hydrators::of(*node)
                .closed(RequestRows::Posts)
                .contains(Hydrator::Follows)
        {
            return false;
        }
        rest = tail;
    }
    true
}

const _: () = assert!(inputs_precede_nodes());
const _: () = assert!(stakes_fit_their_nodes());
const _: () = assert!(best_effort_inputs_key_only_best_effort_nodes());
const _: () = assert!(quote_only_overrides_preserve_reads());
const _: () = assert!(follows_demand_inputs_are_acyclic());
const _: () = assert!(Hydrator::VARIANTS.len() <= u64::BITS as usize);

const fn variants_match_discriminants() -> bool {
    let mut index = 0usize;
    let mut rest = Hydrator::VARIANTS;
    while let [node, tail @ ..] = rest {
        if *node as usize != index {
            return false;
        }
        index += 1;
        rest = tail;
    }
    true
}

const _: () = assert!(variants_match_discriminants());

impl Hydrators {
    pub(crate) const fn closed(self, rows: RequestRows) -> Self {
        let mut closed = match rows {
            RequestRows::Posts | RequestRows::ActorPosts => self.with(Hydrator::PureCore),
            RequestRows::Users => self,
        };
        let mut rest = Hydrator::VARIANTS;
        while let [head @ .., node] = rest {
            if closed.contains(*node) {
                closed = closed.union(node.closed_over_at(rows));
            }
            rest = head;
        }
        closed
    }

    #[inline]
    pub(crate) fn iter(self) -> impl Iterator<Item = Hydrator> {
        let mut bits = self.0;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let index = usize::try_from(bits.trailing_zeros()).ok()?;
            bits &= bits - 1;
            Hydrator::VARIANTS.get(index).copied()
        })
    }
}
