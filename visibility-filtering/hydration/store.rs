use crate::clients::socialgraph_client::{EdgeFrom, EdgeQuery};
use crate::hydration::decode::tweet::{PureCoreColumn, TweetFallbackCache};
use crate::hydration::decode::viewer::DecodedViewer;
use crate::hydration::fetcher::{Fetcher, Owner};
use crate::hydration::hydrator::{Edge, EdgeKey, Names, NodeSpec};
use crate::hydration::inventory::{Answer, Effect, Stake, claimed_answer_fails, classify};
use crate::hydration::plan::Group;
use crate::hydration::relation::{Related, Relation, reacted_to, retweet_source};
use crate::hydration::sources::CommunityPost;
use crate::hydration::sources::{Input, Registered, Reply, Source, SourceFetchers, Value, source};
use crate::hydration::{
    Cause, HydratedTweet, HydratedUser, Hydration, HydrationPlan, Hydrator, Hydrators, QuoteEntry,
};
use crate::metrics::RequestMetrics;
use crate::metrics::families::HYDRATOR_UNASKED_KEYS;
use crate::models::{
    AuthorId, EdgeSet, NotificationFilters, RawCandidate, RequestFacts, RetweetMerge,
    TweetFeatures, TweetId, Viewer, ViewerFeatures,
};
pub(super) use edges::Lands;
use quotes::Quotes;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use strum::VariantArray;
use xai_core_entities::entities::ConversationControl;

mod conversation_root;
mod edges;
mod keys;
mod quotes;
mod resolve;

pub(in crate::hydration) struct RequestRow {
    tweet_id: Option<TweetId>,
    request_author: Option<AuthorId>,
        share_author: Option<AuthorId>,
    author: Option<AuthorId>,
}

impl RequestRow {
    fn user(user: AuthorId) -> Self {
        Self {
            tweet_id: None,
            request_author: Some(user),
            share_author: None,
            author: Some(user),
        }
    }

    pub(in crate::hydration) fn tweet_id(&self) -> Option<TweetId> {
        self.tweet_id
    }
}

pub(super) struct CallRequest<'p> {
    pub(super) group: &'p Group,
    pub(super) fields: &'p [xai_core_entities::gizmoduck_client::QueryFields],
    pub(super) is_first: bool,
    pub(super) keys: Vec<u64>,
    pub(super) key_count: usize,
    queries: Vec<EdgeQuery>,
    queried_edges: Vec<Edge>,
    pub(super) community_posts: Vec<CommunityPost>,
    pub(super) viewer_id: Option<u64>,
        pub(super) candidate_count_by_claimed_key: FxHashMap<u64, usize>,
}

impl CallRequest<'_> {
    pub(super) fn queries(&self) -> &[EdgeQuery] {
        &self.queries
    }

    pub(super) fn input<'a>(&'a self, metrics: &'a RequestMetrics) -> Input<'a> {
        Input {
            keys: &self.keys,
            viewer_id: self.viewer_id,
            fields: self.fields,
            queries: &self.queries,
            community_posts: &self.community_posts,
            safety_labels: self.group.safety_labels(),
            label: self.group.label(),
            metrics,
            #[cfg(test)]
            fetcher: self.group.fetcher,
        }
    }

    fn edge_queries(&self) -> impl Iterator<Item = (Edge, &EdgeQuery)> {
        debug_assert_eq!(self.queried_edges.len(), self.queries.len());
        self.queried_edges.iter().copied().zip(&self.queries)
    }

    pub(super) fn claimed_edges(&self) -> impl Iterator<Item = Edge> + '_ {
        self.edge_queries()
            .filter(|(_, query)| !query.destination_ids.is_empty())
            .map(|(edge, _)| edge)
    }
}

fn claimed<'a>(keys: &'a [u64], queries: &'a [EdgeQuery]) -> impl Iterator<Item = u64> + 'a {
    let destinations = queries.iter().flat_map(|query| &query.destination_ids);
    keys.iter().chain(destinations).copied()
}

pub(super) trait FetcherKey<V>: Sized {
    fn answer(fetcher: &Fetcher<V, Self>, key: u64) -> Option<Answer>;
    fn claim(fetcher: &mut Fetcher<V, Self>, keys: Vec<u64>) -> Vec<u64>;
    fn edges(fetcher: &Fetcher<V, Self>) -> Option<&Fetcher<bool, EdgeKey>>;
    fn edges_mut(fetcher: &mut Fetcher<V, Self>) -> Option<&mut Fetcher<bool, EdgeKey>>;
}

impl<V> FetcherKey<V> for u64 {
    fn answer(fetcher: &Fetcher<V, Self>, key: u64) -> Option<Answer> {
        Some(fetcher.answer(key))
    }

    fn claim(fetcher: &mut Fetcher<V, Self>, keys: Vec<u64>) -> Vec<u64> {
        fetcher.claim(keys)
    }

    fn edges(_: &Fetcher<V, Self>) -> Option<&Fetcher<bool, EdgeKey>> {
        None
    }

    fn edges_mut(_: &mut Fetcher<V, Self>) -> Option<&mut Fetcher<bool, EdgeKey>> {
        None
    }
}

impl FetcherKey<bool> for EdgeKey {
    fn answer(_: &Fetcher<bool, Self>, _: u64) -> Option<Answer> {
        None
    }

    fn claim(_: &mut Fetcher<bool, Self>, _: Vec<u64>) -> Vec<u64> {
        Vec::new()
    }

    fn edges(fetcher: &Fetcher<bool, Self>) -> Option<&Fetcher<bool, EdgeKey>> {
        Some(fetcher)
    }

    fn edges_mut(fetcher: &mut Fetcher<bool, Self>) -> Option<&mut Fetcher<bool, EdgeKey>> {
        Some(fetcher)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PureCoreSeedCounts {
    pub(super) hits: usize,
    pub(super) misses: usize,
}

pub(in crate::hydration) struct Store<'p> {
    plan: &'p HydrationPlan,
    facts: RequestFacts,
    rows: Vec<RequestRow>,
    related: FxHashMap<(Relation, usize), TweetId>,
    paired: Vec<(usize, TweetId)>,
        requested_tweet_ids: FxHashSet<TweetId>,
        joined_tweet_ids: FxHashSet<TweetId>,
    quotes: Quotes,
    retweet_merge: RetweetMerge,
    callable: Hydrators,
    deciding_existence: Hydrators,
    fetchers: SourceFetchers,
    has_called: Vec<bool>,
    skip_viewer_labels: bool,
    ready: Vec<&'p Group>,
    in_flight: usize,
}

impl<'p> Store<'p> {
    pub(super) fn new(
        plan: &'p HydrationPlan,
        facts: RequestFacts,
        raw: &[RawCandidate],
        retweet_merge: RetweetMerge,
    ) -> Self {
        debug_assert!(
            plan.unconfigured_safety_label_group().is_none(),
            "{:?} {:?} plans safety labels without a non-empty SafetyLabelQuery",
            plan.level(),
            plan.unconfigured_safety_label_group()
        );
        let callable = plan.callable(facts.viewer_id());
        Self {
            plan,
            callable,
            deciding_existence: plan.deciding_existence().intersection(callable),
            facts,
            retweet_merge,
            rows: raw
                .iter()
                .map(|candidate| RequestRow {
                    tweet_id: Some(candidate.tweet_id),
                    request_author: candidate.request_author_id.map(AuthorId),
                    share_author: None,
                    author: None,
                })
                .collect(),
            related: FxHashMap::default(),
            paired: Vec::new(),
            requested_tweet_ids: raw.iter().map(|candidate| candidate.tweet_id).collect(),
            joined_tweet_ids: FxHashSet::default(),
            quotes: Quotes::default(),
            fetchers: SourceFetchers::default(),
            has_called: vec![false; plan.groups().count()],
            skip_viewer_labels: false,
            ready: plan.inputless().collect(),
            in_flight: 0,
        }
    }

    pub(super) fn with_skip_viewer_labels(mut self, skip: bool) -> Self {
        self.skip_viewer_labels = skip;
        self
    }

    pub(super) fn with_quotes(mut self, quotes: Vec<QuoteEntry>) -> Self {
        self.quotes = Quotes::new(quotes);
        self
    }

    pub(super) fn with_users(mut self, users: &[AuthorId]) -> Self {
        self.rows
            .extend(users.iter().copied().map(RequestRow::user));
        self
    }

    pub(in crate::hydration) fn facts(&self) -> &RequestFacts {
        &self.facts
    }

    pub(in crate::hydration) fn is_quote_inner(&self, tweet_id: TweetId) -> bool {
        self.quotes.is_inner(tweet_id)
    }

    pub(in crate::hydration) fn request_fetcher<S: Registered>(
        &self,
    ) -> &Fetcher<Value<S>, S::Key> {
        S::fetchers(&self.fetchers).request()
    }

    fn fetcher_of<S: Registered>(&self, owner: Owner) -> &Fetcher<Value<S>, S::Key> {
        S::fetchers(&self.fetchers).of(owner)
    }

    fn take<S: Registered<Key = u64>>(&mut self, key: u64) -> Option<Value<S>> {
        S::fetchers_mut(&mut self.fetchers)
            .of_mut(Owner::Request)
            .take(key)
    }

    pub(super) fn tweet_features_by_id(&self, tweet_id: u64) -> Option<&TweetFeatures> {
        if self.plan.uses_tweet_core() {
            self.request_fetcher::<source::TesTweetForVisibilityCore>()
                .get(tweet_id)
        } else {
            self.request_fetcher::<source::TesTweetForVisibility>()
                .get(tweet_id)
        }
    }

        pub(super) fn land_reply<S: Registered>(&mut self, call: &CallRequest<'_>, reply: S::Reply)
    where
        S::Reply: Lands<S::Key>,
    {
        let fetcher = S::fetchers_mut(&mut self.fetchers).of_mut(call.group.fetcher.owner);
        reply.land(fetcher, call, S::EDGE);
        if call.group.fetcher.owner == Owner::Request
            && matches!(S::SOURCE, Source::TesPureCoreData | Source::TesQuotedTweet)
        {
            self.land_authors();
        }
    }

    fn spec(&self, node: Hydrator) -> NodeSpec {
        self.plan.node_spec(node)
    }

    pub(in crate::hydration) fn stake(&self, node: Hydrator) -> Stake {
        self.spec(node).stake()
    }

    pub(super) fn existence_miss(&self, node: Hydrator, key: u64) -> Option<Cause> {
        match classify(self.stake(node), self.keyed_answer(node, key)?) {
            Effect::Unresolves(cause) => Some(cause),
            Effect::Value | Effect::Absent | Effect::Fails => None,
        }
    }

    fn owner(&self, node: Hydrator) -> Owner {
        self.spec(node).fetcher().owner
    }

    fn viewer_filters(&self, filters: impl FnOnce(NotificationFilters) -> bool) -> bool {
        self.facts
            .viewer_id()
            .and_then(|viewer_id| {
                self.request_fetcher::<source::GizmoduckViewer>()
                    .get(viewer_id)
            })
            .is_some_and(|viewer| filters(viewer.profile.notification_filters))
    }

    fn has_joined_retweet_sources(&self) -> bool {
        !self.joined_tweet_ids.is_empty()
    }

    fn is_on(&self, relation: Relation) -> bool {
        relation.is_on(self.retweet_merge, self.callable)
    }

    fn named(&self, relation: Relation, parent: &RequestRow) -> Option<Related> {
        match relation {
            Relation::RetweetSource => retweet_source(
                self.request_fetcher::<source::TesPureCoreData>()
                    .get(parent.tweet_id()?.0)?,
            ),
            Relation::ReactedTo => reacted_to(self.tweet_features_by_id(parent.tweet_id()?.0)?),
            Relation::ConversationRoot => Some(Related {
                tweet_id: self.conversation_root_to_fetch(parent)?,
                author: None,
            }),
            Relation::QuoteOuter => None,
        }
    }

    fn related_post(&self, relation: Relation, parent: usize) -> Option<Related> {
        let tweet_id = *self.related.get(&(relation, parent))?;
        let named = self.named(relation, self.rows.get(parent)?)?;
        (named.tweet_id == tweet_id).then_some(named)
    }

    fn related_posts(&self, relation: Relation) -> impl Iterator<Item = Related> + '_ {
        self.related
            .keys()
            .filter(move |&&(joined, _)| joined == relation)
            .filter_map(|&(relation, parent)| self.related_post(relation, parent))
    }

    fn read_key(&self, node: Hydrator, parent: usize) -> Option<u64> {
        let related = self.related_post(node.relation()?, parent)?;
        self.related_key(node, related)
    }

    fn parent_key(&self, node: Hydrator, row: &RequestRow, position: usize) -> Option<u64> {
        match node.relation() {
            None => self.row_key(node, row),
            Some(_) => self.read_key(node, position),
        }
    }

    fn read<S: Registered<Key = u64>>(
        &self,
        node: Hydrator,
        row: &RequestRow,
        position: usize,
    ) -> Option<&Value<S>> {
        if !self.callable.contains(node) {
            return None;
        }
        let key = self.parent_key(node, row, position)?;
        self.fetcher_of::<S>(self.owner(node)).get(key)
    }

    fn control(&self, row: &RequestRow) -> Option<&ConversationControl> {
        self.request_fetcher::<source::TesConversationControl>()
            .get(row.tweet_id()?.0)
    }

    fn source_tweet_id(&self, tweet_id: TweetId) -> Option<TweetId> {
        self.request_fetcher::<source::TesPureCoreData>()
            .get(tweet_id.0)?
            .source_tweet_id
    }

    fn is_reply(&self, tweet_id: TweetId) -> bool {
        self.request_fetcher::<source::TesPureCoreData>()
            .get(tweet_id.0)
            .is_some_and(|core| core.is_reply)
    }

        fn community_post(&self, row: &RequestRow) -> Option<CommunityPost> {
        let tweet_id = row.tweet_id()?.0;
        let author_id = row.author?.get();
        if self.facts.viewer_id() == Some(author_id) {
            return None;
        }
        Some(CommunityPost {
            tweet_id,
            author_id,
            community_id: self.tweet_features_by_id(tweet_id)?.community_id?.get(),
        })
    }

        fn community_posts(&self, tweet_ids: &[u64]) -> Vec<CommunityPost> {
        let mut posts: Vec<CommunityPost> = self
            .rows
            .iter()
            .filter_map(|row| self.community_post(row))
            .filter(|post| tweet_ids.binary_search(&post.tweet_id).is_ok())
            .collect();
        posts.sort_by_key(|post| post.tweet_id);
        posts.dedup_by_key(|post| post.tweet_id);
        posts
    }

    fn keys(&self, nodes: Hydrators) -> Vec<u64> {
        let mut keys = Vec::new();
        for node in nodes.iter() {
            self.node_keys(node, |key| keys.push(key));
        }
        if nodes.contains(Hydrator::PureCore) {
            keys.extend(self.paired.iter().map(|&(_, tweet_id)| tweet_id.0));
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    fn claim(&mut self, nodes: Hydrators) -> Vec<u64> {
        let keys = self.keys(nodes);
        let Some(node) = nodes.iter().next() else {
            return Vec::new();
        };
        if node.is_edge() {
            return self.claim_viewer_edge(node, keys);
        }
        let fetcher = self.spec(node).fetcher();
        self.fetchers.claim(fetcher, keys)
    }

    fn keyed_answer(&self, node: Hydrator, key: u64) -> Option<Answer> {
        self.fetchers.answer(self.spec(node).fetcher(), key)
    }

    fn candidate_count_by_claimed_key(
        &self,
        nodes: Hydrators,
        claimed: impl Iterator<Item = u64>,
        key_count: usize,
    ) -> FxHashMap<u64, usize> {
        let mut counts = FxHashMap::with_capacity_and_hasher(key_count, Default::default());
        counts.extend(claimed.map(|key| (key, 0)));
        self.count_pair_candidates(nodes, &mut counts);
        let mut inline_nodes = [Hydrator::PureCore; 8];
        let mut inline_len = 0usize;
        let mut overflow_nodes = Vec::new();
        for node in nodes.iter() {
            if self.spec(node).names == Names::Viewer {
                self.node_keys(node, |key| {
                    if let Some(count) = counts.get_mut(&key) {
                        *count = 1;
                    }
                });
            } else if let Some(slot) = inline_nodes.get_mut(inline_len) {
                *slot = node;
                inline_len += 1;
            } else {
                overflow_nodes.push(node);
            }
        }
        let row_nodes = inline_nodes.get(..inline_len).unwrap_or_default();
        if row_nodes.is_empty() {
            return counts;
        }
        if let [node] = *row_nodes
            && overflow_nodes.is_empty()
        {
            let precedes_author = node.precedes_author(self.plan.rows());
            for (parent, row) in self.rows.iter().enumerate() {
                if (row.author.is_some() || precedes_author)
                    && let Some(key) = self.parent_key(node, row, parent)
                    && let Some(count) = counts.get_mut(&key)
                {
                    *count += 1;
                }
            }
            return counts;
        }
        let mut seen_inline = [0u64; 8];
        let mut seen_overflow = Vec::new();
        for (parent, row) in self.rows.iter().enumerate() {
            let mut seen_len = 0usize;
            seen_overflow.clear();
            for &node in row_nodes.iter().chain(&overflow_nodes) {
                if row.author.is_none() && !node.precedes_author(self.plan.rows()) {
                    continue;
                }
                let Some(key) = self.parent_key(node, row, parent) else {
                    continue;
                };
                let already_seen = seen_inline
                    .get(..seen_len)
                    .is_some_and(|seen| seen.contains(&key))
                    || seen_overflow.contains(&key);
                if already_seen {
                    continue;
                }
                if let Some(slot) = seen_inline.get_mut(seen_len) {
                    *slot = key;
                    seen_len += 1;
                } else {
                    seen_overflow.push(key);
                }
                if let Some(count) = counts.get_mut(&key) {
                    *count += 1;
                }
            }
        }
        counts
    }

    pub(super) fn next_call(&mut self) -> Option<CallRequest<'p>> {
        while let Some(group) = self.ready.pop() {
            if let Some(call) = self.offer(group) {
                return Some(call);
            }
        }
        if self.in_flight == 0 {
            for group in self.plan.groups() {
                if let Some(call) = self.offer(group) {
                    debug_assert_eq!(
                        call.key_count,
                        0,
                        "{:?} {:?} still had unclaimed keys at hydration exit",
                        self.plan.level(),
                        group.label(),
                    );
                    self.ready.extend(self.plan.groups());
                    return Some(call);
                }
            }
        }
        None
    }

    pub(super) fn offer(&mut self, group: &'p Group) -> Option<CallRequest<'p>> {
        let callable = group.nodes.intersection(self.callable);
        if callable.is_empty() {
            return None;
        }
        let is_first = self.has_called.get(group.position) != Some(&true);
        let mut queries = Vec::new();
        let mut queried_edges = Vec::new();
        for &(edge, graph, direction, nodes) in group.edges() {
            let nodes = nodes.intersection(callable);
            let query = |from, destination_ids| EdgeQuery {
                graph,
                direction,
                from,
                destination_ids,
            };
            let viewer_nodes = nodes
                .iter()
                .filter(|node| !node.is_quote_pair_edge())
                .fold(Hydrators::empty(), Hydrators::with);
            let pair_nodes = nodes.difference(viewer_nodes);
            if !viewer_nodes.is_empty() {
                let destinations = self.claim(viewer_nodes);
                if !destinations.is_empty() || group.fetcher.owner == Owner::Request {
                    queried_edges.push(edge);
                    queries.push(query(EdgeFrom::Viewer, destinations));
                }
            }
            if !pair_nodes.is_empty() {
                for (source, destination_ids) in self.claim_quote_pairs(pair_nodes) {
                    queried_edges.push(edge);
                    queries.push(query(EdgeFrom::User(source), destination_ids));
                }
            }
        }
        let keys = if group.edges().is_empty() {
            self.claim(callable)
        } else {
            Vec::new()
        };
        let key_count = claimed(&keys, &queries).count();
        if key_count == 0 {
            return None;
        }
        let community_posts = if group.fetcher.source == Source::CommunityModeration {
            self.community_posts(&keys)
        } else {
            Vec::new()
        };
        if let Some(has_called) = self.has_called.get_mut(group.position) {
            *has_called = true;
        }
        let candidate_count_by_claimed_key =
            self.candidate_count_by_claimed_key(callable, claimed(&keys, &queries), key_count);
        let fields = if self.skip_viewer_labels && group.fetcher.source == Source::GizmoduckViewer {
            group.fields_without_labels()
        } else {
            group.fields()
        };
        self.in_flight += 1;
        Some(CallRequest {
            group,
            fields,
            is_first,
            candidate_count_by_claimed_key,
            viewer_id: self.facts.viewer_id(),
            keys,
            key_count,
            queries,
            queried_edges,
            community_posts,
        })
    }

    pub(super) fn land(&mut self, call: &CallRequest<'p>, reply: Reply) -> bool {
        self.in_flight = self.in_flight.saturating_sub(1);
        reply.land(self, call);
        let joined = self.join(call.group.nodes);
        if joined {
            self.ready.extend(self.plan.inputless());
        }
        self.ready.extend(self.plan.readers(call.group));
        joined
    }

    pub(super) fn seed_initial_pure_core_from_cache(
        &mut self,
        cache: &TweetFallbackCache,
    ) -> Option<(PureCoreSeedCounts, bool)> {
        let pure_core_group = self
            .plan
            .groups()
            .find(|g| g.nodes.contains(Hydrator::PureCore))?;
        let counts = self.seed_pure_core_from_cache(cache);
        let all_hit = counts.hits > 0 && counts.misses == 0 && !self.has_unclaimed_pure_core();
        if all_hit {
            self.ready.extend(self.plan.readers(pure_core_group));
        }
        Some((counts, all_hit))
    }

    pub(super) fn seed_pure_core_from_cache(
        &mut self,
        cache: &TweetFallbackCache,
    ) -> PureCoreSeedCounts {
        let mut checked = FxHashSet::default();
        let mut counts = PureCoreSeedCounts::default();
        loop {
            let extra = self.seed_unchecked_tweet_pure_cores(cache, &mut checked);
            counts.hits += extra.hits;
            counts.misses += extra.misses;
            if extra.hits == 0 || !self.join(Hydrators::of(Hydrator::PureCore)) {
                break;
            }
        }
        counts
    }

    fn seed_unchecked_tweet_pure_cores(
        &mut self,
        cache: &TweetFallbackCache,
        checked: &mut FxHashSet<u64>,
    ) -> PureCoreSeedCounts {
        let unclaimed: Vec<u64> = {
            let fetcher = source::TesPureCoreData::fetchers(&self.fetchers).request();
            self.keys(Hydrators::of(Hydrator::Tweet))
                .into_iter()
                .filter(|&id| fetcher.answer(id) == Answer::Unclaimed && checked.insert(id))
                .collect()
        };
        if unclaimed.is_empty() {
            return PureCoreSeedCounts::default();
        }
        self.seed_pure_core_keys(cache, &unclaimed)
    }

    fn has_unclaimed_pure_core(&self) -> bool {
        let fetcher = source::TesPureCoreData::fetchers(&self.fetchers).request();
        self.keys(Hydrators::of(Hydrator::PureCore))
            .into_iter()
            .any(|id| fetcher.answer(id) == Answer::Unclaimed)
    }

    fn seed_pure_core_keys(
        &mut self,
        cache: &TweetFallbackCache,
        keys: &[u64],
    ) -> PureCoreSeedCounts {
        let mut hits = 0;
        let mut misses = 0;
        {
            let fetcher =
                source::TesPureCoreData::fetchers_mut(&mut self.fetchers).of_mut(Owner::Request);
            for &tweet_id in keys {
                if let Some(core) = cache.get::<PureCoreColumn>(tweet_id) {
                    fetcher.seed(tweet_id, core);
                    hits += 1;
                } else {
                    misses += 1;
                }
            }
        }
        if hits > 0 {
            self.land_authors();
        }
        PureCoreSeedCounts { hits, misses }
    }

    fn land_authors(&mut self) {
        let pure_cores = source::TesPureCoreData::fetchers(&self.fetchers).request();
        let quoted_tweets = source::TesQuotedTweet::fetchers(&self.fetchers).request();
        let carrier = |outer: TweetId| {
            pure_cores
                .get(outer.0)
                .and_then(|core| core.source_tweet_id)
                .unwrap_or(outer)
        };
        for row in &mut self.rows {
            let Some(tweet_id) = row.tweet_id() else {
                continue;
            };
            let share_author = row.share_author.filter(|_| {
                matches!(
                    pure_cores.answer(tweet_id.0),
                    Answer::Unclaimed | Answer::Unanswered
                )
            });
            row.author = row
                .request_author
                .or_else(|| Some(pure_cores.get(tweet_id.0)?.author_id))
                .or(share_author)
                .or_else(|| {
                    self.quotes
                        .quoted_author(quoted_tweets, carrier, tweet_id)
                        .ok()
                });
        }
    }

    fn join(&mut self, landed: Hydrators) -> bool {
        let mut has_joined = false;
        for &relation in Relation::VARIANTS {
            if relation.reads().intersection(landed).is_empty() || !self.is_on(relation) {
                continue;
            }
            let named: Vec<(usize, Related)> = match relation {
                Relation::QuoteOuter => self.quote_outers(),
                Relation::RetweetSource | Relation::ConversationRoot | Relation::ReactedTo => self
                    .rows
                    .iter()
                    .enumerate()
                    .filter_map(|(parent, row)| Some((parent, self.named(relation, row)?)))
                    .collect(),
            };
            for (parent, related) in named {
                match relation {
                    Relation::QuoteOuter => {
                        let paired = (parent, related.tweet_id);
                        if self.paired.contains(&paired) {
                            continue;
                        }
                        self.paired.push(paired);
                        if self.requested_tweet_ids.contains(&related.tweet_id)
                            || self.joined_tweet_ids.contains(&related.tweet_id)
                        {
                            continue;
                        }
                    }
                    Relation::RetweetSource => {
                        if self.requested_tweet_ids.contains(&related.tweet_id)
                            || !self.joined_tweet_ids.insert(related.tweet_id)
                        {
                            continue;
                        }
                        let pure_cores =
                            source::TesPureCoreData::fetchers(&self.fetchers).request();
                        let share_author = related.author.filter(|_| {
                            matches!(
                                pure_cores.answer(related.tweet_id.0),
                                Answer::Unclaimed | Answer::Unanswered
                            )
                        });
                        let author = pure_cores
                            .get(related.tweet_id.0)
                            .map(|core| core.author_id)
                            .or(share_author);
                        self.rows.push(RequestRow {
                            tweet_id: Some(related.tweet_id),
                            request_author: None,
                            share_author: related.author,
                            author,
                        });
                    }
                    Relation::ConversationRoot | Relation::ReactedTo => {
                        match self.related.entry((relation, parent)) {
                            Entry::Vacant(entry) => {
                                entry.insert(related.tweet_id);
                            }
                            Entry::Occupied(_) => continue,
                        }
                    }
                }
                has_joined = true;
            }
        }
        has_joined
    }

    pub(super) fn assemble(mut self, metrics: &RequestMetrics) -> Hydration {
        debug_assert_eq!(self.in_flight, 0);
        debug_assert!(self.ready.is_empty());
        let viewer_failed = self.viewer_failed();
        let unclaimed = self.unclaimed_keys();
        debug_assert!(
            unclaimed.is_empty(),
            "{:?} assembled with unclaimed keys: {unclaimed:?}",
            self.plan.level()
        );
        for ((backend, call), keys) in self.unclaimed_keys_by_label(unclaimed) {
            metrics
                .plain()
                .count(&HYDRATOR_UNASKED_KEYS, [backend, call], keys as u64);
        }
        let mut tweet_misses: FxHashMap<TweetId, Option<Cause>> =
            FxHashMap::with_capacity_and_hasher(self.rows.len(), Default::default());
        for tweet_id in self.rows.iter().filter_map(RequestRow::tweet_id) {
            if let Entry::Vacant(entry) = tweet_misses.entry(tweet_id) {
                entry.insert(self.tweet_miss(tweet_id));
            }
        }
        let mut tweets: FxHashMap<TweetId, HydratedTweet> =
            FxHashMap::with_capacity_and_hasher(self.rows.len(), Default::default());
        let mut users: FxHashMap<AuthorId, HydratedUser> = FxHashMap::default();
        for (position, row) in self.rows.iter().enumerate() {
            match row.tweet_id {
                Some(tweet_id) => {
                    if let Entry::Vacant(entry) = tweets.entry(tweet_id) {
                        entry.insert(self.hydrated_tweet(row, position, tweet_id, &tweet_misses));
                    }
                }
                None => {
                    if let Some(user) = row.author
                        && let Entry::Vacant(entry) = users.entry(user)
                    {
                        entry.insert(self.hydrated_user(row, position, user));
                    }
                }
            }
        }
        let quotes = self.quoted();
        for (id, tweet) in &mut tweets {
            let labels = self.take::<source::SafetyLabels>(id.0);
            match tweet {
                HydratedTweet::Resolved {
                    candidate,
                    has_safety_labels,
                } => {
                    candidate.post.tweet_features = if self.plan.uses_tweet_core() {
                        self.take::<source::TesTweetForVisibilityCore>(id.0)
                    } else {
                        self.take::<source::TesTweetForVisibility>(id.0)
                    }
                    .unwrap_or_default();
                    if let Some(labels) = labels {
                        candidate.post.safety_labels = labels;
                        *has_safety_labels = true;
                    }
                }
                HydratedTweet::Unresolved { safety_labels, .. } => *safety_labels = labels,
            }
        }
        if self.is_on(Relation::RetweetSource) {
            let copies: Vec<(TweetId, bool)> = tweets
                .iter()
                .filter_map(|(&id, tweet)| {
                    let own = tweet.candidate()?.post.tweet_features.media.has_media;
                    let source = tweets.get(&tweet.source_tweet_id()?)?.candidate()?;
                    let has_media = source.post.tweet_features.media.has_uploaded_media;
                    (has_media != own).then_some((id, has_media))
                })
                .collect();
            for (id, has_media) in copies {
                if let Some(HydratedTweet::Resolved { candidate, .. }) = tweets.get_mut(&id) {
                    candidate.post.tweet_features.media.has_media = has_media;
                }
            }
        }
        let (viewer, viewer_found, viewer_state) = match self.facts.viewer_id() {
            None => (Viewer::LoggedOut, false, None),
            Some(id) => {
                let DecodedViewer {
                    profile,
                    has_age_verified_18_label,
                    found,
                    state,
                } = self.take::<source::GizmoduckViewer>(id).unwrap_or_default();
                let viewer = Viewer::LoggedIn {
                    id,
                    profile,
                    has_age_verified_18_label,
                };
                (viewer, found, state)
            }
        };
        let has_fetched_retweet_sources = self.has_joined_retweet_sources();
        Hydration {
            viewer: ViewerFeatures {
                viewer,
                facts: self.facts,
            },
            viewer_found,
            viewer_state,
            planned: self.callable,
            viewer_failed,
            tweets,
            users,
            quotes,
            has_fetched_retweet_sources,
        }
    }

    fn viewer_failed(&self) -> Hydrators {
        let Some(viewer_id) = self.facts.viewer_id() else {
            return Hydrators::empty();
        };
        self.callable
            .iter()
            .filter(|&node| self.spec(node).names == Names::Viewer)
            .filter(|&node| {
                self.answer(node, viewer_id)
                    .is_some_and(|answer| claimed_answer_fails(self.stake(node), answer))
            })
            .fold(Hydrators::empty(), Hydrators::with)
    }

    fn edges_and_failed(&self, row: &RequestRow, position: usize) -> (EdgeSet, Hydrators) {
        let (unread, root_failed) = self.root_author_block(row);
        let mut edges = EdgeSet::default();
        let mut answered_incompletely = Hydrators::empty();
        let post_nodes = self.callable.difference(self.plan.quote_only());
        for node in post_nodes.iter() {
            let Some(key) = self.parent_key(node, row, position) else {
                continue;
            };
            if node.is_viewer_edge()
                && !unread.contains(node)
                && self.edge_holds(node, key) == Some(true)
            {
                edges = edges.with(node);
            }
            let Some(answer) = self.answer(node, key) else {
                continue;
            };
            if classify(self.stake(node), answer).fails_node() {
                answered_incompletely = answered_incompletely.with(node);
            }
        }
        answered_incompletely = answered_incompletely.union(root_failed.intersection(post_nodes));
        if answered_incompletely.is_empty() {
            return (edges, answered_incompletely);
        }
        let failed = post_nodes
            .iter()
            .fold(answered_incompletely, |failed, node| {
                if self.plan.demand(node).is_some() {
                    return failed;
                }
                match self.plan.node_input(node) {
                    Some(input_node)
                        if failed.contains(input_node)
                            && self.parent_key(node, row, position).is_none() =>
                    {
                        failed.with(node)
                    }
                    _ => failed,
                }
            })
            .difference(unread);
        (edges, failed)
    }

    fn unclaimed_keys(&self) -> Vec<(Hydrator, u64)> {
        let mut unclaimed = Vec::new();
        for node in self.callable.iter() {
            if node.is_quote_pair_edge() {
                let (Some(fetcher), Some(edge)) = (self.edge_fetcher(node), node.edge()) else {
                    continue;
                };
                self.for_each_asked_pair(node, |pair| {
                    if fetcher.answer(EdgeKey { edge, pair }) == Answer::Unclaimed {
                        unclaimed.push((node, pair.destination));
                    }
                });
                continue;
            }
            self.node_keys(node, |key| {
                if self.answer(node, key) == Some(Answer::Unclaimed) {
                    unclaimed.push((node, key));
                }
            });
            if node == Hydrator::PureCore {
                for &(_, tweet_id) in &self.paired {
                    if self.answer(node, tweet_id.0) == Some(Answer::Unclaimed) {
                        unclaimed.push((node, tweet_id.0));
                    }
                }
            }
        }
        unclaimed
    }

    fn unclaimed_keys_by_label(
        &self,
        mut unclaimed: Vec<(Hydrator, u64)>,
    ) -> HashMap<(&'static str, &'static str), usize> {
        if unclaimed.is_empty() {
            return HashMap::new();
        }
        unclaimed.sort_unstable_by_key(|&(node, key)| (node as u8, key));
        unclaimed.dedup();
        let mut by_label = HashMap::new();
        for (node, _) in &unclaimed {
            *by_label.entry(self.spec(*node).label()).or_default() += 1;
        }
        by_label
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::socialgraph_client::{EdgeQuery, Graph};
    use crate::hydration::batch::HydrationBatch;
    use crate::hydration::sources::{Fault, InMemorySources, Source, control, suspended};
    use crate::hydration::test_harness::{
        VIEWER, article_tweet, exclusive_tweet, executor, ids, tweet_failed,
    };
    use crate::hydration::{Cause, HydrationPlan, Hydrator, Hydrators, Lookup, Unresolved};
    use crate::models::PureCore;
    use crate::models::{RetweetMerge, TweetId, Viewer, ViewerProfile};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;
    use std::collections::HashSet;
    use xai_core_entities::entities::{
        ConversationControlArm, GizmoduckUser, GizmoduckUserResult, UserResponseState,
    };

    #[test]
    fn authors_prefer_the_request_author_and_leave_unresolved_tweets_without_one() {
        let core = |author| PureCore {
            author_id: AuthorId(author),
            source_tweet_id: None,
            source_author_id: None,
            is_reply: false,
            reply_to: None,
        };
        let raw =
            [(1, Some(10)), (2, None), (3, None), (4, Some(41))].map(|(id, author)| RawCandidate {
                tweet_id: TweetId(id),
                request_author_id: author,
            });
        let plan = HydrationPlan::new(SafetyLevel::FilterAll, Hydrators::empty());
        let mut store = Store::new(&plan, RequestFacts::default(), &raw, RetweetMerge::Unmerged);
        let group = plan.groups().next().unwrap();
        let call = store
            .offer(group)
            .expect("pure core claims the request tweets");
        let pure_cores = HydrationBatch::from_results(
            [1, 2, 3, 4],
            HashMap::from([(2, Ok::<_, &str>(Some(core(20)))), (4, Ok(Some(core(40))))]),
        );
        store.land(&call, Reply::TesPureCoreData(pure_cores));
        let resolved: Vec<(TweetId, u64)> = store
            .rows
            .iter()
            .filter_map(|row| Some((row.tweet_id()?, row.author?.get())))
            .collect();
        assert_eq!(
            resolved,
            vec![(TweetId(1), 10), (TweetId(2), 20), (TweetId(4), 41)]
        );
    }

    #[test]
    fn a_level_planning_only_the_follow_pair_edge_joins_its_quote_outers() {
        let raw = [RawCandidate {
            tweet_id: TweetId(1),
            request_author_id: None,
        }];
        let plan = HydrationPlan::new(
            SafetyLevel::FilterAll,
            Hydrators::of(Hydrator::OuterAuthorFollowsAuthor),
        );
        let mut store = Store::new(&plan, RequestFacts::default(), &raw, RetweetMerge::Unmerged)
            .with_quotes(vec![QuoteEntry {
                inner: TweetId(1),
                outer: TweetId(9),
            }]);
        let call = store.next_call().unwrap();
        let inner = PureCore {
            author_id: AuthorId(10),
            source_tweet_id: None,
            source_author_id: None,
            is_reply: false,
            reply_to: None,
        };
        let cores =
            HydrationBatch::from_results([1], HashMap::from([(1, Ok::<_, ()>(Some(inner)))]));
        store.land(&call, Reply::TesPureCoreData(cores));
        let pure_core = std::iter::from_fn(|| store.next_call())
            .find(|call| call.group.fetcher.source == Source::TesPureCoreData)
            .unwrap();
        assert_eq!(pure_core.keys, [9]);
    }

    #[test]
    fn a_key_no_call_claimed_fails_its_candidate() {
        let raw = [RawCandidate {
            tweet_id: TweetId(1),
            request_author_id: None,
        }];
        let plan = HydrationPlan::new(SafetyLevel::FilterAll, Hydrators::empty());

        let unmerged = Store::new(&plan, RequestFacts::default(), &raw, RetweetMerge::Unmerged);
        assert_eq!(unmerged.tweet_miss(TweetId(1)), Some(Cause::Failed));
        let candidate = unmerged.candidate(&unmerged.rows[0], 0, TweetId(1), AuthorId(10));
        assert_eq!(candidate.failed, Hydrators::of(Hydrator::PureCore));
        assert_eq!(
            unmerged.unclaimed_keys_by_label(unmerged.unclaimed_keys()),
            HashMap::from([(Hydrator::PureCore.spec().label(), 1)])
        );

        let mut store = Store::new(&plan, RequestFacts::default(), &raw, RetweetMerge::Merged);
        let call = store.next_call().unwrap();
        let retweet = PureCore {
            author_id: AuthorId(10),
            source_tweet_id: Some(TweetId(5)),
            source_author_id: Some(AuthorId(20)),
            is_reply: false,
            reply_to: None,
        };
        let cores =
            HydrationBatch::from_results([1], HashMap::from([(1, Ok::<_, ()>(Some(retweet)))]));
        store.land(&call, Reply::TesPureCoreData(cores));
        let source = &store.rows[1];
        for _ in 0..2 {
            let candidate = store.candidate(source, 1, TweetId(5), AuthorId(20));
            assert_eq!(candidate.failed, Hydrators::of(Hydrator::PureCore));
        }
        assert_eq!(
            store.unclaimed_keys_by_label(store.unclaimed_keys()),
            HashMap::from([(Hydrator::PureCore.spec().label(), 1)])
        );
    }

    #[tokio::test]
    async fn failed_ids_reports_exactly_the_candidates_each_node_flags() {
        use ConversationControlArm::{Co, Subscribers};
        use SafetyLevel::{TimelineHome, TimelineHomeHydration};
        let world = || {
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .authors(&[10, 20])
        };
        let rows = [
            ("healthy home", TimelineHome, world(), vec![], vec![]),
            (
                "healthy home hydration",
                TimelineHomeHydration,
                world(),
                vec![],
                vec![],
            ),
            (
                "failed pure core",
                TimelineHome,
                world().fault(Source::TesPureCoreData, Fault::Fails),
                vec![],
                vec![(TweetId(1), tweet_failed()), (TweetId(2), tweet_failed())],
            ),
            (
                "incomplete author",
                TimelineHome,
                world().user(
                    10,
                    GizmoduckUserResult {
                        response_state: Some(UserResponseState::Failed),
                        ..suspended()
                    },
                ),
                vec![],
                vec![(
                    TweetId(1),
                    Unresolved {
                        lookup: Lookup::Author,
                        cause: Cause::Failed,
                    },
                )],
            ),
            (
                "failed author-keyed select",
                TimelineHome,
                world().fail_graph(Graph::Mutes),
                vec![1, 2],
                vec![],
            ),
            (
                "failed blocked-by select",
                TimelineHomeHydration,
                world().fail_graph(Graph::Blocks),
                vec![1, 2],
                vec![],
            ),
            (
                "failed tweet row",
                TimelineHome,
                world().fail_key(Source::TesTweetForVisibility, 1),
                vec![],
                vec![(TweetId(1), tweet_failed())],
            ),
            (
                "failed label lookup",
                TimelineHome,
                world().fail_key(Source::SafetyLabels, 1),
                vec![1],
                vec![],
            ),
            (
                "failed exclusive select",
                TimelineHome,
                world()
                    .tweet_features(1, exclusive_tweet())
                    .fail_graph(Graph::SuperFollows),
                vec![1],
                vec![],
            ),
            (
                "failed root-edge select",
                TimelineHomeHydration,
                world()
                    .control(1, control(Subscribers, 30, &[]))
                    .fail_graph(Graph::SuperFollows),
                vec![1],
                vec![],
            ),
            (
                "failed conversation-control row",
                TimelineHomeHydration,
                world().fail_key(Source::TesConversationControl, 1),
                vec![1],
                vec![],
            ),
            (
                "failed country lookup",
                TimelineHomeHydration,
                world()
                    .control(1, control(Co, 30, &["us"]))
                    .control(2, control(Co, 30, &[]))
                    .fault(Source::ViewerCountry, Fault::Fails),
                vec![1],
                vec![],
            ),
            (
                "failed viewer",
                TimelineHome,
                world().fault(Source::GizmoduckViewer, Fault::Fails),
                vec![1, 2],
                vec![],
            ),
            (
                "failed article lifecycle",
                TimelineHomeHydration,
                world()
                    .tweet_features(1, article_tweet(70))
                    .fault(Source::ArticleLifecycle, Fault::Fails),
                vec![1],
                vec![],
            ),
        ];
        let raw = [raw(1, Some(10)), raw(2, Some(20))];
        for (name, level, sources, failed, unresolved) in rows {
            let hydrated = executor(sources, level, Some(VIEWER)).hydrate(&raw).await;
            assert_eq!(
                (hydrated.failed_ids, hydrated.unresolved),
                (ids(&failed), unresolved.into_iter().collect()),
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn each_candidate_carries_the_nodes_that_failed_for_it() {
        use ConversationControlArm::MyNetwork;
        use Hydrator::{
            Blocks, MuteRetweets, Mutes, RootFollowsViewer, RootFollowsViewerSecondDegree,
        };
        use SafetyLevel::{TimelineHome, TimelineHomeHydration};
        let world = || {
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .authors(&[10, 20])
        };
        let relationships = Hydrators::of(Blocks).with(Mutes);
        let rows = [
            (
                "failed tweet row",
                TimelineHome,
                Some(VIEWER),
                world()
                    .tweet_features(2, exclusive_tweet())
                    .fail_key(Source::TesTweetForVisibility, 1),
                [Err(tweet_failed()), Ok(Hydrators::empty())],
            ),
            (
                "failed root edge on a MyNetwork reply",
                TimelineHomeHydration,
                Some(VIEWER),
                world()
                    .control(1, control(MyNetwork, 30, &[]))
                    .fail_graph(Graph::Follows),
                [
                    Ok(Hydrators::of(RootFollowsViewer).with(RootFollowsViewerSecondDegree)),
                    Ok(Hydrators::empty()),
                ],
            ),
            (
                "failed pure core, authors from the request",
                TimelineHome,
                Some(VIEWER),
                world().fault(Source::TesPureCoreData, Fault::Fails),
                [Err(tweet_failed()); 2],
            ),
            (
                "failed relationships select on a retweet and an original",
                TimelineHome,
                Some(VIEWER),
                world().retweet(1, 10, 5, Some(30)).fail_graph(Graph::Mutes),
                [Ok(relationships.with(MuteRetweets)), Ok(relationships)],
            ),
        ];
        let raw = [raw(1, Some(10)), raw(2, Some(20))];
        for (name, level, viewer_id, sources, expected) in rows {
            let hydrated = executor(sources, level, viewer_id).hydrate(&raw).await;
            assert_eq!(hydrated.failed_nodes, expected, "{name}");
        }
    }

    #[tokio::test]
    async fn safety_labels_carry_only_the_tweets_whose_labels_were_found() {
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 30)
            .labels(2, Default::default())
            .fail_key(Source::SafetyLabels, 1);
        let raw = [raw(1, None), raw(2, None), raw(3, None)];
        let hydrated = executor(sources, SafetyLevel::TimelineHome, None)
            .hydrate(&raw)
            .await;
        assert_eq!(
            hydrated
                .safety_labels
                .keys()
                .copied()
                .collect::<HashSet<_>>(),
            ids(&[2])
        );
    }

    #[tokio::test]
    async fn authors_share_one_key() {
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 10)
            .authors(&[10]);
        let raw = [raw(1, None), raw(2, None)];
        let scenario = executor(sources, SafetyLevel::TimelineHome, None);
        let sources = scenario.sources();
        let hydrated = scenario.hydrate(&raw).await;
        assert_eq!(sources.keys(Source::GizmoduckAuthor), [vec![10]]);
        assert_eq!(hydrated.candidates.len(), 2);
        assert!(
            hydrated
                .candidates
                .iter()
                .all(|c| c.author.id == 10 && !c.author.features.is_suspended)
        );
        assert!(hydrated.unresolved.is_empty());
        assert!(hydrated.failed_ids.is_empty());
    }

    #[tokio::test]
    async fn repeated_ids_share_the_first_occurrences_resolution() {
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .user(10, suspended());
        let raw = [raw(1, Some(10)), raw(1, Some(20)), raw(1, None)];
        let hydrated = executor(sources, SafetyLevel::TimelineHome, None)
            .hydrate(&raw)
            .await;
        assert_eq!(
            hydrated
                .candidates
                .iter()
                .map(|c| (c.author.id, c.author.features.is_suspended))
                .collect::<Vec<_>>(),
            [(10, true); 3]
        );
        assert!(hydrated.failed_ids.is_empty());
        assert!(hydrated.unresolved.is_empty());
    }

    #[tokio::test]
    async fn a_failed_viewer_call_fails_both_viewer_nodes_unverified() {
        use crate::hydration::plan::HydrationPlan;
        use xai_core_entities::entities::{Label, Labels};
        use xai_x_thrift::user_labels::LabelValue;
        let viewer_nodes = Hydrators::of(Hydrator::ViewerSafety).with(Hydrator::ViewerLabels);
        let labeled = GizmoduckUser {
            labels: Labels {
                labels: vec![Label {
                    label_value: LabelValue::AGE_VERIFIED_18.0,
                    created_at_msec: 0,
                }],
            },
            ..Default::default()
        };
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .viewer(VIEWER, labeled)
            .fault(Source::GizmoduckViewer, Fault::Fails);
        let level = SafetyLevel::TimelineHomeHydration;
        let plan = HydrationPlan::new(level, viewer_nodes);
        let hydrated = executor(sources, level, Some(VIEWER))
            .hydrate_with_plan(&plan, &[raw(1, None)])
            .await;
        assert_eq!(hydrated.candidates[0].failed, viewer_nodes);
        assert_eq!(
            hydrated.viewer_features.viewer,
            Viewer::LoggedIn {
                id: VIEWER,
                profile: ViewerProfile::default(),
                has_age_verified_18_label: false,
            }
        );
    }

    #[tokio::test]
    async fn only_retweeters_are_asked_for_the_mute_retweets_edge() {
        let relationships = |authors: &[u64], retweeters: &[u64]| {
            vec![
                EdgeQuery::forward(Graph::Blocks, authors.to_vec()),
                EdgeQuery::forward(Graph::Mutes, authors.to_vec()),
                EdgeQuery::forward(Graph::MuteRetweets, retweeters.to_vec()),
            ]
        };
        let sources = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .tweet(2, 30)
            .tweet(5, 20);
        let scenario = executor(sources, SafetyLevel::TimelineHome, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged);
        scenario.hydrate(&[raw(1, None), raw(2, None)]).await;
        assert_eq!(
            scenario.sources().selects(),
            [relationships(&[10, 20, 30], &[10])]
        );

        let originals = InMemorySources::default().tweet(2, 30);
        let scenario = executor(originals, SafetyLevel::TimelineHome, Some(VIEWER));
        let originals = scenario.sources();
        scenario.hydrate(&[raw(2, None)]).await;
        assert_eq!(originals.selects(), [relationships(&[30], &[])]);
    }

    #[tokio::test]
    async fn exclusive_edges_dedup_conversation_authors() {
        let sources = || {
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .tweet(3, 40)
                .authors(&[10, 20, 40])
                .tweet_features(1, exclusive_tweet())
                .tweet_features(2, exclusive_tweet())
                .edge(Graph::SuperFollows, VIEWER, 30)
        };
        let raw = [raw(1, None), raw(2, None), raw(1, None), raw(3, Some(40))];
        for viewer_id in [Some(VIEWER), None] {
            let sources = sources();
            let scenario = executor(sources, SafetyLevel::TimelineHome, viewer_id);
            let sources = scenario.sources();
            let hydrated = scenario.hydrate(&raw).await;
            assert_eq!(sources.keys(Source::TesPureCoreData), [vec![1, 2, 3]]);
            assert_eq!(sources.keys(Source::TesTweetForVisibility), [vec![1, 2, 3]]);
            let exclusive = (Some(30), viewer_id.is_some());
            assert_eq!(
                hydrated
                    .candidates
                    .iter()
                    .map(|c| (
                        c.post.tweet_features.exclusive_conversation_author_id,
                        c.edges.contains(Hydrator::SuperFollowsExclusive)
                    ))
                    .collect::<Vec<_>>(),
                [exclusive, exclusive, exclusive, (None, false)]
            );
            let super_follows: Vec<Vec<u64>> = sources
                .selects()
                .into_iter()
                .flatten()
                .filter(|query| query.graph == Graph::SuperFollows)
                .map(|query| query.destination_ids)
                .collect();
            let expected: &[Vec<u64>] = if viewer_id.is_some() {
                &[vec![30]]
            } else {
                &[]
            };
            assert_eq!(super_follows, expected);
        }
    }
}
