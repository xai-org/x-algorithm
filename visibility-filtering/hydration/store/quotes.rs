use super::edges::edge_key;
use super::keys::PairKey;
use super::{RequestRow, Store};
use crate::hydration::fetcher::Fetcher;
use crate::hydration::hydrator::{EdgeKey, UserPair};
use crate::hydration::inventory::{classify, Answer};
use crate::hydration::relation::{quoting_author, Related, Relation};
use crate::hydration::sources::source;
use crate::hydration::{Cause, Hydrator, Hydrators, Lookup, QuoteEntry, QuotedAuthor, Unresolved};
use crate::models::{
    AuthorFeatures, AuthorId, EdgeSet, Quote, QuoteLink, TweetId, UserCandidate, UserEntity,
};
use rustc_hash::FxHashMap;
use xai_core_entities::entities::QuotedTweet;

#[derive(Default)]
pub(super) struct Quotes {
    entries: Vec<QuoteEntry>,
}

impl Quotes {
    pub(super) fn new(mut entries: Vec<QuoteEntry>) -> Self {
        entries.sort_unstable();
        entries.dedup();
        Self { entries }
    }

    pub(super) fn is_inner(&self, tweet_id: TweetId) -> bool {
        self.entries.iter().any(|quote| quote.inner == tweet_id)
    }

    pub(super) fn outers_of(&self, inner: TweetId) -> impl Iterator<Item = TweetId> + '_ {
        self.entries
            .iter()
            .filter(move |quote| quote.inner == inner)
            .map(|quote| quote.outer)
    }

    pub(super) fn quoted_author(
        &self,
        quoted_tweets: &Fetcher<QuotedTweet>,
        carrier: impl Fn(TweetId) -> TweetId,
        inner: TweetId,
    ) -> Result<AuthorId, Cause> {
        let named = self.outers_of(inner).find_map(|outer| {
            quoted_tweets
                .get(carrier(outer).0)
                .filter(|quoted| quoted.tweet_id == inner.0 && quoted.user_id != 0)
        });
        match named {
            Some(quoted) => Ok(AuthorId(quoted.user_id)),
            None if self
                .outers_of(inner)
                .any(|outer| quoted_tweets.is_incomplete(carrier(outer).0)) =>
            {
                Err(Cause::Failed)
            }
            None => Err(Cause::NotFound),
        }
    }
}

impl Store<'_> {
    pub(super) fn quote_outers(&self) -> Vec<(usize, Related)> {
        self.quotes
            .entries
            .iter()
            .filter_map(|quote| {
                let parent = self
                    .rows
                    .iter()
                    .position(|row| row.tweet_id() == Some(quote.inner))?;
                let related = Related {
                    tweet_id: quote.outer,
                    author: None,
                };
                Some((parent, related))
            })
            .collect()
    }

    fn paired_rows(&self) -> impl Iterator<Item = (&RequestRow, TweetId)> {
        self.paired
            .iter()
            .filter_map(|&(parent, outer)| Some((self.rows.get(parent)?, outer)))
    }

    fn quoting_author(&self, outer: TweetId) -> Option<AuthorId> {
        self.request_fetcher::<source::TesPureCoreData>()
            .get(outer.0)
            .and_then(quoting_author)
    }

    pub(super) fn quote_carrier_for_lookup(&self, outer: TweetId) -> Option<TweetId> {
        let pure_cores = self.request_fetcher::<source::TesPureCoreData>();
        match pure_cores.get(outer.0) {
            Some(core) => Some(core.source_tweet_id.unwrap_or(outer)),
            None if self.is_on(Relation::QuoteOuter)
                && matches!(
                    pure_cores.answer(outer.0),
                    Answer::Unclaimed | Answer::Unanswered
                ) =>
            {
                None
            }
            None => Some(outer),
        }
    }

    fn quote_carrier(&self, outer: TweetId) -> TweetId {
        self.source_tweet_id(outer).unwrap_or(outer)
    }

    pub(super) fn quote_pair(
        &self,
        parent: &RequestRow,
        outer: TweetId,
        ask: impl FnOnce(AuthorId, AuthorId) -> PairKey,
    ) -> PairKey {
        let (Some(quoted), Some(quoting)) = (parent.author, self.quoting_author(outer)) else {
            return PairKey::InputFailed;
        };
        if quoted == quoting {
            return PairKey::Unasked;
        }
        ask(quoted, quoting)
    }

    fn pair_key(&self, node: Hydrator, parent: &RequestRow, outer: TweetId) -> PairKey {
        self.quote_pair_key(node, parent, outer)
    }

    pub(super) fn for_each_asked_pair(&self, node: Hydrator, mut each: impl FnMut(UserPair)) {
        for (parent, outer) in self.paired_rows() {
            if let PairKey::Asked(asked) = self.pair_key(node, parent, outer) {
                each(asked);
            }
        }
    }

    fn asked_pairs(&self, node: Hydrator) -> Vec<UserPair> {
        let mut pairs = Vec::new();
        self.for_each_asked_pair(node, |pair| pairs.push(pair));
        pairs.sort_unstable_by_key(|pair| (pair.source, pair.destination));
        pairs.dedup();
        pairs
    }

    pub(super) fn claim_quote_pairs(&mut self, nodes: Hydrators) -> Vec<(u64, Vec<u64>)> {
        let mut claimed: Vec<(u64, Vec<u64>)> = Vec::new();
        for node in nodes.iter() {
            let edges = self
                .asked_pairs(node)
                .into_iter()
                .filter_map(|pair| edge_key(node, pair))
                .collect();
            let Some(fetcher) = self.edge_fetcher_mut(node) else {
                continue;
            };
            for pair in fetcher.claim(edges).into_iter().map(|edge| edge.pair) {
                match claimed.last_mut() {
                    Some((source, destinations)) if *source == pair.source => {
                        destinations.push(pair.destination);
                    }
                    _ => claimed.push((pair.source, vec![pair.destination])),
                }
            }
        }
        claimed
    }

    pub(super) fn count_pair_candidates(
        &self,
        nodes: Hydrators,
        counts: &mut FxHashMap<u64, usize>,
    ) {
        for node in nodes.iter().filter(|node| node.is_quote_pair_edge()) {
            self.for_each_asked_pair(node, |asked| {
                if let Some(count) = counts.get_mut(&asked.destination) {
                    *count += 1;
                }
            });
        }
    }

    pub(super) fn quoted(&self) -> FxHashMap<QuoteEntry, QuotedAuthor> {
        self.paired_rows()
            .filter_map(|(parent, outer)| {
                let inner = parent.tweet_id()?;
                let quote = QuoteEntry { inner, outer };
                Some((quote, self.quoted_entry(parent, inner, outer)))
            })
            .collect()
    }

    fn quoted_entry(&self, parent: &RequestRow, inner: TweetId, outer: TweetId) -> QuotedAuthor {
        let author_id = match self.existence_miss(Hydrator::PureCore, inner.0) {
            Some(Cause::Failed) => {
                return QuotedAuthor::Unresolved(Unresolved {
                    lookup: Lookup::Tweet,
                    cause: Cause::Failed,
                });
            }
            Some(Cause::NotFound) => match self.quotes.quoted_author(
                self.request_fetcher::<source::TesQuotedTweet>(),
                |outer| self.quote_carrier(outer),
                inner,
            ) {
                Ok(author_id) => author_id,
                Err(cause) => {
                    return QuotedAuthor::Unresolved(Unresolved {
                        lookup: Lookup::Tweet,
                        cause,
                    });
                }
            },
            None => match parent.author {
                Some(author_id) => author_id,
                None => {
                    return QuotedAuthor::Unresolved(Unresolved {
                        lookup: Lookup::Tweet,
                        cause: Cause::Failed,
                    });
                }
            },
        };
        let mut failed = Hydrators::empty();
        let user = match self.existence_miss(Hydrator::AuthorSafety, author_id.get()) {
            Some(Cause::Failed) => {
                return QuotedAuthor::Unresolved(Unresolved {
                    lookup: Lookup::Author,
                    cause: Cause::Failed,
                });
            }
            Some(Cause::NotFound) => UserEntity {
                id: author_id.get(),
                features: AuthorFeatures {
                    is_erased: true,
                    ..AuthorFeatures::default()
                },
                ..UserEntity::default()
            },
            None => {
                if self.node_failed(Hydrator::AuthorSafety, author_id.get()) {
                    failed = failed.with(Hydrator::AuthorSafety);
                }
                self.author(author_id)
            }
        };
        let mut edges = EdgeSet::default();
        for node in [Hydrator::Blocks, Hydrator::Mutes, Hydrator::Follows] {
            if !self.callable.contains(node) {
                continue;
            }
            let Some(key) = self.row_key(node, parent) else {
                continue;
            };
            if self.edge_holds(node, key) == Some(true) {
                edges = edges.with(node);
            }
            if self.node_failed(node, key) {
                failed = failed.with(node);
            }
        }
        let mut pair_edges = EdgeSet::default();
        for node in self
            .callable
            .iter()
            .filter(|node| node.is_quote_pair_edge())
        {
            let (Some(fetcher), Some(edge)) = (self.edge_fetcher(node), node.edge()) else {
                continue;
            };
            let holds = match self.pair_key(node, parent, outer) {
                PairKey::Asked(pair) => {
                    let asked = EdgeKey { edge, pair };
                    if classify(self.stake(node), fetcher.answer(asked)).fails_node() {
                        failed = failed.with(node);
                    }
                    fetcher.get(asked).copied().unwrap_or_default()
                }
                PairKey::Unasked => false,
                PairKey::InputFailed => {
                    failed = failed.with(node);
                    false
                }
            };
            if holds {
                pair_edges = pair_edges.with(node);
            }
        }
        QuotedAuthor::Resolved(UserCandidate {
            user,
            edges,
            quote: self.quoting_author(outer).map(|quoting| Quote {
                link: QuoteLink {
                    outer,
                    quoting_author: quoting.get(),
                },
                pair_edges,
            }),
            failed,
        })
    }

    fn node_failed(&self, node: Hydrator, key: u64) -> bool {
        self.answer(node, key)
            .is_some_and(|answer| classify(self.stake(node), answer).fails_node())
    }
}
