pub mod batch;
pub(crate) mod decode;
pub(crate) mod demand;
pub(crate) mod execute;
pub(crate) mod fallback_cache;
mod fetcher;
mod hydrator;
pub(crate) mod inventory;
pub mod metrics;
pub(crate) mod plan;
mod relation;
pub(crate) mod sources;
mod store;
#[cfg(test)]
mod test_harness;

use crate::metrics::RequestMetrics;
use crate::models::{
    AuthorId, Deletion, EdgeSet, Evaluation, PostCandidate, RawCandidate, RequestFacts,
    RetweetMerge, SafetyLabelMap, TweetId, UserCandidate, UserEntity, ViewerFeatures,
};
pub(crate) use decode::author::AuthorNotFound;
pub(crate) use decode::author::fallback_cache as author_fallback_cache;
pub(crate) use decode::tweet::tweet_fallback_cache;
use decode::viewer::ViewerState;
use fallback_cache::FallbackCaches;
#[cfg(test)]
pub(crate) use fetcher::FetcherId;
pub(crate) use hydrator::RequestRows;
pub use hydrator::{Hydrator, Hydrators};
#[cfg(test)]
pub(crate) use inventory::Stake;
#[cfg(test)]
pub(crate) fn nodes_matching_stake(pred: impl Fn(Stake) -> bool) -> Hydrators {
    Hydrator::VARIANTS
        .iter()
        .copied()
        .filter(|node| pred(node.spec().declared))
        .fold(Hydrators::empty(), |set, node| set.with(node))
}
#[cfg(test)]
pub(crate) fn fetchers_matching_stake(pred: impl Fn(Stake) -> bool) -> Vec<FetcherId> {
    let mut fetchers = Vec::new();
    for node in Hydrator::VARIANTS.iter().copied() {
        if pred(node.spec().declared) {
            let fetcher = node.spec().fetcher();
            if !fetchers.contains(&fetcher) {
                fetchers.push(fetcher);
            }
        }
    }
    fetchers
}
pub(crate) use plan::{HydrationPlan, SafetyLabelQuery};
#[cfg(test)]
pub(crate) use relation::Relation;
use rustc_hash::FxHashMap;
use std::time::Duration;
use strum::VariantArray;

pub(crate) const HYDRATION_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_CALLER_BUDGET: Duration = Duration::from_secs(1);
pub(crate) const BEST_EFFORT_HYDRATION_TIMEOUT: Duration = Duration::from_millis(100);
pub(crate) use xai_visibility_common::deadline::INBOUND_ALLOWANCE;

const _: () = {
    assert!(HYDRATION_TIMEOUT.as_nanos() >= MAX_CALLER_BUDGET.as_nanos());
    assert!(BEST_EFFORT_HYDRATION_TIMEOUT.as_nanos() < HYDRATION_TIMEOUT.as_nanos());
    assert!(INBOUND_ALLOWANCE.as_nanos() < BEST_EFFORT_HYDRATION_TIMEOUT.as_nanos());
};

pub(crate) fn request_context(
    entered: tokio::time::Instant,
    grpc_timeout: Option<Duration>,
) -> xai_x_rpc::CallContext {
    let deadline = grpc_timeout
        .and_then(|timeout| entered.checked_add(timeout.saturating_sub(INBOUND_ALLOWANCE)))
        .or_else(|| entered.checked_add(HYDRATION_TIMEOUT.saturating_sub(INBOUND_ALLOWANCE)));
    xai_x_rpc::CallContext { deadline }
}

pub(crate) struct HydrationRequest<'a> {
    facts: RequestFacts,
    raw_candidates: Vec<RawCandidate>,
    users: Vec<AuthorId>,
    quotes: Vec<QuoteEntry>,
    retweet_merge: RetweetMerge,
    fallback_caches: &'a FallbackCaches,
    country_lists: Option<&'a crate::params::CountryLists>,
    metrics: &'a RequestMetrics,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct QuoteEntry {
    pub(crate) inner: TweetId,
    pub(crate) outer: TweetId,
}

impl<'a> HydrationRequest<'a> {
    pub(crate) fn new(
        facts: RequestFacts,
        raw_candidates: Vec<RawCandidate>,
        retweet_merge: RetweetMerge,
        fallback_caches: &'a FallbackCaches,
        metrics: &'a RequestMetrics,
    ) -> Self {
        Self {
            facts,
            raw_candidates,
            users: Vec::new(),
            quotes: Vec::new(),
            retweet_merge,
            fallback_caches,
            country_lists: None,
            metrics,
        }
    }

    pub(crate) fn for_users(
        facts: RequestFacts,
        users: Vec<AuthorId>,
        fallback_caches: &'a FallbackCaches,
        metrics: &'a RequestMetrics,
    ) -> Self {
        Self {
            users,
            ..Self::new(
                facts,
                Vec::new(),
                RetweetMerge::Unmerged,
                fallback_caches,
                metrics,
            )
        }
    }

    pub(crate) fn with_quotes(mut self, quotes: Vec<QuoteEntry>) -> Self {
        self.quotes = quotes;
        self
    }

    pub(crate) fn with_country_lists(
        mut self,
        country_lists: &'a crate::params::CountryLists,
    ) -> Self {
        self.country_lists = Some(country_lists);
        self
    }
}

pub(crate) struct Hydration {
    viewer: ViewerFeatures,
    viewer_found: bool,
    viewer_state: Option<ViewerState>,
    planned: Hydrators,
    viewer_failed: Hydrators,
    tweets: FxHashMap<TweetId, HydratedTweet>,
    users: FxHashMap<AuthorId, HydratedUser>,
    quotes: FxHashMap<QuoteEntry, QuotedAuthor>,
    has_fetched_retweet_sources: bool,
}

pub(crate) enum HydratedUser {
    Resolved {
        user: UserEntity,
        edges: EdgeSet,
        failed: Hydrators,
    },
    Unresolved(Cause),
}

pub(crate) enum QuotedAuthor {
    Resolved(UserCandidate),
    Unresolved(Unresolved),
}

impl Hydration {
    pub(crate) fn viewer(&self) -> &ViewerFeatures {
        &self.viewer
    }

            pub(crate) fn viewer_found(&self) -> bool {
        self.viewer_found
    }

    pub(crate) fn planned(&self) -> Hydrators {
        self.planned
    }

    pub(crate) fn viewer_failed(&self) -> Hydrators {
        self.viewer_failed
    }

    pub(crate) fn tweet(&self, id: TweetId) -> Option<&HydratedTweet> {
        self.tweets.get(&id)
    }

    pub(crate) fn safety_labels(&self, id: TweetId) -> Option<&SafetyLabelMap> {
        self.tweet(id).and_then(HydratedTweet::safety_labels)
    }

    pub(crate) fn user(&self, id: AuthorId) -> Option<&HydratedUser> {
        self.users.get(&id)
    }

    pub(crate) fn quoted_author(
        &self,
        entry: QuoteEntry,
        reads: Hydrators,
    ) -> Option<Result<UserCandidate, Unresolved>> {
        match self.quotes.get(&entry)? {
            QuotedAuthor::Resolved(candidate) => Some(Ok(UserCandidate {
                user: candidate.user.clone(),
                edges: candidate.edges,
                quote: candidate.quote,
                failed: candidate.failed.intersection(reads),
            })),
            QuotedAuthor::Unresolved(reason) => Some(Err(*reason)),
        }
    }

    pub(crate) fn user_candidate(&self, id: AuthorId, reads: Hydrators) -> Option<UserCandidate> {
        let HydratedUser::Resolved {
            user,
            edges,
            failed,
        } = self.user(id)?
        else {
            return None;
        };
        Some(UserCandidate {
            user: user.clone(),
            edges: *edges,
            quote: None,
            failed: failed.intersection(reads),
        })
    }

    pub(crate) fn failed_nodes(&self, post: TweetId) -> Hydrators {
        let Some(candidate) = self.tweet(post).and_then(HydratedTweet::candidate) else {
            return Hydrators::empty();
        };
        let source = candidate
            .post
            .source_tweet_id
            .and_then(|source| self.tweet(TweetId(source))?.candidate())
            .map_or(Hydrators::empty(), |source| source.failed);
        candidate.failed.union(source)
    }

    pub(crate) fn has_fetched_retweet_sources(&self) -> bool {
        self.has_fetched_retweet_sources
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "nearly every tweet resolves, so a box would cost an allocation per tweet"
)]
pub(crate) enum HydratedTweet {
    Resolved {
        candidate: PostCandidate,
        has_safety_labels: bool,
    },
    Unresolved {
        reason: Unresolved,
        deletion: Option<Deletion>,
        safety_labels: Option<SafetyLabelMap>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Unresolved {
    pub(crate) lookup: Lookup,
    pub(crate) cause: Cause,
}

impl Unresolved {
    pub(crate) fn evaluation(self, deletion: Option<Deletion>) -> Evaluation {
        match self.cause {
            Cause::NotFound => {
                deletion.map_or(Evaluation::NotFound(self.lookup), Evaluation::Deleted)
            }
            Cause::Failed => Evaluation::Failed(self.lookup),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::IntoStaticStr, VariantArray)]
#[strum(serialize_all = "snake_case")]
pub enum Lookup {
    Tweet,
    Author,
    SharedTweet,
    SharedAuthor,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, strum::IntoStaticStr, VariantArray,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum Cause {
    NotFound,
    Failed,
}

impl HydratedTweet {
    pub(crate) fn candidate(&self) -> Option<&PostCandidate> {
        match self {
            Self::Resolved { candidate, .. } => Some(candidate),
            Self::Unresolved { .. } => None,
        }
    }

    pub(crate) fn source_tweet_id(&self) -> Option<TweetId> {
        self.candidate()?.post.source_tweet_id.map(TweetId)
    }

    pub(crate) fn source_to_merge(&self) -> Option<TweetId> {
        self.candidate()
            .filter(|candidate| !candidate.failed.has_must_have())?
            .post
            .source_tweet_id
            .map(TweetId)
    }

    pub(crate) fn safety_labels(&self) -> Option<&SafetyLabelMap> {
        match self {
            Self::Resolved {
                candidate,
                has_safety_labels,
            } => has_safety_labels.then_some(&candidate.post.safety_labels),
            Self::Unresolved { safety_labels, .. } => safety_labels.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_context_budget_is_header_or_hang_guard_minus_allowance() {
        let entered = tokio::time::Instant::now();

        let header = Duration::from_millis(400);
        assert_eq!(
            request_context(entered, Some(header)).deadline,
            Some(entered + header - INBOUND_ALLOWANCE)
        );
        assert_eq!(
            request_context(entered, None).deadline,
            Some(entered + HYDRATION_TIMEOUT - INBOUND_ALLOWANCE)
        );
        assert_eq!(
            request_context(entered, Some(Duration::MAX)).deadline,
            Some(entered + HYDRATION_TIMEOUT - INBOUND_ALLOWANCE)
        );
    }
}
