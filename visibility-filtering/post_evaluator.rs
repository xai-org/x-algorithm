use crate::hydration::fallback_cache::FallbackCaches;
use crate::hydration::sources::Sources;
use crate::hydration::{HydratedTweet, Hydration, HydrationRequest, Lookup, QuoteEntry};
use crate::metrics::{self as ft_metrics, Metrics, RequestMetrics, RetweetSources, Stage};
use crate::models::{
    Evaluation, EvaluationKey, PlacedCandidate, Placement, RequestFacts, RetweetMerge, TweetId,
};
use crate::quote::{self, QuotePass, QuoteRendering, Rerendered};
use crate::rules::engine::{Admitted, AdmittedPost, AdmittedUser};
use crate::rules::{LevelSpec, QuoteEntries, RuleEngine, SafetyLevel};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::hash_map::Entry;
use std::hash::Hash;
use std::sync::Arc;
use std::time::Instant;

mod author;
mod notification;
mod retweet;

pub(crate) use retweet::hydrate_and_trace;
pub use retweet::MergeSelection;

pub struct PostBatch {
    pub(crate) facts: RequestFacts,
    pub safety_level: SafetyLevel,
    pub candidates: Vec<PlacedCandidate>,
    pub retweet_merge: RetweetMerge,
}

fn runs_quote_pass(level: SafetyLevel) -> bool {
    matches!(
        level.spec().quote_entries(),
        QuoteEntries::JudgedWithQuotePass { .. }
    )
}

impl PostBatch {
    pub(crate) fn hydration_request<'a>(
        &self,
        fallback_caches: &'a FallbackCaches,
        metrics: &'a RequestMetrics,
    ) -> HydrationRequest<'a> {
        let needs_quotes = match self.safety_level.spec() {
            LevelSpec::Posts(_) => runs_quote_pass(self.safety_level),
            LevelSpec::QuotePass { .. } | LevelSpec::Notifications { .. } => false,
        };
        let quotes = if needs_quotes {
            self.candidates
                .iter()
                .filter_map(|placed| match placed.placement {
                    Placement::InnerQuoted { outer } => Some(QuoteEntry {
                        inner: placed.tweet_id(),
                        outer,
                    }),
                    Placement::Standalone | Placement::RetweetSource => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        HydrationRequest::new(
            self.facts.clone(),
            self.candidates
                .iter()
                .map(|placed| placed.candidate)
                .collect(),
            self.retweet_merge,
            fallback_caches,
            metrics,
        )
        .with_quotes(quotes)
    }
}

#[derive(Clone)]
pub struct PostEvaluation {
    pub tweet_id: TweetId,
    pub placement: Placement,
    pub source_tweet_id: Option<TweetId>,
    pub evaluation: Evaluation,
    pub(crate) quote_pass: Option<QuotePass>,
}

impl PostEvaluation {
    pub fn key(&self) -> EvaluationKey {
        EvaluationKey {
            tweet_id: self.tweet_id,
            placement: self.placement,
        }
    }

    pub(crate) fn rerendered(&self) -> Option<&Rerendered> {
        match self.quote_pass.as_ref()?.outcome.rendering() {
            QuoteRendering::Rerendered(rerendered) => Some(rerendered),
            QuoteRendering::Served | QuoteRendering::Omitted => None,
        }
    }
}

pub struct PostEvaluator {
    sources: Arc<dyn Sources>,
    rule_engine: RuleEngine,
    fallback_caches: Arc<FallbackCaches>,
    metrics: Metrics,
}

impl PostEvaluator {
    pub(crate) fn new(
        sources: Arc<dyn Sources>,
        rule_engine: RuleEngine,
        fallback_caches: Arc<FallbackCaches>,
        metrics: Metrics,
    ) -> Self {
        Self {
            sources,
            rule_engine,
            fallback_caches,
            metrics,
        }
    }

    pub(crate) fn rule_engine(&self) -> &RuleEngine {
        &self.rule_engine
    }

    pub(crate) fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    pub(crate) async fn run<O: PostObserver>(
        &self,
        request: PostBatch,
        metrics: &RequestMetrics,
        observer: &mut O,
    ) -> (HydratedRequest, Vec<PostEvaluation>) {
        let hydrated = self.hydrate(request, metrics).await;
        let (source_ids, repeats) = match hydrated.retweet_merge {
            RetweetMerge::Unmerged => (FxHashSet::default(), false),
            RetweetMerge::Merged => retweet::collect_sources(&hydrated),
        };
        let (evaluations, sources) = self.evaluate(&hydrated, source_ids, repeats, observer);
        let mut evaluations = match hydrated.retweet_merge {
            RetweetMerge::Unmerged => evaluations,
            RetweetMerge::Merged => retweet::merge(evaluations, &sources, observer),
        };
        self.attach_quote_pass(&hydrated, &mut evaluations, metrics, observer);
        (hydrated, evaluations)
    }

    fn attach_quote_pass<O: PostObserver>(
        &self,
        hydrated: &HydratedRequest,
        evaluations: &mut [PostEvaluation],
        metrics: &RequestMetrics,
        observer: &mut O,
    ) {
        if !runs_quote_pass(hydrated.safety_level)
            || !hydrated
                .candidates
                .iter()
                .any(|placed| matches!(placed.placement, Placement::InnerQuoted { .. }))
        {
            return;
        }
        let admitted = self
            .rule_engine
            .admit(SafetyLevel::QuotedTweetRules, hydrated.hydration());
        quote::apply_pass(
            hydrated.safety_level,
            hydrated.hydration(),
            evaluations,
            |key, entry| author::judge_quoted_author(admitted.as_ref(), key, entry, observer),
            &metrics.at_level(SafetyLevel::QuotedTweetRules),
        );
    }

    async fn hydrate(&self, request: PostBatch, metrics: &RequestMetrics) -> HydratedRequest {
        let started = Instant::now();
        let plan = self.rule_engine.plan(request.safety_level);
        let hydration = plan
            .hydrate(
                &*self.sources,
                request
                    .hydration_request(&self.fallback_caches, metrics)
                    .with_country_lists(self.rule_engine.country_lists()),
            )
            .await;
        let hydrated_at = Instant::now();
        let retweet_sources = if request.retweet_merge == RetweetMerge::Unmerged {
            RetweetSources::NoSource
        } else if hydration.has_fetched_retweet_sources() {
            RetweetSources::Fetched
        } else if request.candidates.iter().any(|candidate| {
            hydration
                .tweet(candidate.tweet_id())
                .is_some_and(|tweet| tweet.source_to_merge().is_some())
        }) {
            RetweetSources::InBatch
        } else {
            RetweetSources::NoSource
        };
        ft_metrics::record_phase(
            metrics,
            Stage::Hydration,
            retweet_sources,
            hydrated_at - started,
        );
        HydratedRequest {
            safety_level: request.safety_level,
            metrics: metrics.clone(),
            retweet_sources,
            retweet_merge: request.retweet_merge,
            candidates: request.candidates,
            hydration,
        }
    }

    fn evaluate<O: PostObserver>(
        &self,
        hydrated: &HydratedRequest,
        sources: FxHashSet<TweetId>,
        repeats: bool,
        observer: &mut O,
    ) -> (Vec<PostEvaluation>, FxHashMap<TweetId, Evaluation>) {
        let evaluating = Instant::now();
        let admitted = self
            .rule_engine
            .admit(hydrated.safety_level, &hydrated.hydration);
        let mut firsts = repeats.then(FxHashMap::default);
        let mut evaluations = Vec::with_capacity(hydrated.candidates.len());
        for candidate in &hydrated.candidates {
            let key = candidate.key();
            push_once(&mut evaluations, firsts.as_mut(), key, || {
                Self::evaluate_post(hydrated, admitted.as_ref(), key, observer)
            });
        }
        let sources = sources
            .into_iter()
            .map(|source_id| {
                let key = EvaluationKey::retweet_source(source_id);
                let tweet = hydrated.hydration.tweet(source_id);
                let source = Self::evaluation(admitted.as_ref(), key, tweet, observer);
                (source_id, source)
            })
            .collect();
        ft_metrics::record_phase(
            &hydrated.metrics,
            Stage::PostHydration,
            hydrated.retweet_sources,
            evaluating.elapsed(),
        );
        (evaluations, sources)
    }

    fn evaluate_post<O: PostObserver>(
        hydrated: &HydratedRequest,
        admitted: Option<&Admitted<'_>>,
        key: EvaluationKey,
        observer: &mut O,
    ) -> PostEvaluation {
        let tweet = hydrated.hydration.tweet(key.tweet_id);
        PostEvaluation {
            tweet_id: key.tweet_id,
            placement: key.placement,
            source_tweet_id: tweet.and_then(HydratedTweet::source_tweet_id),
            evaluation: Self::evaluation(admitted, key, tweet, observer),
            quote_pass: None,
        }
    }

    fn evaluation<O: PostObserver>(
        admitted: Option<&Admitted<'_>>,
        key: EvaluationKey,
        tweet: Option<&HydratedTweet>,
        observer: &mut O,
    ) -> Evaluation {
        let EvaluationKey {
            tweet_id,
            placement,
        } = key;
        match tweet {
            Some(HydratedTweet::Unresolved {
                reason, deletion, ..
            }) => reason.evaluation(*deletion),
            Some(HydratedTweet::Resolved { .. }) | None => admitted
                .and_then(|admitted| admitted.post(tweet_id, placement))
                .map_or(Evaluation::Failed(Lookup::Tweet), |post| {
                    observer.judge(key, &post)
                }),
        }
    }
}

fn push_once<K: Hash + Eq, V: Clone>(
    answers: &mut Vec<V>,
    firsts: Option<&mut FxHashMap<K, usize>>,
    key: K,
    answer: impl FnOnce() -> V,
) {
    let first = firsts.and_then(|firsts| match firsts.entry(key) {
        Entry::Occupied(first) => answers.get(*first.get()).cloned(),
        Entry::Vacant(slot) => {
            slot.insert(answers.len());
            None
        }
    });
    answers.push(first.unwrap_or_else(answer));
}

pub(crate) trait PostObserver {
    #[inline]
    fn judge(&mut self, _: EvaluationKey, post: &AdmittedPost<'_>) -> Evaluation {
        post.evaluate()
    }

    #[inline]
    fn judge_quote_author(&mut self, _: EvaluationKey, author: &AdmittedUser<'_>) -> Evaluation {
        author.evaluate()
    }

    #[inline]
    fn select(&mut self, _: EvaluationKey, _: MergeSelection) {}
}

pub(crate) struct NoTrace;

impl PostObserver for NoTrace {}

pub(crate) struct HydratedRequest {
    safety_level: SafetyLevel,
    metrics: RequestMetrics,
    retweet_sources: RetweetSources,
    retweet_merge: RetweetMerge,
    candidates: Vec<PlacedCandidate>,
    hydration: Hydration,
}

impl HydratedRequest {
    pub(crate) fn hydration(&self) -> &Hydration {
        &self.hydration
    }

    pub(crate) fn viewer(&self) -> &crate::models::RequestViewer {
        self.hydration.viewer().facts.viewer()
    }

    #[cfg(test)]
    pub(crate) fn into_hydration(self) -> Hydration {
        self.hydration
    }

    pub(crate) fn requested_ids(&self) -> impl ExactSizeIterator<Item = TweetId> + '_ {
        self.candidates.iter().map(|placed| placed.tweet_id())
    }
}

#[cfg(test)]
mod tests;
