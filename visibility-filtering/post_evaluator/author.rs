use super::{PostEvaluator, PostObserver};
use crate::hydration::{
    Cause, HydratedUser, Hydration, HydrationRequest, Hydrator, Hydrators, Lookup, QuoteEntry,
    Unresolved,
};
use crate::metrics::RequestMetrics;
use crate::models::{AuthorId, Evaluation, EvaluationKey, RequestFacts};
use crate::rules::engine::Admitted;
use crate::rules::SafetyLevel;
use std::collections::HashMap;

const VIEWER_LOOKUPS: Hydrators = Hydrators::of(Hydrator::ViewerProfile)
    .with(Hydrator::ViewerLabels)
    .with(Hydrator::ViewerNotificationFilters);

pub(super) fn viewer_lookup_failed(hydration: &Hydration) -> bool {
    !hydration
        .viewer_failed()
        .intersection(VIEWER_LOOKUPS)
        .is_empty()
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum AuthorJudgement {
    Judged(Evaluation),
    Unresolved(Unresolved),
}

impl AuthorJudgement {
    fn judged(evaluation: Evaluation, failed: Hydrators) -> Self {
        Self::Judged(match evaluation {
            Evaluation::Complete {
                verdict,
                fail_open_defaults,
            } if !failed.is_empty() => Evaluation::Partial {
                verdict,
                fail_open_defaults,
            },
            evaluation @ (Evaluation::Complete { .. }
            | Evaluation::Partial { .. }
            | Evaluation::NotFound(_)
            | Evaluation::Deleted(_)
            | Evaluation::Failed(_)) => evaluation,
        })
    }

    pub(crate) fn evaluation(&self) -> Option<Evaluation> {
        match self {
            Self::Judged(evaluation) => Some(evaluation.clone()),
            Self::Unresolved(Unresolved {
                lookup,
                cause: Cause::Failed,
            }) => Some(Evaluation::Failed(*lookup)),
            Self::Unresolved(Unresolved {
                cause: Cause::NotFound,
                ..
            }) => None,
        }
    }
}

pub(super) fn judge_quoted_author<O: PostObserver>(
    admitted: Option<&Admitted<'_>>,
    key: EvaluationKey,
    entry: QuoteEntry,
    observer: &mut O,
) -> AuthorJudgement {
    match admitted.and_then(|admitted| admitted.quoted_author(entry)) {
        Some(Ok(author)) => AuthorJudgement::judged(
            observer.judge_quote_author(key, &author),
            author.user_candidate().failed,
        ),
        Some(Err(reason)) => AuthorJudgement::Unresolved(reason),
        None => AuthorJudgement::Unresolved(Unresolved {
            lookup: Lookup::Tweet,
            cause: Cause::Failed,
        }),
    }
}

impl PostEvaluator {
    pub(super) async fn evaluate_users(
        &self,
        level: SafetyLevel,
        facts: &RequestFacts,
        users: Vec<AuthorId>,
        metrics: &RequestMetrics,
    ) -> HashMap<AuthorId, Option<Evaluation>> {
        if users.is_empty() {
            return HashMap::new();
        }
        let facts = facts.clone();
        let hydration = self
            .rule_engine
            .plan(level)
            .hydrate(
                &*self.sources,
                HydrationRequest::for_users(facts, users.clone(), &self.fallback_caches, metrics),
            )
            .await;
        let viewer_failed = viewer_lookup_failed(&hydration);
        let admitted = self.rule_engine.admit(level, &hydration);
        users
            .into_iter()
            .map(|id| {
                let result = match (&admitted, hydration.user(id)) {
                    _ if viewer_failed => None,
                    (_, Some(HydratedUser::Unresolved(Cause::NotFound))) => {
                        Some(Evaluation::NotFound(Lookup::Author))
                    }
                    (Some(admitted), _) => admitted.user(id).map(|user| user.evaluate()),
                    (None, _) => None,
                };
                (id, result)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::socialgraph_client::{EdgeFrom, EdgeQuery, Graph};
    use crate::hydration::fallback_cache::FallbackCaches;
    use crate::hydration::sources::InMemorySources;
    use crate::hydration::sources::Source;
    use crate::hydration::Hydrator;
    use crate::metrics::{Endpoint, Metrics, RequestLevel};
    use crate::models::{PlacedCandidate, Placement, RequestFacts, RetweetMerge, TweetId};
    use crate::post_evaluator::PostBatch;
    use crate::rules::fixtures::{allow, dropped};
    use crate::rules::{NoTrace, RuleEngine, SafetyLevel};
    use crate::scenario::raw;
    use std::sync::Arc;
    use xai_core_entities::entities::{
        GizmoduckUser, GizmoduckUserResult, Safety, UserResponseState,
    };
    use xai_visibility_filtering::models::FilteredReason;

    async fn evaluate_authors(
        post_evaluator: &PostEvaluator,
        request: PostBatch,
        metrics: &RequestMetrics,
    ) -> HashMap<EvaluationKey, AuthorJudgement> {
        let level = request.safety_level;
        let hydration = post_evaluator
            .rule_engine
            .plan(level)
            .hydrate(
                &*post_evaluator.sources,
                request.hydration_request(&FallbackCaches::default(), metrics),
            )
            .await;
        let admitted = post_evaluator.rule_engine.admit(level, &hydration);
        request
            .candidates
            .iter()
            .map(|placed| {
                let judgement = match placed.placement {
                    Placement::InnerQuoted { outer } => judge_quoted_author(
                        admitted.as_ref(),
                        placed.key(),
                        QuoteEntry {
                            inner: placed.tweet_id(),
                            outer,
                        },
                        &mut NoTrace,
                    ),
                    Placement::Standalone | Placement::RetweetSource => {
                        AuthorJudgement::Unresolved(Unresolved {
                            lookup: Lookup::Tweet,
                            cause: Cause::Failed,
                        })
                    }
                };
                (placed.key(), judgement)
            })
            .collect()
    }

    #[tokio::test]
    async fn the_quote_pass_fetches_a_missing_outer_and_reads_its_pair_edges_logged_out() {
        const QUOTING_AUTHOR: u64 = 30;
        let protected = || GizmoduckUserResult {
            user: Some(GizmoduckUser {
                safety: Safety {
                    is_protected: true,
                    ..Default::default()
                },
                ..Default::default()
            }),
            response_state: Some(UserResponseState::Found),
        };
        let sources = Arc::new(
            InMemorySources::default()
                .tweet(1, 20)
                .tweet(2, 21)
                .tweet(3, 22)
                .tweet(4, QUOTING_AUTHOR)
                .tweet(9, QUOTING_AUTHOR)
                .authors(&[20, QUOTING_AUTHOR])
                .user(21, protected())
                .user(22, protected())
                .user(QUOTING_AUTHOR, protected())
                .edge(Graph::Blocks, 20, QUOTING_AUTHOR)
                .edge(Graph::Follows, QUOTING_AUTHOR, 22),
        );
        let post_evaluator = PostEvaluator::new(
            Arc::clone(&sources) as _,
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        );
        let quoted = |tweet_id| PlacedCandidate {
            candidate: raw(tweet_id, None),
            placement: Placement::InnerQuoted { outer: TweetId(9) },
        };
        let authors = evaluate_authors(
            &post_evaluator,
            PostBatch {
                facts: RequestFacts::default(),
                safety_level: SafetyLevel::QuotedTweetRules,
                candidates: [1, 2, 3, 4].map(quoted).into(),
                retweet_merge: RetweetMerge::Unmerged,
                quote_pass: crate::quote::QuotePassMode::Off,
            },
            &Metrics::none().request(
                Endpoint::EvaluateTweets,
                RequestLevel::Named(SafetyLevel::QuotedTweetRules),
            ),
        )
        .await;
        let judged = |verdict| AuthorJudgement::Judged(Evaluation::complete(verdict));
        assert_eq!(
            authors,
            HashMap::from([
                (
                    quoted(1).key(),
                    judged(dropped(
                        FilteredReason::AuthorBlockViewer,
                        "quoted_author_blocks_quoting_author/drop/author_block_viewer"
                    ))
                ),
                (
                    quoted(2).key(),
                    judged(dropped(
                        FilteredReason::AuthorIsProtected,
                        "protected_quoted_author/drop"
                    ))
                ),
                (quoted(3).key(), judged(allow())),
                (quoted(4).key(), judged(allow())),
            ])
        );
        assert_eq!(
            sources.keys(Source::TesPureCoreData),
            [vec![1, 2, 3, 4], vec![9]]
        );
        let sourced = |graph, source_id, destination_ids| EdgeQuery {
            from: EdgeFrom::User(source_id),
            ..EdgeQuery::forward(graph, destination_ids)
        };
        let mut selects = sources.selects();
        selects.sort_by_key(|queries| queries.first().map(|query| <&str>::from(query.graph)));
        assert_eq!(
            selects,
            [
                vec![
                    sourced(Graph::Blocks, 20, vec![QUOTING_AUTHOR]),
                    sourced(Graph::Blocks, 21, vec![QUOTING_AUTHOR]),
                    sourced(Graph::Blocks, 22, vec![QUOTING_AUTHOR]),
                ],
                vec![sourced(Graph::Follows, QUOTING_AUTHOR, vec![21, 22])],
            ]
        );
    }

    #[tokio::test]
    async fn a_failed_outer_fails_only_its_quotes_pair_nodes() {
        let sources = InMemorySources::default()
            .tweet(1, 20)
            .tweet(2, 20)
            .tweet(8, 30)
            .authors(&[20, 30])
            .fail_key(Source::TesPureCoreData, 9);
        let post_evaluator = PostEvaluator::new(
            Arc::new(sources),
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        );
        let quoted = |tweet_id, outer| PlacedCandidate {
            candidate: raw(tweet_id, None),
            placement: Placement::InnerQuoted {
                outer: TweetId(outer),
            },
        };
        let batch = || PostBatch {
            facts: RequestFacts::logged_in(50),
            safety_level: SafetyLevel::QuotedTweetRules,
            candidates: vec![quoted(1, 8), quoted(2, 9)],
            retweet_merge: RetweetMerge::Unmerged,
            quote_pass: crate::quote::QuotePassMode::Off,
        };
        let authors = evaluate_authors(
            &post_evaluator,
            batch(),
            &Metrics::none().request(
                Endpoint::EvaluateTweets,
                RequestLevel::Named(SafetyLevel::QuotedTweetRules),
            ),
        )
        .await;
        assert_eq!(
            authors[&quoted(1, 8).key()],
            AuthorJudgement::Judged(Evaluation::complete(allow()))
        );
        assert_eq!(
            authors[&quoted(2, 9).key()],
            AuthorJudgement::Judged(Evaluation::Partial {
                verdict: allow(),
                fail_open_defaults: Hydrators::of(Hydrator::AuthorBlocksOuterAuthor),
            })
        );
        let hydration = post_evaluator
            .rule_engine
            .plan(SafetyLevel::QuotedTweetRules)
            .hydrate(
                &*post_evaluator.sources,
                batch().hydration_request(
                    &FallbackCaches::default(),
                    &Metrics::none().request(
                        Endpoint::EvaluateTweets,
                        RequestLevel::Named(SafetyLevel::QuotedTweetRules),
                    ),
                ),
            )
            .await;
        let admitted = post_evaluator
            .rule_engine
            .admit(SafetyLevel::QuotedTweetRules, &hydration)
            .unwrap();
        let author = admitted
            .quoted_author(QuoteEntry {
                inner: TweetId(2),
                outer: TweetId(9),
            })
            .unwrap()
            .unwrap();
        assert_eq!(
            author.user_candidate().failed,
            Hydrators::of(Hydrator::AuthorBlocksOuterAuthor)
                .with(Hydrator::OuterAuthorFollowsAuthor)
        );
    }
}
