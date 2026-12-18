use super::{
    all_expired, all_map_expired, hedge_chunks, source, Backends, BatchAttempt, CallContext,
    Expired, Input, SourceFetch,
};
use crate::clients::hedge::HedgePolicy;
use crate::clients::strato;
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::decode::tweet::{
    decode_tweet, decode_tweet_state, pure_core, PureCoreColumn, TweetCoreRowColumn,
    TweetRowColumn, TweetState,
};
use crate::hydration::execute::fall_back;
use crate::hydration::metrics::record_tweet_states;
use crate::models::{PureCore, TweetFeatures};
use rustc_hash::FxHashMap;
use xai_core_entities::entities::{ConversationControl, QuotedTweet};
use xai_core_entities::rpc_constants::{RpcConstants, TESRpcConstants};
use xai_strato::{encode, Bytes, StratoGrpc};
#[cfg(test)]
use {super::InMemoryCall, std::collections::HashMap, xai_core_entities::entities::PureCoreData};

const TWEET_FOR_VISIBILITY_COLUMN: &str = "tweetypie/federated/tweetForVisibility.Tweet";
const TWEET_FOR_VISIBILITY_CORE_COLUMN: &str = "tweetypie/federated/tweetForVisibilityCore.Tweet";
const TWEET_STATE_COLUMN: &str = "tweetypie/federated/tweetState.Tweet";

async fn fetch_tes_column(
    grpc: &StratoGrpc,
    column: &str,
    tweet_ids: &[u64],
) -> Vec<anyhow::Result<Bytes>> {
    let keys = tweet_ids
        .iter()
        .map(|tweet_id| (column, encode(&(*tweet_id, ()))));
    strato::fetch_each(grpc, keys, None).await
}

impl SourceFetch for source::TesPureCoreData {
    const DECIDES_EXISTENCE: bool = true;
    type Key = u64;
    type Reply = RawHydrationBatch<PureCore>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let cores = backends.tes.get_tweet_core_datas(input.keys.to_vec()).await;
        if all_map_expired(input.keys.iter().copied(), &cores) {
            return Err(Expired);
        }
        Ok(HydrationBatch::from_results_with(
            input.keys.iter().copied(),
            cores,
            |core| Hydrated::from(core).map(|core| pure_core(&core)),
        ))
    }

    fn fall_back(context: &CallContext<'_>, _: &Input<'_>, cores: Self::Reply) -> Self::Reply {
        fall_back::<PureCoreColumn>(context.metrics.plain(), context.tweet_cache, cores)
    }

    #[cfg(test)]
    type World = HashMap<u64, PureCoreData>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world).map(|core| pure_core(&core))
    }
}

async fn fetch_tweet_column(
    grpc: &StratoGrpc,
    hedge: &HedgePolicy,
    column: &str,
    input: &Input<'_>,
) -> Result<RawHydrationBatch<TweetFeatures>, Expired> {
    hedge_chunks(
        hedge,
        input.label,
        input.keys,
        TESRpcConstants::max_batch_size(),
        |chunk| async move {
            let batch = fetch_tes_column(grpc, column, chunk).await;
            let all_expired = all_expired(chunk.len(), &batch);
            BatchAttempt { batch, all_expired }
        },
        |values| tweet_batch(input.keys, values, decode_tweet),
        |chunks, attempts| {
            let mut results =
                FxHashMap::with_capacity_and_hasher(input.keys.len(), Default::default());
            for (chunk, attempt) in chunks.zip(attempts) {
                insert_tweet_results(&mut results, chunk, attempt.batch, decode_tweet);
            }
            HydrationBatch::from_hydrated(results)
        },
    )
    .await
}

impl SourceFetch for source::TesTweetForVisibility {
    const DECIDES_EXISTENCE: bool = true;
    type Key = u64;
    type Reply = RawHydrationBatch<TweetFeatures>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        fetch_tweet_column(
            &backends.tes_strato,
            &backends.tweet_for_visibility_hedge,
            TWEET_FOR_VISIBILITY_COLUMN,
            input,
        )
        .await
    }

    fn fall_back(context: &CallContext<'_>, _: &Input<'_>, tweets: Self::Reply) -> Self::Reply {
        fall_back::<TweetRowColumn>(context.metrics.plain(), context.tweet_cache, tweets)
    }

    #[cfg(test)]
    type World = HashMap<u64, TweetFeatures>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world)
    }
}

impl SourceFetch for source::TesTweetForVisibilityCore {
    const DECIDES_EXISTENCE: bool = true;
    type Key = u64;
    type Reply = RawHydrationBatch<TweetFeatures>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        fetch_tweet_column(
            &backends.tes_strato,
            &backends.tweet_for_visibility_core_hedge,
            TWEET_FOR_VISIBILITY_CORE_COLUMN,
            input,
        )
        .await
    }

    fn fall_back(context: &CallContext<'_>, _: &Input<'_>, tweets: Self::Reply) -> Self::Reply {
        fall_back::<TweetCoreRowColumn>(context.metrics.plain(), context.tweet_cache, tweets)
    }

    #[cfg(test)]
    type World = HashMap<u64, TweetFeatures>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world)
    }
}

impl SourceFetch for source::TesConversationControl {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<ConversationControl>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        hedge_chunks(
            &backends.conversation_control_hedge,
            input.label,
            input.keys,
            TESRpcConstants::max_batch_size(),
            |chunk| async move {
                let controls = backends.tes.get_conversation_controls(chunk.to_vec()).await;
                let all_expired = all_map_expired(chunk.iter().copied(), &controls);
                BatchAttempt {
                    batch: controls,
                    all_expired,
                }
            },
            |controls| HydrationBatch::from_results(input.keys.iter().copied(), controls),
            |chunks, attempts| {
                let mut results =
                    FxHashMap::with_capacity_and_hasher(input.keys.len(), Default::default());
                for (chunk, mut attempt) in chunks.zip(attempts) {
                    for &key in chunk {
                        results.entry(key).or_insert_with(|| {
                            attempt
                                .batch
                                .remove(&key)
                                .map_or(Hydrated::Unanswered, Hydrated::from)
                        });
                    }
                }
                HydrationBatch::from_hydrated(results)
            },
        )
        .await
    }

    #[cfg(test)]
    type World = HashMap<u64, ConversationControl>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world)
    }
}

impl SourceFetch for source::TesQuotedTweet {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<QuotedTweet>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let quoted = backends.tes.get_quoted_tweets(input.keys.to_vec()).await;
        if all_map_expired(input.keys.iter().copied(), &quoted) {
            return Err(Expired);
        }
        Ok(HydrationBatch::from_results(
            input.keys.iter().copied(),
            quoted,
        ))
    }

    #[cfg(test)]
    type World = HashMap<u64, QuotedTweet>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world)
    }
}

impl SourceFetch for source::TesTweetState {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<TweetState>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let values = fetch_tes_column(&backends.tes_strato, TWEET_STATE_COLUMN, input.keys).await;
        if all_expired(input.keys.len(), &values) {
            return Err(Expired);
        }
        Ok(tweet_batch(input.keys, values, decode_tweet_state))
    }

    fn count(context: &CallContext<'_>, _: &Input<'_>, states: Self::Reply) -> Self::Reply {
        record_tweet_states(context.metrics, states)
    }

    #[cfg(test)]
    type World = HashMap<u64, TweetState>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world)
    }
}

fn tweet_batch<V>(
    tweet_ids: &[u64],
    values: Vec<anyhow::Result<Bytes>>,
    decode: fn(&Bytes) -> anyhow::Result<Option<V>>,
) -> RawHydrationBatch<V> {
    let mut results = FxHashMap::with_capacity_and_hasher(tweet_ids.len(), Default::default());
    insert_tweet_results(&mut results, tweet_ids, values, decode);
    HydrationBatch::from_hydrated(results)
}

fn insert_tweet_results<V>(
    results: &mut FxHashMap<u64, Hydrated<V>>,
    tweet_ids: &[u64],
    values: Vec<anyhow::Result<Bytes>>,
    decode: fn(&Bytes) -> anyhow::Result<Option<V>>,
) {
    let mut values = values.into_iter();
    for &tweet_id in tweet_ids {
        let hydrated = match values.next() {
            Some(value) => Hydrated::from(value.and_then(|bytes| decode(&bytes))),
            None => Hydrated::Unanswered,
        };
        results.entry(tweet_id).or_insert(hydrated);
    }
}

#[cfg(test)]
mod tests {
    use crate::hydration::decode::tweet::tweet_fallback_cache;
    use crate::hydration::fallback_cache::FallbackCaches;
    use crate::hydration::sources::{Fault, InMemorySources, Source};
    use crate::hydration::test_harness::{executor, tweet_failed, VIEWER};
    use crate::hydration::{Cause, Hydrators, Lookup, Relation, Unresolved};
    use crate::models::{TweetFeatures, TweetId};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;
    use std::collections::HashMap;
    use xai_core_entities::entities::PureCoreData;

    #[tokio::test]
    async fn a_conversation_root_lookup_reads_and_writes_the_tweet_fallback_cache() {
        let nested = |author_id, conversation_id| PureCoreData {
            author_id,
            conversation_id: Some(conversation_id),
            in_reply_to_tweet_id: Some(conversation_id + 1),
            in_reply_to_user_id: Some(99),
            ..Default::default()
        };
        let sources = InMemorySources::default()
            .pure_core(1, nested(10, 100))
            .pure_core(2, nested(11, 200))
            .tweet(100, 30)
            .tweet(200, 40)
            .authors(&[10, 11, 30, 40]);
        let caches = FallbackCaches {
            tweets: Some(tweet_fallback_cache(8)),
            authors: None,
            ..FallbackCaches::default()
        };
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
            .fallback_caches(caches);
        let first = scenario
            .hydrate(&[raw(1, None), raw(2, None), raw(200, None)])
            .await;
        assert_eq!(first.failed_nodes, [Ok(Hydrators::empty()); 3]);

        let sources = scenario.sources();
        sources.break_source(Source::TesPureCoreData, Fault::Fails);
        sources.break_source(
            (Relation::ConversationRoot, Source::TesPureCoreData),
            Fault::Fails,
        );
        let second = scenario.hydrate(&[raw(100, None), raw(2, None)]).await;
        assert_eq!(second.failed_nodes, [Ok(Hydrators::empty()); 2]);
        assert_eq!(
            sources.keys((Relation::ConversationRoot, Source::TesPureCoreData)),
            [vec![100], vec![200]]
        );
    }

    #[tokio::test]
    async fn a_pure_core_not_found_is_not_served_when_the_call_fails() {
        let sources = InMemorySources::default().tweet_features(1, TweetFeatures::default());
        let raw = [raw(1, Some(10))];
        let scenario =
            executor(sources, SafetyLevel::TimelineHome, None).fallback_caches(FallbackCaches {
                tweets: Some(tweet_fallback_cache(8)),
                authors: None,
                ..FallbackCaches::default()
            });
        let sources = scenario.sources();
        let first = scenario.hydrate(&raw).await;
        assert_eq!(
            first.unresolved,
            HashMap::from([(
                TweetId(1),
                Unresolved {
                    lookup: Lookup::Tweet,
                    cause: Cause::NotFound,
                }
            )])
        );

        sources.break_source(Source::TesPureCoreData, Fault::Fails);
        let second = scenario.hydrate(&raw).await;
        assert_eq!(
            second.unresolved,
            HashMap::from([(TweetId(1), tweet_failed())])
        );
    }

    #[tokio::test]
    async fn pure_core_read_through_skips_all_hit_calls_and_never_splits_downstream_on_partial_hit()
    {
        use crate::metrics::families::{PURE_CORE_CACHE_BATCHES, PURE_CORE_CACHE_KEYS};
        use crate::metrics::Metrics;

        let sources = InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 30)
            .authors(&[10, 20, 30]);
        let (metrics, recording) = Metrics::recording();
        let scenario = executor(sources, SafetyLevel::TimelineHome, Some(VIEWER))
            .metrics(metrics)
            .fallback_caches(FallbackCaches {
                tweets: Some(tweet_fallback_cache(16)),
                authors: None,
                pure_core_read_through: true,
            });
        let sources = scenario.sources();

        let first = scenario.hydrate(&[raw(1, None), raw(2, None)]).await;
        assert!(first.failed_ids.is_empty());
        assert_eq!(sources.keys(Source::TesPureCoreData), [vec![1, 2]]);

        let second = scenario.hydrate(&[raw(1, None), raw(2, None)]).await;
        assert!(second.failed_ids.is_empty());
        assert_eq!(
            second
                .candidates
                .iter()
                .map(|c| c.author.id)
                .collect::<Vec<_>>(),
            [10, 20]
        );
        assert_eq!(sources.keys(Source::TesPureCoreData), [vec![1, 2]]);
        assert_eq!(
            sources.keys(Source::GizmoduckAuthor),
            [vec![10, 20], vec![10, 20]]
        );
        assert_eq!(sources.selects().len(), 2);

        let third = scenario
            .hydrate(&[raw(1, None), raw(2, None), raw(3, None)])
            .await;
        assert!(third.failed_ids.is_empty());
        assert_eq!(
            third
                .candidates
                .iter()
                .map(|c| c.author.id)
                .collect::<Vec<_>>(),
            [10, 20, 30]
        );
        assert_eq!(sources.keys(Source::TesPureCoreData), [vec![1, 2], vec![3]]);
        assert_eq!(
            sources.keys(Source::GizmoduckAuthor),
            [vec![10, 20], vec![10, 20], vec![10, 20, 30]]
        );
        assert_eq!(sources.selects().len(), 3);

        let batches: Vec<(String, f64)> = recording
            .take(&PURE_CORE_CACHE_BATCHES.family)
            .into_iter()
            .map(|s| (s.label("outcome").unwrap_or_default().to_owned(), s.value))
            .collect();
        assert_eq!(
            batches,
            vec![
                ("all_miss".to_owned(), 1.0),
                ("all_hit".to_owned(), 1.0),
                ("partial_hit".to_owned(), 1.0),
            ]
        );
        let keys: Vec<(String, f64)> = recording
            .take(&PURE_CORE_CACHE_KEYS.family)
            .into_iter()
            .map(|s| (s.label("result").unwrap_or_default().to_owned(), s.value))
            .collect();
        assert_eq!(
            keys,
            vec![
                ("miss".to_owned(), 2.0),
                ("hit".to_owned(), 2.0),
                ("hit".to_owned(), 2.0),
                ("miss".to_owned(), 1.0),
            ]
        );
    }

    #[tokio::test]
    async fn pure_core_read_through_folds_cached_retweet_sources_into_wave_one() {
        use crate::models::RetweetMerge;

        let sources = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .tweet(5, 20)
            .authors(&[10, 20]);
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged)
            .fallback_caches(FallbackCaches {
                tweets: Some(tweet_fallback_cache(16)),
                authors: None,
                pure_core_read_through: true,
            });
        let sources = scenario.sources();

        let first = scenario.hydrate(&[raw(1, None)]).await;
        assert!(first.failed_ids.is_empty());
        assert_eq!(
            sources.keys(Source::TesTweetForVisibility),
            [vec![1], vec![5]]
        );

        let second = scenario.hydrate(&[raw(1, None)]).await;
        assert!(second.failed_ids.is_empty());
        assert_eq!(sources.keys(Source::TesPureCoreData), [vec![1], vec![5]]);
        assert_eq!(
            sources.keys(Source::TesTweetForVisibility),
            [vec![1], vec![5], vec![1, 5]]
        );
        assert_eq!(
            sources.keys(Source::SafetyLabels),
            [vec![1], vec![5], vec![1, 5]]
        );
    }

    #[tokio::test]
    async fn pure_core_read_through_catches_deletion_via_tweet_row_and_evicts_cached_core() {
        use crate::hydration::HydrationRequest;
        use crate::metrics::{Endpoint, Metrics, RequestLevel};
        use crate::models::{RequestFacts, RetweetMerge};
        use crate::rules::RuleEngine;

        let engine = RuleEngine::for_tests();
        let plan = engine.plan(SafetyLevel::TimelineHome);
        let caches = FallbackCaches {
            tweets: Some(tweet_fallback_cache(16)),
            authors: None,
            pure_core_read_through: true,
        };
        let metrics = Metrics::none().request(
            Endpoint::FilterTweets,
            RequestLevel::Named(SafetyLevel::TimelineHome),
        );
        let request = || {
            HydrationRequest::new(
                RequestFacts::default(),
                vec![raw(1, None)],
                RetweetMerge::Unmerged,
                &caches,
                &metrics,
            )
        };

        let live = InMemorySources::default().tweet(1, 10).authors(&[10]);
        let first = plan.hydrate(&live, request()).await;
        assert!(first
            .tweet(TweetId(1))
            .and_then(|t| t.candidate())
            .is_some());
        assert_eq!(live.keys(Source::TesPureCoreData), [vec![1]]);

        let deleted = InMemorySources::default().authors(&[10]);
        let second = plan.hydrate(&deleted, request()).await;
        assert!(matches!(
            second.tweet(TweetId(1)),
            Some(crate::hydration::HydratedTweet::Unresolved {
                reason: Unresolved {
                    lookup: Lookup::Tweet,
                    cause: Cause::NotFound,
                },
                ..
            })
        ));
        assert!(deleted.keys(Source::TesPureCoreData).is_empty());

        let third = plan.hydrate(&deleted, request()).await;
        assert!(matches!(
            third.tweet(TweetId(1)),
            Some(crate::hydration::HydratedTweet::Unresolved {
                reason: Unresolved {
                    lookup: Lookup::Tweet,
                    cause: Cause::NotFound,
                },
                ..
            })
        ));
        assert_eq!(deleted.keys(Source::TesPureCoreData), [vec![1]]);
    }

    #[tokio::test]
    async fn pure_core_read_through_is_bypassed_on_plans_without_tweet_row() {
        let sources = InMemorySources::default().tweet(1, 10);
        let scenario =
            executor(sources, SafetyLevel::FilterAll, None).fallback_caches(FallbackCaches {
                tweets: Some(tweet_fallback_cache(16)),
                authors: None,
                pure_core_read_through: true,
            });
        let sources = scenario.sources();

        scenario.hydrate(&[raw(1, None)]).await;
        scenario.hydrate(&[raw(1, None)]).await;
        assert_eq!(sources.keys(Source::TesPureCoreData), [vec![1], vec![1]]);
    }

    #[tokio::test]
    async fn pure_core_read_through_skips_wave_two_pure_core_when_retweet_source_is_cached() {
        use crate::models::RetweetMerge;

        let sources = InMemorySources::default()
            .retweet(2, 10, 5, None)
            .tweet(5, 20)
            .authors(&[10, 20]);
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged)
            .fallback_caches(FallbackCaches {
                tweets: Some(tweet_fallback_cache(16)),
                authors: None,
                pure_core_read_through: true,
            });
        let sources = scenario.sources();

        let warm = scenario.hydrate(&[raw(5, None)]).await;
        assert!(warm.failed_ids.is_empty());
        assert_eq!(sources.keys(Source::TesPureCoreData), [vec![5]]);

        let hydrated = scenario.hydrate(&[raw(2, None)]).await;
        assert!(hydrated.failed_ids.is_empty());
        assert_eq!(sources.keys(Source::TesPureCoreData), [vec![5], vec![2]]);
        assert_eq!(
            sources.keys(Source::GizmoduckAuthor),
            [vec![20], vec![10, 20]]
        );
        assert_eq!(
            sources.keys(Source::TesTweetForVisibility),
            [vec![5], vec![2], vec![5]]
        );
    }

    #[tokio::test]
    async fn pure_core_read_through_fetches_unrequested_quote_outer_live() {
        use crate::hydration::{HydrationRequest, QuoteEntry};
        use crate::metrics::{Endpoint, Metrics, RequestLevel};
        use crate::models::{RequestFacts, RetweetMerge};
        use crate::rules::RuleEngine;

        let engine = RuleEngine::for_tests();
        let plan = engine.plan(SafetyLevel::TimelineHomeHydration);
        let caches = FallbackCaches {
            tweets: Some(tweet_fallback_cache(16)),
            authors: None,
            pure_core_read_through: true,
        };
        let metrics = Metrics::none().request(
            Endpoint::EvaluateTweets,
            RequestLevel::Named(SafetyLevel::TimelineHomeHydration),
        );
        let warm_sources = InMemorySources::default()
            .tweet(1, 10)
            .tweet(9, 20)
            .authors(&[10, 20]);
        plan.hydrate(
            &warm_sources,
            HydrationRequest::new(
                RequestFacts::logged_in(VIEWER),
                vec![raw(1, None), raw(9, None)],
                RetweetMerge::Merged,
                &caches,
                &metrics,
            ),
        )
        .await;

        let live_sources = InMemorySources::default()
            .tweet(1, 10)
            .tweet(9, 20)
            .authors(&[10, 20]);
        plan.hydrate(
            &live_sources,
            HydrationRequest::new(
                RequestFacts::logged_in(VIEWER),
                vec![raw(1, None)],
                RetweetMerge::Merged,
                &caches,
                &metrics,
            )
            .with_quotes(vec![QuoteEntry {
                inner: TweetId(1),
                outer: TweetId(9),
            }]),
        )
        .await;

        assert_eq!(live_sources.keys(Source::TesPureCoreData), [vec![9]]);
        assert_eq!(live_sources.keys(Source::TesTweetForVisibility), [vec![1]]);
    }

    #[tokio::test]
    async fn pure_core_read_through_joins_a_cached_retweet_sources_own_source() {
        use crate::models::{Evaluation, RetweetMerge};
        use crate::rules::fixtures::allow;

        let missing_leaf = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .retweet(5, 20, 7, Some(70))
            .authors(&[10, 20, 70]);
        let live_no_cache = executor(
            InMemorySources::default()
                .retweet(1, 10, 5, Some(20))
                .retweet(5, 20, 7, Some(70))
                .authors(&[10, 20, 70]),
            SafetyLevel::TimelineHomeHydration,
            Some(VIEWER),
        )
        .retweet_merge(RetweetMerge::Merged)
        .evaluate(&[raw(1, None)])
        .await
        .evaluations();
        assert_eq!(
            live_no_cache,
            [Evaluation::Partial {
                verdict: allow(),
                fail_open_defaults: Hydrators::empty(),
            }]
        );

        let shared_cache = FallbackCaches {
            tweets: Some(tweet_fallback_cache(16)),
            authors: None,
            pure_core_read_through: true,
        };
        let seed_world = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .retweet(5, 20, 7, Some(70))
            .tweet(7, 70)
            .authors(&[10, 20, 70]);
        let engine = crate::rules::RuleEngine::for_tests();
        let plan = engine.plan(SafetyLevel::TimelineHomeHydration);
        let metrics = crate::metrics::Metrics::none().request(
            crate::metrics::Endpoint::EvaluateTweets,
            crate::metrics::RequestLevel::Named(SafetyLevel::TimelineHomeHydration),
        );
        plan.hydrate(
            &seed_world,
            crate::hydration::HydrationRequest::new(
                crate::models::RequestFacts::logged_in(VIEWER),
                vec![raw(1, None)],
                RetweetMerge::Merged,
                &shared_cache,
                &metrics,
            ),
        )
        .await;
        let with_cache = executor(
            missing_leaf,
            SafetyLevel::TimelineHomeHydration,
            Some(VIEWER),
        )
        .retweet_merge(RetweetMerge::Merged)
        .fallback_caches(shared_cache)
        .evaluate(&[raw(1, None)])
        .await
        .evaluations();
        assert_eq!(with_cache, live_no_cache);

        let partial_cache = FallbackCaches {
            tweets: Some(tweet_fallback_cache(16)),
            authors: None,
            pure_core_read_through: true,
        };
        plan.hydrate(
            &seed_world,
            crate::hydration::HydrationRequest::new(
                crate::models::RequestFacts::logged_in(VIEWER),
                vec![raw(5, None)],
                RetweetMerge::Unmerged,
                &partial_cache,
                &metrics,
            ),
        )
        .await;
        let missing_leaf_wave2 = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .retweet(5, 20, 7, Some(70))
            .authors(&[10, 20, 70]);
        let with_wave2_cache = executor(
            missing_leaf_wave2,
            SafetyLevel::TimelineHomeHydration,
            Some(VIEWER),
        )
        .retweet_merge(RetweetMerge::Merged)
        .fallback_caches(partial_cache)
        .evaluate(&[raw(1, None)])
        .await
        .evaluations();
        assert_eq!(with_wave2_cache, live_no_cache);
    }

    #[tokio::test]
    async fn pure_core_read_through_keeps_share_author_on_uncached_retweet_source() {
        use crate::models::{CommunityModeration, Evaluation, RetweetMerge};
        use crate::rules::fixtures::allow;
        let caches = FallbackCaches {
            tweets: Some(tweet_fallback_cache(16)),
            authors: None,
            pure_core_read_through: true,
        };
        let engine = crate::rules::RuleEngine::for_tests();
        let plan = engine.plan(SafetyLevel::TimelineHomeHydration);
        let metrics = crate::metrics::Metrics::none().request(
            crate::metrics::Endpoint::EvaluateTweets,
            crate::metrics::RequestLevel::Named(SafetyLevel::TimelineHomeHydration),
        );
        let warm_world = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .retweet(2, 11, 6, Some(30))
            .tweet(6, 30)
            .authors(&[10, 11, 20, 30]);
        plan.hydrate(
            &warm_world,
            crate::hydration::HydrationRequest::new(
                crate::models::RequestFacts::logged_in(VIEWER),
                vec![raw(1, None), raw(2, None), raw(6, None)],
                RetweetMerge::Unmerged,
                &caches,
                &metrics,
            ),
        )
        .await;
        let live = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .tweet(5, 20)
            .community_post(5, 500)
            .community_moderation(
                5,
                CommunityModeration {
                    is_hidden: true,
                    is_author_removed: false,
                },
            )
            .moderator_of(500)
            .retweet(2, 11, 6, Some(30))
            .tweet(6, 30)
            .authors(&[10, 11, 20, 30]);
        let scenario = executor(live, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged)
            .fallback_caches(caches);
        let evaluations = scenario
            .evaluate(&[raw(1, None), raw(2, None)])
            .await
            .evaluations();
        assert_eq!(evaluations, vec![Evaluation::complete(allow()); 2]);
        assert_eq!(scenario.sources().keys(Source::TesPureCoreData), [vec![5]]);
        assert_eq!(
            scenario.sources().keys(Source::CommunityModerator),
            [vec![500]]
        );
    }

    #[tokio::test]
    async fn tweet_for_visibility_core_routes_safely_with_shared_fallback_cache_and_verdict_parity()
    {
        use crate::hydration::HydrationRequest;
        use crate::metrics::families::HYDRATOR_REQUESTS;
        use crate::metrics::{Endpoint, Metrics, RequestLevel};
        use crate::models::{Evaluation, Placement, RequestFacts, RetweetMerge};
        use crate::rules::RuleEngine;
        use xai_visibility_filtering::models::FilteredReason;

        struct Ctx {
            engine: RuleEngine,
            caches: FallbackCaches,
        }
        impl Ctx {
            async fn hydrate(
                &self,
                level: SafetyLevel,
                sources: &InMemorySources,
            ) -> crate::hydration::Hydration {
                let (endpoint, merge) = if level == SafetyLevel::TimelineHomeHydration {
                    (Endpoint::EvaluateTweets, RetweetMerge::Merged)
                } else {
                    (Endpoint::FilterTweets, RetweetMerge::Unmerged)
                };
                let metrics = Metrics::none().request(endpoint, RequestLevel::Named(level));
                let req = HydrationRequest::new(
                    RequestFacts::logged_in(VIEWER).with_country("us"),
                    vec![raw(1, None)],
                    merge,
                    &self.caches,
                    &metrics,
                );
                self.engine.plan(level).hydrate(sources, req).await
            }
        }

        let (core_lvl, full_lvl) = (
            SafetyLevel::TimelineHomeHydration,
            SafetyLevel::TimelineHomeRecommendations,
        );
        let mut dmca = TweetFeatures::default();
        dmca.media.has_media = true;
        dmca.media.has_uploaded_media = true;
        dmca.media.has_dmca_media = true;
        dmca.nsfw.user = true;
        let world = || {
            InMemorySources::default()
                .tweet(1, 10)
                .tweet_features(1, dmca.clone())
                .authors(&[10])
        };

        let batch = [raw(1, None)];
        let off = executor(world(), core_lvl, Some(VIEWER))
            .evaluate_with(RuleEngine::for_tests(), &batch)
            .await
            .evaluations();
        let (metrics, recording) = Metrics::recording();
        let on_s = executor(world(), core_lvl, Some(VIEWER)).metrics(metrics);
        let on = on_s
            .evaluate_with(RuleEngine::for_tests_with_tweet_core(), &batch)
            .await
            .evaluations();
        assert_eq!(on, off);
        assert!(on_s
            .sources()
            .keys(Source::TesTweetForVisibility)
            .is_empty());
        assert_eq!(
            on_s.sources().keys(Source::TesTweetForVisibilityCore),
            [vec![1]]
        );
        assert!(recording.take(&HYDRATOR_REQUESTS.family).iter().any(|s| {
            s.label("backend") == Some("tes")
                && s.label("call") == Some("tweet_for_visibility_core")
        }));

        let ctx = Ctx {
            engine: RuleEngine::for_tests_with_tweet_core(),
            caches: FallbackCaches {
                tweets: Some(tweet_fallback_cache(16)),
                authors: None,
                pure_core_read_through: true,
            },
        };
        let _ = ctx.hydrate(core_lvl, &world()).await;
        let broken_full = world().fault(Source::TesTweetForVisibility, Fault::Fails);
        let miss = ctx.hydrate(full_lvl, &broken_full).await;
        assert!(miss.tweet(TweetId(1)).and_then(|t| t.candidate()).is_none());

        let live_full = world();
        let _ = ctx.hydrate(full_lvl, &live_full).await;
        assert_eq!(live_full.keys(Source::TesTweetForVisibility), [vec![1]]);
        assert!(live_full.keys(Source::TesTweetForVisibilityCore).is_empty());
        let _ = ctx.hydrate(core_lvl, &world()).await;

        let rescued = ctx.hydrate(full_lvl, &broken_full).await;
        let cand = rescued
            .tweet(TweetId(1))
            .and_then(|t| t.candidate())
            .unwrap();
        assert_eq!(
            ctx.engine
                .evaluate(full_lvl, rescued.viewer(), cand, Placement::Standalone),
            Evaluation::complete(crate::rules::fixtures::dropped(
                FilteredReason::UnspecifiedReason,
                "dmca_media/drop/unspecified",
            ))
        );
    }
}
