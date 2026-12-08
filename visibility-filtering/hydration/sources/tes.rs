use super::{source, Backends, CallContext, Expired, Input, SourceFetch};
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::decode::tweet::{pure_core, PureCoreColumn, TweetRowColumn};
use crate::hydration::execute::fall_back;
use crate::hydration::metrics::record_tweet_states;
use crate::hydration::tweet_source::{decode_tweet, decode_tweet_state, TweetState};
use crate::models::{PureCore, TweetFeatures};
use std::collections::HashMap;
use std::hash::Hash;
use std::pin::pin;
use std::time::Duration;
use tokio::time::sleep;
use tower::retry::budget::{Budget, TpsBudget};
use xai_core_entities::entities::{ConversationControl, QuotedTweet};
use xai_strato::Bytes;
#[cfg(test)]
use {super::InMemoryCall, xai_core_entities::entities::PureCoreData};

const CONVERSATION_CONTROL_HEDGE_DELAY: Duration = Duration::from_millis(20);
const CONVERSATION_CONTROL_HEDGE_BUDGET_TTL: Duration = Duration::from_secs(10);
const CONVERSATION_CONTROL_HEDGE_BUDGET_MIN_PER_SEC: u32 = 0;
const CONVERSATION_CONTROL_HEDGE_BUDGET_RATIO: f32 = 0.05;
const PARTIAL_WAIT_ALLOWANCE: Duration = Duration::from_millis(5);

pub(crate) fn conversation_control_hedge_budget() -> TpsBudget {
    TpsBudget::new(
        CONVERSATION_CONTROL_HEDGE_BUDGET_TTL,
        CONVERSATION_CONTROL_HEDGE_BUDGET_MIN_PER_SEC,
        CONVERSATION_CONTROL_HEDGE_BUDGET_RATIO,
    )
}

fn is_complete<K, V, E>(keys: &[K], results: &HashMap<K, Result<Option<V>, E>>) -> bool
where
    K: Eq + Hash,
{
    keys.iter()
        .all(|key| matches!(results.get(key), Some(Ok(_))))
}

fn merge_batches<K, V, E>(
    first: HashMap<K, Result<Option<V>, E>>,
    second: HashMap<K, Result<Option<V>, E>>,
) -> HashMap<K, Result<Option<V>, E>>
where
    K: Eq + Hash,
{
    let mut merged = first;
    for (key, candidate) in second {
        let replace = match merged.get(&key) {
            None => true,
            Some(Err(_)) => candidate.is_ok(),
            Some(Ok(None)) => matches!(candidate, Ok(Some(_))),
            Some(Ok(Some(_))) => false,
        };
        if replace {
            merged.insert(key, candidate);
        }
    }
    merged
}

async fn finish_second<K, V, E>(
    first: HashMap<K, Result<Option<V>, E>>,
    second: impl Future<Output = HashMap<K, Result<Option<V>, E>>>,
) -> HashMap<K, Result<Option<V>, E>>
where
    K: Eq + Hash,
{
    if !first.values().any(Result::is_ok) {
        return merge_batches(first, second.await);
    }
    let cap = tokio::time::Instant::now() + CONVERSATION_CONTROL_HEDGE_DELAY;
    let wait_until = match xai_x_rpc::current_deadline() {
        Some(deadline) => cap.min(
            deadline
                .checked_sub(PARTIAL_WAIT_ALLOWANCE)
                .unwrap_or(deadline),
        ),
        None => cap,
    };
    match tokio::time::timeout_at(wait_until, second).await {
        Ok(other) => merge_batches(first, other),
        Err(_) => first,
    }
}

async fn run_hedged<K, V, E, F, Fut>(
    budget: &TpsBudget,
    keys: &[K],
    mut call: F,
) -> HashMap<K, Result<Option<V>, E>>
where
    K: Eq + Hash,
    F: FnMut() -> Fut,
    Fut: Future<Output = HashMap<K, Result<Option<V>, E>>>,
{
    enum FirstFinished<M> {
        Primary(M),
        Hedge(M),
    }

    let result = {
        let mut primary = pin!(call());
        let mut timer = pin!(sleep(CONVERSATION_CONTROL_HEDGE_DELAY));

        let early = tokio::select! {
            biased;
            result = &mut primary => Some(result),
            () = &mut timer => None,
        };

        if let Some(result) = early {
            result
        } else if !budget.withdraw() {
            primary.await
        } else {
            let mut hedge = pin!(call());
            let first = tokio::select! {
                biased;
                result = &mut primary => FirstFinished::Primary(result),
                result = &mut hedge => FirstFinished::Hedge(result),
            };
            match first {
                FirstFinished::Primary(resp) if is_complete(keys, &resp) => resp,
                FirstFinished::Hedge(resp) if is_complete(keys, &resp) => resp,
                FirstFinished::Primary(resp) => finish_second(resp, hedge).await,
                FirstFinished::Hedge(resp) => finish_second(resp, primary).await,
            }
        }
    };
    if !keys.is_empty() && is_complete(keys, &result) {
        budget.deposit();
    }
    result
}

impl SourceFetch for source::TesPureCoreData {
    const DECIDES_EXISTENCE: bool = true;
    type Key = u64;
    type Reply = RawHydrationBatch<PureCore>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let cores = backends.tes.get_tweet_core_datas(input.keys.to_vec()).await;
        Ok(HydrationBatch::from_results_with(
            input.keys.iter().copied(),
            cores,
            |core| Hydrated::from(core).map(|core| pure_core(&core)),
        ))
    }

    fn fall_back(context: &CallContext<'_>, cores: Self::Reply) -> Self::Reply {
        fall_back::<PureCoreColumn>(context.metrics.plain(), context.tweet_cache, cores)
    }

    #[cfg(test)]
    type World = HashMap<u64, PureCoreData>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world).map(|core| pure_core(&core))
    }
}

impl SourceFetch for source::TesTweetForVisibility {
    const DECIDES_EXISTENCE: bool = true;
    type Key = u64;
    type Reply = RawHydrationBatch<TweetFeatures>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let values = backends.tweets.get_tweet_values(input.keys).await;
        Ok(tweet_batch(input.keys, values, decode_tweet))
    }

    fn fall_back(context: &CallContext<'_>, tweets: Self::Reply) -> Self::Reply {
        fall_back::<TweetRowColumn>(context.metrics.plain(), context.tweet_cache, tweets)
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
        let controls = run_hedged(&backends.conversation_control_hedge, input.keys, || {
            backends.tes.get_conversation_controls(input.keys.to_vec())
        })
        .await;
        Ok(HydrationBatch::from_results(
            input.keys.iter().copied(),
            controls,
        ))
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
        let values = backends.tweets.get_tweet_states(input.keys).await;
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
    values: HashMap<u64, anyhow::Result<Bytes>>,
    decode: fn(&Bytes) -> anyhow::Result<Option<V>>,
) -> RawHydrationBatch<V> {
    HydrationBatch::from_results_with(tweet_ids.iter().copied(), values, |value| {
        Hydrated::from(value.and_then(|bytes| decode(&bytes)))
    })
}

#[cfg(test)]
mod tests {
    use super::{
        conversation_control_hedge_budget, run_hedged, CONVERSATION_CONTROL_HEDGE_BUDGET_RATIO,
        CONVERSATION_CONTROL_HEDGE_DELAY,
    };
    use crate::hydration::decode::tweet::tweet_fallback_cache;
    use crate::hydration::execute::tests::{executor, tweet_failed, VIEWER};
    use crate::hydration::fallback_cache::FallbackCaches;
    use crate::hydration::sources::{Fault, InMemorySources, Source};
    use crate::hydration::{Cause, Hydrators, Lookup, Relation, Unresolved};
    use crate::models::{TweetFeatures, TweetId};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;
    use std::collections::HashMap;
    use std::future::pending;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::time::{sleep, timeout, Instant};
    use tower::retry::budget::{Budget, TpsBudget};
    use xai_core_entities::entities::PureCoreData;
    use xai_x_rpc::WithBudget;

    const DEPOSITS_PER_HEDGE: usize = (1.0 / CONVERSATION_CONTROL_HEDGE_BUDGET_RATIO) as usize;

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn funded_hedge_budget(tokens: usize) -> TpsBudget {
        let budget = conversation_control_hedge_budget();
        for _ in 0..(tokens * DEPOSITS_PER_HEDGE) {
            budget.deposit();
        }
        budget
    }

    fn ok_batch(value: &'static str) -> HashMap<u64, Result<Option<&'static str>, &'static str>> {
        HashMap::from([(1, Ok(Some(value)))])
    }

    fn err_batch(err: &'static str) -> HashMap<u64, Result<Option<&'static str>, &'static str>> {
        HashMap::from([(1, Err(err))])
    }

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
    async fn the_tweet_cache_serves_the_last_known_core_when_the_call_fails() {
        let sources = InMemorySources::default().tweet(1, 10).authors(&[10]);
        let raw = [raw(1, None)];
        let scenario =
            executor(sources, SafetyLevel::TimelineHome, None).fallback_caches(FallbackCaches {
                tweets: Some(tweet_fallback_cache(8)),
                authors: None,
                ..FallbackCaches::default()
            });
        let sources = scenario.sources();
        let first = scenario.hydrate(&raw).await;
        assert_eq!(first.candidates[0].author.id, 10);

        sources.break_source(Source::TesPureCoreData, Fault::Fails);
        let second = scenario.hydrate(&raw).await;
        assert_eq!(second.candidates[0].author.id, 10);
        assert!(second.failed_ids.is_empty());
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

    #[tokio::test(start_paused = true)]
    async fn fast_primary_issues_one_call_and_funds_budget() {
        let budget = conversation_control_hedge_budget();
        assert!(!budget.withdraw());

        let calls = Arc::new(AtomicUsize::new(0));
        for expected in 1..=DEPOSITS_PER_HEDGE {
            let calls_ref = Arc::clone(&calls);
            let result = run_hedged(&budget, &[1], || {
                let n = calls_ref.fetch_add(1, Ordering::SeqCst) + 1;
                async move {
                    sleep(Duration::from_millis(5)).await;
                    HashMap::from([(1u64, Ok::<Option<usize>, &str>(Some(n)))])
                }
            })
            .await;
            assert_eq!(result[&1], Ok(Some(expected)));
        }

        assert_eq!(calls.load(Ordering::SeqCst), DEPOSITS_PER_HEDGE);
        assert!(budget.withdraw());
        assert!(!budget.withdraw());

        let err_calls = Arc::new(AtomicUsize::new(0));
        let err_result = run_hedged(&budget, &[1], || {
            let calls_ref = Arc::clone(&err_calls);
            calls_ref.fetch_add(1, Ordering::SeqCst);
            async {
                sleep(Duration::from_millis(5)).await;
                err_batch("boom")
            }
        })
        .await;
        assert_eq!(err_result[&1], Err("boom"));
        assert_eq!(err_calls.load(Ordering::SeqCst), 1);
        assert!(!budget.withdraw());
    }

    #[tokio::test(start_paused = true)]
    async fn slow_primary_triggers_hedge_and_fast_hedge_wins_dropping_primary() {
        let budget = funded_hedge_budget(2);
        for hedge_value in [Some("hedge"), None] {
            let calls = Arc::new(AtomicUsize::new(0));
            let primary_completed = Arc::new(AtomicBool::new(false));
            let primary_drop_count = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();

            let result = run_hedged(&budget, &[1], || {
                let attempt = calls.fetch_add(1, Ordering::SeqCst);
                let drop_count = Arc::clone(&primary_drop_count);
                let completed_flag = Arc::clone(&primary_completed);
                async move {
                    if attempt == 0 {
                        let _guard = DropCounter(drop_count);
                        sleep(Duration::from_millis(100)).await;
                        completed_flag.store(true, Ordering::SeqCst);
                        ok_batch("primary")
                    } else {
                        sleep(Duration::from_millis(5)).await;
                        HashMap::from([(1, Ok(hedge_value))])
                    }
                }
            })
            .await;

            assert_eq!(result[&1], Ok(hedge_value));
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            assert_eq!(
                start.elapsed(),
                CONVERSATION_CONTROL_HEDGE_DELAY + Duration::from_millis(5)
            );
            assert_eq!(primary_drop_count.load(Ordering::SeqCst), 1);
            assert!(!primary_completed.load(Ordering::SeqCst));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn exhausted_budget_suppresses_hedge() {
        let budget = conversation_control_hedge_budget();
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();

        let result = run_hedged(&budget, &[1], || {
            let calls_ref = Arc::clone(&calls);
            calls_ref.fetch_add(1, Ordering::SeqCst);
            async {
                sleep(Duration::from_millis(50)).await;
                ok_batch("primary")
            }
        })
        .await;

        assert_eq!(result[&1], Ok(Some("primary")));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(start.elapsed(), Duration::from_millis(50));
    }

    #[tokio::test(start_paused = true)]
    async fn late_error_or_partial_batch_waits_and_merges_per_key() {
        let budget = funded_hedge_budget(4);
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();

        let result = run_hedged(&budget, &[1], || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(25)).await;
                    err_batch("primary failed")
                } else {
                    sleep(Duration::from_millis(15)).await;
                    ok_batch("hedge")
                }
            }
        })
        .await;

        assert_eq!(result[&1], Ok(Some("hedge")));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            start.elapsed(),
            CONVERSATION_CONTROL_HEDGE_DELAY + Duration::from_millis(15)
        );

        let calls = Arc::new(AtomicUsize::new(0));
        let result = run_hedged(&budget, &[1], || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(35)).await;
                    ok_batch("primary")
                } else {
                    sleep(Duration::from_millis(5)).await;
                    err_batch("hedge failed")
                }
            }
        })
        .await;

        assert_eq!(result[&1], Ok(Some("primary")));
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let calls = Arc::new(AtomicUsize::new(0));
        let result = run_hedged(&budget, &[1], || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(25)).await;
                    err_batch("primary failed")
                } else {
                    sleep(Duration::from_millis(15)).await;
                    err_batch("hedge also failed")
                }
            }
        })
        .await;

        assert_eq!(result[&1], Err("primary failed"));
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let calls = Arc::new(AtomicUsize::new(0));
        let partial_start = Instant::now();
        let result = run_hedged(&budget, &[1, 2, 3, 4], || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(25)).await;
                    HashMap::from([
                        (1u64, Ok(Some("from-primary"))),
                        (2u64, Err("bad key")),
                        (3u64, Ok(None)),
                    ])
                } else {
                    sleep(Duration::from_millis(15)).await;
                    HashMap::from([
                        (1u64, Err("hedge missed 1")),
                        (2u64, Ok(Some("rescued-by-hedge"))),
                        (3u64, Ok(Some("restrictive-from-hedge"))),
                        (4u64, Ok(None)),
                    ])
                }
            }
        })
        .await;

        assert_eq!(result[&1], Ok(Some("from-primary")));
        assert_eq!(result[&2], Ok(Some("rescued-by-hedge")));
        assert_eq!(result[&3], Ok(Some("restrictive-from-hedge")));
        assert_eq!(result[&4], Ok(None));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            partial_start.elapsed(),
            CONVERSATION_CONTROL_HEDGE_DELAY + Duration::from_millis(15)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn partial_hedge_returns_before_budget_expires_when_primary_hangs() {
        let budget = funded_hedge_budget(2);
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();

        let result = run_hedged(&budget, &[1, 2], || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    pending::<HashMap<u64, Result<Option<&'static str>, &'static str>>>().await
                } else {
                    sleep(Duration::from_millis(5)).await;
                    HashMap::from([(1u64, Ok(Some("from-hedge"))), (2u64, Err("bad key"))])
                }
            }
        })
        .with_budget(Duration::from_millis(100))
        .await
        .expect("partial hedge must return before the 100 ms call budget expires");

        assert_eq!(result[&1], Ok(Some("from-hedge")));
        assert_eq!(result[&2], Err("bad key"));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            start.elapsed(),
            CONVERSATION_CONTROL_HEDGE_DELAY
                + Duration::from_millis(5)
                + CONVERSATION_CONTROL_HEDGE_DELAY
        );

        let tight_start = Instant::now();
        let tight_calls = Arc::new(AtomicUsize::new(0));
        let tight = run_hedged(&budget, &[1, 2], || {
            let attempt = tight_calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    pending::<HashMap<u64, Result<Option<&'static str>, &'static str>>>().await
                } else {
                    sleep(Duration::from_millis(5)).await;
                    HashMap::from([(1u64, Ok(Some("tight"))), (2u64, Err("bad key"))])
                }
            }
        })
        .with_budget(Duration::from_millis(35))
        .await
        .expect("partial hedge must clip to caller deadline minus allowance");

        assert_eq!(tight[&1], Ok(Some("tight")));
        assert_eq!(tight[&2], Err("bad key"));
        assert_eq!(tight_start.elapsed(), Duration::from_millis(30));
    }

    #[tokio::test(start_paused = true)]
    async fn partial_batch_never_outlives_caller_budget_or_drops_ok_keys_across_deadlines() {
        for primary_partial in [true, false] {
            for budget_ms in [26u64, 28, 30, 35, 50, 100] {
                let hedge_budget = funded_hedge_budget(1);
                let calls = Arc::new(AtomicUsize::new(0));
                let start = Instant::now();
                let result = run_hedged(&hedge_budget, &[1, 2], || {
                    let attempt = calls.fetch_add(1, Ordering::SeqCst);
                    async move {
                        let is_fast_partial = (attempt == 0) == primary_partial;
                        if is_fast_partial {
                            let delay = if attempt == 0 { 25 } else { 5 };
                            sleep(Duration::from_millis(delay)).await;
                            HashMap::from([(1u64, Ok(Some("kept"))), (2u64, Err("partial-err"))])
                        } else {
                            pending::<HashMap<u64, Result<Option<&'static str>, &'static str>>>()
                                .await
                        }
                    }
                })
                .with_budget(Duration::from_millis(budget_ms))
                .await
                .expect("partial ok must finish within caller budget");

                assert_eq!(
                    result[&1],
                    Ok(Some("kept")),
                    "primary_partial={primary_partial} budget_ms={budget_ms}"
                );
                assert!(
                    start.elapsed() <= Duration::from_millis(budget_ms),
                    "outlived budget: elapsed={:?} budget={budget_ms}ms",
                    start.elapsed()
                );
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_outer_future_drops_both_in_flight_attempts() {
        let budget = funded_hedge_budget(1);
        let calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));

        let result = timeout(
            CONVERSATION_CONTROL_HEDGE_DELAY + Duration::from_millis(5),
            run_hedged(&budget, &[1], || {
                calls.fetch_add(1, Ordering::SeqCst);
                let dropped_ref = Arc::clone(&dropped);
                async move {
                    let _guard = DropCounter(dropped_ref);
                    pending::<HashMap<u64, Result<Option<()>, ()>>>().await
                }
            }),
        )
        .await;

        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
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
}
