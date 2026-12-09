use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash};
use std::pin::pin;
use std::time::Duration;
use tokio::time::{sleep, timeout_at, Instant};
use tower::retry::budget::{Budget, TpsBudget};
use xai_strato::Bytes;

const HEDGE_BUDGET_TTL: Duration = Duration::from_secs(10);
const HEDGE_BUDGET_MIN_PER_SEC: u32 = 0;
const HEDGE_BUDGET_RATIO: f32 = 0.05;
const PARTIAL_WAIT_ALLOWANCE: Duration = Duration::from_millis(5);
#[cfg(test)]
const DEPOSITS_PER_HEDGE: usize = (1.0 / HEDGE_BUDGET_RATIO) as usize;

pub(crate) struct HedgeBudget(TpsBudget);

impl HedgeBudget {
    pub(crate) fn new() -> Self {
        Self(TpsBudget::new(
            HEDGE_BUDGET_TTL,
            HEDGE_BUDGET_MIN_PER_SEC,
            HEDGE_BUDGET_RATIO,
        ))
    }

    #[cfg(test)]
    pub(crate) fn funded(tokens: usize) -> Self {
        let budget = Self::new();
        for _ in 0..(tokens * DEPOSITS_PER_HEDGE) {
            budget.0.deposit();
        }
        budget
    }

    pub(crate) async fn run_unary<T, E, F, Fut>(
        &self,
        delay: Duration,
        is_retryable: impl Fn(&E) -> bool,
        call: F,
    ) -> Result<T, E>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        race(&self.0, delay, call, UnaryStrategy { is_retryable }).await
    }

    pub(crate) async fn run_batch<K, B, F, Fut>(&self, delay: Duration, keys: &[K], call: F) -> B
    where
        B: HedgeBatch<K>,
        F: FnMut() -> Fut,
        Fut: Future<Output = B>,
    {
        race(&self.0, delay, call, BatchStrategy { keys }).await
    }
}

pub(crate) trait HedgeValue {
    fn prefer_candidate(&self, _candidate: &Self) -> bool {
        false
    }
}

impl<V> HedgeValue for Option<V> {
    fn prefer_candidate(&self, candidate: &Self) -> bool {
        self.is_none() && candidate.is_some()
    }
}

impl HedgeValue for Bytes {}

pub(crate) trait HedgeBatch<K> {
    fn is_complete(&self, keys: &[K]) -> bool;
    fn has_any_ok(&self) -> bool;
    fn merge(self, second: Self) -> Self;
}

fn should_replace<V: HedgeValue, E>(existing: &Result<V, E>, candidate: &Result<V, E>) -> bool {
    match existing {
        Err(_) => candidate.is_ok(),
        Ok(existing) => match candidate {
            Ok(candidate) => existing.prefer_candidate(candidate),
            Err(_) => false,
        },
    }
}

impl<K, V, E, S> HedgeBatch<K> for HashMap<K, Result<V, E>, S>
where
    K: Eq + Hash,
    V: HedgeValue,
    S: BuildHasher,
{
    fn is_complete(&self, keys: &[K]) -> bool {
        keys.iter().all(|key| matches!(self.get(key), Some(Ok(_))))
    }

    fn has_any_ok(&self) -> bool {
        self.values().any(Result::is_ok)
    }

    fn merge(mut self, second: Self) -> Self {
        for (key, candidate) in second {
            match self.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(candidate);
                }
                Entry::Occupied(mut slot) => {
                    if should_replace(slot.get(), &candidate) {
                        *slot.get_mut() = candidate;
                    }
                }
            }
        }
        self
    }
}

impl<K, V, E> HedgeBatch<K> for Vec<Result<V, E>>
where
    V: HedgeValue,
{
    fn is_complete(&self, keys: &[K]) -> bool {
        self.len() >= keys.len() && self.iter().all(Result::is_ok)
    }

    fn has_any_ok(&self) -> bool {
        self.iter().any(Result::is_ok)
    }

    fn merge(mut self, second: Self) -> Self {
        for (idx, candidate) in second.into_iter().enumerate() {
            match self.get_mut(idx) {
                Some(slot) => {
                    if should_replace(slot, &candidate) {
                        *slot = candidate;
                    }
                }
                None => self.push(candidate),
            }
        }
        self
    }
}

trait Strategy<R> {
    fn retry_early(&self, _first: &R) -> bool {
        false
    }

    fn is_complete(&self, response: &R) -> bool;

    fn should_deposit(&self, response: &R) -> bool {
        self.is_complete(response)
    }

    fn partial_wait_cap(_first: &R, _delay: Duration) -> Option<Instant> {
        None
    }

    fn merge(first: R, second: R) -> R;
}

struct UnaryStrategy<P> {
    is_retryable: P,
}

impl<T, E, P> Strategy<Result<T, E>> for UnaryStrategy<P>
where
    P: Fn(&E) -> bool,
{
    fn retry_early(&self, first: &Result<T, E>) -> bool {
        first.as_ref().is_err_and(|err| (self.is_retryable)(err))
    }

    fn is_complete(&self, response: &Result<T, E>) -> bool {
        response.is_ok()
    }

    fn merge(_first: Result<T, E>, second: Result<T, E>) -> Result<T, E> {
        second
    }
}

struct BatchStrategy<'a, K> {
    keys: &'a [K],
}

impl<K, B> Strategy<B> for BatchStrategy<'_, K>
where
    B: HedgeBatch<K>,
{
    fn is_complete(&self, response: &B) -> bool {
        response.is_complete(self.keys)
    }

    fn should_deposit(&self, response: &B) -> bool {
        !self.keys.is_empty() && response.is_complete(self.keys)
    }

    fn partial_wait_cap(first: &B, delay: Duration) -> Option<Instant> {
        if !first.has_any_ok() {
            return None;
        }
        let cap = Instant::now() + delay;
        Some(match xai_x_rpc::current_deadline() {
            Some(deadline) => cap.min(
                deadline
                    .checked_sub(PARTIAL_WAIT_ALLOWANCE)
                    .unwrap_or(deadline),
            ),
            None => cap,
        })
    }

    fn merge(first: B, second: B) -> B {
        first.merge(second)
    }
}

async fn race<R, F, Fut, S>(budget: &TpsBudget, delay: Duration, mut call: F, strategy: S) -> R
where
    F: FnMut() -> Fut,
    Fut: Future<Output = R>,
    S: Strategy<R>,
{
    enum FirstFinished<R> {
        Primary(R),
        Hedge(R),
    }

    let result = {
        let mut primary = pin!(call());
        let mut timer = pin!(sleep(delay));

        let early = tokio::select! {
            biased;
            result = &mut primary => Some(result),
            () = &mut timer => None,
        };

        if let Some(result) = early {
            if strategy.retry_early(&result) && budget.withdraw() {
                call().await
            } else {
                result
            }
        } else if !budget.withdraw() {
            primary.await
        } else {
            let mut hedge = pin!(call());
            let first = tokio::select! {
                biased;
                result = &mut primary => FirstFinished::Primary(result),
                result = &mut hedge => FirstFinished::Hedge(result),
            };
            let (first, second) = match first {
                FirstFinished::Primary(resp) => (resp, hedge),
                FirstFinished::Hedge(resp) => (resp, primary),
            };
            if strategy.is_complete(&first) {
                first
            } else if let Some(wait_until) = S::partial_wait_cap(&first, delay) {
                match timeout_at(wait_until, second).await {
                    Ok(other) => S::merge(first, other),
                    Err(_) => first,
                }
            } else {
                S::merge(first, second.await)
            }
        }
    };
    if strategy.should_deposit(&result) {
        budget.deposit();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::pending;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::time::timeout;
    use xai_x_rpc::WithBudget;

    const DELAY: Duration = Duration::from_millis(20);
    const SLOW_DELAY: Duration = Duration::from_millis(35);

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn err_batch(err: &'static str) -> HashMap<u64, Result<Option<&'static str>, &'static str>> {
        HashMap::from([(1, Err(err))])
    }

    #[tokio::test(start_paused = true)]
    async fn fast_primary_and_budget_accounting() {
        let budget = HedgeBudget::new();
        assert!(!budget.0.withdraw());

        let mut unary_calls = 0usize;
        for expected in 1..DEPOSITS_PER_HEDGE {
            let value = budget
                .run_unary(
                    DELAY,
                    |_| false,
                    || {
                        unary_calls += 1;
                        let n = unary_calls;
                        async move {
                            sleep(Duration::from_millis(5)).await;
                            Ok::<_, &'static str>(n)
                        }
                    },
                )
                .await
                .unwrap();
            assert_eq!(value, expected);
        }
        assert_eq!(unary_calls, DEPOSITS_PER_HEDGE - 1);
        assert!(!budget.0.withdraw());

        for _ in 0..DEPOSITS_PER_HEDGE {
            let empty = budget
                .run_batch(DELAY, &[] as &[u64], || async {
                    HashMap::<u64, Result<Option<usize>, &str>>::new()
                })
                .await;
            assert!(empty.is_empty());
        }
        assert!(!budget.0.withdraw());

        let mut err_calls = 0usize;
        let err_result = budget
            .run_batch(DELAY, &[1], || {
                err_calls += 1;
                async {
                    sleep(Duration::from_millis(5)).await;
                    err_batch("boom")
                }
            })
            .await;
        assert_eq!(err_result[&1], Err("boom"));
        assert_eq!(err_calls, 1);
        assert!(!budget.0.withdraw());

        let mut batch_calls = 0usize;
        let result = budget
            .run_batch(DELAY, &[1], || {
                batch_calls += 1;
                async {
                    sleep(Duration::from_millis(5)).await;
                    HashMap::from([(1u64, Ok::<Option<&'static str>, &str>(Some("ok")))])
                }
            })
            .await;
        assert_eq!(result[&1], Ok(Some("ok")));
        assert_eq!(batch_calls, 1);
        assert!(budget.0.withdraw());
        assert!(!budget.0.withdraw());
    }

    #[tokio::test(start_paused = true)]
    async fn slow_primary_hedge_race_and_exhausted_budget() {
        let budget = HedgeBudget::funded(3);

        for primary_wins in [false, true] {
            let mut calls = 0usize;
            let loser_completed = Arc::new(AtomicBool::new(false));
            let loser_dropped = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            let result = budget
                .run_unary(
                    DELAY,
                    |_| false,
                    || {
                        let attempt = calls;
                        calls += 1;
                        let dropped = Arc::clone(&loser_dropped);
                        let completed = Arc::clone(&loser_completed);
                        async move {
                            let is_winner = (attempt == 0) == primary_wins;
                            let label = if attempt == 0 { "primary" } else { "hedge" };
                            if is_winner {
                                let wait = if attempt == 0 {
                                    DELAY + Duration::from_millis(5)
                                } else {
                                    Duration::from_millis(5)
                                };
                                sleep(wait).await;
                                Ok::<_, &'static str>(label)
                            } else {
                                let _guard = DropCounter(dropped);
                                sleep(Duration::from_millis(100)).await;
                                completed.store(true, Ordering::SeqCst);
                                Ok(label)
                            }
                        }
                    },
                )
                .await;
            assert_eq!(
                result.unwrap(),
                if primary_wins { "primary" } else { "hedge" }
            );
            assert_eq!(calls, 2);
            assert_eq!(start.elapsed(), DELAY + Duration::from_millis(5));
            assert_eq!(loser_dropped.load(Ordering::SeqCst), 1);
            assert!(!loser_completed.load(Ordering::SeqCst));
        }

        let mut calls = 0usize;
        let primary_dropped = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();
        let batch = budget
            .run_batch(DELAY, &[1], || {
                let attempt = calls;
                calls += 1;
                let dropped = Arc::clone(&primary_dropped);
                async move {
                    if attempt == 0 {
                        let _guard = DropCounter(dropped);
                        sleep(Duration::from_millis(100)).await;
                        HashMap::from([(
                            1u64,
                            Ok::<Option<&'static str>, &'static str>(Some("primary")),
                        )])
                    } else {
                        sleep(Duration::from_millis(5)).await;
                        HashMap::from([(1u64, Ok(None))])
                    }
                }
            })
            .await;
        assert_eq!(batch[&1], Ok(None));
        assert_eq!(calls, 2);
        assert_eq!(start.elapsed(), DELAY + Duration::from_millis(5));
        assert_eq!(primary_dropped.load(Ordering::SeqCst), 1);

        let empty_budget = HedgeBudget::new();
        let mut calls = 0usize;
        let start = Instant::now();
        let result = empty_budget
            .run_unary(
                DELAY,
                |_| false,
                || {
                    calls += 1;
                    async {
                        sleep(Duration::from_millis(50)).await;
                        Ok::<_, &'static str>("primary")
                    }
                },
            )
            .await;
        assert_eq!(result.unwrap(), "primary");
        assert_eq!(calls, 1);
        assert_eq!(start.elapsed(), Duration::from_millis(50));
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_outer_future_drops_both_in_flight_attempts() {
        let budget = HedgeBudget::funded(1);
        let mut calls = 0usize;
        let dropped = Arc::new(AtomicUsize::new(0));

        let result = timeout(
            DELAY + Duration::from_millis(5),
            budget.run_unary(
                DELAY,
                |_| false,
                || {
                    calls += 1;
                    let dropped = Arc::clone(&dropped);
                    async move {
                        let _guard = DropCounter(dropped);
                        pending::<Result<(), &'static str>>().await
                    }
                },
            ),
        )
        .await;
        assert!(result.is_err());
        assert_eq!(calls, 2);
        assert_eq!(dropped.load(Ordering::SeqCst), 2);

        for primary_fails_first in [true, false] {
            let budget = HedgeBudget::funded(1);
            let mut calls = 0usize;
            let dropped = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            let result = budget
                .run_unary(
                    DELAY,
                    |_| true,
                    || {
                        let attempt = calls;
                        calls += 1;
                        let dropped = Arc::clone(&dropped);
                        async move {
                            let _guard = DropCounter(dropped);
                            if (attempt == 0) == primary_fails_first {
                                let delay = if attempt == 0 { 25 } else { 5 };
                                sleep(Duration::from_millis(delay)).await;
                                Err::<(), _>("boom")
                            } else {
                                pending::<Result<(), &'static str>>().await
                            }
                        }
                    },
                )
                .with_budget(Duration::from_millis(40))
                .await;

            assert!(result.is_err(), "primary_fails_first={primary_fails_first}");
            assert_eq!(start.elapsed(), Duration::from_millis(40));
            assert_eq!(calls, 2);
            assert_eq!(dropped.load(Ordering::SeqCst), 2);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn unary_early_and_late_errors() {
        let budget = HedgeBudget::funded(1);
        let mut calls = 0usize;
        let start = Instant::now();
        let result = budget
            .run_unary(
                DELAY,
                |err: &&str| *err == "retryable",
                || {
                    let attempt = calls;
                    calls += 1;
                    async move {
                        if attempt == 0 {
                            sleep(Duration::from_millis(5)).await;
                            Err("retryable")
                        } else {
                            sleep(Duration::from_millis(3)).await;
                            Ok("retry")
                        }
                    }
                },
            )
            .await;
        assert_eq!(result.unwrap(), "retry");
        assert_eq!(calls, 2);
        assert_eq!(start.elapsed(), Duration::from_millis(8));

        let budget = HedgeBudget::funded(1);
        let mut calls = 0usize;
        let err = budget
            .run_unary(
                DELAY,
                |err: &&str| *err == "retryable",
                || {
                    calls += 1;
                    async {
                        sleep(Duration::from_millis(5)).await;
                        Err::<(), _>("fatal")
                    }
                },
            )
            .await
            .unwrap_err();
        assert_eq!(err, "fatal");
        assert_eq!(calls, 1);
        assert!(budget.0.withdraw());

        let budget = HedgeBudget::funded(3);
        let cases = [
            (25, Err("primary failed"), 15, Ok("hedge"), Ok("hedge")),
            (35, Ok("primary"), 5, Err("hedge failed"), Ok("primary")),
            (
                25,
                Err("primary failed"),
                15,
                Err("hedge also failed"),
                Err("hedge also failed"),
            ),
        ];
        for (p_ms, p_res, h_ms, h_res, expected) in cases {
            let mut calls = 0usize;
            let result = budget
                .run_unary(
                    DELAY,
                    |_| true,
                    || {
                        let attempt = calls;
                        calls += 1;
                        async move {
                            let (ms, res) = if attempt == 0 {
                                (p_ms, p_res)
                            } else {
                                (h_ms, h_res)
                            };
                            sleep(Duration::from_millis(ms)).await;
                            res
                        }
                    },
                )
                .await;
            assert_eq!(result, expected);
            assert_eq!(calls, 2);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn batch_hashmap_merges_partial_and_error_responses() {
        let budget = HedgeBudget::funded(4);

        for (hedge_val, expected) in [
            (Ok(Some("hedge")), Ok(Some("hedge"))),
            (Err("hedge also failed"), Err("primary failed")),
        ] {
            let mut calls = 0usize;
            let start = Instant::now();
            let result = budget
                .run_batch(DELAY, &[1], || {
                    let attempt = calls;
                    calls += 1;
                    async move {
                        if attempt == 0 {
                            sleep(Duration::from_millis(25)).await;
                            err_batch("primary failed")
                        } else {
                            sleep(Duration::from_millis(15)).await;
                            HashMap::from([(1u64, hedge_val)])
                        }
                    }
                })
                .await;
            assert_eq!(result[&1], expected);
            assert_eq!(calls, 2);
            assert_eq!(start.elapsed(), DELAY + Duration::from_millis(15));
        }

        let mut calls = 0usize;
        let partial_start = Instant::now();
        let result = budget
            .run_batch(DELAY, &[1, 2, 3, 4], || {
                let attempt = calls;
                calls += 1;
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
        assert_eq!(calls, 2);
        assert_eq!(partial_start.elapsed(), DELAY + Duration::from_millis(15));

        let mut bytes_calls = 0usize;
        let bytes_start = Instant::now();
        let bytes_merged = budget
            .run_batch(SLOW_DELAY, &[1, 2, 3, 4], || {
                let attempt = bytes_calls;
                bytes_calls += 1;
                async move {
                    if attempt == 0 {
                        sleep(Duration::from_millis(40)).await;
                        HashMap::from([
                            (1u64, Ok(Bytes::from_static(b"primary-1"))),
                            (2u64, Err("primary-err-2")),
                            (4u64, Err("primary-err-4")),
                        ])
                    } else {
                        sleep(Duration::from_millis(15)).await;
                        HashMap::from([
                            (1u64, Ok(Bytes::from_static(b"hedge-1"))),
                            (2u64, Ok(Bytes::from_static(b"hedge-2"))),
                            (3u64, Ok(Bytes::from_static(b"hedge-3"))),
                            (4u64, Err("hedge-err-4")),
                        ])
                    }
                }
            })
            .await;
        assert_eq!(bytes_merged[&1], Ok(Bytes::from_static(b"primary-1")));
        assert_eq!(bytes_merged[&2], Ok(Bytes::from_static(b"hedge-2")));
        assert_eq!(bytes_merged[&3], Ok(Bytes::from_static(b"hedge-3")));
        assert_eq!(bytes_merged[&4], Err("primary-err-4"));
        assert_eq!(bytes_calls, 2);
        assert_eq!(
            bytes_start.elapsed(),
            SLOW_DELAY + Duration::from_millis(15)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn batch_vec_merges_errors_short_responses_and_option_values() {
        let budget = HedgeBudget::funded(2);
        let mut calls = 0usize;
        let merged = budget
            .run_batch(SLOW_DELAY, &[1, 2, 3, 4], || {
                let attempt = calls;
                calls += 1;
                async move {
                    if attempt == 0 {
                        sleep(Duration::from_millis(40)).await;
                        vec![
                            Ok(Bytes::from_static(b"primary-1")),
                            Err("primary-err-2"),
                            Err("primary-err-3"),
                        ]
                    } else {
                        sleep(Duration::from_millis(15)).await;
                        vec![
                            Ok(Bytes::from_static(b"hedge-1")),
                            Ok(Bytes::from_static(b"hedge-2")),
                            Err("hedge-err-3"),
                            Ok(Bytes::from_static(b"hedge-4")),
                        ]
                    }
                }
            })
            .await;
        assert_eq!(
            merged,
            vec![
                Ok(Bytes::from_static(b"primary-1")),
                Ok(Bytes::from_static(b"hedge-2")),
                Err("primary-err-3"),
                Ok(Bytes::from_static(b"hedge-4")),
            ]
        );
        assert_eq!(calls, 2);

        let mut opt_calls = 0usize;
        let opt_merged = budget
            .run_batch(DELAY, &[1, 2], || {
                let attempt = opt_calls;
                opt_calls += 1;
                async move {
                    if attempt == 0 {
                        sleep(Duration::from_millis(25)).await;
                        vec![Ok(None)]
                    } else {
                        sleep(Duration::from_millis(10)).await;
                        vec![Ok(Some("from-hedge")), Ok(Some("tail"))]
                    }
                }
            })
            .await;
        assert_eq!(
            opt_merged,
            vec![Ok::<_, &str>(Some("from-hedge")), Ok(Some("tail"))]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn batch_partial_wait_caps_to_delay_and_caller_deadline() {
        for primary_partial in [true, false] {
            for budget_ms in [26u64, 28, 30, 35, 50, 100] {
                let hedge_budget = HedgeBudget::funded(1);
                let mut calls = 0usize;
                let start = Instant::now();
                let result = hedge_budget
                    .run_batch(DELAY, &[1, 2], || {
                        let attempt = calls;
                        calls += 1;
                        async move {
                            if (attempt == 0) == primary_partial {
                                let delay = if attempt == 0 { 25 } else { 5 };
                                sleep(Duration::from_millis(delay)).await;
                                HashMap::from([
                                    (1u64, Ok(Some("kept"))),
                                    (2u64, Err("partial-err")),
                                ])
                            } else {
                                pending::<HashMap<u64, Result<Option<&'static str>, &'static str>>>(
                                )
                                .await
                            }
                        }
                    })
                    .with_budget(Duration::from_millis(budget_ms))
                    .await
                    .expect("partial ok must finish within caller budget");

                assert_eq!(calls, 2);
                assert_eq!(
                    result[&1],
                    Ok(Some("kept")),
                    "primary_partial={primary_partial} budget_ms={budget_ms}"
                );
                assert_eq!(result[&2], Err("partial-err"));
                assert!(
                    start.elapsed() <= Duration::from_millis(budget_ms),
                    "outlived budget: elapsed={:?} budget={budget_ms}ms",
                    start.elapsed()
                );
                if !primary_partial && budget_ms == 100 {
                    assert_eq!(start.elapsed(), DELAY + Duration::from_millis(5) + DELAY);
                } else if !primary_partial && budget_ms == 35 {
                    assert_eq!(start.elapsed(), Duration::from_millis(30));
                }
            }
        }
    }
}
