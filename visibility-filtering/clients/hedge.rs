use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::{sleep, timeout_at, Instant};
use tower::retry::budget::{Budget, TpsBudget};
use xai_visibility_common::client_rpc::grpc_timeout_expired;

pub(crate) fn status_expired(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::DeadlineExceeded || grpc_timeout_expired(status)
}

pub(crate) fn is_retryable_status(status: &tonic::Status) -> bool {
    !status_expired(status)
        && matches!(
            status.code(),
            tonic::Code::Unavailable
                | tonic::Code::Internal
                | tonic::Code::Unknown
                | tonic::Code::Aborted
        )
}

pub(crate) fn error_expired(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<tonic::TimeoutExpired>()
            || cause
                .downcast_ref::<tonic::Status>()
                .is_some_and(|status| status.code() == tonic::Code::DeadlineExceeded)
    })
}

const HEDGE_BUDGET_TTL: Duration = Duration::from_secs(10);
const HEDGE_BUDGET_MIN_PER_SEC: u32 = 0;
const HEDGE_BUDGET_RATIO: f32 = 0.05;
const PARTIAL_WAIT_ALLOWANCE: Duration = Duration::from_millis(5);
#[cfg(test)]
const DEPOSITS_PER_HEDGE: usize = (1.0 / HEDGE_BUDGET_RATIO) as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum HedgeOutcome {
    Fired,
    Exhausted,
    Won,
}

pub(crate) type HedgeLabel = (&'static str, &'static str);

pub(crate) trait HedgeMetrics: Send + Sync {
    fn record(&self, label: HedgeLabel, outcome: HedgeOutcome);
}

#[cfg(test)]
pub(crate) struct NoopHedgeMetrics;

#[cfg(test)]
impl HedgeMetrics for NoopHedgeMetrics {
    fn record(&self, _: HedgeLabel, _: HedgeOutcome) {}
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct RecordingHedgeMetrics(std::sync::Mutex<Vec<(HedgeLabel, HedgeOutcome)>>);

#[cfg(test)]
impl RecordingHedgeMetrics {
    pub(crate) fn take(&self) -> Vec<(HedgeLabel, HedgeOutcome)> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

#[cfg(test)]
impl HedgeMetrics for RecordingHedgeMetrics {
    fn record(&self, label: HedgeLabel, outcome: HedgeOutcome) {
        self.0.lock().unwrap().push((label, outcome));
    }
}

pub(crate) struct HedgePolicy {
    budget: TpsBudget,
    delay: Duration,
    metrics: Arc<dyn HedgeMetrics>,
}

impl HedgePolicy {
    pub(crate) fn new(delay: Duration, metrics: Arc<dyn HedgeMetrics>) -> Self {
        Self {
            budget: TpsBudget::new(
                HEDGE_BUDGET_TTL,
                HEDGE_BUDGET_MIN_PER_SEC,
                HEDGE_BUDGET_RATIO,
            ),
            delay,
            metrics,
        }
    }

    #[cfg(test)]
    pub(crate) fn unfunded(delay: Duration) -> Self {
        Self::new(delay, Arc::new(NoopHedgeMetrics))
    }

    #[cfg(test)]
    pub(crate) fn funded(delay: Duration, tokens: usize) -> Self {
        Self::funded_with(delay, tokens, Arc::new(NoopHedgeMetrics))
    }

    #[cfg(test)]
    pub(crate) fn funded_with(
        delay: Duration,
        tokens: usize,
        metrics: Arc<dyn HedgeMetrics>,
    ) -> Self {
        let policy = Self::new(delay, metrics);
        for _ in 0..(tokens * DEPOSITS_PER_HEDGE) {
            policy.budget.deposit();
        }
        policy
    }

    pub(crate) async fn run_unary<T, E, F, Fut>(
        &self,
        label: HedgeLabel,
        is_retryable: impl Fn(&E) -> bool,
        is_expired: impl Fn(&E) -> bool,
        call: F,
    ) -> Result<T, E>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        race(
            &self.budget,
            self.delay,
            &*self.metrics,
            label,
            call,
            UnaryStrategy {
                is_retryable,
                is_expired,
            },
        )
        .await
    }

    pub(crate) async fn run_batch<K, B, F, Fut>(
        &self,
        label: HedgeLabel,
        keys: &[K],
        not_found: NotFoundPolicy,
        call: F,
    ) -> B
    where
        B: HedgeBatch<K>,
        F: FnMut() -> Fut,
        Fut: Future<Output = B>,
    {
        race(
            &self.budget,
            self.delay,
            &*self.metrics,
            label,
            call,
            BatchStrategy { keys, not_found },
        )
        .await
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotFoundPolicy {
    Complete,
    Incomplete,
}

pub(crate) trait HedgeBatch<K>: Sized {
    fn is_complete(&self, keys: &[K], not_found: NotFoundPolicy) -> bool;
    fn has_any_ok(&self) -> bool;
    fn merge(self, second: Self) -> (Self, bool);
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

    fn merge(&self, primary: R, hedge: R) -> (R, bool);
}

struct UnaryStrategy<R, X> {
    is_retryable: R,
    is_expired: X,
}

impl<T, E, R, X> Strategy<Result<T, E>> for UnaryStrategy<R, X>
where
    R: Fn(&E) -> bool,
    X: Fn(&E) -> bool,
{
    fn retry_early(&self, first: &Result<T, E>) -> bool {
        first.as_ref().is_err_and(|err| (self.is_retryable)(err))
    }

    fn is_complete(&self, response: &Result<T, E>) -> bool {
        response.is_ok()
    }

    fn merge(&self, primary: Result<T, E>, hedge: Result<T, E>) -> (Result<T, E>, bool) {
        match (primary, hedge) {
            (Ok(value), _) => (Ok(value), false),
            (Err(_), Ok(value)) => (Ok(value), true),
            (Err(first), Err(second)) => {
                let err = if (self.is_expired)(&second) && !(self.is_expired)(&first) {
                    first
                } else {
                    second
                };
                (Err(err), false)
            }
        }
    }
}

struct BatchStrategy<'a, K> {
    keys: &'a [K],
    not_found: NotFoundPolicy,
}

impl<K, B> Strategy<B> for BatchStrategy<'_, K>
where
    B: HedgeBatch<K>,
{
    fn is_complete(&self, response: &B) -> bool {
        response.is_complete(self.keys, self.not_found)
    }

    fn should_deposit(&self, response: &B) -> bool {
        !self.keys.is_empty() && response.is_complete(self.keys, self.not_found)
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

    fn merge(&self, primary: B, hedge: B) -> (B, bool) {
        primary.merge(hedge)
    }
}

async fn race<R, F, Fut, S>(
    budget: &TpsBudget,
    delay: Duration,
    metrics: &dyn HedgeMetrics,
    label: HedgeLabel,
    mut call: F,
    strategy: S,
) -> R
where
    F: FnMut() -> Fut,
    Fut: Future<Output = R>,
    S: Strategy<R>,
{
    enum FirstFinished<R> {
        Primary(R),
        Hedge(R),
    }

    let record = |outcome: HedgeOutcome| {
        metrics.record(label, outcome);
    };

    let result = {
        let mut primary = pin!(call());
        let mut timer = pin!(sleep(delay));

        let early = tokio::select! {
            biased;
            result = &mut primary => Some(result),
            () = &mut timer => None,
        };

        if let Some(result) = early {
            if strategy.retry_early(&result) {
                if budget.withdraw() {
                    record(HedgeOutcome::Fired);
                    let (merged, won) = strategy.merge(result, call().await);
                    if won {
                        record(HedgeOutcome::Won);
                    }
                    merged
                } else {
                    record(HedgeOutcome::Exhausted);
                    result
                }
            } else {
                result
            }
        } else if !budget.withdraw() {
            record(HedgeOutcome::Exhausted);
            primary.await
        } else {
            record(HedgeOutcome::Fired);
            let mut hedge = pin!(call());
            let first = tokio::select! {
                biased;
                result = &mut primary => FirstFinished::Primary(result),
                result = &mut hedge => FirstFinished::Hedge(result),
            };
            let (first, second, hedge_first) = match first {
                FirstFinished::Primary(resp) => (resp, hedge, false),
                FirstFinished::Hedge(resp) => (resp, primary, true),
            };
            if strategy.is_complete(&first) {
                if hedge_first {
                    record(HedgeOutcome::Won);
                }
                first
            } else {
                let other = if let Some(wait_until) = S::partial_wait_cap(&first, delay) {
                    timeout_at(wait_until, second).await.ok()
                } else {
                    Some(second.await)
                };
                match other {
                    None => {
                        if hedge_first {
                            record(HedgeOutcome::Won);
                        }
                        first
                    }
                    Some(other) => {
                        let (primary, hedge) = if hedge_first {
                            (other, first)
                        } else {
                            (first, other)
                        };
                        let (merged, won) = strategy.merge(primary, hedge);
                        if won {
                            record(HedgeOutcome::Won);
                        }
                        merged
                    }
                }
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
    use std::collections::hash_map::Entry;
    use std::collections::HashMap;
    use std::future::pending;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tokio::time::timeout;
    use xai_x_rpc::WithBudget;

    const DELAY: Duration = Duration::from_millis(20);
    const LABEL: HedgeLabel = ("tes", "test_call");

    fn funded(delay: Duration, tokens: usize) -> HedgePolicy {
        HedgePolicy::funded(delay, tokens)
    }

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct TestBatch<V>(HashMap<u64, Result<Option<V>, &'static str>>);

    impl<V> TestBatch<V> {
        fn from_rows<const N: usize>(rows: [(u64, Result<Option<V>, &'static str>); N]) -> Self {
            Self(HashMap::from(rows))
        }
    }

    impl<V> HedgeBatch<u64> for TestBatch<V> {
        fn is_complete(&self, keys: &[u64], not_found: NotFoundPolicy) -> bool {
            keys.iter().all(|key| match self.0.get(key) {
                Some(Ok(Some(_))) => true,
                Some(Ok(None)) => not_found == NotFoundPolicy::Complete,
                Some(Err(_)) | None => false,
            })
        }

        fn has_any_ok(&self) -> bool {
            self.0.values().any(Result::is_ok)
        }

        fn merge(mut self, second: Self) -> (Self, bool) {
            let mut rescued = false;
            for (key, candidate) in second.0 {
                match self.0.entry(key) {
                    Entry::Vacant(slot) => {
                        rescued |= candidate.is_ok();
                        slot.insert(candidate);
                    }
                    Entry::Occupied(mut slot) => {
                        let replace = matches!(
                            (slot.get(), &candidate),
                            (Err(_), Ok(_)) | (Ok(None), Ok(Some(_)))
                        );
                        if replace {
                            *slot.get_mut() = candidate;
                            rescued = true;
                        }
                    }
                }
            }
            (self, rescued)
        }
    }

    fn err_batch(err: &'static str) -> TestBatch<&'static str> {
        TestBatch::from_rows([(1, Err(err))])
    }

    #[tokio::test(start_paused = true)]
    async fn fast_primary_and_budget_accounting() {
        let policy = HedgePolicy::unfunded(DELAY);
        assert!(!policy.budget.withdraw());

        let mut unary_calls = 0usize;
        for expected in 1..DEPOSITS_PER_HEDGE {
            let value = policy
                .run_unary(
                    LABEL,
                    |_| false,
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
        assert!(!policy.budget.withdraw());

        for _ in 0..DEPOSITS_PER_HEDGE {
            let empty = policy
                .run_batch(LABEL, &[] as &[u64], NotFoundPolicy::Complete, || async {
                    TestBatch::<usize>(HashMap::new())
                })
                .await;
            assert!(empty.0.is_empty());
        }
        assert!(!policy.budget.withdraw());

        let mut err_calls = 0usize;
        let err_result = policy
            .run_batch(LABEL, &[1], NotFoundPolicy::Complete, || {
                err_calls += 1;
                async {
                    sleep(Duration::from_millis(5)).await;
                    err_batch("boom")
                }
            })
            .await;
        assert_eq!(err_result.0[&1], Err("boom"));
        assert_eq!(err_calls, 1);
        assert!(!policy.budget.withdraw());

        let mut batch_calls = 0usize;
        let result = policy
            .run_batch(LABEL, &[1], NotFoundPolicy::Complete, || {
                batch_calls += 1;
                async {
                    sleep(Duration::from_millis(5)).await;
                    TestBatch::from_rows([(1, Ok(Some("ok")))])
                }
            })
            .await;
        assert_eq!(result.0[&1], Ok(Some("ok")));
        assert_eq!(batch_calls, 1);
        assert!(policy.budget.withdraw());
        assert!(!policy.budget.withdraw());
    }

    #[tokio::test(start_paused = true)]
    async fn slow_primary_hedge_race_and_exhausted_budget() {
        let policy = funded(DELAY, 3);

        for primary_wins in [false, true] {
            let mut calls = 0usize;
            let loser_completed = Arc::new(AtomicBool::new(false));
            let loser_dropped = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            let result = policy
                .run_unary(
                    LABEL,
                    |_| false,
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
        let batch = policy
            .run_batch(LABEL, &[1], NotFoundPolicy::Complete, || {
                let attempt = calls;
                calls += 1;
                let dropped = Arc::clone(&primary_dropped);
                async move {
                    if attempt == 0 {
                        let _guard = DropCounter(dropped);
                        sleep(Duration::from_millis(100)).await;
                        TestBatch::from_rows([(1, Ok(Some("primary")))])
                    } else {
                        sleep(Duration::from_millis(5)).await;
                        TestBatch::from_rows([(1, Ok(None))])
                    }
                }
            })
            .await;
        assert_eq!(batch.0[&1], Ok(None));
        assert_eq!(calls, 2);
        assert_eq!(start.elapsed(), DELAY + Duration::from_millis(5));
        assert_eq!(primary_dropped.load(Ordering::SeqCst), 1);

        let empty_policy = HedgePolicy::unfunded(DELAY);
        let mut calls = 0usize;
        let start = Instant::now();
        let result = empty_policy
            .run_unary(
                LABEL,
                |_| false,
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
    async fn not_found_policy_controls_hedge_completion_and_budget_deposits() {
        let policy = funded(DELAY, 1);
        let mut calls = 0usize;
        let start = Instant::now();
        let waited = policy
            .run_batch(LABEL, &[1], NotFoundPolicy::Incomplete, || {
                let attempt = calls;
                calls += 1;
                async move {
                    if attempt == 0 {
                        sleep(Duration::from_millis(35)).await;
                        TestBatch::from_rows([(1, Ok(Some("primary")))])
                    } else {
                        sleep(Duration::from_millis(5)).await;
                        TestBatch::from_rows([(1, Ok(None))])
                    }
                }
            })
            .await;
        assert_eq!(waited.0[&1], Ok(Some("primary")));
        assert_eq!(calls, 2);
        assert_eq!(start.elapsed(), Duration::from_millis(35));

        let unfunded_incomplete = HedgePolicy::unfunded(DELAY);
        let unfunded_complete = HedgePolicy::unfunded(DELAY);
        for _ in 0..DEPOSITS_PER_HEDGE {
            unfunded_incomplete
                .run_batch(LABEL, &[1], NotFoundPolicy::Incomplete, || async {
                    TestBatch::<&str>::from_rows([(1, Ok(None))])
                })
                .await;
            unfunded_complete
                .run_batch(LABEL, &[1], NotFoundPolicy::Complete, || async {
                    TestBatch::<&str>::from_rows([(1, Ok(None))])
                })
                .await;
        }
        assert!(!unfunded_incomplete.budget.withdraw());
        assert!(unfunded_complete.budget.withdraw());
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_outer_future_drops_both_in_flight_attempts() {
        let policy = funded(DELAY, 1);
        let mut calls = 0usize;
        let dropped = Arc::new(AtomicUsize::new(0));

        let result = timeout(
            DELAY + Duration::from_millis(5),
            policy.run_unary(
                LABEL,
                |_| false,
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
            let policy = funded(DELAY, 1);
            let mut calls = 0usize;
            let dropped = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            let result = policy
                .run_unary(
                    LABEL,
                    |_| true,
                    |_| false,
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
        let policy = funded(DELAY, 1);
        let mut calls = 0usize;
        let start = Instant::now();
        let result = policy
            .run_unary(
                LABEL,
                |err: &&str| *err == "retryable",
                |_| false,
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

        let policy = funded(DELAY, 1);
        let mut calls = 0usize;
        let err = policy
            .run_unary(
                LABEL,
                |err: &&str| *err == "retryable",
                |_| false,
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
        assert!(policy.budget.withdraw());

        let policy = funded(DELAY, 9);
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
            (25, Err("retryable"), 15, Err("expired"), Err("retryable")),
            (35, Err("retryable"), 5, Err("expired"), Err("retryable")),
            (25, Err("cancelled"), 15, Err("expired"), Err("cancelled")),
            (35, Err("cancelled"), 5, Err("expired"), Err("cancelled")),
            (25, Err("expired"), 15, Err("cancelled"), Err("cancelled")),
            (25, Err("expired"), 15, Err("expired"), Err("expired")),
        ];
        for (p_ms, p_res, h_ms, h_res, expected) in cases {
            let mut calls = 0usize;
            let result = policy
                .run_unary(
                    LABEL,
                    |err: &&str| *err == "retryable",
                    |err: &&str| *err == "expired",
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
    async fn batch_merges_partial_and_error_responses() {
        let policy = funded(DELAY, 3);

        for (hedge_val, expected) in [
            (Ok(Some("hedge")), Ok(Some("hedge"))),
            (Err("hedge also failed"), Err("primary failed")),
        ] {
            let mut calls = 0usize;
            let start = Instant::now();
            let result = policy
                .run_batch(LABEL, &[1], NotFoundPolicy::Complete, || {
                    let attempt = calls;
                    calls += 1;
                    async move {
                        if attempt == 0 {
                            sleep(Duration::from_millis(25)).await;
                            err_batch("primary failed")
                        } else {
                            sleep(Duration::from_millis(15)).await;
                            TestBatch::from_rows([(1, hedge_val)])
                        }
                    }
                })
                .await;
            assert_eq!(result.0[&1], expected);
            assert_eq!(calls, 2);
            assert_eq!(start.elapsed(), DELAY + Duration::from_millis(15));
        }

        let mut calls = 0usize;
        let partial_start = Instant::now();
        let result = policy
            .run_batch(LABEL, &[1, 2, 3, 4], NotFoundPolicy::Complete, || {
                let attempt = calls;
                calls += 1;
                async move {
                    if attempt == 0 {
                        sleep(Duration::from_millis(25)).await;
                        TestBatch::from_rows([
                            (1, Ok(Some("from-primary"))),
                            (2, Err("bad key")),
                            (3, Ok(None)),
                        ])
                    } else {
                        sleep(Duration::from_millis(15)).await;
                        TestBatch::from_rows([
                            (1, Err("hedge missed 1")),
                            (2, Ok(Some("rescued-by-hedge"))),
                            (3, Ok(Some("restrictive-from-hedge"))),
                            (4, Ok(None)),
                        ])
                    }
                }
            })
            .await;
        assert_eq!(result.0[&1], Ok(Some("from-primary")));
        assert_eq!(result.0[&2], Ok(Some("rescued-by-hedge")));
        assert_eq!(result.0[&3], Ok(Some("restrictive-from-hedge")));
        assert_eq!(result.0[&4], Ok(None));
        assert_eq!(calls, 2);
        assert_eq!(partial_start.elapsed(), DELAY + Duration::from_millis(15));
    }

    #[tokio::test(start_paused = true)]
    async fn batch_partial_wait_caps_to_delay_and_caller_deadline() {
        for primary_partial in [true, false] {
            for budget_ms in [26u64, 28, 30, 35, 50, 100] {
                let policy = funded(DELAY, 1);
                let mut calls = 0usize;
                let start = Instant::now();
                let result = policy
                    .run_batch(LABEL, &[1, 2], NotFoundPolicy::Complete, || {
                        let attempt = calls;
                        calls += 1;
                        async move {
                            if (attempt == 0) == primary_partial {
                                let delay = if attempt == 0 { 25 } else { 5 };
                                sleep(Duration::from_millis(delay)).await;
                                TestBatch::from_rows([
                                    (1, Ok(Some("kept"))),
                                    (2, Err("partial-err")),
                                ])
                            } else {
                                pending::<TestBatch<&'static str>>().await
                            }
                        }
                    })
                    .with_budget(Duration::from_millis(budget_ms))
                    .await
                    .expect("partial ok must finish within caller budget");

                assert_eq!(calls, 2);
                assert_eq!(
                    result.0[&1],
                    Ok(Some("kept")),
                    "primary_partial={primary_partial} budget_ms={budget_ms}"
                );
                assert_eq!(result.0[&2], Err("partial-err"));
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

    #[tokio::test(start_paused = true)]
    async fn hedge_attempts_records_fired_exhausted_and_won_for_unary_and_batch() {
        let recording = Arc::new(RecordingHedgeMetrics::default());
        let outcomes = |label: HedgeLabel, expected: &[HedgeOutcome]| {
            let want: Vec<(HedgeLabel, HedgeOutcome)> =
                expected.iter().map(|&outcome| (label, outcome)).collect();
            assert_eq!(recording.take(), want);
        };

        let unary = |tokens, p, h, want, expected: &'static [HedgeOutcome]| {
            let recording = Arc::clone(&recording);
            async move {
                let policy = HedgePolicy::funded_with(DELAY, tokens, recording);
                let mut attempt = 0usize;
                let res = policy
                    .run_unary(
                        ("about_this_account", "viewer_country"),
                        |e: &&str| *e == "retryable",
                        |_| false,
                        || {
                            let n = attempt;
                            attempt += 1;
                            async move {
                                let (ms, out) = if n == 0 { p } else { h };
                                sleep(Duration::from_millis(ms)).await;
                                out
                            }
                        },
                    )
                    .await;
                assert_eq!(res, want);
                outcomes(("about_this_account", "viewer_country"), expected);
            }
        };
        unary(
            1,
            (100, Ok("p")),
            (5, Ok("h")),
            Ok("h"),
            &[HedgeOutcome::Fired, HedgeOutcome::Won],
        )
        .await;
        unary(
            1,
            (25, Ok("p")),
            (50, Ok("h")),
            Ok("p"),
            &[HedgeOutcome::Fired],
        )
        .await;
        unary(
            1,
            (3, Err("retryable")),
            (3, Ok("h")),
            Ok("h"),
            &[HedgeOutcome::Fired, HedgeOutcome::Won],
        )
        .await;
        unary(
            0,
            (50, Ok("p")),
            (0, Ok("h")),
            Ok("p"),
            &[HedgeOutcome::Exhausted],
        )
        .await;
        unary(
            0,
            (2, Err("retryable")),
            (0, Ok("h")),
            Err("retryable"),
            &[HedgeOutcome::Exhausted],
        )
        .await;

        let batch = |tokens,
                     p_ms: Option<u64>,
                     p_rows: [(u64, Result<Option<i32>, &'static str>); 2],
                     h_ms,
                     h_rows: [(u64, Result<Option<i32>, &'static str>); 2],
                     expected: &'static [HedgeOutcome]| {
            let recording = Arc::clone(&recording);
            async move {
                let policy = HedgePolicy::funded_with(DELAY, tokens, recording);
                let mut attempt = 0usize;
                let _ = policy
                    .run_batch(
                        ("articles", "article_lifecycle"),
                        &[1, 2],
                        NotFoundPolicy::Complete,
                        || {
                            let n = attempt;
                            attempt += 1;
                            async move {
                                if n == 0 {
                                    match p_ms {
                                        Some(ms) => {
                                            sleep(Duration::from_millis(ms)).await;
                                            TestBatch::from_rows(p_rows)
                                        }
                                        None => pending::<TestBatch<i32>>().await,
                                    }
                                } else {
                                    sleep(Duration::from_millis(h_ms)).await;
                                    TestBatch::from_rows(h_rows)
                                }
                            }
                        },
                    )
                    .await;
                outcomes(("articles", "article_lifecycle"), expected);
            }
        };
        let ok = [(1, Ok(Some(1))), (2, Ok(Some(2)))];
        let partial = [(1, Ok(Some(1))), (2, Err("e"))];
        let rescued = [(1, Err("m")), (2, Ok(None))];
        batch(
            1,
            Some(25),
            partial,
            10,
            rescued,
            &[HedgeOutcome::Fired, HedgeOutcome::Won],
        )
        .await;
        batch(1, Some(25), partial, 10, partial, &[HedgeOutcome::Fired]).await;
        batch(1, Some(30), ok, 5, partial, &[HedgeOutcome::Fired]).await;
        batch(
            1,
            None,
            partial,
            5,
            partial,
            &[HedgeOutcome::Fired, HedgeOutcome::Won],
        )
        .await;
        batch(0, Some(50), ok, 5, ok, &[HedgeOutcome::Exhausted]).await;
    }
}
