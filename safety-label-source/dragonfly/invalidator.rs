use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::future::pending as never;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use governor::{DefaultDirectRateLimiter, Quota, RateLimiter};
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;
use tokio::time::{sleep, sleep_until, timeout_at, Instant};
use tracing::warn;

use crate::metrics::LabelMetrics;
use crate::remote::CacheWrite;

use super::envelope::cache_key;

pub(super) const REPEAT_AFTER: Duration = Duration::from_secs(30);
const REPEAT_QUEUE: usize = 500_000;
const RETRY_QUEUE: usize = 2_000_000;
const RETRY_CHANNEL_CAP: usize = 16_384;
const RETRY_SHRINK_THRESHOLD: usize = 65_536;
const DELETE_PERMITS: u32 = 256;
const RETRY_PERMITS: u32 = 128;
const DELETE_RETRY_BACKOFFS: [Duration; 2] =
    [Duration::from_millis(50), Duration::from_millis(200)];
const RETRY_DELAYS: [Duration; 5] = [
    Duration::from_secs(5),
    Duration::from_secs(30),
    Duration::from_secs(120),
    Duration::from_secs(300),
    Duration::from_secs(600),
];
const DELETE_FAIL_LOGS_PER_SEC: u32 = 10;

pub struct LabelCacheInvalidator {
    target: Arc<DeleteTarget>,
    permits: Arc<Semaphore>,
    retry_permits: Arc<Semaphore>,
    repeat_tx: mpsc::Sender<(u64, Instant)>,
    retry_tx: mpsc::Sender<u64>,
    repeats: JoinHandle<()>,
    retries: JoinHandle<()>,
}

struct DeleteTarget {
    cache: Arc<dyn CacheWrite>,
    fail_logs: DefaultDirectRateLimiter,
    metrics: LabelMetrics,
}

impl DeleteTarget {
    async fn delete(&self, tweet_id: u64, attempt: &'static str) -> bool {
        let key = cache_key(tweet_id);
        let mut backoffs = DELETE_RETRY_BACKOFFS.into_iter();
        loop {
            match self.cache.delete(&key).await {
                Ok(()) => return true,
                Err(error) => {
                    if let Some(backoff) = backoffs.next() {
                        sleep(backoff).await;
                    } else {
                        if self.fail_logs.check().is_ok() {
                            warn!(tweet_id, attempt, %error, "label cache delete failed");
                        }
                        return false;
                    }
                }
            }
        }
    }
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
struct Retry {
    due: Instant,
    tweet_id: u64,
    step: usize,
}

impl Retry {
    fn first(tweet_id: u64) -> Self {
        Self {
            due: Instant::now() + RETRY_DELAYS[0],
            tweet_id,
            step: 0,
        }
    }

    fn next(&self) -> Option<Self> {
        let step = self.step + 1;
        let delay = *RETRY_DELAYS.get(step)?;
        Some(Self {
            due: Instant::now() + delay,
            tweet_id: self.tweet_id,
            step,
        })
    }
}

impl LabelCacheInvalidator {
    pub(crate) fn spawn(cache: Arc<dyn CacheWrite>, metrics: LabelMetrics) -> Self {
        Self::with_queues(cache, metrics, REPEAT_QUEUE, RETRY_QUEUE)
    }

    fn with_queues(
        cache: Arc<dyn CacheWrite>,
        metrics: LabelMetrics,
        repeat_queue: usize,
        retry_queue: usize,
    ) -> Self {
        let (repeat_tx, repeat_rx) = mpsc::channel(repeat_queue);
        let (retry_tx, retry_rx) = mpsc::channel(retry_queue.clamp(1, RETRY_CHANNEL_CAP));
        let permits = Arc::new(Semaphore::new(DELETE_PERMITS as usize));
        let retry_permits = Arc::new(Semaphore::new(RETRY_PERMITS as usize));
        let target = Arc::new(DeleteTarget {
            cache,
            fail_logs: RateLimiter::direct(Quota::per_second(
                NonZeroU32::new(DELETE_FAIL_LOGS_PER_SEC).unwrap_or(NonZeroU32::MIN),
            )),
            metrics,
        });
        let repeats = tokio::spawn(repeat(
            repeat_rx,
            Arc::clone(&target),
            Arc::clone(&permits),
            retry_tx.clone(),
        ));
        let retries = tokio::spawn(retry_loop(
            retry_rx,
            Arc::clone(&target),
            Arc::clone(&retry_permits),
            retry_queue,
        ));
        Self {
            target,
            permits,
            retry_permits,
            repeat_tx,
            retry_tx,
            repeats,
            retries,
        }
    }

    pub async fn drain(self, deadline: Instant) {
        let Self {
            permits,
            retry_permits,
            repeat_tx,
            retry_tx,
            mut repeats,
            mut retries,
            ..
        } = self;
        drop(repeat_tx);
        drop(retry_tx);
        let drained = timeout_at(deadline, async {
            if let Err(error) = (&mut repeats).await {
                warn!(%error, "Label cache repeat task failed while draining");
            }
            drop(permits.acquire_many(DELETE_PERMITS).await);
            if let Err(error) = (&mut retries).await {
                warn!(%error, "Label cache retry task failed while draining");
            }
            drop(retry_permits.acquire_many(RETRY_PERMITS).await);
        })
        .await;
        if drained.is_err() {
            repeats.abort();
            retries.abort();
            warn!(
                "Label cache invalidator drain reached its deadline; its queued repeats are lost"
            );
        }
    }

    pub async fn invalidate(&self, tweet_ids: &[u64]) {
        if tweet_ids.is_empty() {
            return;
        }
        let results = futures::future::join_all(tweet_ids.iter().map(|&tweet_id| async move {
            let Ok(_permit) = self.permits.acquire().await else {
                return (tweet_id, false);
            };
            (tweet_id, self.target.delete(tweet_id, "first").await)
        }))
        .await;
        let mut failed = 0;
        let mut retry_dropped = 0;
        for (tweet_id, deleted) in results {
            if !deleted {
                failed += 1;
                if matches!(self.retry_tx.try_send(tweet_id), Err(TrySendError::Full(_))) {
                    retry_dropped += 1;
                }
            }
        }
        let due = Instant::now() + REPEAT_AFTER;
        let dropped = tweet_ids
            .iter()
            .filter(|&&tweet_id| self.repeat_tx.try_send((tweet_id, due)).is_err())
            .count();
        self.target
            .metrics
            .first_deletes(tweet_ids.len() - failed, failed, dropped);
        self.target.metrics.retry_dropped(retry_dropped);
    }
}

async fn repeat(
    mut rx: mpsc::Receiver<(u64, Instant)>,
    target: Arc<DeleteTarget>,
    permits: Arc<Semaphore>,
    retry_tx: mpsc::Sender<u64>,
) {
    while let Some((tweet_id, due)) = rx.recv().await {
        sleep_until(due).await;
        let Ok(permit) = Arc::clone(&permits).acquire_owned().await else {
            return;
        };
        let target = Arc::clone(&target);
        let retry_tx = retry_tx.clone();
        tokio::spawn(async move {
            let deleted = target.delete(tweet_id, "repeat").await;
            target.metrics.repeat_delete(deleted);
            if !deleted && matches!(retry_tx.try_send(tweet_id), Err(TrySendError::Full(_))) {
                target.metrics.retry_dropped(1);
            }
            drop(permit);
        });
    }
}

struct RetryDone {
    item: Retry,
    failed: bool,
}

fn enqueue_new_retry(
    pending: &mut BinaryHeap<Reverse<Retry>>,
    queued: &mut FxHashSet<u64>,
    in_flight: &mut FxHashMap<u64, bool>,
    max_queue: usize,
    tweet_id: u64,
    metrics: &LabelMetrics,
) {
    if queued.contains(&tweet_id) {
        return;
    }
    if let Some(retrigger) = in_flight.get_mut(&tweet_id) {
        *retrigger = true;
        return;
    }
    if queued.len() + in_flight.len() >= max_queue {
        metrics.retry_dropped(1);
        return;
    }
    queued.insert(tweet_id);
    pending.push(Reverse(Retry::first(tweet_id)));
}

async fn wait_next_due(
    due: Option<Instant>,
    permits: &Arc<Semaphore>,
) -> Option<OwnedSemaphorePermit> {
    let Some(due) = due else {
        return never().await;
    };
    sleep_until(due).await;
    Arc::clone(permits).acquire_owned().await.ok()
}

async fn retry_loop(
    mut incoming_rx: mpsc::Receiver<u64>,
    target: Arc<DeleteTarget>,
    permits: Arc<Semaphore>,
    max_queue: usize,
) {
    let (done_tx, mut done_rx) = mpsc::channel::<RetryDone>(RETRY_PERMITS as usize);
    let mut pending: BinaryHeap<Reverse<Retry>> = BinaryHeap::new();
    let mut queued: FxHashSet<u64> = FxHashSet::default();
    let mut in_flight: FxHashMap<u64, bool> = FxHashMap::default();

    loop {
        if incoming_rx.is_closed() {
            return;
        }
        let next_due = pending.peek().map(|Reverse(next)| next.due);
        tokio::select! {
            msg = incoming_rx.recv() => {
                if incoming_rx.is_closed() {
                    return;
                }
                let Some(tweet_id) = msg else { return; };
                enqueue_new_retry(
                    &mut pending,
                    &mut queued,
                    &mut in_flight,
                    max_queue,
                    tweet_id,
                    &target.metrics,
                );
            }
            Some(RetryDone { item, failed }) = done_rx.recv() => {
                let retrigger = in_flight.remove(&item.tweet_id).unwrap_or(false);
                let next = if failed {
                    item.next()
                } else if retrigger {
                    Some(Retry::first(item.tweet_id))
                } else {
                    None
                };
                if let Some(next) = next {
                    queued.insert(next.tweet_id);
                    pending.push(Reverse(next));
                } else if pending.is_empty() && in_flight.is_empty() {
                    if pending.capacity() > RETRY_SHRINK_THRESHOLD {
                        pending.shrink_to_fit();
                    }
                    if queued.capacity() > RETRY_SHRINK_THRESHOLD {
                        queued.shrink_to_fit();
                    }
                }
            }
            permit = wait_next_due(next_due, &permits) => {
                if incoming_rx.is_closed() {
                    return;
                }
                let Some(permit) = permit else { return; };
                let Some(Reverse(item)) = pending.pop() else { continue; };
                queued.remove(&item.tweet_id);
                in_flight.insert(item.tweet_id, false);
                spawn_retry(
                    item,
                    Arc::clone(&target),
                    done_tx.clone(),
                    permit,
                );
            }
        }
    }
}

fn spawn_retry(
    item: Retry,
    target: Arc<DeleteTarget>,
    done_tx: mpsc::Sender<RetryDone>,
    permit: OwnedSemaphorePermit,
) {
    tokio::spawn(async move {
        let key = cache_key(item.tweet_id);
        let failed = match target.cache.delete(&key).await {
            Ok(()) => {
                target.metrics.retry_delete(true);
                false
            }
            Err(error) => {
                if item.next().is_none() {
                    if target.fail_logs.check().is_ok() {
                        warn!(
                            tweet_id = item.tweet_id,
                            attempt = "retry",
                            %error,
                            "label cache delete retries exhausted"
                        );
                    }
                    target.metrics.retry_delete(false);
                }
                true
            }
        };
        drop(done_tx.send(RetryDone { item, failed }).await);
        drop(permit);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;
    use xai_cache::Key;

    use crate::dragonfly::envelope::{Envelope, LabelCachePolicy, Status};
    use crate::dragonfly::test_support::{
        fill, labels, spam, world_every_post, FakeDragonfly, World, BASE_MS,
    };
    use crate::testing::{settle, RecordedStats};

    fn invalidator(w: &World, repeat_queue: usize) -> LabelCacheInvalidator {
        LabelCacheInvalidator::with_queues(
            Arc::<FakeDragonfly>::clone(&w.dragonfly),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&w.stats) as _)),
            repeat_queue,
            RETRY_QUEUE,
        )
    }

    fn invalidator_with_retry_queue(w: &World, retry_queue: usize) -> LabelCacheInvalidator {
        LabelCacheInvalidator::with_queues(
            Arc::<FakeDragonfly>::clone(&w.dragonfly),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&w.stats) as _)),
            REPEAT_QUEUE,
            retry_queue,
        )
    }

    fn deletes(w: &World, attempt: &str, result: &str) -> u64 {
        w.stats.count(
            "vf_label_store_deletes",
            &[("attempt", attempt), ("result", result)],
        )
    }

    fn keys(ids: &[u64]) -> Vec<Key> {
        ids.iter().map(|&id| cache_key(id)).collect()
    }

    #[tokio::test(start_paused = true)]
    async fn a_fill_that_read_manhattan_before_the_label_write_is_deleted_by_the_repeat() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.manhattan.set_spam(1, 0.5);
        w.dragonfly.hold_sets();

        assert_eq!(labels(&w.source.get(&[1], None).await, 1), spam(0.5));
        settle().await;
        w.manhattan.set_spam(1, 0.9);
        invalidator.invalidate(&[1]).await;
        w.dragonfly.release_sets();
        settle().await;

        assert_eq!(
            labels(&w.source.get(&[1], None).await, 1),
            spam(0.5),
            "the fill landed after the first delete"
        );
        tokio::time::sleep(REPEAT_AFTER - Duration::from_secs(1)).await;
        assert_eq!(w.dragonfly.deleted(), keys(&[1]));
        tokio::time::sleep(Duration::from_secs(1)).await;
        settle().await;

        assert_eq!(w.dragonfly.entry(1), None);
        assert_eq!(labels(&w.source.get(&[1], None).await, 1), spam(0.9));
        assert_eq!(deletes(&w, "first", "deleted"), 1);
        assert_eq!(deletes(&w, "repeat", "deleted"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_refresh_that_read_manhattan_before_the_label_write_is_deleted_by_the_repeat() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        let filled_at_ms = BASE_MS - 60_000;
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(filled_at_ms, 0));
        w.manhattan.set_spam(1, 0.5);
        w.dragonfly.hold_sets();

        w.source.get(&[1], None).await;
        settle().await;
        w.manhattan.set_spam(1, 0.9);
        invalidator.invalidate(&[1]).await;
        assert_eq!(w.dragonfly.entry(1), None);
        w.dragonfly.release_sets();
        settle().await;

        assert_eq!(
            w.dragonfly.entry(1).unwrap().0,
            Envelope {
                fill: fill(filled_at_ms, 1),
                status: Status::Found(spam(0.5)),
            },
            "the refresh landed after the first delete"
        );
        tokio::time::sleep(REPEAT_AFTER).await;
        settle().await;

        assert_eq!(w.dragonfly.entry(1), None);
        assert_eq!(labels(&w.source.get(&[1], None).await, 1), spam(0.9));
    }

    #[tokio::test(start_paused = true)]
    async fn a_failed_delete_is_retried_and_still_repeated() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS, 0));
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        invalidator.invalidate(&[1]).await;
        w.dragonfly.failing.store(false, Ordering::SeqCst);
        sleep(RETRY_DELAYS[0]).await;
        settle().await;

        assert_eq!(w.dragonfly.entry(1), None);
        assert_eq!(deletes(&w, "first", "failed"), 1);
        assert_eq!(deletes(&w, "retry", "deleted"), 1);

        sleep(REPEAT_AFTER - RETRY_DELAYS[0]).await;
        settle().await;

        assert_eq!(w.dragonfly.deleted(), keys(&[1, 1, 1, 1, 1]));
        assert_eq!(deletes(&w, "repeat", "deleted"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn failed_repeat_only_recovers_via_stepped_retry() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);

        invalidator.invalidate(&[1]).await;
        assert_eq!(deletes(&w, "first", "deleted"), 1);

        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS, 0));
        w.dragonfly.failing.store(true, Ordering::SeqCst);
        sleep(REPEAT_AFTER + Duration::from_secs(1)).await;
        settle().await;
        assert_eq!(deletes(&w, "repeat", "failed"), 1);
        assert!(w.dragonfly.entry(1).is_some());

        w.dragonfly.failing.store(false, Ordering::SeqCst);
        sleep(RETRY_DELAYS[0]).await;
        settle().await;

        assert_eq!(w.dragonfly.entry(1), None);
        assert_eq!(deletes(&w, "retry", "deleted"), 1);
        assert_eq!(deletes(&w, "retry", "failed"), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn failed_repeat_recovers_after_multi_minute_outage_via_stepped_retry() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS, 0));
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        invalidator.invalidate(&[1]).await;
        sleep(Duration::from_secs(90)).await;
        settle().await;
        assert!(w.dragonfly.entry(1).is_some());
        assert_eq!(deletes(&w, "first", "failed"), 1);
        assert_eq!(deletes(&w, "repeat", "failed"), 1);
        assert_eq!(deletes(&w, "retry", "deleted"), 0);

        w.dragonfly.failing.store(false, Ordering::SeqCst);
        sleep(Duration::from_secs(90)).await;
        settle().await;

        assert_eq!(w.dragonfly.entry(1), None);
        assert_eq!(deletes(&w, "retry", "deleted"), 1);
        assert_eq!(deletes(&w, "retry", "failed"), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn retry_exhausts_all_steps_and_records_failed() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        invalidator.invalidate(&[1]).await;
        let inline_attempts = 1 + DELETE_RETRY_BACKOFFS.len();
        let total_window: Duration = RETRY_DELAYS.into_iter().sum();
        sleep(total_window + Duration::from_secs(60)).await;
        settle().await;

        assert_eq!(deletes(&w, "retry", "failed"), 1);
        assert_eq!(deletes(&w, "retry", "deleted"), 0);
        let expected_attempts = inline_attempts * 2 + RETRY_DELAYS.len();
        assert_eq!(w.dragonfly.deleted().len(), expected_attempts);

        sleep(Duration::from_secs(600)).await;
        settle().await;
        assert_eq!(w.dragonfly.deleted().len(), expected_attempts);
    }

    #[tokio::test(start_paused = true)]
    async fn duplicate_failures_for_same_post_coalesce_in_retry_queue() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        invalidator.invalidate(&[1]).await;
        invalidator.invalidate(&[1]).await;
        w.dragonfly.failing.store(false, Ordering::SeqCst);
        sleep(RETRY_DELAYS[0]).await;
        settle().await;

        assert_eq!(deletes(&w, "first", "failed"), 2);
        assert_eq!(deletes(&w, "retry", "deleted"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn full_retry_queue_drops_excess_and_counts_them() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator_with_retry_queue(&w, 1);
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS, 0));
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        invalidator.invalidate(&[1]).await;
        settle().await;
        invalidator.invalidate(&[2]).await;
        settle().await;

        assert_eq!(deletes(&w, "retry", "dropped_queue_full"), 1);

        w.dragonfly.failing.store(false, Ordering::SeqCst);
        sleep(RETRY_DELAYS[0]).await;
        settle().await;
        assert_eq!(w.dragonfly.entry(1), None);
        assert_eq!(deletes(&w, "retry", "deleted"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn drain_drops_future_retry_timers_and_awaits_in_flight_retry() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        invalidator.invalidate(&[1]).await;
        w.dragonfly.failing.store(false, Ordering::SeqCst);
        *w.dragonfly.delete_latency.lock().unwrap() = Duration::from_secs(2);
        sleep(RETRY_DELAYS[0]).await;
        settle().await;
        let drain_start = Instant::now();
        invalidator
            .drain(drain_start + Duration::from_secs(60))
            .await;

        assert_eq!(deletes(&w, "retry", "deleted"), 1);
        assert_eq!(deletes(&w, "repeat", "deleted"), 1);
        assert!(drain_start.elapsed() < Duration::from_secs(35));
    }

    #[tokio::test(start_paused = true)]
    async fn a_transient_delete_failure_retries_and_succeeds() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS, 0));
        w.dragonfly
            .fail_deletes_remaining
            .store(DELETE_RETRY_BACKOFFS.len(), Ordering::SeqCst);

        let start = tokio::time::Instant::now();
        invalidator.invalidate(&[1]).await;

        assert_eq!(
            start.elapsed(),
            DELETE_RETRY_BACKOFFS.into_iter().sum::<Duration>()
        );
        assert_eq!(w.dragonfly.entry(1), None);
        assert_eq!(w.dragonfly.deleted(), keys(&[1, 1, 1]));
        assert_eq!(deletes(&w, "first", "deleted"), 1);
        assert_eq!(deletes(&w, "first", "failed"), 0);

        w.dragonfly
            .fail_deletes_remaining
            .store(1, Ordering::SeqCst);
        tokio::time::sleep(REPEAT_AFTER + DELETE_RETRY_BACKOFFS[0]).await;
        settle().await;

        assert_eq!(w.dragonfly.deleted(), keys(&[1, 1, 1, 1, 1]));
        assert_eq!(deletes(&w, "repeat", "deleted"), 1);
        assert_eq!(deletes(&w, "repeat", "failed"), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_full_repeat_queue_drops_the_repeat_but_not_the_first_delete() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, 1);

        invalidator.invalidate(&[1, 2]).await;
        tokio::time::sleep(REPEAT_AFTER).await;
        settle().await;

        assert_eq!(w.dragonfly.deleted(), keys(&[1, 2, 1]));
        assert_eq!(deletes(&w, "first", "deleted"), 2);
        assert_eq!(deletes(&w, "repeat", "dropped_queue_full"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn drain_returns_once_the_queued_repeats_have_answered() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        let start = tokio::time::Instant::now();

        invalidator.invalidate(&[1]).await;
        tokio::time::sleep(Duration::from_secs(10)).await;
        invalidator.invalidate(&[2]).await;
        *w.dragonfly.delete_latency.lock().unwrap() = Duration::from_secs(1);
        invalidator.drain(start + Duration::from_secs(60)).await;

        assert_eq!(
            start.elapsed(),
            Duration::from_secs(10) + REPEAT_AFTER + Duration::from_secs(1),
            "the last repeat answered"
        );
        assert_eq!(w.dragonfly.deleted(), keys(&[1, 2, 1, 2]));
        assert_eq!(deletes(&w, "repeat", "deleted"), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn drain_abandons_the_repeats_not_due_by_its_deadline() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        let start = tokio::time::Instant::now();

        invalidator.invalidate(&[1]).await;
        invalidator.drain(start + Duration::from_secs(10)).await;
        assert_eq!(start.elapsed(), Duration::from_secs(10));
        tokio::time::sleep(REPEAT_AFTER).await;
        settle().await;

        assert_eq!(w.dragonfly.deleted(), keys(&[1]));
        assert_eq!(deletes(&w, "repeat", "deleted"), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn invalidate_caps_concurrency_at_delete_permits_and_conserves_delete_metrics() {
        let w = world_every_post(LabelCachePolicy::default());
        let repeat_cap = 300usize;
        let batch_len = 400usize;
        let invalidator = invalidator(&w, repeat_cap);
        *w.dragonfly.delete_latency.lock().unwrap() = Duration::from_millis(5);
        w.dragonfly
            .fail_deletes_remaining
            .store(10, Ordering::SeqCst);

        let ids: Vec<u64> = (1..=batch_len as u64).collect();
        invalidator.invalidate(&ids).await;
        invalidator
            .drain(tokio::time::Instant::now() + REPEAT_AFTER + Duration::from_secs(30))
            .await;

        let peak = w.dragonfly.max_in_flight_deletes.load(Ordering::SeqCst);
        assert!(
            peak <= DELETE_PERMITS as usize,
            "peak in-flight deletes {peak} exceeded DELETE_PERMITS ({DELETE_PERMITS})"
        );
        assert_eq!(
            deletes(&w, "first", "deleted") + deletes(&w, "first", "failed"),
            batch_len as u64
        );
        assert_eq!(
            deletes(&w, "repeat", "deleted")
                + deletes(&w, "repeat", "failed")
                + deletes(&w, "repeat", "dropped_queue_full"),
            batch_len as u64
        );
        assert_eq!(
            deletes(&w, "repeat", "dropped_queue_full"),
            (batch_len - repeat_cap) as u64
        );
    }
}
