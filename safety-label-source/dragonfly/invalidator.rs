use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, Semaphore};
use tokio::task::JoinHandle;
use tracing::warn;

use crate::metrics::{self, DeleteAttempt, DeleteResult, LabelMetrics};
use crate::remote::CacheWrite;

use super::envelope::cache_key;

pub(super) const REPEAT_AFTER: Duration = Duration::from_secs(30);
const REPEAT_QUEUE: usize = 500_000;
const DELETE_PERMITS: u32 = 256;

pub struct LabelCacheInvalidator {
    cache: Arc<dyn CacheWrite>,
    permits: Arc<Semaphore>,
    repeat_tx: mpsc::Sender<Repeat>,
    repeats: JoinHandle<()>,
    metrics: LabelMetrics,
}

struct Repeat {
    tweet_id: u64,
    due: tokio::time::Instant,
}

impl LabelCacheInvalidator {
    pub(crate) fn spawn(cache: Arc<dyn CacheWrite>, metrics: LabelMetrics) -> Self {
        Self::with_repeat_queue(cache, metrics, REPEAT_QUEUE)
    }

    fn with_repeat_queue(cache: Arc<dyn CacheWrite>, metrics: LabelMetrics, queue: usize) -> Self {
        let (repeat_tx, repeat_rx) = mpsc::channel(queue);
        let permits = Arc::new(Semaphore::new(DELETE_PERMITS as usize));
        let repeats = tokio::spawn(repeat(
            repeat_rx,
            Arc::clone(&cache),
            Arc::clone(&permits),
            metrics.clone(),
        ));
        Self {
            cache,
            permits,
            repeat_tx,
            repeats,
            metrics,
        }
    }

    pub async fn drain(self, deadline: tokio::time::Instant) {
        let Self {
            permits,
            repeat_tx,
            mut repeats,
            ..
        } = self;
        drop(repeat_tx);
        let drained = tokio::time::timeout_at(deadline, async {
            if let Err(error) = (&mut repeats).await {
                warn!(%error, "Label cache repeat task failed while draining");
            }
            drop(permits.acquire_many(DELETE_PERMITS).await);
        })
        .await;
        if drained.is_err() {
            repeats.abort();
            warn!(
                "Label cache invalidator drain reached its deadline; its queued repeats are lost"
            );
        }
    }

    pub async fn invalidate(&self, tweet_ids: &[u64]) {
        let results = futures::future::join_all(tweet_ids.iter().map(|&tweet_id| async move {
            let Ok(_permit) = self.permits.acquire().await else {
                return DeleteResult::Failed;
            };
            delete(self.cache.as_ref(), tweet_id).await
        }))
        .await;
        let failed = results
            .iter()
            .filter(|&&result| result == DeleteResult::Failed)
            .count();
        metrics::record_deletes(
            &self.metrics,
            DeleteAttempt::First,
            DeleteResult::Deleted,
            results.len() - failed,
        );
        metrics::record_deletes(
            &self.metrics,
            DeleteAttempt::First,
            DeleteResult::Failed,
            failed,
        );

        let due = tokio::time::Instant::now() + REPEAT_AFTER;
        let dropped = tweet_ids
            .iter()
            .filter(|&&tweet_id| self.repeat_tx.try_send(Repeat { tweet_id, due }).is_err())
            .count();
        metrics::record_deletes(
            &self.metrics,
            DeleteAttempt::Repeat,
            DeleteResult::DroppedQueueFull,
            dropped,
        );
    }
}

async fn delete(cache: &dyn CacheWrite, tweet_id: u64) -> DeleteResult {
    match cache.delete(&cache_key(tweet_id)).await {
        Ok(()) => DeleteResult::Deleted,
        Err(_) => DeleteResult::Failed,
    }
}

async fn repeat(
    mut rx: mpsc::Receiver<Repeat>,
    cache: Arc<dyn CacheWrite>,
    permits: Arc<Semaphore>,
    metrics: LabelMetrics,
) {
    while let Some(Repeat { tweet_id, due }) = rx.recv().await {
        tokio::time::sleep_until(due).await;
        let Ok(permit) = Arc::clone(&permits).acquire_owned().await else {
            return;
        };
        let cache = Arc::clone(&cache);
        let metrics = metrics.clone();
        tokio::spawn(async move {
            let result = delete(cache.as_ref(), tweet_id).await;
            metrics::record_deletes(&metrics, DeleteAttempt::Repeat, result, 1);
            drop(permit);
        });
    }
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
        LabelCacheInvalidator::with_repeat_queue(
            Arc::<FakeDragonfly>::clone(&w.dragonfly),
            LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&w.stats) as _)),
            repeat_queue,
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
    async fn a_failed_delete_is_counted_and_still_repeated() {
        let w = world_every_post(LabelCachePolicy::default());
        let invalidator = invalidator(&w, REPEAT_QUEUE);
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        invalidator.invalidate(&[1]).await;
        w.dragonfly.failing.store(false, Ordering::SeqCst);
        tokio::time::sleep(REPEAT_AFTER).await;
        settle().await;

        assert_eq!(w.dragonfly.deleted(), keys(&[1, 1]));
        assert_eq!(deletes(&w, "first", "failed"), 1);
        assert_eq!(deletes(&w, "repeat", "deleted"), 1);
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
}
