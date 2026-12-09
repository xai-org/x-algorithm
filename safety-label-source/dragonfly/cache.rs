use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use enum_map::EnumMap;
use rustc_hash::FxHashSet;
use tokio::sync::mpsc;
use xai_cache::Key;

use crate::decode::RawSafetyLabel;
use crate::metrics::{CacheKeyCounts, CacheTier, LabelMetrics, RefreshResult};
use crate::remote::{cache_reply, CacheWrite, FallbackReason, LabelSource, ManhattanSource, Scan};

use super::envelope::{cache_key, encode_entry, Envelope, Fill, ReadContext, Status};
use super::invalidator::REPEAT_AFTER;

pub(super) const WRITE_TTL_SECS: u32 = 24 * 60 * 60;
const FILL_QUEUE_KEYS: usize = 10_000;
const FILL_BATCH_KEYS: usize = 100;

pub(crate) enum EntryRead {
    Hit {
        envelope: Envelope,
        refresh: Option<FillJob>,
    },
    Miss,
    Failed,
}

pub(crate) struct FillJob {
    pub(crate) tweet_id: u64,
    pub(crate) fill: Fill,
    pub(crate) labels: FillLabels,
}

pub(crate) enum FillLabels {
    Scanned {
        items: Vec<RawSafetyLabel>,
        read_at: tokio::time::Instant,
    },
    Reread,
    Refresh {
        entry: Envelope,
        served_at_ms: u64,
    },
}

pub(crate) struct DragonflySource {
    cache: Arc<dyn CacheWrite>,
    manhattan: ManhattanSource,
    fill_tx: mpsc::Sender<FillJob>,
    pending_fills: Arc<Mutex<FxHashSet<u64>>>,
    metrics: LabelMetrics,
}

impl DragonflySource {
    pub(crate) fn spawn(
        cache: Arc<dyn CacheWrite>,
        manhattan: ManhattanSource,
        metrics: LabelMetrics,
    ) -> Arc<Self> {
        let (source, rx) = Self::without_fill_task(cache, manhattan, metrics, FILL_QUEUE_KEYS);
        tokio::spawn(drain(
            rx,
            Arc::clone(&source.cache),
            source.manhattan.clone(),
            Arc::clone(&source.pending_fills),
            source.metrics.clone(),
        ));
        Arc::new(source)
    }

    pub(super) fn without_fill_task(
        cache: Arc<dyn CacheWrite>,
        manhattan: ManhattanSource,
        metrics: LabelMetrics,
        queue_keys: usize,
    ) -> (Self, mpsc::Receiver<FillJob>) {
        let (fill_tx, rx) = mpsc::channel(queue_keys);
        let source = Self {
            cache,
            manhattan,
            fill_tx,
            pending_fills: Arc::default(),
            metrics,
        };
        (source, rx)
    }

    pub(crate) async fn read(
        &self,
        ids: &[u64],
        context: &ReadContext,
        tier: CacheTier,
    ) -> Vec<(u64, EntryRead)> {
        let start = Instant::now();
        let keys: Vec<Key> = ids.iter().map(|&id| cache_key(id)).collect();
        let replies = self.cache.multi_get(&keys).await;

        let mut counts = CacheKeyCounts::default();
        let mut failures = EnumMap::<FallbackReason, usize>::default();
        let mut reads = Vec::with_capacity(ids.len());
        for (&id, key) in ids.iter().zip(&keys) {
            let read = match cache_reply(replies.get(key)) {
                Ok(Some(bytes)) => match Envelope::decode(bytes) {
                    Some(envelope) if envelope.is_live(context) => {
                        match envelope.status {
                            Status::Found(_) => counts.hit += 1,
                            Status::NotFound => counts.not_found += 1,
                        }
                        let refresh = envelope.fill.due_refresh(context).map(|fill| FillJob {
                            tweet_id: id,
                            fill,
                            labels: FillLabels::Refresh {
                                entry: envelope.clone(),
                                served_at_ms: context.now_ms,
                            },
                        });
                        EntryRead::Hit { envelope, refresh }
                    }
                    Some(_) => {
                        counts.expired += 1;
                        EntryRead::Miss
                    }
                    None => {
                        counts.miss += 1;
                        EntryRead::Miss
                    }
                },
                Ok(None) => {
                    counts.miss += 1;
                    EntryRead::Miss
                }
                Err(reason) => {
                    failures[reason] += 1;
                    EntryRead::Failed
                }
            };
            reads.push((id, read));
        }

        let m = &self.metrics;
        m.source_request(
            LabelSource::Dragonfly,
            true,
            start.elapsed().as_secs_f64() * 1000.0,
        );
        m.cache_keys(tier, &counts);
        m.cache_fallback_keys(LabelSource::Dragonfly, failures);
        reads
    }

    pub(crate) fn fill(&self, mut jobs: Vec<FillJob>) {
        let total = jobs.len();
        if total == 0 {
            return;
        }
        {
            let mut pending = self
                .pending_fills
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            jobs.retain(|job| pending.insert(job.tweet_id));
        }
        let fresh = jobs.len();
        let mut dropped = Vec::new();
        for job in jobs {
            let tweet_id = job.tweet_id;
            if self.fill_tx.try_send(job).is_err() {
                dropped.push(tweet_id);
            }
        }
        if !dropped.is_empty() {
            let mut pending = self
                .pending_fills
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for tweet_id in &dropped {
                pending.remove(tweet_id);
            }
        }
        self.metrics
            .fill_queued(fresh - dropped.len(), total - fresh, dropped.len());
    }

    pub(super) fn manhattan(&self) -> &ManhattanSource {
        &self.manhattan
    }

    pub(super) fn metrics(&self) -> &LabelMetrics {
        &self.metrics
    }
}

async fn write_fills(
    cache: &dyn CacheWrite,
    manhattan: &ManhattanSource,
    pending_fills: &Mutex<FxHashSet<u64>>,
    metrics: &LabelMetrics,
    jobs: Vec<FillJob>,
) {
    let ids: Vec<u64> = jobs.iter().map(|job| job.tweet_id).collect();
    let reread: Vec<u64> = jobs
        .iter()
        .filter(|job| !matches!(job.labels, FillLabels::Scanned { .. }))
        .map(|job| job.tweet_id)
        .collect();
    let reread_at = tokio::time::Instant::now();
    let mut reread_results = manhattan.scan(&reread).await;
    let mut old_reads = 0;
    let mut refreshes: BTreeMap<(u8, &'static str, RefreshResult), usize> = BTreeMap::new();
    let writes: Vec<_> = jobs
        .into_iter()
        .filter_map(|job| {
            let (items, read_at) = match job.labels {
                FillLabels::Scanned { items, read_at } => (items, read_at),
                FillLabels::Reread => {
                    (reread_results.remove(&job.tweet_id)?.ok()?.items, reread_at)
                }
                FillLabels::Refresh {
                    entry,
                    served_at_ms,
                } => {
                    let Scan { items, labels } = reread_results.remove(&job.tweet_id)?.ok()?;
                    let result = entry.refresh_result_at(&labels, Some(served_at_ms));
                    let status = <&'static str>::from(&entry.status);
                    *refreshes
                        .entry((entry.fill.step, status, result))
                        .or_default() += 1;
                    (items, reread_at)
                }
            };
            if read_at.elapsed() >= REPEAT_AFTER {
                old_reads += 1;
                return None;
            }
            let key = cache_key(job.tweet_id);
            let value = encode_entry(job.fill, &items);
            Some(async move { cache.set(&key, value, WRITE_TTL_SECS).await.is_ok() })
        })
        .collect();
    let written = futures::future::join_all(writes)
        .await
        .into_iter()
        .filter(|&written| written)
        .count();
    metrics.fill_completed(written, old_reads, ids.len() - written - old_reads);
    for ((step, status, result), count) in refreshes {
        metrics.cache_refresh_keys(step, status, result, count);
    }
    let mut pending = pending_fills.lock().unwrap_or_else(PoisonError::into_inner);
    for tweet_id in &ids {
        pending.remove(tweet_id);
    }
}

async fn drain(
    mut rx: mpsc::Receiver<FillJob>,
    cache: Arc<dyn CacheWrite>,
    manhattan: ManhattanSource,
    pending_fills: Arc<Mutex<FxHashSet<u64>>>,
    metrics: LabelMetrics,
) {
    let mut jobs = Vec::with_capacity(FILL_BATCH_KEYS);
    while rx.recv_many(&mut jobs, FILL_BATCH_KEYS).await > 0 {
        write_fills(
            cache.as_ref(),
            &manhattan,
            pending_fills.as_ref(),
            &metrics,
            std::mem::take(&mut jobs),
        )
        .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::time::Duration;
    use xai_safety_label_store::types::encode_lkey;
    use xai_visibility_filtering_proto as vf_pb;
    use xai_x_thrift::tweet_safety_label::SafetyLabelType;

    use crate::decode::tests::{minimal_mval, mval_with_score};
    use crate::dragonfly::envelope::{LabelCachePolicy, StoredItem, TEST_VALUE_VERSION};
    use crate::dragonfly::test_support::{
        build, empty, fill, labels, spam, stored, world_every_post, Built, BASE_MS, DAY_SECS,
    };
    use crate::dragonfly::ServingMode;
    use crate::remote::{FailureKind, DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC};
    use crate::testing::settle;

    #[tokio::test(start_paused = true)]
    async fn a_served_miss_reads_manhattan_and_fills_the_entry_for_a_day() {
        let w = world_every_post(LabelCachePolicy::default());
        w.manhattan.set_spam(1, 0.5);

        let first = w.source.get(&[1, 2], None).await;
        settle().await;

        assert_eq!(labels(&first, 1), spam(0.5));
        assert_eq!(labels(&first, 2), empty());
        assert_eq!(w.manhattan.calls().concat().len(), 2);
        assert_eq!(
            w.dragonfly.entry(1),
            Some((
                Envelope {
                    fill: fill(BASE_MS, 0),
                    status: Status::Found(spam(0.5)),
                },
                DAY_SECS
            ))
        );
        assert_eq!(
            w.dragonfly.entry(2),
            Some((
                Envelope {
                    fill: fill(BASE_MS, 0),
                    status: Status::NotFound,
                },
                DAY_SECS
            ))
        );

        let second = w.source.get(&[1, 2], None).await;
        assert_eq!(labels(&second, 1), spam(0.5));
        assert_eq!(labels(&second, 2), empty());
        assert_eq!(
            w.manhattan.calls().len(),
            1,
            "a filled entry skips Manhattan"
        );
        assert_eq!(w.twemcache.keys_read.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn an_entry_in_an_unknown_version_reads_as_a_miss_and_is_overwritten() {
        let w = world_every_post(LabelCachePolicy::default());
        let mut newer = stored(&Envelope {
            fill: fill(BASE_MS, 2),
            status: Status::Found(spam(0.1)),
        });
        newer[0] = TEST_VALUE_VERSION + 1;
        w.dragonfly.put_bytes(1, newer);
        w.manhattan.set_spam(1, 0.5);

        let answers = w.source.get(&[1], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), spam(0.5));
        assert_eq!(w.manhattan.calls(), vec![vec![1]]);
        assert_eq!(
            w.dragonfly.entry(1).unwrap().0.status,
            Status::Found(spam(0.5))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn entries_expire_at_read_from_their_fill_time_under_the_ttl_switches() {
        let w = world_every_post(LabelCachePolicy::default());
        let an_hour_ago = BASE_MS - 3_600_000;
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(an_hour_ago, 2));
        w.dragonfly.put(2, Status::NotFound, fill(an_hour_ago, 2));
        w.dragonfly
            .put(3, Status::NotFound, fill(an_hour_ago + 1, 2));
        w.manhattan.set_spam(1, 0.9);
        w.manhattan.set_spam(2, 0.7);

        let answers = w.source.get(&[1, 2, 3], None).await;
        assert_eq!(labels(&answers, 1), spam(0.5));
        assert_eq!(labels(&answers, 2), spam(0.7));
        assert_eq!(labels(&answers, 3), empty());
        assert_eq!(w.manhattan.calls(), vec![vec![2]]);

        w.source.set_label_cache_policy(LabelCachePolicy {
            found_ttl: Duration::from_secs(300),
            ..LabelCachePolicy::default()
        });
        let answers = w.source.get(&[1], None).await;
        assert_eq!(labels(&answers, 1), spam(0.9));
    }

    #[tokio::test(start_paused = true)]
    async fn a_ttl_switch_below_a_minute_reads_as_a_minute() {
        let w = world_every_post(LabelCachePolicy {
            found_ttl: Duration::ZERO,
            not_found_ttl: Duration::ZERO,
            ..LabelCachePolicy::default()
        });
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS - 59_999, 2));
        w.dragonfly
            .put(2, Status::NotFound, fill(BASE_MS - 59_999, 2));
        w.dragonfly
            .put(3, Status::NotFound, fill(BASE_MS - 60_000, 2));
        w.manhattan.set_spam(1, 0.9);
        w.manhattan.set_spam(3, 0.7);

        let answers = w.source.get(&[1, 2, 3], None).await;

        assert_eq!(labels(&answers, 1), spam(0.5));
        assert_eq!(labels(&answers, 2), empty());
        assert_eq!(labels(&answers, 3), spam(0.7));
    }

    #[tokio::test(start_paused = true)]
    async fn a_filled_entry_is_reread_once_at_60s_then_never() {
        let w = world_every_post(LabelCachePolicy::default());
        let start = tokio::time::Instant::now();
        let at = |secs| tokio::time::sleep_until(start + Duration::from_secs(secs));
        w.manhattan.set_spam(1, 0.5);
        w.source.get(&[1], None).await;
        settle().await;
        w.manhattan.set_spam(1, 0.9);

        at(59).await;
        w.source.get(&[1], None).await;
        settle().await;
        assert_eq!(w.manhattan.calls().len(), 1, "not due before 60 s");

        at(60).await;
        let first = w.source.get(&[1], None).await;
        let second = w.source.get(&[1], None).await;
        assert_eq!(labels(&first, 1), spam(0.5));
        assert_eq!(labels(&second, 1), spam(0.5));
        settle().await;
        assert_eq!(
            w.manhattan.calls(),
            vec![vec![1], vec![1]],
            "one reread for two due reads"
        );
        assert_eq!(w.dragonfly.entry(1).unwrap().0.fill, fill(BASE_MS, 1));
        assert_eq!(labels(&w.source.get(&[1], None).await, 1), spam(0.9));

        at(3600).await;
        w.source.get(&[1], None).await;
        settle().await;
        assert_eq!(w.manhattan.calls().len(), 2, "step 1 is never reread");
    }

    #[tokio::test(start_paused = true)]
    async fn fills_and_rereads_drop_the_label_types_twemcache_does_not_decode() {
        let w = world_every_post(LabelCachePolicy::default());
        let undecoded = i32::from(SafetyLabelType::DEPRECATED_LABEL_144);
        w.manhattan.set_spam(1, 0.5);
        w.manhattan
            .add_label(1, SafetyLabelType::DEPRECATED_LABEL_144);

        let answers = w.source.get(&[1], None).await;
        settle().await;

        assert!(
            labels(&answers, 1).labels.contains_key(&undecoded),
            "a miss answers with Manhattan's labels, as a twemcache miss does"
        );
        assert_eq!(
            w.dragonfly.entry(1).unwrap().0.status,
            Status::Found(spam(0.5))
        );

        w.dragonfly
            .put(1, Status::Found(spam(0.1)), fill(BASE_MS - 60_000, 0));
        w.source.get(&[1], None).await;
        settle().await;

        assert_eq!(w.manhattan.calls().len(), 2);
        assert_eq!(
            w.dragonfly.entry(1).unwrap().0,
            Envelope {
                fill: fill(BASE_MS - 60_000, 1),
                status: Status::Found(spam(0.5)),
            }
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_refresh_counts_what_its_reread_found_by_the_entry_step_and_status() {
        let w = world_every_post(LabelCachePolicy::default());
        let due = fill(BASE_MS - 60_000, 0);
        w.dragonfly.put(1, Status::Found(spam(0.5)), due);
        w.dragonfly.put(2, Status::Found(spam(0.5)), due);
        w.dragonfly.put(3, Status::NotFound, due);
        w.dragonfly.put(4, Status::Found(spam(0.5)), due);
        let mut with_expired = spam(0.5);
        with_expired.labels.insert(
            i32::from(SafetyLabelType::NSFA_HIGH_PRECISION),
            vf_pb::SafetyLabel {
                expires_at_msec: Some((BASE_MS - 1).cast_signed()),
                ..vf_pb::SafetyLabel::default()
            },
        );
        w.dragonfly.put(5, Status::Found(with_expired), due);
        w.manhattan.set_spam(1, 0.5);
        w.manhattan.set_spam(2, 0.9);
        w.manhattan.set_spam(3, 0.7);
        w.manhattan.set_spam(5, 0.5);

        w.source.get(&[1, 2, 3, 4, 5], None).await;
        settle().await;

        let refreshes = |step, status, result| {
            w.stats.count(
                "vf_label_source_cache_refresh_keys",
                &[("step", step), ("status", status), ("result", result)],
            )
        };
        assert_eq!(refreshes("0", "found", "unchanged"), 2);
        assert_eq!(refreshes("0", "found", "changed"), 1);
        assert_eq!(refreshes("0", "not_found", "added"), 1);
        assert_eq!(refreshes("0", "found", "removed"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn an_entry_filled_before_the_refresh_cutoff_is_served_then_refilled() {
        let w = world_every_post(LabelCachePolicy {
            refresh_cutoff_ms: BASE_MS - 1_000,
            ..LabelCachePolicy::default()
        });
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS - 1_001, 2));
        w.dragonfly
            .put(2, Status::Found(spam(0.5)), fill(BASE_MS - 1_000, 2));
        w.manhattan.set_spam(1, 0.9);
        w.manhattan.set_spam(2, 0.9);

        let answers = w.source.get(&[1, 2], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), spam(0.5));
        assert_eq!(labels(&answers, 2), spam(0.5));
        assert_eq!(w.manhattan.calls(), vec![vec![1]]);
        assert_eq!(
            w.dragonfly.entry(1).unwrap().0,
            Envelope {
                fill: fill(BASE_MS, 0),
                status: Status::Found(spam(0.9)),
            }
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_refresh_cutoff_later_than_the_read_is_ignored() {
        let w = world_every_post(LabelCachePolicy {
            refresh_cutoff_ms: BASE_MS + 60_000,
            ..LabelCachePolicy::default()
        });
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS - 1_000, 2));
        w.manhattan.set_spam(1, 0.9);

        let answers = w.source.get(&[1], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), spam(0.5));
        assert!(w.manhattan.calls().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_full_fill_queue_drops_the_fill_but_not_the_answer() {
        let Built {
            world: w,
            label_cache,
            fill_rx,
            ..
        } = build(
            LabelCachePolicy::default(),
            ServingMode::EveryPost,
            None,
            Some(1),
        );
        let mut fill_rx = fill_rx.unwrap();
        w.manhattan.set_spam(1, 0.5);
        w.manhattan.set_spam(2, 0.6);

        let first = w.source.get(&[1], None).await;
        let second = w.source.get(&[2], None).await;

        assert_eq!(labels(&first, 1), spam(0.5));
        assert_eq!(labels(&second, 2), spam(0.6));
        assert!(matches!(fill_rx.try_recv(), Ok(job) if job.tweet_id == 1));
        assert!(fill_rx.try_recv().is_err());
        let fills = |result| {
            w.stats
                .count("vf_label_source_cache_fill_keys", &[("result", result)])
        };
        assert_eq!(fills("dropped_queue_full"), 1);
        assert!(
            !label_cache.pending_fills.lock().unwrap().contains(&2),
            "a dropped fill can be queued again"
        );

        w.source.get(&[2], None).await;
        assert!(matches!(fill_rx.try_recv(), Ok(job) if job.tweet_id == 2));
        assert_eq!(fills("enqueued"), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_fill_stores_manhattans_items_as_scanned_and_reads_back_twemcache_types_only() {
        let w = world_every_post(LabelCachePolicy::default());
        w.manhattan.set_spam(1, 0.5);
        w.manhattan
            .add_label(1, SafetyLabelType::DEPRECATED_LABEL_144);

        w.source.get(&[1], None).await;
        settle().await;

        assert_eq!(
            w.dragonfly.stored_items(1),
            vec![
                StoredItem {
                    lkey: encode_lkey(SafetyLabelType::SPAM).to_vec(),
                    mval: mval_with_score(0.5),
                },
                StoredItem {
                    lkey: encode_lkey(SafetyLabelType::DEPRECATED_LABEL_144).to_vec(),
                    mval: minimal_mval(),
                },
            ]
        );
        assert_eq!(
            w.dragonfly.entry(1).unwrap().0.status,
            Status::Found(spam(0.5))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn when_the_label_cache_fails_stale_hot_keys_then_budgeted_manhattan_then_failed_ids() {
        let (clock, mock) = quanta::Clock::mock();
        let w = build(
            LabelCachePolicy::default(),
            ServingMode::EveryPost,
            Some(clock),
            None,
        )
        .world;
        w.manhattan.set_spam(1, 0.5);
        w.source.get(&[1], None).await;
        mock.increment(Duration::from_secs(10));
        w.manhattan.set_spam(1, 0.9);
        w.dragonfly.failing.store(true, Ordering::SeqCst);
        let uncached: Vec<u64> = (2..3_002).collect();

        let answers = w
            .source
            .get(&[vec![1], uncached.clone()].concat(), None)
            .await;

        assert_eq!(labels(&answers, 1), spam(0.5), "the expired hot-key entry");
        let admitted = uncached.iter().filter(|id| answers[id].is_ok()).count();
        assert!((2_500..3_000).contains(&admitted), "{admitted}");
        assert!(uncached.iter().all(|id| match &answers[id] {
            Ok(_) => true,
            Err(failure) => failure.kind == FailureKind::LabelCacheUnavailable,
        }));
        let outage = |result| {
            w.stats.count(
                "vf_label_source_outage_keys",
                &[("result", result), ("kind", "label_cache_unavailable")],
            )
        };
        assert_eq!(outage("stale"), 1);
        assert_eq!(outage("manhattan"), admitted as u64);
        assert_eq!(outage("failed"), (3_000 - admitted) as u64);
    }

    #[tokio::test(start_paused = true)]
    async fn an_outage_reads_manhattan_in_the_batchs_one_call_and_keeps_stale_hot_keys() {
        let (clock, mock) = quanta::Clock::mock();
        let w = build(
            LabelCachePolicy::default(),
            ServingMode::EveryPost,
            Some(clock),
            None,
        )
        .world;
        for id in 1..=3 {
            w.manhattan.set_spam(id, 0.5);
        }
        w.source.get(&[1], None).await;
        settle().await;
        mock.increment(Duration::from_secs(10));
        w.manhattan.set_spam(1, 0.9);
        w.dragonfly.fail(1);
        w.dragonfly.fail(2);

        let answers = w.source.get(&[1, 2, 3], None).await;

        assert_eq!(labels(&answers, 1), spam(0.5), "the expired hot-key entry");
        assert_eq!(labels(&answers, 2), spam(0.5));
        assert_eq!(labels(&answers, 3), spam(0.5));
        let mut calls = w.manhattan.calls();
        assert_eq!(calls.len(), 2, "{calls:?}");
        calls[1].sort_unstable();
        assert_eq!(calls[1], vec![2, 3]);
        let outage = |result| {
            w.stats.count(
                "vf_label_source_outage_keys",
                &[("result", result), ("kind", "label_cache_unavailable")],
            )
        };
        assert_eq!(
            (outage("stale"), outage("manhattan"), outage("failed")),
            (1, 1, 0)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_label_cache_failure_read_once_the_deadline_has_passed_spends_no_outage_read() {
        let w = world_every_post(LabelCachePolicy::default());
        w.dragonfly.fail(2);

        let answers = w.source.get(&[2], Some(tokio::time::Instant::now())).await;

        assert!(matches!(&answers[&2], Err(failure) if failure.kind == FailureKind::Deadline));
        assert!(w.manhattan.calls().is_empty());
        let manhattan = [("result", "manhattan"), ("kind", "label_cache_unavailable")];
        assert_eq!(w.stats.count("vf_label_source_outage_keys", &manhattan), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn an_outage_read_manhattan_fails_counts_as_failed() {
        let (clock, _mock) = quanta::Clock::mock();
        let w = build(
            LabelCachePolicy::default(),
            ServingMode::EveryPost,
            Some(clock),
            None,
        )
        .world;
        w.manhattan.set_spam(1, 0.5);
        w.manhattan.fail(2);
        w.dragonfly.fail(1);
        w.dragonfly.fail(2);

        let answers = w.source.get(&[1, 2], None).await;

        assert_eq!(labels(&answers, 1), spam(0.5));
        assert!(answers[&2].is_err());
        let outage = |result, kind| {
            w.stats.count(
                "vf_label_source_outage_keys",
                &[("result", result), ("kind", kind)],
            )
        };
        assert_eq!(
            (
                outage("stale", "label_cache_unavailable"),
                outage("manhattan", "label_cache_unavailable"),
                outage("failed", "manhattan_fetch"),
            ),
            (0, 1, 1)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_fill_whose_manhattan_read_is_repeat_after_old_is_dropped_and_a_refresh_is_not() {
        let w = world_every_post(LabelCachePolicy::default());
        for id in 1..=4 {
            w.manhattan.set_spam(id, 0.5);
        }
        let filled_at_ms = BASE_MS - 60_000;
        w.dragonfly
            .put(3, Status::Found(spam(0.5)), fill(filled_at_ms, 0));
        w.dragonfly.hold_sets();

        w.source.get(&[1], None).await;
        settle().await;
        w.source.get(&[2, 3], None).await;
        tokio::time::sleep(Duration::from_secs(1)).await;
        w.source.get(&[4], None).await;
        tokio::time::sleep(REPEAT_AFTER - Duration::from_secs(1)).await;
        w.dragonfly.release_sets();
        settle().await;

        assert!(w.dragonfly.entry(1).is_some());
        assert_eq!(w.dragonfly.entry(2), None, "its read waited in the queue");
        assert!(w.dragonfly.entry(4).is_some(), "its read is 29 s old");
        assert_eq!(
            w.dragonfly.entry(3).unwrap().0.fill,
            fill(filled_at_ms, 1),
            "a refresh reads Manhattan when it leaves the queue"
        );
        let fills = |result| {
            w.stats
                .count("vf_label_source_cache_fill_keys", &[("result", result)])
        };
        assert_eq!(fills("dropped_old_read"), 1);
        assert_eq!(fills("written"), 3);
        assert_eq!(fills("failed"), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn duplicate_ids_under_a_label_cache_outage_spend_one_budget_token_per_distinct_post() {
        let w = world_every_post(LabelCachePolicy::default());
        w.manhattan.set_spam(1, 0.5);
        w.manhattan.set_spam(2, 0.9);
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        let mut ids = vec![1u64; DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC as usize + 1];
        ids.push(2);
        let answers = w.source.get(&ids, None).await;

        assert_eq!(labels(&answers, 1), spam(0.5));
        assert_eq!(
            labels(&answers, 2),
            spam(0.9),
            "repeating post 1 must not exhaust the outage budget for post 2"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn direct_remote_get_spends_one_outage_token_per_distinct_post() {
        use crate::remote::{RemoteLabels, RemoteSource, StaleEntries};

        let built = build(
            LabelCachePolicy::default(),
            ServingMode::EveryPost,
            None,
            None,
        );
        let w = built.world;
        w.manhattan.set_spam(1, 0.5);
        w.manhattan.set_spam(2, 0.9);
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        let metrics = LabelMetrics::default();
        let remote = RemoteSource::new(
            Some(Arc::clone(&w.twemcache) as _),
            None,
            Arc::clone(&w.manhattan) as _,
            metrics,
        );
        let (remote, _) = remote.with_test_dragonfly(
            built.label_cache,
            ServingMode::EveryPost,
            Arc::new(|| BASE_MS),
        );
        let mut ids = vec![1u64; DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC as usize + 1];
        ids.push(2);
        let answers = remote.get(&ids, &StaleEntries::default(), None).await;
        assert_eq!(answers[&1].as_ref().unwrap(), &spam(0.5));
        assert_eq!(answers[&2].as_ref().unwrap(), &spam(0.9));
    }

    #[tokio::test(start_paused = true)]
    async fn an_already_expired_deadline_skips_dragonfly_and_twemcache_reads() {
        let w = world_every_post(LabelCachePolicy::default());
        w.dragonfly
            .put(1, Status::Found(spam(0.5)), fill(BASE_MS, 1));

        let answers = w.source.get(&[1], Some(tokio::time::Instant::now())).await;

        assert!(
            matches!(&answers[&1], Err(failure) if failure.kind == FailureKind::Deadline),
            "expected Deadline error, got {:?}",
            answers[&1]
        );
        assert_eq!(
            w.dragonfly.keys_read.load(Ordering::SeqCst),
            0,
            "an already-expired deadline must not issue a Dragonfly read"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn outage_metric_conservation_and_label_cache_failure_at_deadline_law() {
        let (clock, mock) = quanta::Clock::mock();
        let ramp = crate::dragonfly::RampSwitches {
            serve_buckets: 5_000,
            ..Default::default()
        };
        let w = build(
            LabelCachePolicy::default(),
            ServingMode::Ramp(ramp),
            Some(clock),
            None,
        )
        .world;
        let mut served_ids = Vec::new();
        let mut unserved_id = None;
        for id in 1..20_000u64 {
            if ramp.serves(id) {
                if served_ids.len() < 4 {
                    served_ids.push(id);
                }
            } else if unserved_id.is_none() {
                unserved_id = Some(id);
            }
            if served_ids.len() == 4 && unserved_id.is_some() {
                break;
            }
        }
        let [stale_id, mh_ok_id, mh_fail_id, deadline_id] = served_ids[..] else {
            panic!("expected 4 served ids");
        };
        let unserved_id = unserved_id.unwrap();

        w.manhattan.set_spam(stale_id, 0.4);
        w.source.get(&[stale_id], None).await;
        settle().await;
        mock.increment(Duration::from_secs(10));

        w.manhattan.set_spam(mh_ok_id, 0.7);
        w.manhattan.fail(mh_fail_id);
        for id in [stale_id, mh_ok_id, mh_fail_id] {
            w.dragonfly.fail(id);
        }
        let answers = w.source.get(&[stale_id, mh_ok_id, mh_fail_id], None).await;
        assert_eq!(labels(&answers, stale_id), spam(0.4));
        assert_eq!(labels(&answers, mh_ok_id), spam(0.7));
        assert!(answers[&mh_fail_id].is_err());

        let deadline_ids: Vec<u64> = (1..100_000u64)
            .filter(|&id| ramp.serves(id) && !served_ids.contains(&id))
            .take(DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC as usize * 2)
            .collect();
        for &id in &deadline_ids {
            w.dragonfly.fail(id);
        }
        w.twemcache.hanging.store(true, Ordering::SeqCst);
        let calls_before = w.manhattan.calls().len();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(20);
        let mut deadline_batch = deadline_ids.clone();
        deadline_batch.push(unserved_id);
        let timed = w.source.get(&deadline_batch, Some(deadline)).await;
        for &id in &deadline_batch {
            assert!(matches!(
                &timed[&id],
                Err(f) if f.kind == FailureKind::Deadline
            ));
        }
        assert_eq!(w.manhattan.calls().len(), calls_before);

        w.twemcache.hanging.store(false, Ordering::SeqCst);
        w.manhattan.set_spam(deadline_id, 0.8);
        w.dragonfly.fail(deadline_id);
        let after = w.source.get(&[deadline_id], None).await;
        assert_eq!(
            labels(&after, deadline_id),
            spam(0.8),
            "past-deadline label-cache failures must not consume outage budget tokens"
        );

        let stats = &w.stats;
        let total_outage: u64 = ["stale", "manhattan", "failed"]
            .into_iter()
            .flat_map(|result| {
                [
                    "manhattan_fetch",
                    "manhattan_decode",
                    "label_cache_unavailable",
                    "deadline",
                ]
                .into_iter()
                .map(move |kind| {
                    stats.count(
                        "vf_label_source_outage_keys",
                        &[("result", result), ("kind", kind)],
                    )
                })
            })
            .sum();
        assert_eq!(total_outage, 3 + deadline_batch.len() as u64 + 1);
    }

    #[tokio::test(start_paused = true)]
    async fn fill_metric_conservation_and_pending_fills_drain_law() {
        let Built {
            world: w,
            label_cache,
            ..
        } = build(
            LabelCachePolicy::default(),
            ServingMode::EveryPost,
            None,
            None,
        );
        w.manhattan.set_spam(1, 0.5);
        w.manhattan.fail(2);
        w.manhattan.set_spam(3, 0.6);
        w.manhattan.set_spam(4, 0.7);

        let now = tokio::time::Instant::now();
        w.dragonfly.hold_sets();
        label_cache.fill(vec![
            FillJob {
                tweet_id: 1,
                fill: fill(BASE_MS, 0),
                labels: FillLabels::Scanned {
                    items: Vec::new(),
                    read_at: now,
                },
            },
            FillJob {
                tweet_id: 1,
                fill: fill(BASE_MS, 0),
                labels: FillLabels::Reread,
            },
            FillJob {
                tweet_id: 2,
                fill: fill(BASE_MS, 0),
                labels: FillLabels::Reread,
            },
            FillJob {
                tweet_id: 3,
                fill: fill(BASE_MS, 0),
                labels: FillLabels::Scanned {
                    items: Vec::new(),
                    read_at: now,
                },
            },
        ]);
        settle().await;
        tokio::time::sleep(REPEAT_AFTER).await;
        w.dragonfly.fail_sets.store(true, Ordering::SeqCst);
        label_cache.fill(vec![FillJob {
            tweet_id: 4,
            fill: fill(BASE_MS, 0),
            labels: FillLabels::Reread,
        }]);
        w.dragonfly.release_sets();
        settle().await;

        let count = |result| {
            w.stats
                .count("vf_label_source_cache_fill_keys", &[("result", result)])
        };
        let submitted = 5u64;
        assert_eq!(
            count("enqueued") + count("deduped") + count("dropped_queue_full"),
            submitted
        );
        assert_eq!(
            count("written") + count("dropped_old_read") + count("failed"),
            count("enqueued")
        );
        assert!(
            label_cache.pending_fills.lock().unwrap().is_empty(),
            "pending_fills leaked entries after drain"
        );
    }
}
