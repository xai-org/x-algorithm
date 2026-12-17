use std::sync::atomic::AtomicU64;

use xai_abuse_proto::enforcement::ScoreResult;

use super::*;
use crate::action_control::test_support::record;
use crate::action_control::{ControlMode, Lifetime, PageAction};
use crate::dedup_cache::test_support::RecordingDedup;
use crate::replay_tests::{
    message, on_config, rule_labels, switched_off, Account, BedConfig, TestBed, BAKED_POST_RULES,
    BAKED_USER_RULES,
};

const POST_HEAD: &str = "SpamEmbeddingPtosDistilled";

async fn bed() -> TestBed {
    TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: on_config(false, None),
        off_switches: vec![switched_off()],
        control_records: vec![record(
            POST_HEAD,
            None,
            None,
            ControlMode::Live,
            vec![PageAction::PostSpamHighRecall {
                lifetime: Lifetime::Days30,
                policy: None,
            }],
        )],
    })
    .await
}

fn post(id: i64) -> ScoreResult {
    let label = rule_labels(BAKED_POST_RULES)
        .into_iter()
        .next()
        .expect("a post routing label");
    let mut s = message(
        EntityType::Post,
        POST_HEAD,
        "clf",
        &[&label],
        Account::Clean,
    );
    s.entity_id = id;
    s
}

struct ReadThenWrite {
    inner: Arc<RecordingDedup>,
    gap: Duration,
    next_nonce: AtomicU64,
}

#[async_trait::async_trait]
impl DedupSlot for ReadThenWrite {
    async fn try_insert(&self, key: &DedupKey, incoming_class: u8) -> DedupCheck {
        if self.inner.slots.lock().unwrap().contains_key(key) {
            return self.inner.try_insert(key, incoming_class).await;
        }
        tokio::time::sleep(self.gap).await;
        let nonce = Some(1_000_000 + self.next_nonce.fetch_add(1, Ordering::SeqCst));
        self.inner
            .slots
            .lock()
            .unwrap()
            .insert(key.clone(), (incoming_class, true, nonce));
        DedupCheck::New { claim_nonce: nonce }
    }
    async fn peek(&self, key: &DedupKey, incoming_class: u8) -> Option<u8> {
        self.inner.peek(key, incoming_class).await
    }
    async fn holder(&self, key: &DedupKey, own_nonce: Option<u64>) -> Option<SlotHolder> {
        self.inner.holder(key, own_nonce).await
    }
    async fn update(&self, key: &DedupKey, value: &[u8], class: u8, nonce: Option<u64>) {
        self.inner.update(key, value, class, nonce).await
    }
    async fn update_skip(&self, key: &DedupKey, value: &[u8], class: u8, nonce: Option<u64>) {
        self.inner.update_skip(key, value, class, nonce).await
    }
    async fn invalidate(&self, key: &DedupKey, nonce: Option<u64>) {
        self.inner.invalidate(key, nonce).await
    }
}

#[tokio::test]
async fn two_decisions_for_one_post_in_one_pod_act_once() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed().await;
    let dedup = Arc::new(ReadThenWrite {
        inner: b.dedup.clone(),
        gap: Duration::from_millis(100),
        next_nonce: AtomicU64::new(0),
    });
    let processor = ScoreResultProcessor {
        dedup_cache: dedup,
        ..b.processor()
    };
    b.ais.take();
    let score = post(9_300_000_001);
    let (first, second) = tokio::join!(
        processor.process(&score, None),
        processor.process(&score, None)
    );
    let mut statuses = vec![
        first.map_err(|e| e.source.to_string()).unwrap(),
        second.map_err(|e| e.source.to_string()).unwrap(),
    ];
    statuses.sort();
    assert_eq!(statuses, ["dedup_skipped", "success"]);
    let calls = b.ais.take();
    assert_eq!(calls.len(), 1, "one AIS call: {calls:?}");
}

#[tokio::test]
async fn decisions_for_two_posts_run_together() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed().await;
    let gap = Duration::from_millis(400);
    let processor = ScoreResultProcessor {
        dedup_cache: Arc::new(ReadThenWrite {
            inner: b.dedup.clone(),
            gap,
            next_nonce: AtomicU64::new(0),
        }),
        ..b.processor()
    };
    b.ais.take();
    let (one, two) = (post(9_300_000_011), post(9_300_000_012));
    let started = tokio::time::Instant::now();
    let (a, c) = tokio::join!(processor.process(&one, None), processor.process(&two, None));
    assert_eq!(a.map_err(|e| e.source.to_string()).unwrap(), "success");
    assert_eq!(c.map_err(|e| e.source.to_string()).unwrap(), "success");
    assert!(started.elapsed() < gap * 2, "{:?}", started.elapsed());
    assert_eq!(b.ais.take().len(), 2);
}

fn failed(b: &TestBed, score: ScoreResult, age: Duration, due_in: Duration) -> RetryEntry {
    let now = tokio::time::Instant::now();
    let (entity_type, _) = Facts::resolve_target(&score);
    let decision = DecisionContext {
        control: resolve_control(&b.ctx, &score, entity_type),
        would_dedup_held: None,
        held_class: dedup_cache::CLASS_NONE,
        global_dry_run: false,
        run: None,
        run_nonce: backfill_claims::new_claim_nonce(),
        slot: None,
    };
    let nonce = 2_000_000 + score.entity_id as u64 % 1_000_000;
    let entry = RetryEntry {
        score,
        attempt: 1,
        next_retry_at: now + due_in,
        queued_at: now
            .checked_sub(age)
            .expect("process older than the test age"),
        topic: "abuse.embeddings.post_decisions".into(),
        dedup_cache: b.dedup.clone(),
        claim_nonce: Some(nonce),
        decision,
    };
    assert!(entry.decision.claimed(), "a live page decision claims");
    b.dedup
        .slots
        .lock()
        .unwrap()
        .insert(entry.dedup_key(), (1, true, Some(nonce)));
    entry
}

fn slot(b: &TestBed, score: &ScoreResult) -> Option<(u8, bool, Option<u64>)> {
    let key = failed_key(b, score);
    b.dedup.slots.lock().unwrap().get(&key).copied()
}

fn failed_key(b: &TestBed, score: &ScoreResult) -> DedupKey {
    let (entity_type, entity_id) = Facts::resolve_target(score);
    let control = resolve_control(&b.ctx, score, entity_type);
    DecisionContext {
        control,
        ..Default::default()
    }
    .dedup_key(entity_type, entity_id)
}

fn settings(max_concurrency: usize, drain_wait: Duration) -> RetrySettings {
    RetrySettings {
        max_concurrency,
        drain_wait,
        abort_wait: Duration::from_secs(1),
        release_wait: Duration::from_secs(2),
    }
}

async fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn shutdown_drops() -> u64 {
    metrics::RETRY_ATTEMPTS
        .with_label_values(&["shutdown"])
        .get_sample_count()
}

#[tokio::test]
async fn due_retries_run_in_parallel_up_to_the_limit() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed().await;
    b.ais.delay_ms.store(200, Ordering::SeqCst);
    b.ais.take();
    let scores: Vec<ScoreResult> = (0..8).map(|i| post(9_300_000_100 + i)).collect();
    let queue = Arc::new(RetryQueue::new(RETRY_QUEUE_CAP));
    queue
        .enqueue(
            scores
                .iter()
                .map(|s| failed(&b, s.clone(), Duration::ZERO, Duration::ZERO))
                .collect(),
        )
        .await;
    let cancel = CancellationToken::new();
    let started = tokio::time::Instant::now();
    let worker = tokio::spawn(run_retry_worker(
        b.ctx.clone(),
        queue.clone(),
        settings(4, Duration::from_secs(3)),
        cancel.clone(),
    ));
    wait_for("8 retries to reach AIS", || {
        b.ais.calls.lock().unwrap().len() == 8
    })
    .await;
    let took = started.elapsed();
    assert_eq!(b.ais.peak_in_flight.load(Ordering::SeqCst), 4);
    assert!(took < Duration::from_millis(1600), "{took:?}");
    wait_for("every outcome written", || {
        scores
            .iter()
            .all(|s| slot(&b, s).is_some_and(|(_, claim, _)| !claim))
    })
    .await;
    cancel.cancel();
    worker.await.unwrap();
}

#[tokio::test]
async fn the_oldest_failure_age_is_reported_and_queued_claims_are_released_on_stop() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed().await;
    let scores: Vec<ScoreResult> = (0..3).map(|i| post(9_300_000_200 + i)).collect();
    let queue = Arc::new(RetryQueue::new(RETRY_QUEUE_CAP));
    let ages = [10, 40, 25];
    queue
        .enqueue(
            scores
                .iter()
                .zip(ages)
                .map(|(s, age)| {
                    failed(
                        &b,
                        s.clone(),
                        Duration::from_secs(age),
                        Duration::from_secs(3600),
                    )
                })
                .collect(),
        )
        .await;
    let drops = shutdown_drops();
    let cancel = CancellationToken::new();
    let worker = tokio::spawn(run_retry_worker(
        b.ctx.clone(),
        queue.clone(),
        settings(4, Duration::from_secs(3)),
        cancel.clone(),
    ));
    wait_for("the oldest age", || {
        metrics::RETRY_OLDEST_AGE_SECONDS.get() >= 40
    })
    .await;
    assert!(metrics::RETRY_OLDEST_AGE_SECONDS.get() < 45);
    assert_eq!(metrics::RETRY_QUEUE_SIZE.get(), 3);
    assert!(scores.iter().all(|s| slot(&b, s).is_some()));

    cancel.cancel();
    worker.await.unwrap();
    for s in &scores {
        assert_eq!(slot(&b, s), None, "claim released");
    }
    assert_eq!(shutdown_drops() - drops, 3);
    assert_eq!(metrics::RETRY_OLDEST_AGE_SECONDS.get(), 0);
    assert_eq!(metrics::RETRY_QUEUE_SIZE.get(), 0);
    assert!(b.ais.take().is_empty(), "nothing was due");
}

#[tokio::test]
async fn a_retry_still_running_at_stop_is_aborted_and_its_claim_released() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed().await;
    b.ais.delay_ms.store(30_000, Ordering::SeqCst);
    let score = post(9_300_000_300);
    let queue = Arc::new(RetryQueue::new(RETRY_QUEUE_CAP));
    queue
        .enqueue(vec![failed(
            &b,
            score.clone(),
            Duration::ZERO,
            Duration::ZERO,
        )])
        .await;
    let cancel = CancellationToken::new();
    let worker = tokio::spawn(run_retry_worker(
        b.ctx.clone(),
        queue.clone(),
        settings(4, Duration::from_millis(200)),
        cancel.clone(),
    ));
    wait_for("the retry to reach AIS", || {
        b.ais.peak_in_flight.load(Ordering::SeqCst) == 1
    })
    .await;
    assert_eq!(metrics::RETRY_QUEUE_SIZE.get(), 0, "running, not queued");
    let stopping = tokio::time::Instant::now();
    cancel.cancel();
    tokio::time::timeout(Duration::from_secs(5), worker)
        .await
        .expect("stops after its drain wait")
        .unwrap();
    assert!(stopping.elapsed() < Duration::from_secs(3));
    assert_eq!(slot(&b, &score), None, "claim released");
    assert!(b.ais.take().is_empty(), "AIS never answered");
}

#[tokio::test]
async fn a_failure_that_finds_the_queue_full_is_dropped_and_its_claim_released() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed().await;
    let scores: Vec<ScoreResult> = (0..3).map(|i| post(9_300_000_400 + i)).collect();
    let full = metrics::RETRY_ATTEMPTS
        .with_label_values(&["queue_full"])
        .get_sample_count();
    let queue = RetryQueue::new(2);
    queue
        .enqueue(
            scores
                .iter()
                .map(|s| failed(&b, s.clone(), Duration::ZERO, Duration::from_secs(3600)))
                .collect(),
        )
        .await;
    assert_eq!(queue.size_and_oldest().await.0, 2);
    assert_eq!(metrics::RETRY_QUEUE_SIZE.get(), 2);
    assert!(slot(&b, &scores[0]).is_some());
    assert!(slot(&b, &scores[1]).is_some());
    assert_eq!(slot(&b, &scores[2]), None, "the dropped failure's claim");
    assert_eq!(
        metrics::RETRY_ATTEMPTS
            .with_label_values(&["queue_full"])
            .get_sample_count()
            - full,
        1
    );
}
