use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use thrift::protocol::{TBinaryInputProtocol, TSerializable};
use tokio::sync::watch;
use tokio::time::Instant;
use tracing::{error, info, warn};
use xai_kafka::{
    KafkaConsumer, KafkaConsumerConfig, KafkaMessage, LazyKafkaAdminClient, Watermarks,
};
use xai_x_thrift::tweet_safety_label::{ActionType, TweetSafetyLabelEvent};

use crate::l1_cache::LocalCache;
use crate::metrics::{L1InvalidationSkipReason, Metrics};

fn decode_invalidated_tweet_id(mut payload: &[u8]) -> Option<u64> {
    let event = TweetSafetyLabelEvent::read_from_in_protocol(&mut TBinaryInputProtocol::new(
        &mut payload,
        true,
    ))
    .ok()?;
    matches!(event.action_type, ActionType::APPLIED | ActionType::REMOVED)
        .then_some(event.tweet_id.cast_unsigned())
}

fn unix_ms() -> i64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_millis());
    i64::try_from(millis).unwrap_or(i64::MAX)
}

const POLL_MESSAGES: usize = 1_000;
const MAX_HEALTHY_LAG_MS: i64 = 5_000;
const SUSTAINED_LAG_UNHEALTHY: Duration = Duration::from_secs(15);
const SKIP_TO_LATEST_LAG_MS: i64 = 60_000;
const SUSTAINED_LAG_SKIP: Duration = Duration::from_secs(30);
const LAG_COOLDOWN: Duration = Duration::from_secs(5);
const FIRST_REPEAT_AFTER: Duration = Duration::from_secs(5);
const SECOND_REPEAT_AFTER: Duration = Duration::from_secs(30);
const SECOND_REPEAT_GAP: Duration = SECOND_REPEAT_AFTER.saturating_sub(FIRST_REPEAT_AFTER);
const LOOKBACK_REPEAT_MAX_AGE_MS: i64 = 30_000;
const REPEAT_QUEUE_MAX_KEYS: usize = 2_000_000;
const OFFSET_LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);
const RESTART_DELAY: Duration = Duration::from_secs(5);
const RESTART_JITTER_MAX_MS: u64 = 2_000;
const HEALTH_CHECK_INTERVAL: Duration = Duration::from_secs(5);
const MAX_IDLE_BEFORE_UNHEALTHY: Duration = Duration::from_secs(30);
const PARTITION_IDLE_PROBE_INTERVAL: Duration = Duration::from_secs(15);
const HEALTH_REPORT_INTERVAL: Duration = Duration::from_secs(30);
const THREAD_NAME: &str = "l1-invalidator";

const _: () = {
    assert!(SKIP_TO_LATEST_LAG_MS > MAX_HEALTHY_LAG_MS);
    assert!(SUSTAINED_LAG_SKIP.as_secs() >= SUSTAINED_LAG_UNHEALTHY.as_secs());
    assert!(!SECOND_REPEAT_GAP.is_zero());
    assert!(
        LOOKBACK_REPEAT_MAX_AGE_MS > 0
            && LOOKBACK_REPEAT_MAX_AGE_MS.cast_unsigned() == SECOND_REPEAT_AFTER.as_secs() * 1_000
    );
    assert!(RESTART_JITTER_MAX_MS > 0);
};

#[derive(Debug, PartialEq, Eq)]
enum ConsumeExit {
    Draining,
    RestartAtLatest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PartitionStart {
    start_offset: i64,
    initial_high: i64,
}

fn resolve_start_offsets(
    watermarks: &HashMap<i32, Watermarks>,
    ts_offsets: Option<&HashMap<i32, i64>>,
) -> anyhow::Result<Vec<PartitionStart>> {
    let partition_count = watermarks.len();
    if partition_count == 0 {
        anyhow::bail!("topic reported 0 partitions");
    }
    let mut starts = Vec::with_capacity(partition_count);
    for idx in 0..partition_count {
        let partition = i32::try_from(idx).context("partition index overflows i32")?;
        let wm = watermarks
            .get(&partition)
            .with_context(|| format!("missing watermark for partition {partition}"))?;
        let low = wm.low.min(wm.high);
        let start_offset = ts_offsets
            .and_then(|map| map.get(&partition).copied())
            .map_or(wm.high, |offset| offset.clamp(low, wm.high));
        starts.push(PartitionStart {
            start_offset,
            initial_high: wm.high,
        });
    }
    Ok(starts)
}

async fn wait_draining_repeats(
    delay: Duration,
    repeats: &mut RepeatQueue,
    target: &impl LocalInvalidator,
    drain_deadline: &mut watch::Receiver<Option<Instant>>,
) {
    repeats.drain_due(Instant::now(), target);
    if !delay.is_zero() {
        drop(tokio::time::timeout(delay, drain_deadline.wait_for(Option::is_some)).await);
        repeats.drain_due(Instant::now(), target);
    }
}

pub(crate) fn spawn(
    config: KafkaConsumerConfig,
    lookback: Duration,
    local: Arc<LocalCache>,
    metrics: Metrics,
    drain_deadline: watch::Receiver<Option<Instant>>,
) -> watch::Receiver<bool> {
    let (ready_tx, ready_rx) = watch::channel(false);
    spawn_on_dedicated_runtime(
        Arc::clone(&local),
        metrics.clone(),
        drain_deadline,
        move |mut health, mut drain_deadline| async move {
            let mut repeats = RepeatQueue::new(REPEAT_QUEUE_MAX_KEYS);
            let rng = RandomState::new();
            let mut restart_seq = 0u64;
            loop {
                if drain_deadline.borrow().is_some() || drain_deadline.has_changed().is_err() {
                    break;
                }
                restart_seq = restart_seq.wrapping_add(1);
                let run_seed = rng.hash_one(restart_seq);
                let jitter = Duration::from_millis(run_seed % RESTART_JITTER_MAX_MS);
                match run(
                    &config,
                    lookback,
                    &metrics,
                    &mut health,
                    &mut repeats,
                    &ready_tx,
                    &mut drain_deadline,
                    run_seed,
                )
                .await
                {
                    Ok(ConsumeExit::Draining) => break,
                    Ok(ConsumeExit::RestartAtLatest) => {
                        wait_draining_repeats(jitter, &mut repeats, &local, &mut drain_deadline)
                            .await;
                    }
                    Err(e) => {
                        health.update(false, Instant::now());
                        error!(
                            error = format!("{e:#}"),
                            topic = config.base_config.topic,
                            "L1 invalidation consumer failed; restarting"
                        );
                        wait_draining_repeats(
                            RESTART_DELAY + jitter,
                            &mut repeats,
                            &local,
                            &mut drain_deadline,
                        )
                        .await;
                    }
                }
            }
            health.update(false, Instant::now());
        },
    );
    ready_rx
}

fn spawn_on_dedicated_runtime<T, F, Fut>(
    target: Arc<T>,
    metrics: Metrics,
    drain_deadline: watch::Receiver<Option<Instant>>,
    task: F,
) where
    T: LocalInvalidator + Send + Sync + 'static,
    F: FnOnce(HealthTracker<Arc<T>>, watch::Receiver<Option<Instant>>) -> Fut + Send + 'static,
    Fut: Future<Output = ()>,
{
    target.set_invalidation_healthy(false);
    let fallback_target = Arc::clone(&target);
    let fallback_metrics = metrics.clone();
    let spawn_result = std::thread::Builder::new()
        .name(THREAD_NAME.into())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    error!(
                        %error,
                        "failed to build L1 invalidator Tokio runtime; L1 invalidation disabled"
                    );
                    let now = Instant::now();
                    let mut health = HealthTracker::new(target, metrics, now);
                    health.update(false, now);
                    drop(drain_deadline);
                    return;
                }
            };
            runtime.block_on(async move {
                let now = Instant::now();
                let mut health = HealthTracker::new(target, metrics, now);
                health.update(false, now);
                task(health, drain_deadline).await;
            });
        });
    if let Err(error) = spawn_result {
        error!(
            %error,
            "failed to spawn L1 invalidator OS thread; L1 invalidation disabled"
        );
        let now = Instant::now();
        let mut health = HealthTracker::new(fallback_target, fallback_metrics, now);
        health.update(false, now);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal startup loop runner threading invalidator state"
)]
async fn run(
    config: &KafkaConsumerConfig,
    lookback: Duration,
    metrics: &Metrics,
    health: &mut HealthTracker<Arc<LocalCache>>,
    repeats: &mut RepeatQueue,
    ready_tx: &watch::Sender<bool>,
    drain_deadline: &mut watch::Receiver<Option<Instant>>,
    run_seed: u64,
) -> anyhow::Result<ConsumeExit> {
    let admin = LazyKafkaAdminClient::new(config.base_config.clone(), config.s2s_certs.clone());
    let watermarks = tokio::select! {
        biased;
        _ = drain_deadline.wait_for(Option::is_some) => return Ok(ConsumeExit::Draining),
        res = admin.fetch_topic_watermarks(&config.base_config.topic) => {
            res.context("fetching L1 invalidation topic watermarks")?
        }
    };
    let partition_count = watermarks.len();
    if partition_count == 0 {
        anyhow::bail!("topic {} reported 0 partitions", config.base_config.topic);
    }
    let mut partitions = Vec::with_capacity(partition_count);
    let mut high_offsets = HashMap::with_capacity(partition_count);
    for idx in 0..partition_count {
        let partition = i32::try_from(idx).context("partition index overflows i32")?;
        let wm = watermarks
            .get(&partition)
            .with_context(|| format!("missing watermark for partition {partition}"))?;
        partitions.push(partition);
        high_offsets.insert(partition, wm.high);
    }
    let mut consumer = KafkaConsumer::new(
        config
            .clone()
            .with_partitions(partitions.clone())
            .with_seek_to_offsets(high_offsets),
    );
    let started = tokio::select! {
        biased;
        _ = drain_deadline.wait_for(Option::is_some) => return Ok(ConsumeExit::Draining),
        res = consumer.start() => res,
    };
    started.context("starting L1 invalidation consumer")?;
    let partition_starts = if !lookback.is_zero() {
        let lookback_ms = i64::try_from(lookback.as_millis()).unwrap_or(i64::MAX);
        let target_ts_ms = unix_ms().saturating_sub(lookback_ms);
        let ts_offsets = tokio::select! {
            biased;
            _ = drain_deadline.wait_for(Option::is_some) => {
                consumer.stop().await;
                return Ok(ConsumeExit::Draining);
            }
            res = consumer.offsets_for_timestamp(&partitions, target_ts_ms, OFFSET_LOOKUP_TIMEOUT) => {
                match res {
                    Ok(offsets) => offsets,
                    Err(err) => {
                        consumer.stop().await;
                        return Err(err).context("resolving L1 invalidation lookback offsets");
                    }
                }
            }
        };
        let starts = resolve_start_offsets(&watermarks, Some(&ts_offsets))?;
        if starts.iter().any(|s| s.start_offset != s.initial_high) {
            let mut seek_offsets = HashMap::with_capacity(partition_count);
            for (idx, start) in starts.iter().enumerate() {
                let partition = i32::try_from(idx).context("partition index overflows i32")?;
                seek_offsets.insert(partition, start.start_offset);
            }
            if let Err(err) = consumer.assign_offsets(&seek_offsets) {
                consumer.stop().await;
                return Err(err).context("assigning L1 invalidation lookback offsets");
            }
        }
        starts
    } else {
        resolve_start_offsets(&watermarks, None)?
    };
    let backlog_messages: i64 = partition_starts
        .iter()
        .map(|s| s.initial_high.saturating_sub(s.start_offset).max(0))
        .sum();
    info!(
        topic = config.base_config.topic,
        partition_count,
        lookback_secs = lookback.as_secs(),
        backlog_messages,
        "L1 invalidation consumer started"
    );
    let start_probe_partition =
        usize::try_from(run_seed % u64::try_from(partition_count).unwrap_or(1)).unwrap_or(0);
    let result = consume(
        &mut consumer,
        ConsumeParams {
            partition_starts: &partition_starts,
            start_probe_partition,
        },
        metrics,
        health,
        repeats,
        ready_tx,
        drain_deadline,
        unix_ms,
    )
    .await;
    consumer.stop().await;
    result
}

trait L1EventConsumer {
    async fn poll(&mut self, max_messages: usize) -> anyhow::Result<Vec<KafkaMessage>>;
    async fn fetch_watermarks(&self, partition: i32) -> anyhow::Result<(i64, i64)>;
}

impl L1EventConsumer for KafkaConsumer {
    async fn poll(&mut self, max_messages: usize) -> anyhow::Result<Vec<KafkaMessage>> {
        KafkaConsumer::poll(self, max_messages).await
    }

    async fn fetch_watermarks(&self, partition: i32) -> anyhow::Result<(i64, i64)> {
        KafkaConsumer::fetch_watermarks(self, partition).await
    }
}

trait LocalInvalidator {
    fn invalidate_local(&self, tweet_ids: &[u64]);
    fn set_invalidation_healthy(&self, healthy: bool);
}

impl LocalInvalidator for LocalCache {
    fn invalidate_local(&self, tweet_ids: &[u64]) {
        let _ = LocalCache::invalidate_keys(self, tweet_ids);
    }

    fn set_invalidation_healthy(&self, healthy: bool) {
        LocalCache::set_invalidation_healthy(self, healthy);
    }
}

impl<T: LocalInvalidator + ?Sized> LocalInvalidator for Arc<T> {
    fn invalidate_local(&self, tweet_ids: &[u64]) {
        (**self).invalidate_local(tweet_ids);
    }

    fn set_invalidation_healthy(&self, healthy: bool) {
        (**self).set_invalidation_healthy(healthy);
    }
}

impl<T: LocalInvalidator + ?Sized> LocalInvalidator for &T {
    fn invalidate_local(&self, tweet_ids: &[u64]) {
        (**self).invalidate_local(tweet_ids);
    }

    fn set_invalidation_healthy(&self, healthy: bool) {
        (**self).set_invalidation_healthy(healthy);
    }
}

struct RepeatQueue {
    first: VecDeque<(Instant, Vec<u64>)>,
    second: VecDeque<(Instant, Vec<u64>)>,
    queued_keys: usize,
    max_keys: usize,
}

impl RepeatQueue {
    fn new(max_keys: usize) -> Self {
        Self {
            first: VecDeque::new(),
            second: VecDeque::new(),
            queued_keys: 0,
            max_keys,
        }
    }

    fn push(&mut self, now: Instant, ids: Vec<u64>) -> usize {
        if ids.is_empty() {
            return 0;
        }
        if self.queued_keys.saturating_add(ids.len()) > self.max_keys {
            return ids.len();
        }
        self.queued_keys += ids.len();
        self.first.push_back((now + FIRST_REPEAT_AFTER, ids));
        0
    }

    fn drain_due(&mut self, now: Instant, target: &impl LocalInvalidator) {
        while let Some((due, _)) = self.second.front() {
            if *due > now {
                break;
            }
            if let Some((_, ids)) = self.second.pop_front() {
                self.queued_keys = self.queued_keys.saturating_sub(ids.len());
                target.invalidate_local(&ids);
            }
        }
        while let Some((first_due, _)) = self.first.front() {
            if *first_due > now {
                break;
            }
            if let Some((first_due, ids)) = self.first.pop_front() {
                target.invalidate_local(&ids);
                let second_due = first_due + SECOND_REPEAT_GAP;
                if second_due <= now {
                    self.queued_keys = self.queued_keys.saturating_sub(ids.len());
                } else {
                    self.second.push_back((second_due, ids));
                }
            }
        }
    }
}

struct HealthTracker<T> {
    target: T,
    metrics: Metrics,
    healthy: Option<bool>,
    last_reported: Instant,
}

impl<T: LocalInvalidator> HealthTracker<T> {
    fn new(target: T, metrics: Metrics, now: Instant) -> Self {
        Self {
            target,
            metrics,
            healthy: None,
            last_reported: now,
        }
    }

    fn invalidate_local(&self, tweet_ids: &[u64]) {
        self.target.invalidate_local(tweet_ids);
    }

    fn update(&mut self, next: bool, now: Instant) {
        if self.healthy != Some(next) {
            self.healthy = Some(next);
            self.target.set_invalidation_healthy(next);
            self.metrics.l1_invalidation_healthy(next);
            self.last_reported = now;
        } else if now.duration_since(self.last_reported) >= HEALTH_REPORT_INTERVAL {
            self.metrics.l1_invalidation_healthy(next);
            self.last_reported = now;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WatermarkStatus {
    Ok,
    Struck,
    Stalled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LagStatus {
    Healthy,
    Unhealthy,
    RestartAtLatest,
}

struct PartitionState {
    last_seen: Instant,
    last_probe: Instant,
    next_offset: i64,
    initial_high: i64,
    caught_up: bool,
    struck: bool,
    lagging_since: Option<Instant>,
    skip_lagging_since: Option<Instant>,
}

impl PartitionState {
    fn new(now: Instant, start: PartitionStart) -> Self {
        Self {
            last_seen: now,
            last_probe: now,
            next_offset: start.start_offset,
            initial_high: start.initial_high,
            caught_up: start.start_offset >= start.initial_high,
            struck: false,
            lagging_since: None,
            skip_lagging_since: None,
        }
    }

    fn record_message(&mut self, now: Instant, offset: i64, age_ms: Option<i64>) {
        self.last_seen = now;
        self.last_probe = now;
        self.next_offset = self.next_offset.max(offset.saturating_add(1));
        self.struck = false;
        if !self.caught_up
            && (self.next_offset >= self.initial_high
                || age_ms.is_some_and(|age| age <= MAX_HEALTHY_LAG_MS))
        {
            self.caught_up = true;
        }
    }

    fn record_steady_lag(&mut self, now: Instant, min_age_ms: i64) -> LagStatus {
        if min_age_ms > MAX_HEALTHY_LAG_MS {
            let since = *self.lagging_since.get_or_insert(now);
            let unhealthy = now.duration_since(since) >= SUSTAINED_LAG_UNHEALTHY;
            if min_age_ms > SKIP_TO_LATEST_LAG_MS {
                let skip_since = *self.skip_lagging_since.get_or_insert(now);
                if now.duration_since(skip_since) >= SUSTAINED_LAG_SKIP {
                    return LagStatus::RestartAtLatest;
                }
            } else {
                self.skip_lagging_since = None;
            }
            if unhealthy {
                LagStatus::Unhealthy
            } else {
                LagStatus::Healthy
            }
        } else {
            self.lagging_since = None;
            self.skip_lagging_since = None;
            LagStatus::Healthy
        }
    }

    fn is_sustained_lag(&self, now: Instant) -> bool {
        self.lagging_since
            .is_some_and(|since| now.duration_since(since) >= SUSTAINED_LAG_UNHEALTHY)
    }

    fn probe_due(&self, now: Instant) -> bool {
        let wait = if self.struck {
            HEALTH_CHECK_INTERVAL
        } else {
            PARTITION_IDLE_PROBE_INTERVAL
        };
        (self.struck || now.duration_since(self.last_seen) >= PARTITION_IDLE_PROBE_INTERVAL)
            && now.duration_since(self.last_probe) >= wait
    }

    fn record_watermark(&mut self, now: Instant, high: i64) -> WatermarkStatus {
        self.last_probe = now;
        if high > self.next_offset {
            if self.struck {
                WatermarkStatus::Stalled
            } else {
                self.struck = true;
                WatermarkStatus::Struck
            }
        } else {
            self.struck = false;
            self.lagging_since = None;
            self.skip_lagging_since = None;
            WatermarkStatus::Ok
        }
    }
}

struct ConsumeParams<'a> {
    partition_starts: &'a [PartitionStart],
    start_probe_partition: usize,
}

async fn probe_broker(
    consumer: &impl L1EventConsumer,
    partition: i32,
    drain_deadline: &mut watch::Receiver<Option<Instant>>,
) -> anyhow::Result<Option<(i64, i64)>> {
    tokio::select! {
        biased;
        _ = drain_deadline.wait_for(Option::is_some) => Ok(None),
        res = consumer.fetch_watermarks(partition) => {
            let watermarks = res.with_context(|| {
                format!("probing broker watermarks for L1 invalidation partition {partition}")
            })?;
            Ok(Some(watermarks))
        }
    }
}

async fn probe_partition_health<H: LocalInvalidator>(
    consumer: &impl L1EventConsumer,
    partition_idx: usize,
    partitions: &mut [PartitionState],
    health: &mut HealthTracker<H>,
    drain_deadline: &mut watch::Receiver<Option<Instant>>,
) -> anyhow::Result<Option<Instant>> {
    let partition = i32::try_from(partition_idx).unwrap_or(0);
    match probe_broker(consumer, partition, drain_deadline).await {
        Ok(Some((_low, high))) => {
            let probe_now = Instant::now();
            if let Some(state) = partitions.get_mut(partition_idx) {
                match state.record_watermark(probe_now, high) {
                    WatermarkStatus::Ok => {}
                    WatermarkStatus::Struck => {
                        health.update(false, probe_now);
                    }
                    WatermarkStatus::Stalled => {
                        health.update(false, probe_now);
                        anyhow::bail!(
                            "L1 invalidation partition {partition} stalled at next_offset={} behind high watermark {high}",
                            state.next_offset
                        );
                    }
                }
            }
            Ok(Some(probe_now))
        }
        Ok(None) => Ok(None),
        Err(err) => {
            health.update(false, Instant::now());
            Err(err)
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal poll loop threading consumer, readiness, and health state"
)]
async fn consume<H: LocalInvalidator>(
    consumer: &mut impl L1EventConsumer,
    params: ConsumeParams<'_>,
    metrics: &Metrics,
    health: &mut HealthTracker<H>,
    repeats: &mut RepeatQueue,
    ready_tx: &watch::Sender<bool>,
    drain_deadline: &mut watch::Receiver<Option<Instant>>,
    now_ms: impl Fn() -> i64,
) -> anyhow::Result<ConsumeExit> {
    let partition_count = params.partition_starts.len();
    if partition_count == 0 {
        anyhow::bail!("L1 invalidation started with 0 partitions");
    }
    let mut idle_probe_cursor = params.start_probe_partition % partition_count;
    let mut quiet_partition_cursor = idle_probe_cursor;

    health.update(false, Instant::now());
    let initial_partition = i32::try_from(idle_probe_cursor).unwrap_or(0);
    if probe_broker(consumer, initial_partition, drain_deadline)
        .await?
        .is_none()
    {
        return Ok(ConsumeExit::Draining);
    }
    idle_probe_cursor = (idle_probe_cursor + 1) % partition_count;

    let mut last_live_at = Instant::now();
    let mut last_probe_at = last_live_at;
    let mut lag_cooldown_until: Option<Instant> = None;
    let mut partitions: Vec<PartitionState> = params
        .partition_starts
        .iter()
        .map(|&start| PartitionState::new(last_live_at, start))
        .collect();
    if partitions.iter().all(|p| p.caught_up) && !*ready_tx.borrow() {
        ready_tx.send_replace(true);
    }

    while drain_deadline.borrow().is_none() {
        let messages = match consumer.poll(POLL_MESSAGES).await {
            Ok(messages) => messages,
            Err(err) => {
                health.update(false, Instant::now());
                return Err(err).context("polling L1 invalidation events");
            }
        };
        let now = Instant::now();
        if !messages.is_empty() {
            last_live_at = now;
            let batch_now_ms = now_ms();
            let mut steady_min_age: HashMap<usize, Option<i64>> = HashMap::new();
            let mut evict_ids = Vec::new();
            let mut repeat_ids = Vec::new();
            for message in &messages {
                let age_ms = message
                    .timestamp
                    .filter(|&ts| ts > 0)
                    .map(|ts| batch_now_ms.saturating_sub(ts));
                let is_lookback = if let Ok(idx) = usize::try_from(message.partition)
                    && let Some(state) = partitions.get_mut(idx)
                {
                    let was_caught_up = state.caught_up;
                    let lookback = !was_caught_up && message.offset < state.initial_high;
                    state.record_message(now, message.offset, age_ms);
                    if !lookback {
                        steady_min_age
                            .entry(idx)
                            .and_modify(|min_age| {
                                if let Some(age) = age_ms {
                                    *min_age = Some(min_age.map_or(age, |cur| cur.min(age)));
                                }
                            })
                            .or_insert(age_ms);
                    }
                    lookback
                } else {
                    false
                };
                if let Some(tweet_id) = message
                    .payload
                    .as_deref()
                    .and_then(decode_invalidated_tweet_id)
                {
                    evict_ids.push(tweet_id);
                    if !is_lookback || age_ms.is_none_or(|age| age <= LOOKBACK_REPEAT_MAX_AGE_MS) {
                        repeat_ids.push(tweet_id);
                    }
                }
            }
            let mut restart_at_latest: Option<(usize, i64)> = None;
            for (idx, min_age) in steady_min_age {
                if let Some(state) = partitions.get_mut(idx) {
                    let min_age_ms = min_age.unwrap_or(0);
                    match state.record_steady_lag(now, min_age_ms) {
                        LagStatus::Healthy => {}
                        LagStatus::Unhealthy => {
                            lag_cooldown_until = Some(now + LAG_COOLDOWN);
                        }
                        LagStatus::RestartAtLatest => {
                            lag_cooldown_until = Some(now + LAG_COOLDOWN);
                            restart_at_latest = Some((idx, min_age_ms));
                        }
                    }
                }
            }
            evict_ids.sort_unstable();
            evict_ids.dedup();
            if !evict_ids.is_empty() {
                health.invalidate_local(&evict_ids);
            }
            repeats.drain_due(now, &health.target);
            repeat_ids.sort_unstable();
            repeat_ids.dedup();
            if !repeat_ids.is_empty() {
                let dropped = repeats.push(now, repeat_ids);
                if dropped > 0 {
                    lag_cooldown_until = Some(now + LAG_COOLDOWN);
                    metrics.l1_invalidation_skip(L1InvalidationSkipReason::DroppedRepeat, dropped);
                }
            }
            if let Some((partition_idx, min_age_ms)) = restart_at_latest {
                health.update(false, Instant::now());
                metrics.l1_invalidation_skip(L1InvalidationSkipReason::Lag, 1);
                warn!(
                    partition = partition_idx,
                    min_age_ms,
                    "L1 invalidation partition lagged past skip threshold; restarting at latest"
                );
                repeats.drain_due(Instant::now(), &health.target);
                return Ok(ConsumeExit::RestartAtLatest);
            }
        } else if now.duration_since(last_live_at) >= HEALTH_CHECK_INTERVAL
            && now.duration_since(last_probe_at) >= HEALTH_CHECK_INTERVAL
        {
            let Some(probe_now) = probe_partition_health(
                consumer,
                idle_probe_cursor,
                &mut partitions,
                health,
                drain_deadline,
            )
            .await?
            else {
                return Ok(ConsumeExit::Draining);
            };
            last_probe_at = probe_now;
            idle_probe_cursor = (idle_probe_cursor + 1) % partition_count;
        }
        let probe_start = quiet_partition_cursor;
        for offset in 0..partition_count {
            let idx = (probe_start + offset) % partition_count;
            let probe_time = Instant::now();
            if partitions.get(idx).is_some_and(|p| p.probe_due(probe_time)) {
                quiet_partition_cursor = (idx + 1) % partition_count;
                if probe_partition_health(consumer, idx, &mut partitions, health, drain_deadline)
                    .await?
                    .is_none()
                {
                    return Ok(ConsumeExit::Draining);
                }
            }
        }
        let all_caught_up = partitions.iter().all(|p| p.caught_up);
        if all_caught_up && !*ready_tx.borrow() {
            ready_tx.send_replace(true);
        }
        let eval_now = Instant::now();
        let any_struck = partitions.iter().any(|p| p.struck);
        let any_sustained_lag = partitions.iter().any(|p| p.is_sustained_lag(eval_now));
        let healthy = all_caught_up
            && !any_struck
            && !any_sustained_lag
            && eval_now.duration_since(last_live_at) < MAX_IDLE_BEFORE_UNHEALTHY
            && lag_cooldown_until.is_none_or(|until| eval_now >= until);
        health.update(healthy, eval_now);
        repeats.drain_due(Instant::now(), &health.target);
    }
    Ok(ConsumeExit::Draining)
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use thrift::protocol::{TBinaryOutputProtocol, TSerializable};
    use xai_x_thrift::tweet_safety_label::{ActionType, SafetyLabelType, TweetSafetyLabelEvent};

    use super::*;

    const NOW_MS: i64 = 1_700_000_000_000;

    fn encode_event(tweet_id: i64, action_type: ActionType) -> Vec<u8> {
        let mut bytes = Vec::new();
        TweetSafetyLabelEvent::new(tweet_id, SafetyLabelType::SPAM, action_type, None, None)
            .write_to_out_protocol(&mut TBinaryOutputProtocol::new(&mut bytes, true))
            .unwrap();
        bytes
    }

    fn message(partition: i32, offset: i64, payload: Vec<u8>, timestamp: i64) -> KafkaMessage {
        KafkaMessage {
            partition,
            offset,
            payload: Some(payload),
            timestamp: Some(timestamp),
            ..KafkaMessage::default()
        }
    }

    enum PollStep {
        Messages(Duration, Vec<KafkaMessage>),
        WatermarkError(Duration, &'static str),
        SetWatermarks(Duration, i32, (i64, i64), Vec<KafkaMessage>),
    }

    impl PollStep {
        fn delay(&self) -> Duration {
            match self {
                Self::Messages(d, _)
                | Self::WatermarkError(d, _)
                | Self::SetWatermarks(d, _, _, _) => *d,
            }
        }
    }

    struct FakeL1Consumer {
        steps: VecDeque<PollStep>,
        watermark_error: Cell<Option<&'static str>>,
        watermarks: RefCell<HashMap<i32, (i64, i64)>>,
        probed_partitions: RefCell<Vec<i32>>,
        drain_tx: Option<watch::Sender<Option<Instant>>>,
    }

    impl FakeL1Consumer {
        fn new(steps: Vec<PollStep>, drain_tx: Option<watch::Sender<Option<Instant>>>) -> Self {
            Self {
                steps: VecDeque::from(steps),
                watermark_error: Cell::new(None),
                watermarks: RefCell::new(HashMap::new()),
                probed_partitions: RefCell::new(Vec::new()),
                drain_tx,
            }
        }
    }

    impl L1EventConsumer for FakeL1Consumer {
        async fn poll(&mut self, _max_messages: usize) -> anyhow::Result<Vec<KafkaMessage>> {
            if let Some(step) = self.steps.pop_front() {
                let delay = step.delay();
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                return match step {
                    PollStep::Messages(_, msgs) => Ok(msgs),
                    PollStep::WatermarkError(_, msg) => {
                        self.watermark_error.set(Some(msg));
                        Ok(Vec::new())
                    }
                    PollStep::SetWatermarks(_, partition, wm, msgs) => {
                        self.watermarks.borrow_mut().insert(partition, wm);
                        Ok(msgs)
                    }
                };
            }
            if let Some(tx) = self.drain_tx.take() {
                tx.send_replace(Some(Instant::now() + Duration::from_secs(5)));
            }
            Ok(Vec::new())
        }

        async fn fetch_watermarks(&self, partition: i32) -> anyhow::Result<(i64, i64)> {
            self.probed_partitions.borrow_mut().push(partition);
            if let Some(msg) = self.watermark_error.get() {
                return Err(anyhow::anyhow!(msg));
            }
            Ok(self
                .watermarks
                .borrow()
                .get(&partition)
                .copied()
                .unwrap_or((0, 1)))
        }
    }

    #[derive(Default)]
    struct RecordingTarget {
        invalidated: RefCell<Vec<(Instant, Vec<u64>)>>,
        health_states: RefCell<Vec<bool>>,
    }

    impl LocalInvalidator for RecordingTarget {
        fn invalidate_local(&self, tweet_ids: &[u64]) {
            self.invalidated
                .borrow_mut()
                .push((Instant::now(), tweet_ids.to_vec()));
        }

        fn set_invalidation_healthy(&self, healthy: bool) {
            self.health_states.borrow_mut().push(healthy);
        }
    }

    fn starts_at_latest(offsets: &[i64]) -> Vec<PartitionStart> {
        offsets
            .iter()
            .map(|&offset| PartitionStart {
                start_offset: offset,
                initial_high: offset,
            })
            .collect()
    }

    fn params(
        partition_starts: &[PartitionStart],
        start_probe_partition: usize,
    ) -> ConsumeParams<'_> {
        ConsumeParams {
            partition_starts,
            start_probe_partition,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn invalidates_applied_and_removed_immediately_and_repeats_at_5s_and_30s() {
        let start = Instant::now();
        let (drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, ready_rx) = watch::channel(false);
        let (metrics, recording) = Metrics::recording();
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), start);
        let mut repeats = RepeatQueue::new(10);
        let batch = vec![
            message(0, 1, encode_event(20, ActionType::APPLIED), NOW_MS - 100),
            message(0, 2, encode_event(10, ActionType::REMOVED), NOW_MS - 100),
            message(0, 3, encode_event(20, ActionType::APPLIED), NOW_MS - 100),
            message(0, 4, encode_event(30, ActionType(99)), NOW_MS - 100),
            message(0, 5, vec![0xff, 0x00], NOW_MS - 100),
        ];
        let mut consumer = FakeL1Consumer::new(
            vec![
                PollStep::Messages(Duration::ZERO, batch),
                PollStep::Messages(Duration::from_secs(4), Vec::new()),
                PollStep::Messages(Duration::from_secs(1), Vec::new()),
                PollStep::Messages(Duration::from_secs(24), Vec::new()),
                PollStep::Messages(Duration::from_secs(1), Vec::new()),
            ],
            Some(drain_tx),
        );

        let starts = starts_at_latest(&[0]);
        let exit = consume(
            &mut consumer,
            params(&starts, 0),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap();

        assert_eq!(exit, ConsumeExit::Draining);
        assert!(*ready_rx.borrow());
        let observed: Vec<(Duration, Vec<u64>)> = target
            .invalidated
            .borrow()
            .iter()
            .map(|(at, ids)| (at.duration_since(start), ids.clone()))
            .collect();
        assert_eq!(
            observed,
            vec![
                (Duration::ZERO, vec![10, 20]),
                (FIRST_REPEAT_AFTER, vec![10, 20]),
                (SECOND_REPEAT_AFTER, vec![10, 20]),
            ]
        );
        assert_eq!(repeats.queued_keys, 0);
        assert_eq!(*target.health_states.borrow(), vec![false, true, false]);
        assert!(
            recording
                .take_rendered("vf_label_store_l1_invalidation_skips")
                .is_empty()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn repeat_queue_tracks_capacity_across_stages_and_collapses_late_drains() {
        let start = Instant::now();
        let target = RecordingTarget::default();
        let mut repeats = RepeatQueue::new(3);

        assert_eq!(repeats.push(start, vec![1, 2]), 0);
        assert_eq!(repeats.push(start + Duration::from_secs(3), vec![3]), 0);
        assert_eq!(repeats.push(start + Duration::from_secs(3), vec![4]), 1);

        repeats.drain_due(start + Duration::from_secs(5), &target);
        assert_eq!(repeats.queued_keys, 3);
        assert_eq!(repeats.push(start + Duration::from_secs(5), vec![4]), 1);

        repeats.drain_due(start + Duration::from_secs(30), &target);
        assert_eq!(repeats.queued_keys, 1);
        assert_eq!(repeats.push(start + Duration::from_secs(30), vec![4, 5]), 0);

        repeats.drain_due(start + Duration::from_secs(65), &target);
        assert_eq!(repeats.queued_keys, 0);
        assert!(repeats.first.is_empty() && repeats.second.is_empty());

        let batches: Vec<Vec<u64>> = target
            .invalidated
            .borrow()
            .iter()
            .map(|(_, ids)| ids.clone())
            .collect();
        assert_eq!(
            batches,
            vec![vec![1, 2], vec![1, 2], vec![3], vec![3], vec![4, 5],]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn per_partition_lag_survives_healthy_peers_and_empty_polls_while_isolated_delays_stay_healthy()
     {
        let (drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let (metrics, recording) = Metrics::recording();
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(10);
        let mut consumer = FakeL1Consumer::new(
            vec![
                PollStep::Messages(
                    Duration::ZERO,
                    vec![
                        message(0, 1, encode_event(1, ActionType::APPLIED), NOW_MS - 90_000),
                        message(0, 2, encode_event(2, ActionType::APPLIED), NOW_MS - 100),
                        message(1, 1, encode_event(3, ActionType::APPLIED), NOW_MS - 100),
                    ],
                ),
                PollStep::Messages(
                    Duration::from_secs(1),
                    vec![
                        message(0, 3, encode_event(4, ActionType::APPLIED), NOW_MS - 100),
                        message(1, 2, encode_event(5, ActionType::APPLIED), NOW_MS - 10_000),
                    ],
                ),
                PollStep::Messages(Duration::from_secs(4), Vec::new()),
                PollStep::Messages(
                    Duration::from_secs(12),
                    vec![
                        message(0, 4, encode_event(6, ActionType::APPLIED), NOW_MS - 100),
                        message(1, 3, encode_event(7, ActionType::APPLIED), NOW_MS - 10_000),
                    ],
                ),
                PollStep::Messages(
                    Duration::from_secs(5),
                    vec![
                        message(0, 5, encode_event(8, ActionType::APPLIED), NOW_MS - 100),
                        message(1, 4, encode_event(9, ActionType::APPLIED), NOW_MS - 100),
                    ],
                ),
            ],
            Some(drain_tx),
        );

        let starts = starts_at_latest(&[0, 0]);
        let exit = consume(
            &mut consumer,
            params(&starts, 0),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap();

        assert_eq!(exit, ConsumeExit::Draining);
        assert_eq!(
            *target.health_states.borrow(),
            vec![false, true, false, true]
        );
        assert!(
            recording
                .take_rendered("vf_label_store_l1_invalidation_skips")
                .is_empty()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn sustained_lag_marks_unhealthy_restarts_after_skip_window_and_preserves_batch_and_repeats()
     {
        let (_drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let (metrics, recording) = Metrics::recording();
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(10);
        let mut consumer = FakeL1Consumer::new(
            vec![
                PollStep::Messages(
                    Duration::ZERO,
                    vec![message(
                        0,
                        1,
                        encode_event(1, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(1),
                    vec![message(
                        0,
                        2,
                        encode_event(2, ActionType::APPLIED),
                        NOW_MS - 7_000,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(15),
                    vec![message(
                        0,
                        3,
                        encode_event(3, ActionType::APPLIED),
                        NOW_MS - 7_000,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(5),
                    vec![message(
                        0,
                        4,
                        encode_event(4, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(1),
                    vec![message(
                        0,
                        5,
                        encode_event(5, ActionType::APPLIED),
                        NOW_MS - 70_000,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(15),
                    vec![message(
                        0,
                        6,
                        encode_event(6, ActionType::APPLIED),
                        NOW_MS - 70_000,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(15),
                    vec![message(
                        0,
                        7,
                        encode_event(7, ActionType::APPLIED),
                        NOW_MS - 70_000,
                    )],
                ),
            ],
            None,
        );

        let starts = starts_at_latest(&[0]);
        let exit = consume(
            &mut consumer,
            params(&starts, 0),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap();

        assert_eq!(exit, ConsumeExit::RestartAtLatest);
        assert_eq!(
            *target.health_states.borrow(),
            vec![false, true, false, true, false]
        );
        let count_7 = || {
            target
                .invalidated
                .borrow()
                .iter()
                .filter(|(_, ids)| ids.as_slice() == [7])
                .count()
        };
        assert_eq!(count_7(), 1);
        tokio::time::advance(FIRST_REPEAT_AFTER).await;
        repeats.drain_due(Instant::now(), &target);
        assert_eq!(count_7(), 2);
        tokio::time::advance(SECOND_REPEAT_GAP).await;
        repeats.drain_due(Instant::now(), &target);
        assert_eq!(count_7(), 3);
        assert_eq!(repeats.queued_keys, 0);
        assert_eq!(
            recording.take_rendered("vf_label_store_l1_invalidation_skips"),
            ["vf_label_store_l1_invalidation_skips{reason=lag} 1"]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_partitions_flip_unhealthy_on_first_strike_and_probe_all_due_partitions() {
        let (_drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let (metrics, _recording) = Metrics::recording();
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(10);
        let mut consumer = FakeL1Consumer::new(
            vec![
                PollStep::Messages(
                    Duration::ZERO,
                    vec![
                        message(0, 10, encode_event(1, ActionType::APPLIED), NOW_MS - 100),
                        message(1, 20, encode_event(2, ActionType::APPLIED), NOW_MS - 100),
                        message(2, 30, encode_event(3, ActionType::APPLIED), NOW_MS - 100),
                    ],
                ),
                PollStep::SetWatermarks(
                    PARTITION_IDLE_PROBE_INTERVAL,
                    1,
                    (0, 25),
                    vec![message(
                        0,
                        11,
                        encode_event(4, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::SetWatermarks(
                    Duration::from_secs(5),
                    1,
                    (0, 26),
                    vec![message(
                        0,
                        12,
                        encode_event(5, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
            ],
            None,
        );
        consumer.watermarks.borrow_mut().insert(2, (0, 31));

        let starts = starts_at_latest(&[0, 0, 0]);
        let err = consume(
            &mut consumer,
            params(&starts, 1),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("partition 1 stalled"));
        assert_eq!(*consumer.probed_partitions.borrow(), vec![1, 1, 2, 1]);
        assert_eq!(*target.health_states.borrow(), vec![false, true, false]);

        let (_drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(10);
        let mut unread_consumer = FakeL1Consumer::new(
            vec![
                PollStep::SetWatermarks(
                    PARTITION_IDLE_PROBE_INTERVAL,
                    1,
                    (0, 101),
                    vec![message(
                        0,
                        1,
                        encode_event(1, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::SetWatermarks(
                    Duration::from_secs(5),
                    1,
                    (0, 101),
                    vec![message(
                        0,
                        2,
                        encode_event(2, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
            ],
            None,
        );

        let starts = starts_at_latest(&[0, 100]);
        let err = consume(
            &mut unread_consumer,
            params(&starts, 0),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("partition 1 stalled"));
        assert_eq!(*unread_consumer.probed_partitions.borrow(), vec![0, 1, 1]);
        assert_eq!(*target.health_states.borrow(), vec![false]);

        let (drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(10);
        let mut quiet_unread = FakeL1Consumer::new(
            vec![
                PollStep::SetWatermarks(
                    PARTITION_IDLE_PROBE_INTERVAL,
                    1,
                    (0, 100),
                    vec![message(
                        0,
                        1,
                        encode_event(1, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::SetWatermarks(
                    PARTITION_IDLE_PROBE_INTERVAL,
                    1,
                    (0, 100),
                    vec![message(
                        0,
                        2,
                        encode_event(2, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
            ],
            Some(drain_tx),
        );

        let starts = starts_at_latest(&[0, 100]);
        let exit = consume(
            &mut quiet_unread,
            params(&starts, 0),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap();
        assert_eq!(exit, ConsumeExit::Draining);
        assert_eq!(*target.health_states.borrow(), vec![false, true]);
    }

    #[tokio::test(start_paused = true)]
    async fn lookback_catch_up_gates_readiness_and_health_isolates_replay_lag_and_filters_repeats()
    {
        let watermarks = HashMap::from([
            (0, Watermarks { low: 50, high: 100 }),
            (1, Watermarks { low: 10, high: 20 }),
            (2, Watermarks { low: 5, high: 5 }),
        ]);
        let ts_offsets = HashMap::from([(0, 10), (1, 999)]);
        let resolved = resolve_start_offsets(&watermarks, Some(&ts_offsets)).unwrap();
        assert_eq!(
            resolved,
            vec![
                PartitionStart {
                    start_offset: 50,
                    initial_high: 100,
                },
                PartitionStart {
                    start_offset: 20,
                    initial_high: 20,
                },
                PartitionStart {
                    start_offset: 5,
                    initial_high: 5,
                },
            ]
        );

        let start = Instant::now();
        let (drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, ready_rx) = watch::channel(false);
        let (metrics, recording) = Metrics::recording();
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), start);
        let mut repeats = RepeatQueue::new(100);
        let mut consumer = FakeL1Consumer::new(
            vec![
                PollStep::Messages(Duration::from_millis(10), Vec::new()),
                PollStep::Messages(
                    Duration::from_secs(1),
                    vec![message(
                        0,
                        10,
                        encode_event(100, ActionType::APPLIED),
                        NOW_MS - 50_000,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(20),
                    vec![message(
                        0,
                        11,
                        encode_event(101, ActionType::REMOVED),
                        NOW_MS - 70_000,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(15),
                    vec![message(
                        0,
                        12,
                        encode_event(102, ActionType::APPLIED),
                        NOW_MS - 20_000,
                    )],
                ),
                PollStep::Messages(Duration::from_secs(5), Vec::new()),
                PollStep::Messages(Duration::from_secs(25), Vec::new()),
            ],
            Some(drain_tx),
        );
        consumer.watermarks.borrow_mut().insert(0, (10, 13));
        consumer.watermarks.borrow_mut().insert(1, (20, 20));

        let starts = vec![
            PartitionStart {
                start_offset: 10,
                initial_high: 13,
            },
            PartitionStart {
                start_offset: 20,
                initial_high: 20,
            },
        ];
        let exit = consume(
            &mut consumer,
            params(&starts, 1),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap();

        assert_eq!(exit, ConsumeExit::Draining);
        assert!(*ready_rx.borrow());
        assert_eq!(*target.health_states.borrow(), vec![false, true, false]);
        let count_id = |needle: u64| {
            target
                .invalidated
                .borrow()
                .iter()
                .filter(|(_, ids)| ids.contains(&needle))
                .count()
        };
        assert_eq!(count_id(100), 1);
        assert_eq!(count_id(101), 1);
        assert_eq!(count_id(102), 3);
        assert!(
            recording
                .take_rendered("vf_label_store_l1_invalidation_skips")
                .is_empty()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn empty_polls_detect_broker_outage_and_all_partition_stall() {
        let (_drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let (metrics, _recording) = Metrics::recording();
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(10);
        let mut consumer = FakeL1Consumer::new(
            vec![
                PollStep::Messages(Duration::ZERO, Vec::new()),
                PollStep::WatermarkError(Duration::from_secs(6), "broker down"),
            ],
            None,
        );

        let starts = starts_at_latest(&[0, 0]);
        let err = consume(
            &mut consumer,
            params(&starts, 1),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap_err();

        assert!(format!("{err:#}").contains("broker down"));
        assert_eq!(*consumer.probed_partitions.borrow(), vec![1, 0]);
        assert_eq!(*target.health_states.borrow(), vec![false, true, false]);

        let (_drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(10);
        let mut stalled = FakeL1Consumer::new(
            vec![
                PollStep::Messages(
                    Duration::ZERO,
                    vec![message(
                        0,
                        5,
                        encode_event(1, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::SetWatermarks(Duration::from_secs(5), 0, (0, 20), Vec::new()),
                PollStep::SetWatermarks(Duration::from_secs(5), 0, (0, 25), Vec::new()),
            ],
            None,
        );
        let starts = starts_at_latest(&[0]);
        let err = consume(
            &mut stalled,
            params(&starts, 0),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("partition 0 stalled"));
        assert_eq!(*target.health_states.borrow(), vec![false, true, false]);
    }

    #[tokio::test]
    async fn dedicated_runtime_runs_on_named_thread_and_drops_drain_receiver_on_shutdown() {
        let (drain_tx, drain_rx) = watch::channel(None);
        let (thread_tx, thread_rx) = tokio::sync::oneshot::channel();
        let (metrics, _recording) = Metrics::recording();

        struct NoopTarget;
        impl LocalInvalidator for NoopTarget {
            fn invalidate_local(&self, _tweet_ids: &[u64]) {}
            fn set_invalidation_healthy(&self, _healthy: bool) {}
        }

        spawn_on_dedicated_runtime(
            Arc::new(NoopTarget),
            metrics,
            drain_rx,
            move |_health, mut drain_deadline| async move {
                let name = std::thread::current().name().unwrap_or_default().to_owned();
                thread_tx.send(name).unwrap();
                let _ = drain_deadline.wait_for(Option::is_some).await.ok();
            },
        );

        assert_eq!(thread_rx.await.unwrap(), THREAD_NAME);
        drain_tx.send_replace(Some(Instant::now() + Duration::from_secs(5)));
        tokio::time::timeout(Duration::from_secs(5), drain_tx.closed())
            .await
            .unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn silent_stream_and_dropped_repeat_mark_unhealthy_until_recovered() {
        let (drain_tx, mut drain_rx) = watch::channel(None);
        let (ready_tx, _ready_rx) = watch::channel(false);
        let (metrics, recording) = Metrics::recording();
        let target = RecordingTarget::default();
        let mut health = HealthTracker::new(&target, metrics.clone(), Instant::now());
        let mut repeats = RepeatQueue::new(1);
        let mut consumer = FakeL1Consumer::new(
            vec![
                PollStep::Messages(
                    Duration::ZERO,
                    vec![message(
                        0,
                        1,
                        encode_event(1, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::Messages(Duration::from_secs(31), Vec::new()),
                PollStep::Messages(
                    Duration::ZERO,
                    vec![message(
                        0,
                        2,
                        encode_event(2, ActionType::APPLIED),
                        NOW_MS - 100,
                    )],
                ),
                PollStep::Messages(
                    Duration::from_secs(1),
                    vec![
                        message(0, 3, encode_event(3, ActionType::APPLIED), NOW_MS - 100),
                        message(0, 4, encode_event(4, ActionType::APPLIED), NOW_MS - 100),
                    ],
                ),
            ],
            Some(drain_tx),
        );

        let starts = starts_at_latest(&[0]);
        let exit = consume(
            &mut consumer,
            params(&starts, 0),
            &metrics,
            &mut health,
            &mut repeats,
            &ready_tx,
            &mut drain_rx,
            || NOW_MS,
        )
        .await
        .unwrap();

        assert_eq!(exit, ConsumeExit::Draining);
        assert_eq!(
            *target.health_states.borrow(),
            vec![false, true, false, true, false]
        );
        assert_eq!(
            recording.take_rendered("vf_label_store_l1_invalidation_skips"),
            ["vf_label_store_l1_invalidation_skips{reason=dropped_repeat} 2"]
        );
    }
}
