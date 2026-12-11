use arc_swap::ArcSwap;
use enum_map::EnumMap;
use governor::{DefaultDirectRateLimiter, Quota, RateLimiter};
use quick_cache::UnitWeighter;
use quick_cache::unsync::{Cache as UnsyncCache, DefaultLifecycle};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::num::NonZeroU32;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio::task::{Id as TaskId, JoinError, JoinSet};
use tonic::async_trait;
use xai_cache::{CacheClient, KVCacheError, Key, Value};
use xai_manhattan::s2s::S2sConfig;
use xai_manhattan::{Key as MhKey, LkeySelector, ManhattanError, NativeManhattanClient, Tenant};
use xai_safety_label_store::types::encode_pkey;
use xai_visibility_filtering_proto as vf_pb;

use super::decode::{self, CachedLabels, RawSafetyLabel};
use super::dragonfly::{
    DragonflySource, EntryRead, Fill, FillJob, FillLabels, LabelCachePolicy, RAMP_BUCKETS,
    RampSwitches, ReadContext, ServingMode, ShadowComparator, maybe_log_replay,
};
use super::metrics::{CacheKeyCounts, CacheTier, LabelMetrics};
use super::source::system_unix_ms;

const KEY_PREFIX: &str = "slm_";
const WARM_CHANNEL_CAPACITY: usize = 1024;
pub(crate) const WARM_LINGER: Duration = Duration::from_millis(100);
pub(crate) const WARM_FETCH_MAX_KEYS: usize = 100;
pub(crate) const WARM_CONCURRENCY: usize = 8;
pub(crate) const WARM_DEDUP_WINDOW: Duration = Duration::from_secs(5);
const WARM_DEDUP_CAPACITY: usize = 65_536;
pub const DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC: u32 = 2_500;
const MANHATTAN_SCAN_LIMIT: u32 = 512;
pub(crate) const MANHATTAN_TIMEOUT: Duration = Duration::from_millis(60);
const MANHATTAN_RETRIES: usize = 1;

const _: () = {
    assert!(
        xai_x_thrift::tweet_safety_label::SafetyLabelType::ENUM_VALUES.len()
            < MANHATTAN_SCAN_LIMIT as usize
    );
};

pub(crate) type FetchResult = Result<Vec<RawSafetyLabel>, ManhattanError>;

#[async_trait]
pub(crate) trait ManhattanLabelFetcher: Send + Sync {
    async fn fetch_labels(&self, tweet_ids: &[u64]) -> Result<Vec<FetchResult>, ManhattanError>;
}

static MANHATTAN_TENANT: LazyLock<Tenant> = LazyLock::new(|| Tenant {
    cluster: "jammer".to_string(),
    app_id: "safety_label_store".to_string(),
    dataset: "tweet_labels".to_string(),
});

pub(crate) struct MhLabelClient {
    mh: NativeManhattanClient,
}

impl MhLabelClient {
    pub(crate) async fn new(
        dc: &str,
        s2s: S2sConfig,
        deterministic_aperture: bool,
    ) -> Result<Self, ManhattanError> {
        let mut builder =
            NativeManhattanClient::builder_from_tenant_s2s(&MANHATTAN_TENANT, dc, s2s)
                .timeout(MANHATTAN_TIMEOUT)
                .retries(MANHATTAN_RETRIES);
        if deterministic_aperture {
            builder = builder.deterministic();
        }
        Ok(Self {
            mh: builder.build().await?,
        })
    }
}

#[async_trait]
impl ManhattanLabelFetcher for MhLabelClient {
    async fn fetch_labels(&self, tweet_ids: &[u64]) -> Result<Vec<FetchResult>, ManhattanError> {
        if tweet_ids.is_empty() {
            return Ok(Vec::new());
        }
        let pkeys: Vec<MhKey> = tweet_ids
            .iter()
            .map(|&id| MhKey::from([&encode_pkey(id.cast_signed())[..]]))
            .collect();
        let selector = LkeySelector::Range {
            from: None,
            to: None,
        };
        let all_results = self
            .mh
            .batch_scan(
                MANHATTAN_TENANT.clone(),
                pkeys,
                selector,
                MANHATTAN_SCAN_LIMIT,
            )
            .await?;

        Ok(all_results
            .into_iter()
            .map(|scan_result| {
                scan_result.map(|items| {
                    items
                        .into_iter()
                        .filter_map(|item| {
                            let lkey_vec = item.lkey().into_byte_vecs().into_iter().next()?;
                            let lkey: [u8; 4] = match lkey_vec.try_into() {
                                Ok(arr) => arr,
                                Err(vec) => {
                                    tracing::debug!(
                                        lkey_len = vec.len(),
                                        "skipping MH item with non-4-byte lkey"
                                    );
                                    return None;
                                }
                            };
                            Some(RawSafetyLabel {
                                lkey,
                                mval: item.into_value(),
                            })
                        })
                        .collect()
                })
            })
            .collect())
    }
}

#[async_trait]
pub trait WarmFetcher: Send + Sync {
    async fn fetch(&self, ids: &[u64]) -> usize;
}

pub(crate) struct CacheWarmer {
    tx: mpsc::Sender<Vec<u64>>,
    metrics: LabelMetrics,
}

impl CacheWarmer {
    pub(crate) fn spawn(fetcher: Arc<dyn WarmFetcher>, metrics: LabelMetrics) -> Arc<Self> {
        let (tx, rx) = mpsc::channel(WARM_CHANNEL_CAPACITY);
        tokio::spawn(drain_warmer(rx, fetcher, metrics.clone()));
        Arc::new(Self { tx, metrics })
    }

    #[cfg(test)]
    pub(crate) fn without_drain_task(
        capacity: usize,
        metrics: LabelMetrics,
    ) -> (Self, mpsc::Receiver<Vec<u64>>) {
        let (tx, rx) = mpsc::channel(capacity);
        (Self { tx, metrics }, rx)
    }

    pub(crate) fn warm(&self, miss_ids: Vec<u64>) {
        if miss_ids.is_empty() {
            return;
        }
        let count = miss_ids.len();
        let enqueued = self.tx.try_send(miss_ids).is_ok();
        self.metrics.warm_enqueued(count, enqueued);
    }
}

struct WarmDedup {
    recent: UnsyncCache<u64, tokio::time::Instant, UnitWeighter, FxBuildHasher>,
    in_flight: FxHashSet<u64>,
    in_flight_tasks: FxHashMap<TaskId, Arc<[u64]>>,
}

impl WarmDedup {
    fn new() -> Self {
        Self {
            recent: UnsyncCache::with(
                WARM_DEDUP_CAPACITY,
                u64::try_from(WARM_DEDUP_CAPACITY).unwrap_or(u64::MAX),
                UnitWeighter,
                FxBuildHasher,
                DefaultLifecycle::default(),
            ),
            in_flight: FxHashSet::default(),
            in_flight_tasks: FxHashMap::default(),
        }
    }

    fn admit(&mut self, ids: Vec<u64>, now: tokio::time::Instant, batch: &mut Vec<u64>) -> usize {
        let mut deduped = 0;
        for id in ids {
            let recently_warmed = self
                .recent
                .peek(&id)
                .is_some_and(|&expires_at| now < expires_at);
            if recently_warmed || !self.in_flight.insert(id) {
                deduped += 1;
            } else {
                batch.push(id);
            }
        }
        deduped
    }

    fn track_task(&mut self, task_id: TaskId, chunk: Arc<[u64]>) {
        self.in_flight_tasks.insert(task_id, chunk);
    }

    fn finish_task(&mut self, completed: Result<(TaskId, bool), JoinError>) {
        let (task_id, succeeded) = match completed {
            Ok((id, succeeded)) => (id, succeeded),
            Err(err) => (err.id(), false),
        };
        let Some(chunk) = self.in_flight_tasks.remove(&task_id) else {
            return;
        };
        let expires_at = succeeded.then(|| tokio::time::Instant::now() + WARM_DEDUP_WINDOW);
        for &id in chunk.iter() {
            self.in_flight.remove(&id);
            if let Some(expires_at) = expires_at {
                self.recent.insert(id, expires_at);
            }
        }
    }
}

async fn drain_tasks(tasks: &mut JoinSet<bool>, dedup: &mut WarmDedup) {
    while let Some(completed) = tasks.join_next_with_id().await {
        dedup.finish_task(completed);
    }
}

async fn drain_warmer(
    mut rx: mpsc::Receiver<Vec<u64>>,
    fetcher: Arc<dyn WarmFetcher>,
    metrics: LabelMetrics,
) {
    let mut dedup = WarmDedup::new();
    let mut tasks: JoinSet<bool> = JoinSet::new();

    loop {
        let first = loop {
            if tasks.is_empty() {
                match rx.recv().await {
                    Some(ids) => break ids,
                    None => return,
                }
            }
            tokio::select! {
                biased;
                Some(completed) = tasks.join_next_with_id() => {
                    dedup.finish_task(completed);
                }
                received = rx.recv() => match received {
                    Some(ids) => break ids,
                    None => {
                        drain_tasks(&mut tasks, &mut dedup).await;
                        return;
                    }
                },
            }
        };

        while let Some(completed) = tasks.try_join_next_with_id() {
            dedup.finish_task(completed);
        }

        let mut batch = Vec::with_capacity(WARM_FETCH_MAX_KEYS);
        let mut deduped = dedup.admit(first, tokio::time::Instant::now(), &mut batch);
        let mut channel_closed = false;

        if !batch.is_empty() && batch.len() < WARM_FETCH_MAX_KEYS {
            let sleep = tokio::time::sleep_until(tokio::time::Instant::now() + WARM_LINGER);
            tokio::pin!(sleep);
            while batch.len() < WARM_FETCH_MAX_KEYS {
                tokio::select! {
                    biased;
                    Some(completed) = tasks.join_next_with_id(), if !tasks.is_empty() => {
                        dedup.finish_task(completed);
                    }
                    () = &mut sleep => break,
                    received = rx.recv() => match received {
                        Some(more) => {
                            deduped += dedup.admit(more, tokio::time::Instant::now(), &mut batch);
                        }
                        None => {
                            channel_closed = true;
                            break;
                        }
                    },
                }
            }
        }

        metrics.warm_deduped(deduped);

        for chunk in batch.chunks(WARM_FETCH_MAX_KEYS) {
            while tasks.len() >= WARM_CONCURRENCY {
                if let Some(completed) = tasks.join_next_with_id().await {
                    dedup.finish_task(completed);
                }
            }
            let chunk: Arc<[u64]> = Arc::from(chunk);
            let task_chunk = Arc::clone(&chunk);
            let fetcher = Arc::clone(&fetcher);
            let metrics = metrics.clone();
            let task_id = tasks
                .spawn(async move {
                    let failed = fetcher.fetch(&task_chunk).await;
                    metrics.warm_fetched(task_chunk.len(), failed);
                    failed == 0
                })
                .id();
            dedup.track_task(task_id, chunk);
        }

        if channel_closed {
            drain_tasks(&mut tasks, &mut dedup).await;
            return;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum LabelSource {
    Twemcache,
    Dragonfly,
    Manhattan,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, enum_map::Enum, strum::IntoStaticStr,
)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum FallbackReason {
    Timeout,
    Backpressure,
    Decode,
    MissingResponse,
    Other,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, enum_map::Enum, strum::IntoStaticStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum FailureKind {
    ManhattanFetch,
    ManhattanDecode,
            LabelCacheUnavailable,
        Deadline,
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("{kind:?}: {message}")]
pub struct LookupError {
    pub kind: FailureKind,
    pub(crate) message: Cow<'static, str>,
}

impl LookupError {
    pub fn new(kind: FailureKind, message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

pub(crate) type LookupResults = FxHashMap<u64, Result<vf_pb::SafetyLabelMap, LookupError>>;

pub(crate) type StaleEntries = FxHashMap<u64, Arc<vf_pb::SafetyLabelMap>>;

fn label_cache_unavailable() -> LookupError {
    LookupError::new(
        FailureKind::LabelCacheUnavailable,
        "label cache read failed",
    )
}

fn missed_deadline() -> LookupError {
    LookupError::new(FailureKind::Deadline, "read pending at the deadline")
}

async fn by_deadline<T>(
    answer_by: Option<tokio::time::Instant>,
    read: impl Future<Output = T>,
) -> Option<T> {
    match answer_by {
        Some(answer_by) if tokio::time::Instant::now() >= answer_by => None,
        Some(answer_by) => tokio::time::timeout_at(answer_by, read).await.ok(),
        None => Some(read.await),
    }
}

#[derive(Debug)]
pub(crate) enum TwemcacheRead {
    Hit(vf_pb::SafetyLabelMap),
    Miss,
    Failed,
}

#[async_trait]
pub(crate) trait RemoteLabels: Send + Sync {
                        async fn get(
        &self,
        ids: &[u64],
        stale: &StaleEntries,
        answer_by: Option<tokio::time::Instant>,
    ) -> LookupResults;

            async fn read_for_consistency_check(
        &self,
        tweet_id: u64,
        timeout: Duration,
    ) -> (TwemcacheRead, Option<vf_pb::SafetyLabelMap>) {
        let _ = (tweet_id, timeout);
        (TwemcacheRead::Failed, None)
    }

    fn set_policy(&self, policy: LabelCachePolicy);
    fn set_ramp(&self, switches: RampSwitches);
}

pub(crate) type CacheOpResult<T> = std::result::Result<T, KVCacheError>;

#[async_trait]
pub(crate) trait CacheRead: Send + Sync + 'static {
    async fn multi_get(&self, keys: &[Key]) -> HashMap<Key, CacheOpResult<Option<Value>>>;
}

#[async_trait]
impl CacheRead for CacheClient {
    async fn multi_get(&self, keys: &[Key]) -> HashMap<Key, CacheOpResult<Option<Value>>> {
        match CacheClient::multi_get(self, keys).await {
            Ok(map) => map,
            Err(e) => keys.iter().cloned().map(|k| (k, Err(e.clone()))).collect(),
        }
    }
}

#[async_trait]
pub(crate) trait CacheWrite: CacheRead {
    async fn set(&self, key: &Key, value: Value, ttl_secs: u32) -> CacheOpResult<()>;
    async fn delete(&self, key: &Key) -> CacheOpResult<()>;
}

#[async_trait]
impl CacheWrite for CacheClient {
    async fn set(&self, key: &Key, value: Value, ttl_secs: u32) -> CacheOpResult<()> {
        CacheClient::set(self, key, value, ttl_secs).await
    }

    async fn delete(&self, key: &Key) -> CacheOpResult<()> {
        CacheClient::delete(self, key).await
    }
}

pub(crate) type NowMs = Arc<dyn Fn() -> u64 + Send + Sync>;

enum DragonflyServing {
    EveryPost(Arc<DragonflySource>),
    Ramp {
        source: Arc<DragonflySource>,
        switches: ArcSwap<RampSwitches>,
        shadow: Arc<ShadowComparator>,
    },
}

impl DragonflyServing {
    fn new(source: Arc<DragonflySource>, serving_mode: ServingMode) -> Self {
        match serving_mode {
            ServingMode::EveryPost => Self::EveryPost(source),
            ServingMode::Ramp(switches) => Self::Ramp {
                source,
                switches: ArcSwap::from_pointee(switches),
                shadow: ShadowComparator::new(),
            },
        }
    }
}

fn outage_limiter(keys_per_sec: u32) -> Option<DefaultDirectRateLimiter> {
    NonZeroU32::new(keys_per_sec).map(|limit| RateLimiter::direct(Quota::per_second(limit)))
}

pub(crate) struct RemoteSource {
        twemcache: Option<Arc<dyn CacheRead>>,
        warmer: Option<Arc<CacheWarmer>>,
    manhattan: ManhattanSource,
    dragonfly: Option<DragonflyServing>,
    outage_budget: Option<DefaultDirectRateLimiter>,
    policy: ArcSwap<LabelCachePolicy>,
    now_ms: NowMs,
    metrics: LabelMetrics,
}

impl RemoteSource {
        pub(crate) fn new(
        twemcache: Option<Arc<dyn CacheRead>>,
        warmer: Option<Arc<CacheWarmer>>,
        fetcher: Arc<dyn ManhattanLabelFetcher>,
        metrics: LabelMetrics,
    ) -> Self {
        let warmer = twemcache.is_some().then_some(warmer).flatten();
        Self {
            twemcache,
            warmer,
            manhattan: ManhattanSource {
                fetcher,
                metrics: metrics.clone(),
            },
            dragonfly: None,
            outage_budget: outage_limiter(DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC),
            policy: ArcSwap::from_pointee(LabelCachePolicy::default()),
            now_ms: Arc::new(|| system_unix_ms().cast_unsigned()),
            metrics,
        }
    }

    pub(crate) fn with_outage_budget(mut self, keys_per_sec: u32) -> Self {
        self.outage_budget = outage_limiter(keys_per_sec);
        self
    }

    fn admit_outage_read(&self) -> bool {
        self.outage_budget
            .as_ref()
            .is_some_and(|budget| budget.check().is_ok())
    }

    fn handle_cache_failure(
        &self,
        tweet_id: u64,
        past_deadline: bool,
        stale: &StaleEntries,
        outage_ids: &mut FxHashSet<u64>,
        fallback_ids: &mut Vec<u64>,
        results: &mut LookupResults,
    ) {
        if past_deadline && !stale.contains_key(&tweet_id) {
            results.insert(tweet_id, Err(missed_deadline()));
        } else if !stale.contains_key(&tweet_id) && self.admit_outage_read() {
            outage_ids.insert(tweet_id);
            fallback_ids.push(tweet_id);
        } else {
            results.insert(tweet_id, Err(label_cache_unavailable()));
        }
    }

    pub(crate) fn with_dragonfly(
        mut self,
        cache: Arc<dyn CacheWrite>,
        serving_mode: ServingMode,
    ) -> Self {
        let source = DragonflySource::spawn(cache, self.manhattan.clone(), self.metrics.clone());
        self.dragonfly = Some(DragonflyServing::new(source, serving_mode));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_test_dragonfly(
        mut self,
        dragonfly: Arc<DragonflySource>,
        serving_mode: ServingMode,
        now_ms: NowMs,
    ) -> (Self, Option<Arc<ShadowComparator>>) {
        let serving = DragonflyServing::new(dragonfly, serving_mode);
        let shadow = match &serving {
            DragonflyServing::EveryPost(_) => None,
            DragonflyServing::Ramp { shadow, .. } => Some(Arc::clone(shadow)),
        };
        self.dragonfly = Some(serving);
        self.now_ms = now_ms;
        (self, shadow)
    }

    #[cfg(test)]
    pub(crate) fn manhattan(&self) -> ManhattanSource {
        self.manhattan.clone()
    }
}

#[async_trait]
impl RemoteLabels for RemoteSource {
    async fn get(
        &self,
        ids: &[u64],
        stale: &StaleEntries,
        answer_by: Option<tokio::time::Instant>,
    ) -> LookupResults {
        let context = ReadContext {
            now_ms: (self.now_ms)(),
            policy: **self.policy.load(),
        };
        let (dragonfly, ramp, served, unserved) = match &self.dragonfly {
            Some(DragonflyServing::EveryPost(source)) => (
                Some(source),
                None,
                Cow::Borrowed(ids),
                Cow::Borrowed(&[][..]),
            ),
            Some(DragonflyServing::Ramp {
                source,
                switches,
                shadow,
            }) => {
                let switches = **switches.load();
                let (served_source, served, unserved) = if switches.serve_buckets >= RAMP_BUCKETS {
                    (Some(source), Cow::Borrowed(ids), Cow::Borrowed(&[][..]))
                } else if switches.serve_buckets > 0 {
                    let (served, unserved) = ids.iter().partition(|&&id| switches.serves(id));
                    (Some(source), Cow::Owned(served), Cow::Owned(unserved))
                } else {
                    (None, Cow::Borrowed(&[][..]), Cow::Borrowed(ids))
                };
                (
                    served_source,
                    Some((source, switches, shadow)),
                    served,
                    unserved,
                )
            }
            None => (None, None, Cow::Borrowed(&[][..]), Cow::Borrowed(ids)),
        };
        let served_reads = async {
            match dragonfly {
                Some(dragonfly) if !served.is_empty() => {
                    let read = dragonfly.read(&served, &context, CacheTier::Dragonfly);
                    by_deadline(answer_by, read).await
                }
                _ => Some(Vec::new()),
            }
        };
        let twemcache_reads = async {
            match &self.twemcache {
                Some(cache) if !unserved.is_empty() => {
                    let read = read_twemcache(
                        cache.as_ref(),
                        self.warmer.as_deref(),
                        &self.metrics,
                        &unserved,
                    );
                    by_deadline(answer_by, read).await
                }
                _ => Some(Vec::new()),
            }
        };
        let (twemcache_reads, served_reads) = tokio::join!(twemcache_reads, served_reads);
        let read_at = tokio::time::Instant::now();
        let past_deadline = answer_by.is_some_and(|answer_by| read_at >= answer_by);
        let mut results = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        let mut fallback_ids = Vec::new();
        let mut outage_ids = FxHashSet::default();
        if self.twemcache.is_none() {
            fallback_ids.extend_from_slice(&unserved);
        } else {
            let twemcache_reads = twemcache_reads.unwrap_or_else(|| {
                results.extend(unserved.iter().map(|&id| (id, Err(missed_deadline()))));
                Vec::new()
            });
            for (tweet_id, read) in twemcache_reads {
                if results.contains_key(&tweet_id) || outage_ids.contains(&tweet_id) {
                    continue;
                }
                match read {
                    TwemcacheRead::Hit(labels) => {
                        results.insert(tweet_id, Ok(labels));
                    }
                    TwemcacheRead::Miss => {
                        fallback_ids.push(tweet_id);
                    }
                    TwemcacheRead::Failed => self.handle_cache_failure(
                        tweet_id,
                        past_deadline,
                        stale,
                        &mut outage_ids,
                        &mut fallback_ids,
                        &mut results,
                    ),
                }
            }
        }
        let served_reads = served_reads.unwrap_or_else(|| {
            results.extend(served.iter().map(|&id| (id, Err(missed_deadline()))));
            Vec::new()
        });

        let mut fills = Vec::new();
        let mut fill_ids = FxHashSet::default();
        for (tweet_id, read) in served_reads {
            if results.contains_key(&tweet_id)
                || fill_ids.contains(&tweet_id)
                || outage_ids.contains(&tweet_id)
            {
                continue;
            }
            match read {
                EntryRead::Hit { envelope, refresh } => {
                    fills.extend(refresh);
                    results.insert(tweet_id, Ok(envelope.into_labels()));
                }
                EntryRead::Miss => {
                    fill_ids.insert(tweet_id);
                    fallback_ids.push(tweet_id);
                }
                EntryRead::Failed => self.handle_cache_failure(
                    tweet_id,
                    past_deadline,
                    stale,
                    &mut outage_ids,
                    &mut fallback_ids,
                    &mut results,
                ),
            }
        }
        fallback_ids.sort_unstable();
        fallback_ids.dedup();
        let scan_results = if fallback_ids.is_empty() {
            Some(FxHashMap::default())
        } else if past_deadline {
            None
        } else {
            by_deadline(answer_by, self.manhattan.scan(&fallback_ids)).await
        }
        .unwrap_or_else(|| {
            results.extend(fallback_ids.iter().map(|&id| (id, Err(missed_deadline()))));
            FxHashMap::default()
        });
        let mut outage_answered = 0;
        for (tweet_id, result) in scan_results {
            let result = match result {
                Ok(Scan { items, labels }) => {
                    if fill_ids.contains(&tweet_id) {
                        fills.push(FillJob {
                            tweet_id,
                            fill: Fill::new(context.now_ms),
                            labels: FillLabels::Scanned { items, read_at },
                        });
                    }
                    Ok(labels)
                }
                Err(e) => Err(e),
            };
            if outage_ids.contains(&tweet_id) && result.is_ok() {
                outage_answered += 1;
            }
            results.insert(tweet_id, result);
        }
        self.metrics
            .outage_manhattan(FailureKind::LabelCacheUnavailable, outage_answered);
        if let Some(dragonfly) = dragonfly {
            dragonfly.fill(fills);
        }

        if let Some((source, switches, shadow)) = ramp {
            shadow.maybe_shadow(source, &unserved, &results, context, switches);
            maybe_log_replay(ids, context.now_ms, &switches, &results);
        }
        results
    }

    async fn read_for_consistency_check(
        &self,
        tweet_id: u64,
        timeout: Duration,
    ) -> (TwemcacheRead, Option<vf_pb::SafetyLabelMap>) {
        let deadline = tokio::time::Instant::now() + timeout;
        let twemcache_fut = async {
            let Some(cache) = &self.twemcache else {
                return TwemcacheRead::Miss;
            };
            let key = cache_key(tweet_id);
            let Ok(replies) =
                tokio::time::timeout_at(deadline, cache.multi_get(std::slice::from_ref(&key)))
                    .await
            else {
                return TwemcacheRead::Failed;
            };
            match twemcache_read(replies.get(&key)) {
                Ok(CachedLabels::Found(labels)) => TwemcacheRead::Hit(labels),
                Ok(CachedLabels::NotFound) => TwemcacheRead::Hit(vf_pb::SafetyLabelMap::default()),
                Ok(CachedLabels::Miss) => TwemcacheRead::Miss,
                Err(_) => TwemcacheRead::Failed,
            }
        };
        let manhattan_fut = async {
            let mut scans = tokio::time::timeout_at(
                deadline,
                self.manhattan
                    .scan_unmetered(std::slice::from_ref(&tweet_id)),
            )
            .await
            .ok()?;
            scans.remove(&tweet_id)?.ok().map(|scan| scan.labels)
        };
        tokio::join!(twemcache_fut, manhattan_fut)
    }

    fn set_policy(&self, policy: LabelCachePolicy) {
        self.policy.store(Arc::new(policy));
    }

    fn set_ramp(&self, switches: RampSwitches) {
        if let Some(DragonflyServing::Ramp { switches: slot, .. }) = &self.dragonfly {
            slot.store(Arc::new(switches));
        }
    }
}

pub(crate) fn cache_key(id: u64) -> Key {
    prefixed_key(KEY_PREFIX, id)
}

pub(crate) fn prefixed_key(prefix: &str, id: u64) -> Key {
    let mut key = String::with_capacity(prefix.len() + 20);
    write!(key, "{prefix}{id}").ok();
    Key::from_bytes(key.into_bytes())
}

#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "KVCacheError belongs to the shared xai-cache client; only its timeout and backpressure errors get their own FallbackReason, and every other error counts as Other, including any the client adds"
)]
fn fallback_reason(e: &KVCacheError) -> FallbackReason {
    match e {
        KVCacheError::Timeout(_) => FallbackReason::Timeout,
        KVCacheError::Backpressure => FallbackReason::Backpressure,
        _ => FallbackReason::Other,
    }
}

pub(crate) fn cache_reply(
    reply: Option<&CacheOpResult<Option<Value>>>,
) -> Result<Option<&Value>, FallbackReason> {
    match reply {
        Some(Ok(value)) => Ok(value.as_ref()),
        Some(Err(e)) => Err(fallback_reason(e)),
        None => Err(FallbackReason::MissingResponse),
    }
}

fn twemcache_read(
    reply: Option<&CacheOpResult<Option<Value>>>,
) -> Result<CachedLabels, FallbackReason> {
    match cache_reply(reply)? {
        Some(bytes) => decode::cached_value(bytes).ok_or(FallbackReason::Decode),
        None => Ok(CachedLabels::Miss),
    }
}

async fn read_twemcache(
    cache: &dyn CacheRead,
    warmer: Option<&CacheWarmer>,
    metrics: &LabelMetrics,
    ids: &[u64],
) -> Vec<(u64, TwemcacheRead)> {
    let start = Instant::now();
    let keys: Vec<Key> = ids.iter().map(|&id| cache_key(id)).collect();
    let replies = cache.multi_get(&keys).await;
    let mut counts = CacheKeyCounts::default();
    let mut fallbacks = EnumMap::<FallbackReason, usize>::default();
    let mut warm_ids = Vec::new();
    let mut reads = Vec::with_capacity(ids.len());
    for (&tweet_id, key) in ids.iter().zip(&keys) {
        let read = match twemcache_read(replies.get(key)) {
            Ok(CachedLabels::Found(labels)) => {
                counts.hit += 1;
                TwemcacheRead::Hit(labels)
            }
            Ok(CachedLabels::NotFound) => {
                counts.not_found += 1;
                TwemcacheRead::Hit(vf_pb::SafetyLabelMap::default())
            }
            Ok(CachedLabels::Miss) => {
                counts.miss += 1;
                if warmer.is_some() {
                    warm_ids.push(tweet_id);
                }
                TwemcacheRead::Miss
            }
            Err(reason) => {
                fallbacks[reason] += 1;
                TwemcacheRead::Failed
            }
        };
        reads.push((tweet_id, read));
    }
    metrics.source_request(
        LabelSource::Twemcache,
        true,
        start.elapsed().as_secs_f64() * 1000.0,
    );
    metrics.cache_keys(CacheTier::Twemcache, &counts);
    metrics.cache_fallback_keys(LabelSource::Twemcache, fallbacks);
    if let Some(warmer) = warmer
        && !warm_ids.is_empty()
    {
        warmer.warm(warm_ids);
    }
    reads
}

#[derive(Clone)]
pub(crate) struct ManhattanSource {
    fetcher: Arc<dyn ManhattanLabelFetcher>,
    metrics: LabelMetrics,
}

pub(crate) struct Scan {
    pub(crate) items: Vec<RawSafetyLabel>,
    pub(crate) labels: vf_pb::SafetyLabelMap,
}

impl ManhattanSource {
    pub(crate) async fn scan(&self, ids: &[u64]) -> FxHashMap<u64, Result<Scan, LookupError>> {
        self.scan_inner(ids, true).await
    }

    async fn scan_unmetered(&self, ids: &[u64]) -> FxHashMap<u64, Result<Scan, LookupError>> {
        self.scan_inner(ids, false).await
    }

    async fn scan_inner(
        &self,
        ids: &[u64],
        record_metrics: bool,
    ) -> FxHashMap<u64, Result<Scan, LookupError>> {
        let mut results = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        if ids.is_empty() {
            return results;
        }

        let start = Instant::now();
        let mut successes = 0usize;
        let request_outcome = match self.fetcher.fetch_labels(ids).await {
            Ok(fetch_results) => {
                let mut fetch_results = fetch_results.into_iter();
                for &tweet_id in ids {
                    let result = match fetch_results.next() {
                        Some(Ok(items)) => match decode::raw_labels(&items) {
                            Some(labels) => Ok(Scan { items, labels }),
                            None => Err(LookupError::new(
                                FailureKind::ManhattanDecode,
                                "decode panic",
                            )),
                        },
                        Some(Err(e)) => {
                            Err(LookupError::new(FailureKind::ManhattanFetch, e.to_string()))
                        }
                        None => Err(LookupError::new(
                            FailureKind::ManhattanFetch,
                            "missing from MH response",
                        )),
                    };
                    successes += usize::from(result.is_ok());
                    results.insert(tweet_id, result);
                }
                true
            }
            Err(e) => {
                for &tweet_id in ids {
                    results.insert(
                        tweet_id,
                        Err(LookupError::new(FailureKind::ManhattanFetch, e.to_string())),
                    );
                }
                false
            }
        };
        if record_metrics {
            self.metrics.source_request(
                LabelSource::Manhattan,
                request_outcome,
                start.elapsed().as_secs_f64() * 1000.0,
            );
            self.metrics
                .manhattan_keys(successes, ids.len() - successes);
        }

        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use xai_manhattan::ManhattanError;
    use xai_x_thrift::tweet_safety_label::SafetyLabelType;

    use crate::decode::RawSafetyLabel;
    use crate::decode::tests::{
        cached_value_found_mval, cached_value_not_found, minimal_mval, mval_with_score, raw_label,
    };

    struct FakeCache {
        results: HashMap<Key, CacheOpResult<Option<Value>>>,
    }

    impl FakeCache {
        fn new<const N: usize>(entries: [(u64, CacheOpResult<Option<Value>>); N]) -> Arc<Self> {
            Self::from_iter(entries)
        }

        fn from_iter(
            entries: impl IntoIterator<Item = (u64, CacheOpResult<Option<Value>>)>,
        ) -> Arc<Self> {
            Arc::new(Self {
                results: entries
                    .into_iter()
                    .map(|(id, result)| (cache_key(id), result))
                    .collect(),
            })
        }
    }

    #[async_trait]
    impl CacheRead for FakeCache {
        async fn multi_get(&self, keys: &[Key]) -> HashMap<Key, CacheOpResult<Option<Value>>> {
            keys.iter()
                .filter_map(|k| self.results.get(k).map(|r| (k.clone(), r.clone())))
                .collect()
        }
    }

    #[derive(Default)]
    struct FakeLabelFetcher {
        items: HashMap<u64, Vec<RawSafetyLabel>>,
        per_key_errors: HashMap<u64, String>,
        batch_error: Option<String>,
        truncate_to: Option<usize>,
        calls: Mutex<Vec<Vec<u64>>>,
    }

    impl FakeLabelFetcher {
        fn with_label(mut self, tweet_id: u64, lt: SafetyLabelType, score: Option<f64>) -> Self {
            let mval = score.map_or_else(minimal_mval, mval_with_score);
            self.items
                .entry(tweet_id)
                .or_default()
                .push(raw_label(lt, mval));
            self
        }

        fn calls(&self) -> Vec<Vec<u64>> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl ManhattanLabelFetcher for FakeLabelFetcher {
        async fn fetch_labels(
            &self,
            tweet_ids: &[u64],
        ) -> Result<Vec<FetchResult>, ManhattanError> {
            self.calls.lock().unwrap().push(tweet_ids.to_vec());
            if let Some(msg) = &self.batch_error {
                return Err(ManhattanError::NativeProtocol(msg.clone()));
            }
            let mut out: Vec<FetchResult> = tweet_ids
                .iter()
                .map(|id| match self.per_key_errors.get(id) {
                    Some(msg) => Err(ManhattanError::NativeProtocol(msg.clone())),
                    None => Ok(self.items.get(id).cloned().unwrap_or_default()),
                })
                .collect();
            if let Some(len) = self.truncate_to {
                out.truncate(len);
            }
            Ok(out)
        }
    }

    #[tokio::test]
    async fn duplicate_ids_resolve_once_without_a_phantom_miss() {
        let fetcher = Arc::new(FakeLabelFetcher::default());
        let source = RemoteSource::new(
            Some(FakeCache::new([(42, Ok(None))]) as _),
            None,
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        let results = source.get(&[42, 42], &StaleEntries::default(), None).await;

        assert!(results.get(&42).unwrap().is_ok());
        assert_eq!(fetcher.calls(), vec![vec![42]]);
    }

    #[tokio::test]
    async fn plain_miss_publishes_to_warmer() {
        let cache = FakeCache::new([
            (1, Ok(Some(cached_value_found_mval()))),
            (2, Ok(Some(cached_value_not_found()))),
            (3, Ok(None)),
            (4, Err(KVCacheError::Timeout("get".into()))),
        ]);
        let fetcher = Arc::new(FakeLabelFetcher::default());
        let (warmer, mut published) = CacheWarmer::without_drain_task(2, LabelMetrics::default());
        let source = RemoteSource::new(
            Some(cache as _),
            Some(Arc::new(warmer)),
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        let results = source
            .get(&[1, 2, 3, 4, 5], &StaleEntries::default(), None)
            .await;

        assert_eq!(results.len(), 5);
        assert!(results.values().all(Result::is_ok));
        assert!(
            results[&1]
                .as_ref()
                .unwrap()
                .labels
                .contains_key(&i32::from(SafetyLabelType::NSFA_HIGH_PRECISION))
        );
        assert!(results[&2].as_ref().unwrap().labels.is_empty());
        assert_eq!(fetcher.calls(), vec![vec![3, 4, 5]]);
        assert_eq!(published.try_recv().unwrap(), vec![3]);
        assert!(published.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_miss_manhattan_does_not_answer_is_a_fetch_error() {
        let fetcher = Arc::new(FakeLabelFetcher {
            truncate_to: Some(0),
            ..Default::default()
        });
        let source = RemoteSource::new(
            Some(FakeCache::new([(42, Ok(None))]) as _),
            None,
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        let results = source.get(&[42], &StaleEntries::default(), None).await;

        assert!(matches!(
            results.get(&42),
            Some(Err(failure)) if failure.kind == FailureKind::ManhattanFetch
        ));
        assert_eq!(fetcher.calls(), vec![vec![42]]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_manhattan_read_due_once_the_deadline_has_passed_is_never_sent() {
        let fetcher = Arc::new(FakeLabelFetcher::default());
        let source = RemoteSource::new(
            Some(FakeCache::new([(42, Ok(None))]) as _),
            None,
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        let answer_by = tokio::time::Instant::now();
        let results = source
            .get(&[42], &StaleEntries::default(), Some(answer_by))
            .await;

        assert!(matches!(
            results.get(&42),
            Some(Err(failure)) if failure.kind == FailureKind::Deadline
        ));
        assert!(fetcher.calls().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn an_already_expired_deadline_never_reads_twemcache_or_warms() {
        let cache = FakeCache::new([(1, Ok(Some(cached_value_found_mval()))), (2, Ok(None))]);
        let fetcher = Arc::new(FakeLabelFetcher::default());
        let (warmer, mut published) = CacheWarmer::without_drain_task(4, LabelMetrics::default());
        let source = RemoteSource::new(
            Some(cache as _),
            Some(Arc::new(warmer)),
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        let answer_by = tokio::time::Instant::now();
        let results = source
            .get(&[1, 2], &StaleEntries::default(), Some(answer_by))
            .await;

        for id in [1, 2] {
            assert!(
                matches!(
                    results.get(&id),
                    Some(Err(failure)) if failure.kind == FailureKind::Deadline
                ),
                "post {id} got {:?}",
                results.get(&id)
            );
        }
        assert!(fetcher.calls().is_empty());
        assert!(
            published.try_recv().is_err(),
            "expired deadline must not enqueue warmer work"
        );
    }

    #[tokio::test]
    async fn full_warm_channel_does_not_affect_fallback_result() {
        let stats = Arc::new(crate::testing::RecordedStats::default());
        let metrics = LabelMetrics::new(Some(
            Arc::<crate::testing::RecordedStats>::clone(&stats) as _
        ));
        let (warmer, _rx) = CacheWarmer::without_drain_task(1, metrics.clone());
        let warmer = Arc::new(warmer);
        warmer.warm(vec![0]);

        let fetcher = Arc::new(FakeLabelFetcher::default());
        let source = RemoteSource::new(
            Some(FakeCache::new([(42, Ok(None))]) as _),
            Some(warmer),
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            metrics,
        );

        let results = source.get(&[42], &StaleEntries::default(), None).await;

        assert!(results.get(&42).unwrap().is_ok());
        assert_eq!(fetcher.calls(), vec![vec![42]]);
        let warm_stat =
            |result| stats.count("vf_label_source_cache_warm_keys", &[("result", result)]);
        assert_eq!(warm_stat("eligible_miss"), 2);
        assert_eq!(warm_stat("enqueued"), 1);
        assert_eq!(warm_stat("dropped_channel_full"), 1);
    }

    #[tokio::test]
    async fn cache_transport_results_select_lookup_outcome() {
        let cases = [
            (FakeCache::new([(42, Ok(None))]), Ok(CachedLabels::Miss)),
            (
                FakeCache::new([(42, Err(KVCacheError::Io("conn refused".into())))]),
                Err(FallbackReason::Other),
            ),
            (
                FakeCache::new([(42, Err(KVCacheError::Timeout("get".into())))]),
                Err(FallbackReason::Timeout),
            ),
            (
                FakeCache::new([(42, Err(KVCacheError::Backpressure))]),
                Err(FallbackReason::Backpressure),
            ),
            (FakeCache::new([]), Err(FallbackReason::MissingResponse)),
        ];

        for (cache, expected) in cases {
            let replies = cache.multi_get(&[cache_key(42)]).await;
            assert_eq!(twemcache_read(replies.get(&cache_key(42))), expected);
        }
    }

    async fn get_with_fetcher(fetcher: FakeLabelFetcher, ids: &[u64]) -> LookupResults {
        ManhattanSource {
            fetcher: Arc::new(fetcher),
            metrics: LabelMetrics::default(),
        }
        .scan(ids)
        .await
        .into_iter()
        .map(|(tweet_id, result)| (tweet_id, result.map(|scan| scan.labels)))
        .collect()
    }

    #[tokio::test]
    async fn manhattan_answers_resolve_or_fail_each_id() {
        let fetch_failed = |result: Option<&Result<_, LookupError>>, message: &str| {
            matches!(result, Some(Err(failure))
                if failure.kind == FailureKind::ManhattanFetch && failure.message.contains(message))
        };

        let empty = get_with_fetcher(FakeLabelFetcher::default(), &[100]).await;
        assert!(matches!(empty.get(&100), Some(Ok(label_map)) if label_map.labels.is_empty()));

        let per_key_error = FakeLabelFetcher {
            per_key_errors: HashMap::from([(2, "key failed".to_owned())]),
            ..Default::default()
        }
        .with_label(1, SafetyLabelType::SPAM, Some(0.5));
        let results = get_with_fetcher(per_key_error, &[1, 2]).await;
        assert!(matches!(
            results.get(&1),
            Some(Ok(label_map)) if label_map.labels.contains_key(&i32::from(SafetyLabelType::SPAM))
        ));
        assert!(fetch_failed(results.get(&2), "key failed"));

        let batch_error = FakeLabelFetcher {
            batch_error: Some("test error".to_owned()),
            ..Default::default()
        };
        let results = get_with_fetcher(batch_error, &[1, 2, 3]).await;
        for id in [1, 2, 3] {
            assert!(fetch_failed(results.get(&id), "test error"));
        }

        let short_response = FakeLabelFetcher {
            truncate_to: Some(2),
            ..Default::default()
        }
        .with_label(1, SafetyLabelType::SPAM, Some(0.5))
        .with_label(2, SafetyLabelType::SPAM, None);
        let results = get_with_fetcher(short_response, &[1, 2, 3]).await;
        assert_eq!(results.len(), 3);
        assert!(results.get(&1).unwrap().is_ok());
        assert!(results.get(&2).unwrap().is_ok());
        assert!(fetch_failed(results.get(&3), "missing from MH response"));
    }

    #[derive(Default)]
    struct FakeWarmFetcher {
        batches: Mutex<Vec<Vec<u64>>>,
        failed: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl WarmFetcher for FakeWarmFetcher {
        async fn fetch(&self, ids: &[u64]) -> usize {
            self.batches.lock().unwrap().push(ids.to_vec());
            self.failed.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn drain_lingers_then_flushes_in_chunks() {
        let fetcher = Arc::new(FakeWarmFetcher::default());
        let warmer = CacheWarmer::spawn(
            Arc::<FakeWarmFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        warmer.warm((0..30).collect());
        warmer.warm((30..60).collect());
        tokio::time::sleep(WARM_LINGER * 2).await;
        warmer.warm(vec![500]);
        tokio::time::sleep(WARM_LINGER * 2).await;

        let batches = fetcher.batches.lock().unwrap().clone();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], (0..60).collect::<Vec<u64>>());
        assert_eq!(batches[1], vec![500]);

        for start in (1_000..1_250).step_by(50) {
            warmer.warm((start..start + 50).collect());
        }
        tokio::time::sleep(WARM_LINGER * 2).await;
        let batches = fetcher.batches.lock().unwrap().clone();
        assert!(
            batches
                .iter()
                .all(|batch| batch.len() <= WARM_FETCH_MAX_KEYS)
        );
        let mut fetched: Vec<u64> = batches[2..].concat();
        fetched.sort_unstable();
        assert_eq!(fetched, (1_000..1_250).collect::<Vec<u64>>());
    }

    #[tokio::test(start_paused = true)]
    async fn warmer_dedups_across_linger_cooldown_and_resists_duplicate_starvation() {
        let stats = Arc::new(crate::testing::RecordedStats::default());
        let fetcher = Arc::new(FakeWarmFetcher::default());
        let warmer = CacheWarmer::spawn(
            Arc::<FakeWarmFetcher>::clone(&fetcher),
            LabelMetrics::new(Some(
                Arc::<crate::testing::RecordedStats>::clone(&stats) as _
            )),
        );

        warmer.warm(vec![42; WARM_FETCH_MAX_KEYS + 20]);
        warmer.warm(vec![1, 2, 1]);
        warmer.warm(vec![2, 3, 42]);
        tokio::time::sleep(WARM_LINGER / 2).await;
        assert!(
            fetcher.batches.lock().unwrap().is_empty(),
            "duplicates must not trigger an early flush before WARM_LINGER"
        );

        tokio::time::sleep(WARM_LINGER).await;
        assert_eq!(
            fetcher.batches.lock().unwrap().clone(),
            vec![vec![42, 1, 2, 3]]
        );
        let warm_stat =
            |result| stats.count("vf_label_source_cache_warm_keys", &[("result", result)]);
        let first_sent = (WARM_FETCH_MAX_KEYS + 20 + 6) as u64;
        assert_eq!(warm_stat("eligible_miss"), first_sent);
        assert_eq!(warm_stat("enqueued"), first_sent);
        assert_eq!(warm_stat("deduped"), first_sent - 4);
        assert_eq!(warm_stat("fetch_issued"), 4);

        tokio::time::sleep(WARM_DEDUP_WINDOW - Duration::from_secs(1)).await;
        warmer.warm(vec![1, 2, 4]);
        tokio::time::sleep(WARM_LINGER + Duration::from_millis(10)).await;
        assert_eq!(
            fetcher.batches.lock().unwrap().clone(),
            vec![vec![42, 1, 2, 3], vec![4]]
        );
        assert_eq!(warm_stat("deduped"), first_sent - 4 + 2);

        tokio::time::sleep(Duration::from_secs(1)).await;
        warmer.warm(vec![1]);
        tokio::time::sleep(WARM_LINGER + Duration::from_millis(10)).await;
        assert_eq!(
            fetcher.batches.lock().unwrap().clone(),
            vec![vec![42, 1, 2, 3], vec![4], vec![1]]
        );

        fetcher.failed.store(1, std::sync::atomic::Ordering::SeqCst);
        warmer.warm(vec![50, 51]);
        tokio::time::sleep(WARM_LINGER + Duration::from_millis(10)).await;
        assert_eq!(
            fetcher.batches.lock().unwrap().clone(),
            vec![vec![42, 1, 2, 3], vec![4], vec![1], vec![50, 51]]
        );
        fetcher.failed.store(0, std::sync::atomic::Ordering::SeqCst);
        warmer.warm(vec![50, 51]);
        tokio::time::sleep(WARM_LINGER + Duration::from_millis(10)).await;
        assert_eq!(
            fetcher.batches.lock().unwrap().clone(),
            vec![
                vec![42, 1, 2, 3],
                vec![4],
                vec![1],
                vec![50, 51],
                vec![50, 51],
            ]
        );
        assert_eq!(warm_stat("deduped"), first_sent - 4 + 2);

        let direct_fetcher = Arc::new(FakeWarmFetcher::default());
        let (tx, rx) = mpsc::channel(32);
        let drain = drain_warmer(
            rx,
            Arc::<FakeWarmFetcher>::clone(&direct_fetcher),
            LabelMetrics::default(),
        );
        tokio::pin!(drain);
        tx.try_send(vec![999]).unwrap();
        tokio::select! {
            () = &mut drain => unreachable!(),
            () = tokio::time::sleep(Duration::from_millis(1)) => {}
        }
        tokio::time::sleep(WARM_LINGER).await;
        for _ in 0..8 {
            tx.try_send(vec![999]).unwrap();
        }
        tx.try_send(vec![1_000]).unwrap();
        tokio::select! {
            () = &mut drain => unreachable!(),
            () = tokio::time::sleep(Duration::from_millis(1)) => {}
        }
        assert_eq!(
            direct_fetcher.batches.lock().unwrap().clone(),
            vec![vec![999]],
            "expired linger timer must flush before draining queued rx messages"
        );
    }

    struct GatedWarmFetcher {
        gate: Arc<tokio::sync::Notify>,
        in_flight: std::sync::atomic::AtomicUsize,
        max_in_flight: std::sync::atomic::AtomicUsize,
        fetched_keys: std::sync::atomic::AtomicUsize,
        started: std::sync::atomic::AtomicUsize,
    }

    impl GatedWarmFetcher {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                gate: Arc::new(tokio::sync::Notify::new()),
                in_flight: std::sync::atomic::AtomicUsize::new(0),
                max_in_flight: std::sync::atomic::AtomicUsize::new(0),
                fetched_keys: std::sync::atomic::AtomicUsize::new(0),
                started: std::sync::atomic::AtomicUsize::new(0),
            })
        }
    }

    #[async_trait]
    impl WarmFetcher for GatedWarmFetcher {
        async fn fetch(&self, ids: &[u64]) -> usize {
            use std::sync::atomic::Ordering;
            self.started.fetch_add(1, Ordering::SeqCst);
            let active = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight.fetch_max(active, Ordering::SeqCst);
            self.gate.notified().await;
            self.fetched_keys.fetch_add(ids.len(), Ordering::SeqCst);
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            0
        }
    }

    #[tokio::test(start_paused = true)]
    async fn warmer_dedups_keys_still_in_flight_past_cooldown_window() {
        use std::sync::atomic::Ordering;
        let stats = Arc::new(crate::testing::RecordedStats::default());
        let fetcher = GatedWarmFetcher::new();
        let warmer = CacheWarmer::spawn(
            Arc::<GatedWarmFetcher>::clone(&fetcher),
            LabelMetrics::new(Some(
                Arc::<crate::testing::RecordedStats>::clone(&stats) as _
            )),
        );

        warmer.warm(vec![7]);
        tokio::time::sleep(WARM_LINGER + Duration::from_millis(10)).await;
        assert_eq!(fetcher.in_flight.load(Ordering::SeqCst), 1);

        tokio::time::sleep(WARM_DEDUP_WINDOW + Duration::from_secs(1)).await;
        warmer.warm(vec![7]);
        tokio::time::sleep(WARM_LINGER + Duration::from_millis(10)).await;
        assert_eq!(fetcher.started.load(Ordering::SeqCst), 1);
        assert_eq!(
            stats.count("vf_label_source_cache_warm_keys", &[("result", "deduped")]),
            1
        );

        fetcher.gate.notify_waiters();
        crate::testing::settle().await;
        assert_eq!(fetcher.fetched_keys.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn warmer_bounds_concurrent_fetches_and_drains_on_shutdown() {
        use std::sync::atomic::Ordering;
        let fetcher = GatedWarmFetcher::new();
        let warmer = CacheWarmer::spawn(
            Arc::<GatedWarmFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        let total_chunks = WARM_CONCURRENCY + 4;
        for chunk in 0..total_chunks {
            let base = (chunk * WARM_FETCH_MAX_KEYS) as u64;
            warmer.warm((base..base + WARM_FETCH_MAX_KEYS as u64).collect());
        }
        tokio::time::sleep(Duration::from_millis(10)).await;

        assert_eq!(fetcher.in_flight.load(Ordering::SeqCst), WARM_CONCURRENCY);
        assert_eq!(
            fetcher.max_in_flight.load(Ordering::SeqCst),
            WARM_CONCURRENCY
        );

        drop(warmer);
        for _ in 0..=total_chunks {
            fetcher.gate.notify_waiters();
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        assert_eq!(fetcher.in_flight.load(Ordering::SeqCst), 0);
        assert_eq!(
            fetcher.max_in_flight.load(Ordering::SeqCst),
            WARM_CONCURRENCY
        );
        assert_eq!(
            fetcher.fetched_keys.load(Ordering::SeqCst),
            total_chunks * WARM_FETCH_MAX_KEYS
        );
    }

    fn spam_map(score: f64) -> Arc<vf_pb::SafetyLabelMap> {
        Arc::new(vf_pb::SafetyLabelMap {
            labels: HashMap::from([(
                i32::from(SafetyLabelType::SPAM),
                vf_pb::SafetyLabel {
                    score: Some(score),
                    ..vf_pb::SafetyLabel::default()
                },
            )]),
        })
    }

    #[tokio::test]
    async fn twemcache_errors_skip_warmer_serve_stale_and_enforce_outage_budget() {
        let (clock, mock) = quanta::Clock::mock();
        let stats = Arc::new(crate::testing::RecordedStats::default());
        let metrics = LabelMetrics::new(Some(
            Arc::<crate::testing::RecordedStats>::clone(&stats) as _
        ));

        let cache = FakeCache::from_iter(
            [
                (1, Err(KVCacheError::Timeout("get".into()))),
                (2, Err(KVCacheError::Backpressure)),
                (3, Err(KVCacheError::Io("conn reset".into()))),
                (5, Ok(Some(vec![0xff; 8]))),
                (6, Ok(None)),
            ]
            .into_iter()
            .chain((10..20).map(|id| (id, Err(KVCacheError::Timeout("get".into()))))),
        );
        let mut fetcher =
            FakeLabelFetcher::default().with_label(6, SafetyLabelType::SPAM, Some(0.7));
        for id in (1..=5).chain(10..20) {
            fetcher = fetcher.with_label(id, SafetyLabelType::SPAM, Some(0.9));
        }
        let fetcher = Arc::new(fetcher);
        let (warmer, mut published) = CacheWarmer::without_drain_task(4, metrics.clone());
        let remote = Arc::new(
            RemoteSource::new(
                Some(cache as _),
                Some(Arc::new(warmer)),
                Arc::<FakeLabelFetcher>::clone(&fetcher),
                metrics.clone(),
            )
            .with_outage_budget(5),
        );
        let source = crate::source::SafetyLabelSource::with_clocks(
            remote,
            Some(64),
            clock,
            Arc::new(crate::source::system_unix_ms),
            metrics,
        );
        let stale = spam_map(0.5);
        for id in 1..=5 {
            source.hold_expired(id, Arc::clone(&stale));
        }
        mock.increment(Duration::from_secs(10));

        let ids: Vec<u64> = (1..=6).chain(10..20).collect();
        let answers = source.get(&ids, None).await;

        for id in 1..=5 {
            assert_eq!(
                answers[&id].as_ref().unwrap().labels[&i32::from(SafetyLabelType::SPAM)].score,
                Some(0.5),
                "post {id} should serve expired L1 entry without reading Manhattan"
            );
        }
        assert_eq!(
            answers[&6].as_ref().unwrap().labels[&i32::from(SafetyLabelType::SPAM)].score,
            Some(0.7)
        );
        let admitted = (10..20).filter(|id| answers[id].is_ok()).count();
        assert_eq!(admitted, 5);
        for id in 10..20 {
            if let Err(err) = &answers[&id] {
                assert_eq!(err.kind, FailureKind::LabelCacheUnavailable);
            }
        }
        assert!(
            fetcher
                .calls()
                .concat()
                .iter()
                .all(|&id| id == 6 || (10..20).contains(&id)),
            "stale L1 posts must not hit Manhattan"
        );
        assert_eq!(published.try_recv().unwrap(), vec![6]);
        assert!(published.try_recv().is_err());

        let outage = |result| {
            stats.count(
                "vf_label_source_outage_keys",
                &[("result", result), ("kind", "label_cache_unavailable")],
            )
        };
        assert_eq!(
            (outage("stale"), outage("manhattan"), outage("failed")),
            (5, 5, 5)
        );

        let dup_fetcher = Arc::new(FakeLabelFetcher::default());
        let dup_remote = RemoteSource::new(
            Some(FakeCache::from_iter(
                [1, 2].map(|id| (id, Err(KVCacheError::Timeout("get".into())))),
            ) as _),
            None,
            Arc::<FakeLabelFetcher>::clone(&dup_fetcher),
            LabelMetrics::default(),
        )
        .with_outage_budget(2);
        let dup_answers = dup_remote
            .get(&[1, 1, 1, 2], &StaleEntries::default(), None)
            .await;
        assert!(dup_answers[&1].is_ok());
        assert!(dup_answers[&2].is_ok());
        assert_eq!(dup_fetcher.calls(), vec![vec![1, 2]]);

        let zero_fetcher = Arc::new(FakeLabelFetcher::default());
        let zero_remote = RemoteSource::new(
            Some(FakeCache::new([(1, Err(KVCacheError::Timeout("get".into())))]) as _),
            None,
            Arc::<FakeLabelFetcher>::clone(&zero_fetcher),
            LabelMetrics::default(),
        )
        .with_outage_budget(0);
        let zero_answers = zero_remote.get(&[1], &StaleEntries::default(), None).await;
        assert!(matches!(
            zero_answers.get(&1),
            Some(Err(err)) if err.kind == FailureKind::LabelCacheUnavailable
        ));
        assert!(zero_fetcher.calls().is_empty());
    }

    struct HangingCache;

    #[async_trait]
    impl CacheRead for HangingCache {
        async fn multi_get(&self, _keys: &[Key]) -> HashMap<Key, CacheOpResult<Option<Value>>> {
            std::future::pending().await
        }
    }

    #[async_trait]
    impl CacheWrite for HangingCache {
        async fn set(&self, _key: &Key, _value: Value, _ttl_secs: u32) -> CacheOpResult<()> {
            Ok(())
        }

        async fn delete(&self, _key: &Key) -> CacheOpResult<()> {
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn twemcache_error_past_deadline_spends_no_outage_budget() {
        let ramp = RampSwitches {
            serve_buckets: 5_000,
            ..Default::default()
        };
        let served_id = (1..20_000u64).find(|&id| ramp.serves(id)).unwrap();
        let mut unserved = (1..20_000u64).filter(|&id| !ramp.serves(id));
        let uncached_id = unserved.next().unwrap();
        let stale_id = unserved.next().unwrap();
        let later_id = unserved.next().unwrap();

        let cache = FakeCache::from_iter(
            [uncached_id, stale_id, later_id]
                .map(|id| (id, Err(KVCacheError::Timeout("get".into())))),
        );
        let fetcher = Arc::new(FakeLabelFetcher::default());
        let remote = RemoteSource::new(
            Some(cache as _),
            None,
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        )
        .with_outage_budget(1)
        .with_dragonfly(Arc::new(HangingCache), ServingMode::Ramp(ramp));

        let mut stale = StaleEntries::default();
        stale.insert(stale_id, Arc::new(vf_pb::SafetyLabelMap::default()));

        let deadline = tokio::time::Instant::now() + Duration::from_millis(20);
        let first = remote
            .get(&[served_id, uncached_id, stale_id], &stale, Some(deadline))
            .await;
        assert!(matches!(
            first.get(&uncached_id),
            Some(Err(err)) if err.kind == FailureKind::Deadline
        ));
        assert!(matches!(
            first.get(&stale_id),
            Some(Err(err)) if err.kind == FailureKind::LabelCacheUnavailable
        ));
        assert!(fetcher.calls().is_empty());

        let second = remote
            .get(&[later_id], &StaleEntries::default(), None)
            .await;
        assert!(
            second[&later_id].is_ok(),
            "past-deadline failure must not spend the outage budget"
        );
    }
}
