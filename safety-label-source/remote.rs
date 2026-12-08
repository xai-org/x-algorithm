use arc_swap::ArcSwap;
use rustc_hash::{FxHashMap, FxHashSet};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use tonic::async_trait;
use xai_cache::{CacheClient, KVCacheError, Key, Value};
use xai_visibility_filtering_proto as vf_pb;

use super::decode::{self, CachedLabels, RawSafetyLabel};
use super::dragonfly::{
    DragonflySource, EntryRead, Fill, FillJob, FillLabels, LabelCachePolicy, RampSwitches,
    ReadContext, ServingMode, ShadowComparator, maybe_log_replay,
};
use super::metrics::{
    self, CacheKeyCounts, CacheTier, LabelMetrics, ManhattanResult, OutageResult, SourceOutcome,
};
use super::mh_client::ManhattanLabelFetcher;
use super::source::system_unix_ms;
use super::warmer::CacheWarmer;

const KEY_PREFIX: &str = "slm_";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum LabelSource {
    Twemcache,
    Dragonfly,
    Manhattan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, strum::IntoStaticStr)]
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
        Some(answer_by) => tokio::time::timeout_at(answer_by, read).await.ok(),
        None => Some(read.await),
    }
}

#[async_trait]
pub(crate) trait RemoteLabels: Send + Sync {
                        async fn get(
        &self,
        ids: &[u64],
        stale: &StaleEntries,
        answer_by: Option<tokio::time::Instant>,
    ) -> LookupResults;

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

struct LabelCache {
    source: Arc<DragonflySource>,
    serving: ServingState,
}

enum ServingState {
    EveryPost,
    Ramp {
        switches: ArcSwap<RampSwitches>,
        shadow: Arc<ShadowComparator>,
    },
}

impl LabelCache {
    fn new(source: Arc<DragonflySource>, serving_mode: ServingMode) -> Self {
        let serving = match serving_mode {
            ServingMode::EveryPost => ServingState::EveryPost,
            ServingMode::Ramp(switches) => ServingState::Ramp {
                switches: ArcSwap::from_pointee(switches),
                shadow: ShadowComparator::new(),
            },
        };
        Self { source, serving }
    }
}

pub(crate) struct RemoteSource {
        twemcache: Option<TwemcacheSource>,
    manhattan: ManhattanSource,
    dragonfly: Option<LabelCache>,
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
        Self {
            twemcache: twemcache.map(|cache| TwemcacheSource {
                cache,
                warmer,
                metrics: metrics.clone(),
            }),
            manhattan: ManhattanSource {
                fetcher,
                metrics: metrics.clone(),
            },
            dragonfly: None,
            policy: ArcSwap::from_pointee(LabelCachePolicy::default()),
            now_ms: Arc::new(|| system_unix_ms().cast_unsigned()),
            metrics,
        }
    }

    pub(crate) fn with_dragonfly(
        mut self,
        cache: Arc<dyn CacheWrite>,
        serving_mode: ServingMode,
    ) -> Self {
        let source = DragonflySource::spawn(cache, self.manhattan.clone(), self.metrics.clone());
        self.dragonfly = Some(LabelCache::new(source, serving_mode));
        self
    }

    #[cfg(test)]
    pub(crate) fn with_test_dragonfly(
        mut self,
        dragonfly: Arc<DragonflySource>,
        serving_mode: ServingMode,
        now_ms: NowMs,
    ) -> (Self, Option<Arc<ShadowComparator>>) {
        let label_cache = LabelCache::new(dragonfly, serving_mode);
        let shadow = match &label_cache.serving {
            ServingState::EveryPost => None,
            ServingState::Ramp { shadow, .. } => Some(Arc::clone(shadow)),
        };
        self.dragonfly = Some(label_cache);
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
            Some(LabelCache {
                source,
                serving: ServingState::EveryPost,
            }) => (
                Some(source),
                None,
                Cow::Borrowed(ids),
                Cow::Borrowed(&[][..]),
            ),
            Some(LabelCache {
                source,
                serving: ServingState::Ramp { switches, shadow },
            }) => {
                let switches = **switches.load();
                let (served_source, served, unserved) = if switches.serve_buckets > 0 {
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
                Some(twemcache) if !unserved.is_empty() => {
                    by_deadline(answer_by, twemcache.get(&unserved)).await
                }
                _ => Some(unserved.iter().map(|&id| (id, None)).collect()),
            }
        };
        let (twemcache_reads, served_reads) = tokio::join!(twemcache_reads, served_reads);
        let read_at = tokio::time::Instant::now();
        let past_deadline = answer_by.is_some_and(|answer_by| read_at >= answer_by);
        let mut results = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        let mut fallback_ids = Vec::new();
        let twemcache_reads = twemcache_reads.unwrap_or_else(|| {
            results.extend(unserved.iter().map(|&id| (id, Err(missed_deadline()))));
            Vec::new()
        });
        let served_reads = served_reads.unwrap_or_else(|| {
            results.extend(served.iter().map(|&id| (id, Err(missed_deadline()))));
            Vec::new()
        });
        for (tweet_id, labels) in twemcache_reads {
            match labels {
                Some(labels) => {
                    results.insert(tweet_id, Ok(labels));
                }
                None => fallback_ids.push(tweet_id),
            }
        }

        let mut fills = Vec::new();
        let mut fill_ids = FxHashSet::default();
        let mut outage_ids = FxHashSet::default();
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
                EntryRead::Failed if past_deadline && !stale.contains_key(&tweet_id) => {
                    results.insert(tweet_id, Err(missed_deadline()));
                }
                EntryRead::Failed => {
                    let admitted = !stale.contains_key(&tweet_id)
                        && dragonfly.is_some_and(|dragonfly| dragonfly.admit_outage_read());
                    if admitted {
                        outage_ids.insert(tweet_id);
                        fallback_ids.push(tweet_id);
                    } else {
                        results.insert(tweet_id, Err(label_cache_unavailable()));
                    }
                }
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
        metrics::record_outage_keys(
            &self.metrics,
            OutageResult::Manhattan,
            FailureKind::LabelCacheUnavailable,
            outage_answered,
        );
        if let Some(dragonfly) = dragonfly {
            dragonfly.fill(fills);
        }

        if let Some((source, switches, shadow)) = ramp {
            shadow.maybe_shadow(source, &unserved, &results, context, switches);
            maybe_log_replay(ids, context.now_ms, &switches, &results);
        }
        results
    }

    fn set_policy(&self, policy: LabelCachePolicy) {
        self.policy.store(Arc::new(policy));
    }

    fn set_ramp(&self, switches: RampSwitches) {
        if let Some(LabelCache {
            serving: ServingState::Ramp { switches: slot, .. },
            ..
        }) = &self.dragonfly
        {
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

struct TwemcacheSource {
    cache: Arc<dyn CacheRead>,
    warmer: Option<Arc<CacheWarmer>>,
    metrics: LabelMetrics,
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

impl TwemcacheSource {
            async fn get(&self, ids: &[u64]) -> Vec<(u64, Option<vf_pb::SafetyLabelMap>)> {
        if ids.is_empty() {
            return Vec::new();
        }
        let start = Instant::now();
        let keys: Vec<Key> = ids.iter().map(|&id| cache_key(id)).collect();
        let replies = self.cache.multi_get(&keys).await;
        let mut counts = CacheKeyCounts::default();
        let mut fallbacks: BTreeMap<FallbackReason, usize> = BTreeMap::new();
        let mut warm_ids = Vec::new();
        let mut reads = Vec::with_capacity(ids.len());
        for (&tweet_id, key) in ids.iter().zip(&keys) {
            let labels = match twemcache_read(replies.get(key)) {
                Ok(CachedLabels::Found(labels)) => {
                    counts.hit += 1;
                    Some(labels)
                }
                Ok(CachedLabels::NotFound) => {
                    counts.not_found += 1;
                    Some(vf_pb::SafetyLabelMap::default())
                }
                Ok(CachedLabels::Miss) => {
                    counts.miss += 1;
                    if self.warmer.is_some() {
                        warm_ids.push(tweet_id);
                    }
                    None
                }
                Err(reason) => {
                    *fallbacks.entry(reason).or_default() += 1;
                    None
                }
            };
            reads.push((tweet_id, labels));
        }
        let m = &self.metrics;
        metrics::record_source_request(
            m,
            LabelSource::Twemcache,
            SourceOutcome::Success,
            start.elapsed().as_secs_f64() * 1000.0,
        );
        metrics::record_cache_keys(m, CacheTier::Twemcache, &counts);
        metrics::record_cache_fallback_keys(m, LabelSource::Twemcache, fallbacks);
        if let Some(warmer) = &self.warmer
            && !warm_ids.is_empty()
        {
            warmer.warm(warm_ids);
        }
        reads
    }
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
                SourceOutcome::Success
            }
            Err(e) => {
                for &tweet_id in ids {
                    results.insert(
                        tweet_id,
                        Err(LookupError::new(FailureKind::ManhattanFetch, e.to_string())),
                    );
                }
                SourceOutcome::Failure
            }
        };
        metrics::record_source_request(
            &self.metrics,
            LabelSource::Manhattan,
            request_outcome,
            start.elapsed().as_secs_f64() * 1000.0,
        );
        metrics::record_manhattan_keys(&self.metrics, ManhattanResult::Success, successes);
        metrics::record_manhattan_keys(
            &self.metrics,
            ManhattanResult::Failed,
            ids.len() - successes,
        );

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
    use crate::mh_client::FetchResult;

    struct FakeCache {
        results: HashMap<Key, CacheOpResult<Option<Value>>>,
    }

    impl FakeCache {
        fn new<const N: usize>(entries: [(u64, CacheOpResult<Option<Value>>); N]) -> Arc<Self> {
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
        let (warmer, mut published) = CacheWarmer::without_drain_task(2);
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

    #[tokio::test]
    async fn full_warm_channel_does_not_affect_fallback_result() {
        let (warmer, _rx) = CacheWarmer::without_drain_task(1);
        let warmer = Arc::new(warmer);
        warmer.warm(vec![0]);

        let fetcher = Arc::new(FakeLabelFetcher::default());
        let source = RemoteSource::new(
            Some(FakeCache::new([(42, Ok(None))]) as _),
            Some(warmer),
            Arc::<FakeLabelFetcher>::clone(&fetcher),
            LabelMetrics::default(),
        );

        let results = source.get(&[42], &StaleEntries::default(), None).await;

        assert!(results.get(&42).unwrap().is_ok());
        assert_eq!(fetcher.calls(), vec![vec![42]]);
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
}
