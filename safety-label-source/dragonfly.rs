mod cache;
#[cfg(test)]
pub(crate) mod envelope;
#[cfg(not(test))]
mod envelope;
mod invalidator;
mod shadow;

pub use envelope::LabelCachePolicy;
pub use invalidator::LabelCacheInvalidator;
pub use shadow::RampSwitches;

pub(crate) use cache::{DragonflySource, EntryRead, FillJob, FillLabels};
pub(crate) use envelope::{Fill, ReadContext, is_served_label, millis, serving_labels_equal};
pub(crate) use shadow::{RAMP_BUCKETS, ShadowComparator, maybe_log_replay};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServingMode {
        EveryPost,
        Ramp(RampSwitches),
}

impl Default for ServingMode {
    fn default() -> Self {
        Self::Ramp(RampSwitches::default())
    }
}

pub(super) fn read_u64_switches(
    feature_switches: &xai_feature_switches::FeatureSwitches,
) -> impl Fn(&str) -> Option<u64> {
    let results =
        feature_switches.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
    move |key| {
        results
            .get_i64_no_impression(key)
            .and_then(|value| u64::try_from(value).ok())
    }
}

#[cfg(test)]
pub(super) mod test_support {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use prost::Message;
    use rustc_hash::FxHashSet;
    use tokio::sync::{Semaphore, mpsc};
    use tonic::async_trait;
    use xai_cache::{KVCacheError, Key, Value};
    use xai_manhattan::ManhattanError;
    use xai_safety_label_store::types::encode_lkey;
    use xai_visibility_filtering_proto as vf_pb;
    use xai_x_thrift::tweet_safety_label::{SafetyLabel, SafetyLabelType};

    use crate::decode::RawSafetyLabel;
    use crate::decode::tests::{cached_value_found_mval, minimal_mval, mval_with_score, raw_label};
    use crate::metrics::LabelMetrics;
    use crate::remote::{
        self, CacheOpResult, CacheWrite, FetchResult, LookupError, ManhattanLabelFetcher, NowMs,
        RemoteLabels, RemoteSource,
    };
    use crate::source::SafetyLabelSource;
    use crate::testing::RecordedStats;

    use super::ServingMode;
    use super::cache::{DragonflySource, FillJob};
    use super::envelope::{
        Envelope, Fill, LabelCachePolicy, Status, StoredEntry, StoredItem, cache_key, encode_entry,
    };
    use super::shadow::ShadowComparator;

    pub(super) const BASE_MS: u64 = 1_700_000_000_000;
    pub(super) const DAY_SECS: u32 = 86_400;

    #[derive(Default)]
    pub(super) struct FakeDragonfly {
        pub(super) entries: Mutex<HashMap<Key, (Value, u32)>>,
        pub(super) failing: AtomicBool,
        pub(super) fail_sets: AtomicBool,
        pub(super) fail_deletes_remaining: AtomicUsize,
        failing_keys: Mutex<FxHashSet<Key>>,
        pub(super) keys_read: AtomicUsize,
        deleted: Mutex<Vec<Key>>,
        pub(super) delete_latency: Mutex<Duration>,
        in_flight_deletes: AtomicUsize,
        pub(super) max_in_flight_deletes: AtomicUsize,
        set_gate: Mutex<Option<Arc<Semaphore>>>,
    }

    impl FakeDragonfly {
        pub(super) fn hold_sets(&self) {
            *self.set_gate.lock().unwrap() = Some(Arc::new(Semaphore::new(0)));
        }

        pub(super) fn release_sets(&self) {
            if let Some(gate) = self.set_gate.lock().unwrap().take() {
                gate.close();
            }
        }

        pub(super) fn deleted(&self) -> Vec<Key> {
            self.deleted.lock().unwrap().clone()
        }

        pub(super) fn fail(&self, id: u64) {
            self.failing_keys.lock().unwrap().insert(cache_key(id));
        }

        pub(super) fn entry(&self, id: u64) -> Option<(Envelope, u32)> {
            let entries = self.entries.lock().unwrap();
            let (bytes, ttl) = entries.get(&cache_key(id))?;
            Some((Envelope::decode(bytes).unwrap(), *ttl))
        }

        pub(super) fn put_bytes(&self, id: u64, bytes: Vec<u8>) {
            self.entries
                .lock()
                .unwrap()
                .insert(cache_key(id), (bytes, DAY_SECS));
        }

        pub(super) fn put(&self, id: u64, status: Status, fill: Fill) {
            self.put_bytes(id, stored(&Envelope { fill, status }));
        }

        pub(super) fn stored_items(&self, id: u64) -> Vec<StoredItem> {
            let entries = self.entries.lock().unwrap();
            let (bytes, _) = entries.get(&cache_key(id)).unwrap();
            StoredEntry::decode(&bytes[1..]).unwrap().items
        }
    }

    #[async_trait]
    impl remote::CacheRead for FakeDragonfly {
        async fn multi_get(&self, keys: &[Key]) -> HashMap<Key, CacheOpResult<Option<Value>>> {
            self.keys_read.fetch_add(keys.len(), Ordering::SeqCst);
            let entries = self.entries.lock().unwrap();
            let failing = self.failing.load(Ordering::SeqCst);
            let failing_keys = self.failing_keys.lock().unwrap();
            keys.iter()
                .map(|key| {
                    let reply = if failing || failing_keys.contains(key) {
                        Err(KVCacheError::Timeout("get".into()))
                    } else {
                        Ok(entries.get(key).map(|(value, _)| value.clone()))
                    };
                    (key.clone(), reply)
                })
                .collect()
        }
    }

    #[async_trait]
    impl CacheWrite for FakeDragonfly {
        async fn set(&self, key: &Key, value: Value, ttl_secs: u32) -> CacheOpResult<()> {
            let gate = self.set_gate.lock().unwrap().clone();
            if let Some(gate) = gate {
                assert!(gate.acquire().await.is_err(), "the gate only closes");
            }
            if self.fail_sets.load(Ordering::SeqCst) {
                return Err(KVCacheError::Timeout("set".into()));
            }
            self.entries
                .lock()
                .unwrap()
                .insert(key.clone(), (value, ttl_secs));
            Ok(())
        }

        async fn delete(&self, key: &Key) -> CacheOpResult<()> {
            let active = self.in_flight_deletes.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_in_flight_deletes
                .fetch_max(active, Ordering::SeqCst);
            self.deleted.lock().unwrap().push(key.clone());
            let latency = *self.delete_latency.lock().unwrap();
            if !latency.is_zero() {
                tokio::time::sleep(latency).await;
            }
            let result = if self.failing.load(Ordering::SeqCst)
                || self
                    .fail_deletes_remaining
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                    .is_ok()
            {
                Err(KVCacheError::Timeout("delete".into()))
            } else {
                self.entries.lock().unwrap().remove(key);
                Ok(())
            };
            self.in_flight_deletes.fetch_sub(1, Ordering::SeqCst);
            result
        }
    }

    #[derive(Default)]
    pub(super) struct FakeTwemcache {
        pub(super) found: Mutex<FxHashSet<u64>>,
        pub(super) keys_read: AtomicUsize,
        pub(super) hanging: AtomicBool,
    }

    #[async_trait]
    impl remote::CacheRead for FakeTwemcache {
        async fn multi_get(&self, keys: &[Key]) -> HashMap<Key, CacheOpResult<Option<Value>>> {
            self.keys_read.fetch_add(keys.len(), Ordering::SeqCst);
            if self.hanging.load(Ordering::SeqCst) {
                std::future::pending::<()>().await;
            }
            let found: Vec<Key> = self
                .found
                .lock()
                .unwrap()
                .iter()
                .map(|&id| remote::cache_key(id))
                .collect();
            keys.iter()
                .map(|key| {
                    let value = found.contains(key).then(cached_value_found_mval);
                    (key.clone(), Ok(value))
                })
                .collect()
        }
    }

    #[derive(Default)]
    pub(super) struct FakeManhattan {
        scores: Mutex<HashMap<u64, f64>>,
        others: Mutex<HashMap<u64, Vec<SafetyLabelType>>>,
        failing: Mutex<FxHashSet<u64>>,
        calls: Mutex<Vec<Vec<u64>>>,
    }

    impl FakeManhattan {
        pub(super) fn fail(&self, id: u64) {
            self.failing.lock().unwrap().insert(id);
        }

        pub(super) fn set_spam(&self, id: u64, score: f64) {
            self.scores.lock().unwrap().insert(id, score);
        }

        pub(super) fn add_label(&self, id: u64, label_type: SafetyLabelType) {
            self.others
                .lock()
                .unwrap()
                .entry(id)
                .or_default()
                .push(label_type);
        }

        pub(super) fn calls(&self) -> Vec<Vec<u64>> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl ManhattanLabelFetcher for FakeManhattan {
        async fn fetch_labels(&self, ids: &[u64]) -> Result<Vec<FetchResult>, ManhattanError> {
            self.calls.lock().unwrap().push(ids.to_vec());
            let scores = self.scores.lock().unwrap();
            let others = self.others.lock().unwrap();
            let failing = self.failing.lock().unwrap();
            Ok(ids
                .iter()
                .map(|id| {
                    if failing.contains(id) {
                        return Err(ManhattanError::NativeProtocol("fake failure".to_owned()));
                    }
                    let spam = scores
                        .get(id)
                        .map(|&s| raw_label(SafetyLabelType::SPAM, mval_with_score(s)));
                    let others = others
                        .get(id)
                        .into_iter()
                        .flatten()
                        .map(|&label_type| raw_label(label_type, minimal_mval()));
                    Ok(spam
                        .into_iter()
                        .chain(others)
                        .collect::<Vec<RawSafetyLabel>>())
                })
                .collect())
        }
    }

    fn paused_clock() -> NowMs {
        let start = tokio::time::Instant::now();
        Arc::new(move || BASE_MS + start.elapsed().as_millis() as u64)
    }

    pub(super) struct World {
        pub(super) dragonfly: Arc<FakeDragonfly>,
        pub(super) twemcache: Arc<FakeTwemcache>,
        pub(super) manhattan: Arc<FakeManhattan>,
        pub(super) stats: Arc<RecordedStats>,
        pub(super) source: SafetyLabelSource,
    }

    pub(super) struct Built {
        pub(super) world: World,
        pub(super) label_cache: Arc<DragonflySource>,
        pub(super) shadow: Option<Arc<ShadowComparator>>,
        pub(super) fill_rx: Option<mpsc::Receiver<FillJob>>,
    }

    pub(super) fn build(
        policy: LabelCachePolicy,
        serving_mode: ServingMode,
        hot_keys: Option<quanta::Clock>,
        undrained_fill_queue: Option<usize>,
    ) -> Built {
        let dragonfly = Arc::new(FakeDragonfly::default());
        let twemcache = Arc::new(FakeTwemcache::default());
        let manhattan = Arc::new(FakeManhattan::default());
        let stats = Arc::new(RecordedStats::default());
        let metrics = LabelMetrics::new(Some(Arc::<RecordedStats>::clone(&stats) as _));
        let remote = RemoteSource::new(
            Some(Arc::<FakeTwemcache>::clone(&twemcache) as _),
            None,
            Arc::<FakeManhattan>::clone(&manhattan),
            metrics.clone(),
        );
        let cache = Arc::<FakeDragonfly>::clone(&dragonfly);
        let (label_cache, fill_rx) = match undrained_fill_queue {
            None => (
                DragonflySource::spawn(cache, remote.manhattan(), metrics.clone()),
                None,
            ),
            Some(keys) => {
                let (source, rx) = DragonflySource::without_fill_task(
                    cache,
                    remote.manhattan(),
                    metrics.clone(),
                    keys,
                );
                (Arc::new(source), Some(rx))
            }
        };
        let (remote, shadow) =
            remote.with_test_dragonfly(Arc::clone(&label_cache), serving_mode, paused_clock());
        remote.set_policy(policy);
        let remote = Arc::new(remote);
        let source = match hot_keys {
            Some(clock) => SafetyLabelSource::with_clocks(
                remote,
                Some(4096),
                clock,
                Arc::new(crate::source::system_unix_ms),
                metrics,
            ),
            None => SafetyLabelSource::new(remote, None, metrics),
        };
        Built {
            world: World {
                dragonfly,
                twemcache,
                manhattan,
                stats,
                source,
            },
            label_cache,
            shadow,
            fill_rx,
        }
    }

    pub(super) fn world_every_post(policy: LabelCachePolicy) -> World {
        build(policy, ServingMode::EveryPost, None, None).world
    }

    pub(super) fn spam(score: f64) -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap {
            labels: HashMap::from([(
                i32::from(SafetyLabelType::SPAM),
                vf_pb::SafetyLabel {
                    score: Some(score),
                    ..vf_pb::SafetyLabel::default()
                },
            )]),
        }
    }

    pub(super) fn nsfa() -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap {
            labels: HashMap::from([(
                i32::from(SafetyLabelType::NSFA_HIGH_PRECISION),
                vf_pb::SafetyLabel::default(),
            )]),
        }
    }

    pub(super) fn empty() -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap::default()
    }

    pub(super) type Answers =
        rustc_hash::FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>;

    pub(super) fn labels(answers: &Answers, id: u64) -> vf_pb::SafetyLabelMap {
        (**answers[&id].as_ref().unwrap()).clone()
    }

    pub(super) fn fill(filled_at_ms: u64, step: u8) -> Fill {
        Fill { filled_at_ms, step }
    }

    pub(super) fn stored(envelope: &Envelope) -> Vec<u8> {
        let items = match &envelope.status {
            Status::Found(labels) => labels
                .labels
                .iter()
                .map(|(&label_type, label)| RawSafetyLabel {
                    lkey: encode_lkey(SafetyLabelType(label_type)),
                    mval: crate::testing::mval(&manhattan_label(label)).unwrap(),
                })
                .collect(),
            Status::NotFound => Vec::new(),
        };
        encode_entry(envelope.fill, &items)
    }

    fn manhattan_label(label: &vf_pb::SafetyLabel) -> SafetyLabel {
        use vf_pb::safety_label::SafetyLabelSource as Source;
        use xai_x_thrift::tweet_safety_label as thrift;
        let source = label
            .safety_label_source
            .as_ref()
            .map(|source| match source {
                Source::BotmakerAction(a) => {
                    thrift::SafetyLabelSource::BotMakerAction(thrift::BotMakerAction {
                        rule_id: a.rule_id,
                    })
                }
                Source::ToolAction(a) => {
                    thrift::SafetyLabelSource::ToolAction(thrift::ToolAction {
                        agent_tool: thrift::AgentTool(a.agent_tool),
                        actor_ldap: a.actor_ldap.clone(),
                    })
                }
                Source::GrokAnnotationAction(a) => {
                    thrift::SafetyLabelSource::GrokAnnotationAction(thrift::GrokAnnotationAction {
                        grok_annotation_source: thrift::GrokAnnotationSource(a.source),
                    })
                }
            });
        SafetyLabel {
            score: label.score.map(Into::into),
            applicable_users: (!label.applicable_users.is_empty()).then(|| {
                label
                    .applicable_users
                    .iter()
                    .map(|&user_id| thrift::PerspectivalUser { user_id })
                    .collect()
            }),
            holdback_experiment: label.holdback_experiment,
            source: label.source.clone(),
            safety_label_source: source,
            created_at_msec: label.created_at_msec,
            expires_at_msec: label.expires_at_msec,
            label_metadata: None,
            applicable_countries: (!label.applicable_countries.is_empty())
                .then(|| label.applicable_countries.clone()),
        }
    }

    pub(super) fn label_created_at(
        label_type: SafetyLabelType,
        score: f64,
        created_at_ms: Option<u64>,
    ) -> (i32, vf_pb::SafetyLabel) {
        let label = vf_pb::SafetyLabel {
            score: Some(score),
            created_at_msec: created_at_ms.map(u64::cast_signed),
            ..vf_pb::SafetyLabel::default()
        };
        (i32::from(label_type), label)
    }

    pub(super) fn found(labels: impl IntoIterator<Item = (i32, vf_pb::SafetyLabel)>) -> Envelope {
        Envelope {
            fill: fill(BASE_MS, 1),
            status: Status::Found(label_map(labels)),
        }
    }

    pub(super) fn label_map(
        labels: impl IntoIterator<Item = (i32, vf_pb::SafetyLabel)>,
    ) -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap {
            labels: labels.into_iter().collect(),
        }
    }

    pub(super) fn spam_expiring_at(score: f64, expires_at_ms: u64) -> (i32, vf_pb::SafetyLabel) {
        let label = vf_pb::SafetyLabel {
            score: Some(score),
            expires_at_msec: Some(expires_at_ms.cast_signed()),
            ..vf_pb::SafetyLabel::default()
        };
        (i32::from(SafetyLabelType::SPAM), label)
    }
}
