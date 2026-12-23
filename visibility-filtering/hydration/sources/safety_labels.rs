use super::{Backends, Expired, Input, SourceFetch, source};
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::metrics::RequestMetrics;
use crate::metrics::families::{
    SAFETY_LABELS_METADATA_FALLBACK_CALLS, SAFETY_LABELS_METADATA_FALLBACK_KEYS,
};
use crate::models::SafetyLabelMap;
use rustc_hash::FxHashMap;
#[cfg(test)]
use {
    super::InMemoryCall, std::collections::HashMap, std::sync::Arc,
    xai_safety_label_store_proto as sls_pb,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum FallbackOutcome {
    Success,
    Partial,
    Timeout,
    Error,
}

fn record_fallback(metrics: &RequestMetrics, outcome: FallbackOutcome, found: u64, failed: u64) {
    metrics.count(&SAFETY_LABELS_METADATA_FALLBACK_CALLS, [outcome.into()], 1);
    if found > 0 {
        metrics.count(&SAFETY_LABELS_METADATA_FALLBACK_KEYS, ["found"], found);
    }
    if failed > 0 {
        metrics.count(&SAFETY_LABELS_METADATA_FALLBACK_KEYS, ["failed"], failed);
    }
}

struct FallbackTimeoutGuard<'a> {
    metrics: &'a RequestMetrics,
    keys: u64,
    armed: bool,
}

impl<'a> FallbackTimeoutGuard<'a> {
    fn new(metrics: &'a RequestMetrics, keys: usize) -> Self {
        Self {
            metrics,
            keys: u64::try_from(keys).unwrap_or(u64::MAX),
            armed: true,
        }
    }

    fn record(mut self, outcome: FallbackOutcome, found: u64, failed: u64) {
        self.armed = false;
        record_fallback(self.metrics, outcome, found, failed);
    }
}

impl Drop for FallbackTimeoutGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            record_fallback(self.metrics, FallbackOutcome::Timeout, 0, self.keys);
        }
    }
}

impl SourceFetch for source::SafetyLabels {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<SafetyLabelMap>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let query = input.safety_labels;
        let deadline = xai_x_rpc::current_deadline();
        let presence_results = backends
            .safety_labels
            .get_safety_label_presence(input.keys, query.label_types(), deadline, input.label)
            .await
            .map_err(|_| Expired)?;

        let mut hydrated =
            FxHashMap::with_capacity_and_hasher(presence_results.len(), Default::default());
        let mut needs_metadata = Vec::new();
        let mut any_found = false;
        for (id, mask) in presence_results {
            match mask {
                None => {
                    hydrated.insert(id, Hydrated::Failed);
                }
                Some(mask) if query.needs_metadata(mask) => {
                    needs_metadata.push(id);
                }
                Some(mask) => {
                    any_found = true;
                    hydrated.insert(id, Hydrated::Found(query.decode_presence(mask)));
                }
            }
        }

        if !needs_metadata.is_empty() {
            let guard = FallbackTimeoutGuard::new(input.metrics, needs_metadata.len());
            let fallback_label = (input.label.0, "tweet_safety_labels_metadata");
            match backends
                .safety_labels
                .get_safety_labels(&needs_metadata, deadline, fallback_label)
                .await
            {
                Ok(full_results) => {
                    let mut found = 0u64;
                    let mut failed = 0u64;
                    for (id, labels) in full_results {
                        let entry = match labels {
                            Some(proto) => {
                                found += 1;
                                Hydrated::Found(SafetyLabelMap::from_proto_label_types(&proto))
                            }
                            None => {
                                failed += 1;
                                Hydrated::Failed
                            }
                        };
                        hydrated.insert(id, entry);
                    }
                    let outcome = match (found, failed) {
                        (_, 0) => FallbackOutcome::Success,
                        (0, _) => FallbackOutcome::Error,
                        _ => FallbackOutcome::Partial,
                    };
                    guard.record(outcome, found, failed);
                }
                Err(_) => {
                    let failed = u64::try_from(needs_metadata.len()).unwrap_or(u64::MAX);
                    guard.record(FallbackOutcome::Timeout, 0, failed);
                    if !any_found {
                        return Err(Expired);
                    }
                    for id in needs_metadata {
                        hydrated.insert(id, Hydrated::Failed);
                    }
                }
            }
        }

        Ok(HydrationBatch::from_hydrated(hydrated))
    }

    #[cfg(test)]
    type World = HashMap<u64, Arc<sls_pb::SafetyLabelMap>>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        let query = input.safety_labels;
        let raw = call.keyed(input.keys, world);
        raw.map(|proto| {
            let mask = presence_mask(&proto, query.label_types());
            if query.needs_metadata(mask) {
                SafetyLabelMap::from_proto_label_types(&proto)
            } else {
                query.decode_presence(mask)
            }
        })
    }
}

#[cfg(test)]
pub(super) fn presence_mask(map: &sls_pb::SafetyLabelMap, label_types: &[i32]) -> u64 {
    let mut mask = 0u64;
    for (bit, &wire_id) in label_types.iter().enumerate() {
        if map.labels.contains_key(&wire_id)
            && let Ok(shift) = u32::try_from(bit)
        {
            mask |= 1u64 << shift;
        }
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::super::fake_backends::test_backends;
    use super::*;
    use crate::clients::hedge::{HedgeOutcome, HedgePolicy, RecordingHedgeMetrics};
    use crate::clients::sls_client::{SLS_HEDGE_DELAY, SlsSafetyLabelsClient};
    use crate::hydration::FetcherId;
    use crate::hydration::fallback_cache::FallbackCaches;
    use crate::hydration::plan::{HydrationPlan, SafetyLabelQuery};
    use crate::hydration::sources::{Fetches, ProdSources, Source};
    use crate::hydration::{HydrationRequest, Hydrator, Hydrators, RequestRows};
    use crate::metrics::families::HYDRATOR_REQUESTS;
    use crate::metrics::{Endpoint, Metrics, Recording, RequestLevel};
    use crate::models::{RequestFacts, RetweetMerge, SafetyLabelType, TweetId};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;
    use std::future::pending;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::time::{Instant, sleep, timeout};
    use tonic::{Request, Response, Status};
    use xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreService;
    use xai_x_rpc::CallContext;

    type PresenceCalls = Arc<Mutex<Vec<(Vec<u64>, Vec<i32>)>>>;

    struct RecordingSls {
        labels: HashMap<u64, sls_pb::SafetyLabelMap>,
        fail_presence_ids: Vec<u64>,
        fail_full_ids: Vec<u64>,
        expire_full: bool,
        stall_full: bool,
        presence_calls: PresenceCalls,
        full_calls: Arc<Mutex<Vec<Vec<u64>>>>,
    }

    #[tonic::async_trait]
    impl SafetyLabelStoreService for RecordingSls {
        async fn get_safety_labels(
            &self,
            request: Request<sls_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
            let tweet_ids = request.into_inner().tweet_ids;
            self.full_calls.lock().unwrap().push(tweet_ids.clone());
            if self.stall_full {
                pending::<()>().await;
            }
            if self.expire_full {
                return Err(Status::deadline_exceeded("fallback expired"));
            }
            let mut results = HashMap::new();
            let mut failed_ids = Vec::new();
            for id in tweet_ids {
                if self.fail_full_ids.contains(&id) {
                    failed_ids.push(id);
                } else {
                    results.insert(id, self.labels.get(&id).cloned().unwrap_or_default());
                }
            }
            Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
                results,
                failed_ids,
            }))
        }

        async fn get_safety_label_presence(
            &self,
            request: Request<sls_pb::GetSafetyLabelPresenceRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
            let req = request.into_inner();
            self.presence_calls
                .lock()
                .unwrap()
                .push((req.tweet_ids.clone(), req.label_types.clone()));
            let mut failed_ids = Vec::new();
            let presence_masks = req
                .tweet_ids
                .iter()
                .map(|id| {
                    if self.fail_presence_ids.contains(id) {
                        failed_ids.push(*id);
                        0
                    } else {
                        self.labels
                            .get(id)
                            .map_or(0, |map| presence_mask(map, &req.label_types))
                    }
                })
                .collect();
            Ok(Response::new(sls_pb::GetSafetyLabelPresenceResponse {
                presence_masks,
                failed_ids,
            }))
        }
    }

    fn test_metrics() -> (RequestMetrics, Arc<Recording>) {
        let (metrics, recording) = Metrics::recording();
        let req = metrics.request(
            Endpoint::EvaluateTweets,
            RequestLevel::Named(SafetyLevel::TimelineHomeHydration),
        );
        (req, recording)
    }

    type MetricSeries = Vec<(String, f64)>;

    fn take_fallback(recording: &Recording) -> (MetricSeries, MetricSeries) {
        let mut calls: Vec<(String, f64)> = recording
            .take(&SAFETY_LABELS_METADATA_FALLBACK_CALLS.family)
            .into_iter()
            .map(|s| (s.label("outcome").unwrap_or_default().to_owned(), s.value))
            .collect();
        calls.sort_by(|a, b| a.0.cmp(&b.0));
        let mut keys: Vec<(String, f64)> = recording
            .take(&SAFETY_LABELS_METADATA_FALLBACK_KEYS.family)
            .into_iter()
            .map(|s| (s.label("result").unwrap_or_default().to_owned(), s.value))
            .collect();
        keys.sort_by(|a, b| a.0.cmp(&b.0));
        (calls, keys)
    }

    fn make_input<'a>(
        keys: &'a [u64],
        safety_labels: &'a SafetyLabelQuery,
        metrics: &'a RequestMetrics,
    ) -> Input<'a> {
        Input {
            keys,
            viewer_id: None,
            fields: &[],
            queries: &[],
            community_posts: &[],
            safety_labels,
            label: ("safety_labels", "tweet_safety_labels"),
            metrics,
            fetcher: FetcherId::from(Source::SafetyLabels),
        }
    }

    fn prod_with(sls: RecordingSls) -> ProdSources {
        ProdSources::new(Backends {
            safety_labels: SlsSafetyLabelsClient::loopback(
                sls,
                HedgePolicy::unfunded(SLS_HEDGE_DELAY),
            ),
            ..test_backends()
        })
    }

    fn found(reply: &RawHydrationBatch<SafetyLabelMap>, id: u64) -> &SafetyLabelMap {
        match reply.hydrated(&id) {
            Some(Hydrated::Found(labels)) => labels,
            other => panic!("expected Found for {id}, got {other:?}"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn presence_first_skips_full_rpc_for_presence_only_and_fetches_metadata_only_for_triggered()
     {
        let presence_calls = Arc::new(Mutex::new(Vec::new()));
        let full_calls = Arc::new(Mutex::new(Vec::new()));
        let mut labels = HashMap::new();
        labels.insert(
            1,
            sls_pb::SafetyLabelMap {
                labels: HashMap::from([(SafetyLabelType::SPAM.0, sls_pb::SafetyLabel::default())]),
            },
        );
        labels.insert(
            2,
            sls_pb::SafetyLabelMap {
                labels: HashMap::from([
                    (
                        SafetyLabelType::LOW_QUALITY.0,
                        sls_pb::SafetyLabel {
                            source: Some("VotingMisinformation".to_owned()),
                            ..Default::default()
                        },
                    ),
                    (
                        SafetyLabelType::FOSNR_ABUSE_INSULTS.0,
                        sls_pb::SafetyLabel {
                            safety_label_source: Some(
                                sls_pb::safety_label::SafetyLabelSource::ToolAction(
                                    sls_pb::ToolAction {
                                        agent_tool: 1,
                                        actor_ldap: "agent".to_owned(),
                                    },
                                ),
                            ),
                            ..Default::default()
                        },
                    ),
                ]),
            },
        );
        let prod = prod_with(RecordingSls {
            labels,
            fail_presence_ids: Vec::new(),
            fail_full_ids: Vec::new(),
            expire_full: false,
            stall_full: false,
            presence_calls: Arc::clone(&presence_calls),
            full_calls: Arc::clone(&full_calls),
        });

        let (metrics, recording) = test_metrics();
        let presence_only = SafetyLabelQuery::compile([SafetyLabelType::SPAM], []);
        let reply = Fetches::<source::SafetyLabels>::fetch(
            &prod,
            &make_input(&[1, 3], &presence_only, &metrics),
        )
        .await
        .unwrap();
        assert!(found(&reply, 1).has_label(SafetyLabelType::SPAM));
        assert!(found(&reply, 3).is_empty());
        assert_eq!(take_fallback(&recording), (vec![], vec![]));
        assert_eq!(presence_calls.lock().unwrap().len(), 1);
        assert!(full_calls.lock().unwrap().is_empty());

        let with_metadata = SafetyLabelQuery::compile(
            [
                SafetyLabelType::SPAM,
                SafetyLabelType::LOW_QUALITY,
                SafetyLabelType::FOSNR_ABUSE_INSULTS,
            ],
            [
                SafetyLabelType::LOW_QUALITY,
                SafetyLabelType::FOSNR_ABUSE_INSULTS,
            ],
        );
        let reply = Fetches::<source::SafetyLabels>::fetch(
            &prod,
            &make_input(&[1, 2, 3], &with_metadata, &metrics),
        )
        .await
        .unwrap();
        assert!(found(&reply, 1).has_label(SafetyLabelType::SPAM));
        assert!(found(&reply, 3).is_empty());
        let rich = found(&reply, 2);
        assert_eq!(
            rich.source(SafetyLabelType::LOW_QUALITY),
            Some("VotingMisinformation")
        );
        assert!(rich.is_by_agent(SafetyLabelType::FOSNR_ABUSE_INSULTS));
        assert_eq!(
            take_fallback(&recording),
            (
                vec![("success".to_owned(), 1.0)],
                vec![("found".to_owned(), 1.0)],
            )
        );
        assert_eq!(*full_calls.lock().unwrap(), vec![vec![2]]);

        struct SlowBothPhases {
            presence_attempts: AtomicUsize,
            full_attempts: AtomicUsize,
        }

        #[tonic::async_trait]
        impl SafetyLabelStoreService for SlowBothPhases {
            async fn get_safety_labels(
                &self,
                _: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                let attempt = self.full_attempts.fetch_add(1, Ordering::SeqCst);
                let ms = if attempt == 0 { 80 } else { 2 };
                sleep(Duration::from_millis(ms)).await;
                Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
                    results: HashMap::from([(
                        2,
                        sls_pb::SafetyLabelMap {
                            labels: HashMap::from([(
                                SafetyLabelType::LOW_QUALITY.0,
                                sls_pb::SafetyLabel {
                                    source: Some("hedged".to_owned()),
                                    ..Default::default()
                                },
                            )]),
                        },
                    )]),
                    failed_ids: Vec::new(),
                }))
            }

            async fn get_safety_label_presence(
                &self,
                _: Request<sls_pb::GetSafetyLabelPresenceRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
                let attempt = self.presence_attempts.fetch_add(1, Ordering::SeqCst);
                let ms = if attempt == 0 { 80 } else { 2 };
                sleep(Duration::from_millis(ms)).await;
                Ok(Response::new(sls_pb::GetSafetyLabelPresenceResponse {
                    presence_masks: vec![0b1],
                    failed_ids: Vec::new(),
                }))
            }
        }

        let hedge_metrics = Arc::new(RecordingHedgeMetrics::default());
        let hedged_prod = ProdSources::new(Backends {
            safety_labels: SlsSafetyLabelsClient::loopback(
                SlowBothPhases {
                    presence_attempts: AtomicUsize::new(0),
                    full_attempts: AtomicUsize::new(0),
                },
                HedgePolicy::funded_with(SLS_HEDGE_DELAY, 2, Arc::clone(&hedge_metrics) as _),
            ),
            ..test_backends()
        });
        let single_metadata = SafetyLabelQuery::compile(
            [SafetyLabelType::LOW_QUALITY],
            [SafetyLabelType::LOW_QUALITY],
        );
        let reply = Fetches::<source::SafetyLabels>::fetch(
            &hedged_prod,
            &make_input(&[2], &single_metadata, &metrics),
        )
        .await
        .unwrap();
        assert_eq!(
            found(&reply, 2).source(SafetyLabelType::LOW_QUALITY),
            Some("hedged")
        );
        assert_eq!(
            hedge_metrics.take(),
            [
                (
                    ("safety_labels", "tweet_safety_labels"),
                    HedgeOutcome::Fired
                ),
                (("safety_labels", "tweet_safety_labels"), HedgeOutcome::Won),
                (
                    ("safety_labels", "tweet_safety_labels_metadata"),
                    HedgeOutcome::Fired,
                ),
                (
                    ("safety_labels", "tweet_safety_labels_metadata"),
                    HedgeOutcome::Won,
                ),
            ]
        );
    }

    #[tokio::test]
    async fn metadata_fallback_failures_mark_only_triggered_tweets_failed_or_expire_whole_call() {
        let query = SafetyLabelQuery::compile(
            [SafetyLabelType::SPAM, SafetyLabelType::LOW_QUALITY],
            [SafetyLabelType::LOW_QUALITY],
        );
        let single = |label: SafetyLabelType| sls_pb::SafetyLabelMap {
            labels: HashMap::from([(label.0, sls_pb::SafetyLabel::default())]),
        };
        let labels = HashMap::from([
            (1, single(SafetyLabelType::SPAM)),
            (2, single(SafetyLabelType::LOW_QUALITY)),
            (3, single(SafetyLabelType::LOW_QUALITY)),
        ]);

        let (metrics, recording) = test_metrics();
        let prod_fail = prod_with(RecordingSls {
            labels: labels.clone(),
            fail_presence_ids: Vec::new(),
            fail_full_ids: vec![2],
            expire_full: false,
            stall_full: false,
            presence_calls: Arc::new(Mutex::new(Vec::new())),
            full_calls: Arc::new(Mutex::new(Vec::new())),
        });
        let all_fail = Fetches::<source::SafetyLabels>::fetch(
            &prod_fail,
            &make_input(&[1, 2], &query, &metrics),
        )
        .await
        .unwrap();
        assert!(found(&all_fail, 1).has_label(SafetyLabelType::SPAM));
        assert!(matches!(all_fail.hydrated(&2), Some(Hydrated::Failed)));
        assert_eq!(
            take_fallback(&recording),
            (
                vec![("error".to_owned(), 1.0)],
                vec![("failed".to_owned(), 1.0)],
            )
        );

        let partial = Fetches::<source::SafetyLabels>::fetch(
            &prod_fail,
            &make_input(&[1, 2, 3], &query, &metrics),
        )
        .await
        .unwrap();
        assert!(found(&partial, 1).has_label(SafetyLabelType::SPAM));
        assert!(matches!(partial.hydrated(&2), Some(Hydrated::Failed)));
        assert!(found(&partial, 3).has_label(SafetyLabelType::LOW_QUALITY));
        assert_eq!(
            take_fallback(&recording),
            (
                vec![("partial".to_owned(), 1.0)],
                vec![("failed".to_owned(), 1.0), ("found".to_owned(), 1.0)],
            )
        );

        let prod_expire = prod_with(RecordingSls {
            labels: labels.clone(),
            fail_presence_ids: Vec::new(),
            fail_full_ids: Vec::new(),
            expire_full: true,
            stall_full: false,
            presence_calls: Arc::new(Mutex::new(Vec::new())),
            full_calls: Arc::new(Mutex::new(Vec::new())),
        });
        let mixed = Fetches::<source::SafetyLabels>::fetch(
            &prod_expire,
            &make_input(&[1, 2], &query, &metrics),
        )
        .await
        .unwrap();
        assert!(found(&mixed, 1).has_label(SafetyLabelType::SPAM));
        assert!(matches!(mixed.hydrated(&2), Some(Hydrated::Failed)));
        assert_eq!(
            take_fallback(&recording),
            (
                vec![("timeout".to_owned(), 1.0)],
                vec![("failed".to_owned(), 1.0)],
            )
        );

        let all_triggered = CallContext {
            deadline: Some(Instant::now() + Duration::from_secs(1)),
        }
        .scope(Fetches::<source::SafetyLabels>::fetch(
            &prod_expire,
            &make_input(&[2], &query, &metrics),
        ))
        .await;
        assert_eq!(all_triggered.err(), Some(Expired));
        assert_eq!(
            take_fallback(&recording),
            (
                vec![("timeout".to_owned(), 1.0)],
                vec![("failed".to_owned(), 1.0)],
            )
        );

        let prod_phase1_fail_phase2_expire = prod_with(RecordingSls {
            labels,
            fail_presence_ids: vec![1],
            fail_full_ids: Vec::new(),
            expire_full: true,
            stall_full: false,
            presence_calls: Arc::new(Mutex::new(Vec::new())),
            full_calls: Arc::new(Mutex::new(Vec::new())),
        });
        let no_key_succeeded = Fetches::<source::SafetyLabels>::fetch(
            &prod_phase1_fail_phase2_expire,
            &make_input(&[1, 2], &query, &metrics),
        )
        .await;
        assert_eq!(no_key_succeeded.err(), Some(Expired));
        assert_eq!(
            take_fallback(&recording),
            (
                vec![("timeout".to_owned(), 1.0)],
                vec![("failed".to_owned(), 1.0)],
            )
        );
    }

    #[tokio::test(start_paused = true)]
    async fn single_tweet_phase_two_timeout_records_fallback_and_hydrator_timeout_through_plan() {
        let query = SafetyLabelQuery::compile(
            [SafetyLabelType::LOW_QUALITY],
            [SafetyLabelType::LOW_QUALITY],
        );
        let labels = HashMap::from([(
            1,
            sls_pb::SafetyLabelMap {
                labels: HashMap::from([(
                    SafetyLabelType::LOW_QUALITY.0,
                    sls_pb::SafetyLabel::default(),
                )]),
            },
        )]);
        let plan = HydrationPlan::with_rows(
            SafetyLevel::TimelineHomeHydration,
            RequestRows::Posts,
            Hydrators::of(Hydrator::TweetSafetyLabels),
        )
        .with_safety_labels(query.clone(), SafetyLabelQuery::default());
        let (metrics, recording) = test_metrics();
        let caches = FallbackCaches::default();

        for (expire_full, stall_full) in [(true, false), (false, true)] {
            let prod = prod_with(RecordingSls {
                labels: labels.clone(),
                fail_presence_ids: Vec::new(),
                fail_full_ids: Vec::new(),
                expire_full,
                stall_full,
                presence_calls: Arc::new(Mutex::new(Vec::new())),
                full_calls: Arc::new(Mutex::new(Vec::new())),
            });
            let hydration = plan
                .hydrate(
                    &prod,
                    HydrationRequest::new(
                        RequestFacts::default(),
                        vec![raw(1, Some(10))],
                        RetweetMerge::Unmerged,
                        &caches,
                        &metrics,
                    ),
                )
                .await;

            assert!(
                hydration
                    .failed_nodes(TweetId(1))
                    .contains(Hydrator::TweetSafetyLabels),
                "expire_full={expire_full} stall_full={stall_full}"
            );
            assert_eq!(
                take_fallback(&recording),
                (
                    vec![("timeout".to_owned(), 1.0)],
                    vec![("failed".to_owned(), 1.0)],
                ),
                "expire_full={expire_full} stall_full={stall_full}"
            );
            assert!(
                recording.take(&HYDRATOR_REQUESTS.family).iter().any(|s| {
                    s.label("backend") == Some("safety_labels")
                        && s.label("call") == Some("tweet_safety_labels")
                        && s.label("outcome") == Some("timeout")
                }),
                "expire_full={expire_full} stall_full={stall_full}"
            );
        }

        for outer_deadline in [Some(Instant::now() + Duration::from_secs(10)), None] {
            let full_calls = Arc::new(Mutex::new(Vec::new()));
            let prod = prod_with(RecordingSls {
                labels: labels.clone(),
                fail_presence_ids: Vec::new(),
                fail_full_ids: Vec::new(),
                expire_full: false,
                stall_full: true,
                presence_calls: Arc::new(Mutex::new(Vec::new())),
                full_calls: Arc::clone(&full_calls),
            });
            let start = Instant::now();
            let timed = timeout(
                Duration::from_millis(50),
                CallContext {
                    deadline: outer_deadline,
                }
                .scope(Fetches::<source::SafetyLabels>::fetch(
                    &prod,
                    &make_input(&[1], &query, &metrics),
                )),
            )
            .await;
            assert!(timed.is_err(), "outer_deadline={outer_deadline:?}");
            assert_eq!(
                start.elapsed(),
                Duration::from_millis(50),
                "outer_deadline={outer_deadline:?}"
            );
            assert_eq!(
                *full_calls.lock().unwrap(),
                vec![vec![1]],
                "outer_deadline={outer_deadline:?}"
            );
            assert_eq!(
                take_fallback(&recording),
                (
                    vec![("timeout".to_owned(), 1.0)],
                    vec![("failed".to_owned(), 1.0)],
                ),
                "outer_deadline={outer_deadline:?}"
            );
        }
    }
}
