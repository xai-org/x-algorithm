use super::hedge::{HedgeLabel, HedgePolicy, is_retryable_status, status_expired};
use futures::future::join_all;
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::{Instant, timeout_at};
use tonic::codec::CompressionEncoding;
use tonic::{Request, Response, Status};
use tracing::warn;
use xai_safety_label_store_proto as sls_pb;
use xai_safety_label_store_proto::safety_label_store_service_client::SafetyLabelStoreServiceClient;
use xai_visibility_common::client_rpc::{ChannelParams, XdsChannelBuilder};
use xai_visibility_common::safety_label_wire::{
    DEFAULT_MAX_BATCH_SIZE, DEFAULT_PRESENCE_MAX_BATCH_SIZE, UniqueChunk, UniqueTweetIds,
    validate_presence_label_types,
};

#[cfg(not(test))]
use xai_x_rpc::balanced_channel::LoadBalancedChannel;
#[cfg(test)]
use {
    std::task::{Context, Poll},
    tonic::body::Body,
    tonic::codegen::{Service, StdError, http},
    tower::ServiceBuilder,
    tower::util::BoxCloneSyncService,
};

const SLS_DEFAULT_TIMEOUT: Duration = Duration::from_secs(1);
const SLS_CONNECT_TIMEOUT: Duration = Duration::from_millis(400);
const SLS_EAGER_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(5);
pub(crate) const SLS_HEDGE_DELAY: Duration = Duration::from_millis(10);

#[cfg(not(test))]
type SlsChannel = LoadBalancedChannel;
#[cfg(test)]
#[derive(Clone)]
struct SlsChannel(BoxCloneSyncService<http::Request<Body>, http::Response<Body>, StdError>);

#[cfg(test)]
impl Service<http::Request<Body>> for SlsChannel {
    type Response = http::Response<Body>;
    type Error = StdError;
    type Future = futures::future::BoxFuture<'static, Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.0.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<Body>) -> Self::Future {
        self.0.call(request)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlsDeadlineExpired;

enum ChunkOutcome<R> {
    Ok(R),
    Expired,
    Failed,
}

fn wrap_client(channel: SlsChannel) -> SafetyLabelStoreServiceClient<SlsChannel> {
    SafetyLabelStoreServiceClient::new(channel).accept_compressed(CompressionEncoding::Zstd)
}

fn record_chunk_results(
    chunk: UniqueChunk<'_>,
    outcome: ChunkOutcome<sls_pb::GetSafetyLabelsResponse>,
    results: &mut Vec<(u64, Option<Arc<sls_pb::SafetyLabelMap>>)>,
) {
    match outcome {
        ChunkOutcome::Ok(response) => {
            results.extend(
                chunk
                    .normalize_response(response.results, &response.failed_ids)
                    .map(|(id, map)| (id, map.map(Arc::new))),
            );
        }
        ChunkOutcome::Expired | ChunkOutcome::Failed => {
            results.extend(chunk.as_slice().iter().map(|&id| (id, None)));
        }
    }
}

fn record_presence_chunk_results(
    chunk: UniqueChunk<'_>,
    outcome: ChunkOutcome<(Vec<u64>, Vec<usize>)>,
    results: &mut Vec<(u64, Option<u64>)>,
) {
    match outcome {
        ChunkOutcome::Ok((masks, failed_positions)) => {
            let mut failed = failed_positions.into_iter().peekable();
            for (idx, (&id, mask)) in chunk.as_slice().iter().zip(masks).enumerate() {
                if failed.peek().copied() == Some(idx) {
                    failed.next();
                    results.push((id, None));
                } else {
                    results.push((id, Some(mask)));
                }
            }
        }
        ChunkOutcome::Expired | ChunkOutcome::Failed => {
            results.extend(chunk.as_slice().iter().map(|&id| (id, None)));
        }
    }
}

pub(crate) struct SlsSafetyLabelsClient {
    client: SafetyLabelStoreServiceClient<SlsChannel>,
    hedge: HedgePolicy,
}

impl SlsSafetyLabelsClient {
    pub(crate) async fn new(
        params: &ChannelParams,
        deterministic_aperture: bool,
        hedge: HedgePolicy,
    ) -> anyhow::Result<Self> {
        let channel = XdsChannelBuilder::new(params)
            .deterministic_aperture(deterministic_aperture)
            .connect_timeout(SLS_CONNECT_TIMEOUT)
            .request_timeout(SLS_DEFAULT_TIMEOUT)
            .eager_resolution(SLS_EAGER_RESOLUTION_TIMEOUT)
            .build()
            .await?;
        #[cfg(test)]
        let channel = SlsChannel(BoxCloneSyncService::new(channel));

        Ok(Self {
            client: wrap_client(channel),
            hedge,
        })
    }

    #[cfg(test)]
    pub(crate) fn loopback<S>(service: S, hedge: HedgePolicy) -> Self
    where
        S: xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreService,
    {
        use xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreServiceServer;

        let server =
            SafetyLabelStoreServiceServer::new(service).send_compressed(CompressionEncoding::Zstd);
        let channel = SlsChannel(BoxCloneSyncService::new(
            ServiceBuilder::new()
                .map_err(|never: std::convert::Infallible| -> StdError { match never {} })
                .service(server),
        ));
        Self {
            client: wrap_client(channel),
            hedge,
        }
    }

    async fn send_rpc<R, F, Fut>(
        &self,
        rpc_name: &'static str,
        batch_index: usize,
        effective_deadline: Instant,
        label: HedgeLabel,
        mut call: F,
    ) -> ChunkOutcome<R>
    where
        F: FnMut(SafetyLabelStoreServiceClient<SlsChannel>, Duration) -> Fut,
        Fut: Future<Output = Result<R, Status>>,
    {
        let result = self
            .hedge
            .run_unary(
                label,
                |status| is_retryable_status(status) && Instant::now() < effective_deadline,
                status_expired,
                || {
                    let client = self.client.clone();
                    let remaining = effective_deadline.saturating_duration_since(Instant::now());
                    let rpc = (!remaining.is_zero()).then(|| call(client, remaining));
                    async move {
                        let Some(rpc) = rpc else {
                            return Err(Status::deadline_exceeded("SLS deadline expired"));
                        };
                        match timeout_at(effective_deadline, rpc).await {
                            Ok(response) => response,
                            Err(_) => Err(Status::deadline_exceeded("SLS deadline expired")),
                        }
                    }
                },
            )
            .await;

        match result {
            Ok(response) => ChunkOutcome::Ok(response),
            Err(status) if status_expired(&status) => ChunkOutcome::Expired,
            Err(status) => {
                warn!(
                    batch = batch_index,
                    code = ?status.code(),
                    %status,
                    "SLS {rpc_name} batch failed"
                );
                ChunkOutcome::Failed
            }
        }
    }

    async fn run_batched<'a, R, V, SendFn, SendFut, RecordFn>(
        unique: &'a UniqueTweetIds<'_>,
        max_batch_size: NonZeroUsize,
        deadline: Option<Instant>,
        mut send: SendFn,
        mut record: RecordFn,
    ) -> Result<Vec<(u64, Option<V>)>, SlsDeadlineExpired>
    where
        SendFn: FnMut(usize, UniqueChunk<'a>, Instant) -> SendFut,
        SendFut: Future<Output = ChunkOutcome<R>>,
        RecordFn: FnMut(UniqueChunk<'a>, ChunkOutcome<R>, &mut Vec<(u64, Option<V>)>),
    {
        let now = Instant::now();
        let effective_deadline = match deadline {
            Some(deadline) if deadline <= now => return Err(SlsDeadlineExpired),
            Some(deadline) => deadline,
            None => now + SLS_DEFAULT_TIMEOUT,
        };

        let mut chunks = unique.chunks(max_batch_size);
        if chunks.len() == 1
            && let Some(chunk) = chunks.next()
        {
            return match send(0, chunk, effective_deadline).await {
                ChunkOutcome::Expired => Err(SlsDeadlineExpired),
                outcome @ (ChunkOutcome::Ok(_) | ChunkOutcome::Failed) => {
                    let mut results = Vec::with_capacity(unique.len());
                    record(chunk, outcome, &mut results);
                    Ok(results)
                }
            };
        }

        let outcomes = join_all(
            chunks
                .clone()
                .enumerate()
                .map(|(i, chunk)| send(i, chunk, effective_deadline)),
        )
        .await;

        if outcomes
            .iter()
            .all(|outcome| matches!(outcome, ChunkOutcome::Expired))
        {
            return Err(SlsDeadlineExpired);
        }
        let mut results = Vec::with_capacity(unique.len());
        for (chunk, outcome) in chunks.zip(outcomes) {
            record(chunk, outcome, &mut results);
        }
        Ok(results)
    }

    pub(crate) async fn get_safety_labels(
        &self,
        tweet_ids: &[u64],
        deadline: Option<Instant>,
        label: HedgeLabel,
    ) -> Result<Vec<(u64, Option<Arc<sls_pb::SafetyLabelMap>>)>, SlsDeadlineExpired> {
        let unique = UniqueTweetIds::from_slice(tweet_ids);
        if unique.is_empty() {
            return Ok(Vec::new());
        }
        Self::run_batched(
            &unique,
            DEFAULT_MAX_BATCH_SIZE,
            deadline,
            |i, chunk, effective_deadline| {
                self.send_rpc(
                    "GetSafetyLabels",
                    i,
                    effective_deadline,
                    label,
                    move |mut client, remaining| {
                        let mut request = Request::new(sls_pb::GetSafetyLabelsRequest {
                            tweet_ids: chunk.to_vec(),
                        });
                        request.set_timeout(remaining);
                        async move {
                            client
                                .get_safety_labels(request)
                                .await
                                .map(Response::into_inner)
                        }
                    },
                )
            },
            record_chunk_results,
        )
        .await
    }

    pub(crate) async fn get_safety_label_presence(
        &self,
        tweet_ids: &[u64],
        label_types: &[i32],
        deadline: Option<Instant>,
        label: HedgeLabel,
    ) -> Result<Vec<(u64, Option<u64>)>, SlsDeadlineExpired> {
        if let Err(reason) = validate_presence_label_types(label_types.len()) {
            warn!(reason, "SLS GetSafetyLabelPresence rejected locally");
            let unique = UniqueTweetIds::from_slice(tweet_ids);
            return Ok(unique.as_slice().iter().map(|&id| (id, None)).collect());
        }
        let unique = UniqueTweetIds::from_slice(tweet_ids);
        if unique.is_empty() {
            return Ok(Vec::new());
        }
        if label_types.is_empty() {
            return Ok(unique.as_slice().iter().map(|&id| (id, Some(0))).collect());
        }
        Self::run_batched(
            &unique,
            DEFAULT_PRESENCE_MAX_BATCH_SIZE,
            deadline,
            |i, chunk, effective_deadline| {
                self.send_rpc(
                    "GetSafetyLabelPresence",
                    i,
                    effective_deadline,
                    label,
                    move |mut client, remaining| {
                        let mut request = Request::new(sls_pb::GetSafetyLabelPresenceRequest {
                            tweet_ids: chunk.to_vec(),
                            label_types: label_types.to_vec(),
                        });
                        request.set_timeout(remaining);
                        async move {
                            let response = client
                                .get_safety_label_presence(request)
                                .await?
                                .into_inner();
                            chunk
                                .normalize_presence_response(
                                    response.presence_masks,
                                    response.failed_ids,
                                )
                                .map_err(|mismatch| Status::internal(mismatch.to_string()))
                        }
                    },
                )
            },
            record_presence_chunk_results,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::hedge::{HedgeOutcome, RecordingHedgeMetrics};
    use std::collections::{HashMap, HashSet};
    use std::future::pending;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::time::sleep;
    use xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreService;
    use xai_visibility_common::safety_label_wire::MAX_PRESENCE_LABEL_TYPES;

    const TEST_LABEL: HedgeLabel = ("safety_labels", "tweet_safety_labels");

    type ResponseFuture =
        futures::future::BoxFuture<'static, Result<sls_pb::GetSafetyLabelsResponse, Status>>;
    type LabelsHandler = Arc<dyn Fn(Vec<u64>) -> ResponseFuture + Send + Sync>;
    type Recorded = Arc<Mutex<Vec<(Vec<u64>, Option<Duration>)>>>;
    type PresenceFuture =
        futures::future::BoxFuture<'static, Result<sls_pb::GetSafetyLabelPresenceResponse, Status>>;
    type PresenceHandler = Arc<dyn Fn(Vec<u64>, Vec<i32>) -> PresenceFuture + Send + Sync>;
    type PresenceRecorded = Arc<Mutex<Vec<(Vec<u64>, Vec<i32>)>>>;

    struct TestSlsServer {
        recorded: Recorded,
        labels_handler: Option<LabelsHandler>,
        presence_recorded: PresenceRecorded,
        presence_handler: Option<PresenceHandler>,
    }

    #[tonic::async_trait]
    impl SafetyLabelStoreService for TestSlsServer {
        async fn get_safety_labels(
            &self,
            request: Request<sls_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
            let Some(handler) = &self.labels_handler else {
                return Err(Status::unimplemented("labels not configured"));
            };
            let grpc_timeout = xai_x_rpc::parse_grpc_timeout(request.metadata());
            let tweet_ids = request.into_inner().tweet_ids;
            self.recorded
                .lock()
                .unwrap()
                .push((tweet_ids.clone(), grpc_timeout));
            handler(tweet_ids).await.map(Response::new)
        }

        async fn get_safety_label_presence(
            &self,
            request: Request<sls_pb::GetSafetyLabelPresenceRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
            let Some(handler) = &self.presence_handler else {
                return Err(Status::unimplemented("presence not configured"));
            };
            let req = request.into_inner();
            self.presence_recorded
                .lock()
                .unwrap()
                .push((req.tweet_ids.clone(), req.label_types.clone()));
            handler(req.tweet_ids, req.label_types)
                .await
                .map(Response::new)
        }
    }

    fn serve(
        hedge: HedgePolicy,
        handler: impl Fn(Vec<u64>) -> ResponseFuture + Send + Sync + 'static,
    ) -> (SlsSafetyLabelsClient, Recorded) {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let client = SlsSafetyLabelsClient::loopback(
            TestSlsServer {
                recorded: Arc::clone(&recorded),
                labels_handler: Some(Arc::new(handler)),
                presence_recorded: Arc::new(Mutex::new(Vec::new())),
                presence_handler: None,
            },
            hedge,
        );
        (client, recorded)
    }

    fn serve_presence(
        hedge: HedgePolicy,
        handler: impl Fn(Vec<u64>, Vec<i32>) -> PresenceFuture + Send + Sync + 'static,
    ) -> (SlsSafetyLabelsClient, PresenceRecorded) {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let client = SlsSafetyLabelsClient::loopback(
            TestSlsServer {
                recorded: Arc::new(Mutex::new(Vec::new())),
                labels_handler: None,
                presence_recorded: Arc::clone(&recorded),
                presence_handler: Some(Arc::new(handler)),
            },
            hedge,
        );
        (client, recorded)
    }

    fn scored(id: u64, score: f64) -> sls_pb::GetSafetyLabelsResponse {
        let label = sls_pb::SafetyLabel {
            score: Some(score),
            ..Default::default()
        };
        sls_pb::GetSafetyLabelsResponse {
            results: HashMap::from([(
                id,
                sls_pb::SafetyLabelMap {
                    labels: HashMap::from([(4, label)]),
                },
            )]),
            failed_ids: Vec::new(),
        }
    }

    fn by_id(
        results: Vec<(u64, Option<Arc<sls_pb::SafetyLabelMap>>)>,
    ) -> HashMap<u64, Option<Arc<sls_pb::SafetyLabelMap>>> {
        let len = results.len();
        let map: HashMap<_, _> = results.into_iter().collect();
        assert_eq!(map.len(), len, "results must not contain duplicate ids");
        map
    }

    #[tokio::test(start_paused = true)]
    async fn get_safety_labels_dedups_chunks_and_maps_results() {
        let (client, recorded) = serve(HedgePolicy::unfunded(SLS_HEDGE_DELAY), |tweet_ids| {
            Box::pin(async move {
                let mut results = HashMap::new();
                let mut failed_ids = Vec::new();
                for id in tweet_ids {
                    match id {
                        7 | 63 | 107 => {
                            failed_ids.push(id);
                            if id == 7 {
                                results.insert(id, sls_pb::SafetyLabelMap::default());
                            }
                        }
                        8 | 64 | 108 => {}
                        1 | 101 => {
                            results.extend(scored(id, 0.9).results);
                        }
                        _ => {
                            results.insert(id, sls_pb::SafetyLabelMap::default());
                        }
                    }
                }
                Ok(sls_pb::GetSafetyLabelsResponse {
                    results,
                    failed_ids,
                })
            })
        });

        assert!(
            client
                .get_safety_labels(&[], None, TEST_LABEL)
                .await
                .unwrap()
                .is_empty()
        );
        let expired = Instant::now()
            .checked_sub(Duration::from_millis(1))
            .unwrap_or_else(Instant::now);
        assert_eq!(
            client
                .get_safety_labels(&[1, 2], Some(expired), TEST_LABEL)
                .await
                .err(),
            Some(SlsDeadlineExpired)
        );
        assert!(recorded.lock().unwrap().is_empty());

        let mut ids: Vec<u64> = (1..=120).collect();
        ids.extend([1, 50, 120]);
        let results = by_id(
            client
                .get_safety_labels(&ids, None, TEST_LABEL)
                .await
                .unwrap(),
        );

        let calls = recorded.lock().unwrap();
        let mut sizes: Vec<usize> = calls.iter().map(|(ids, _)| ids.len()).collect();
        sizes.sort_unstable();
        assert_eq!(sizes, vec![20, 50, 50]);
        let sent: HashSet<u64> = calls
            .iter()
            .flat_map(|(ids, _)| ids.iter().copied())
            .collect();
        assert_eq!(sent, (1..=120).collect::<HashSet<u64>>());

        for id in [7, 63, 107, 8, 64, 108] {
            assert_eq!(results.get(&id), Some(&None), "id {id} should fail");
        }
        for id in [1, 101] {
            assert_eq!(results[&id].as_ref().unwrap().labels[&4].score, Some(0.9));
        }
        assert_eq!(
            results[&2].as_deref(),
            Some(&sls_pb::SafetyLabelMap::default())
        );
    }

    #[tokio::test(start_paused = true)]
    async fn get_safety_labels_classifies_errors_and_deadlines() {
        let (client, recorded) = serve(HedgePolicy::unfunded(SLS_HEDGE_DELAY), |tweet_ids| {
            Box::pin(async move {
                if tweet_ids.contains(&1) {
                    Err(Status::deadline_exceeded("chunk 1 timed out"))
                } else {
                    Err(Status::unavailable("chunk 2 unavailable"))
                }
            })
        });
        let ids: Vec<u64> = (1..=60).collect();
        let results = by_id(
            client
                .get_safety_labels(&ids, None, TEST_LABEL)
                .await
                .unwrap(),
        );
        assert_eq!(recorded.lock().unwrap().len(), 2);
        assert_eq!(results[&1], None);

        let (client, recorded) = serve(HedgePolicy::unfunded(SLS_HEDGE_DELAY), |_| {
            Box::pin(pending())
        });
        let start = Instant::now();
        let err = client
            .get_safety_labels(&[1, 2], Some(start + Duration::from_millis(60)), TEST_LABEL)
            .await
            .unwrap_err();
        assert_eq!(err, SlsDeadlineExpired);
        assert_eq!(start.elapsed(), Duration::from_millis(60));
        let calls = recorded.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, Some(Duration::from_millis(60)));
    }

    #[tokio::test(start_paused = true)]
    async fn hedging_races_slow_primaries_retries_transient_errors_and_records_metrics() {
        let recording = Arc::new(RecordingHedgeMetrics::default());
        let attempts = AtomicUsize::new(0);
        let (client, recorded) = serve(
            HedgePolicy::funded_with(SLS_HEDGE_DELAY, 1, Arc::clone(&recording) as _),
            move |_| {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    if attempt == 1 {
                        sleep(Duration::from_millis(2)).await;
                        Ok(scored(1, 0.9))
                    } else {
                        sleep(Duration::from_millis(80)).await;
                        Ok(scored(1, 0.1))
                    }
                })
            },
        );

        let start = Instant::now();
        let results = by_id(
            client
                .get_safety_labels(
                    &[1, 1],
                    Some(start + Duration::from_millis(100)),
                    TEST_LABEL,
                )
                .await
                .unwrap(),
        );
        assert_eq!(start.elapsed(), SLS_HEDGE_DELAY + Duration::from_millis(2));
        assert_eq!(results[&1].as_ref().unwrap().labels[&4].score, Some(0.9));
        {
            let calls = recorded.lock().unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0], (vec![1], Some(Duration::from_millis(100))));
            assert_eq!(
                calls[1],
                (vec![1], Some(Duration::from_millis(100) - SLS_HEDGE_DELAY))
            );
        }

        let second_start = Instant::now();
        client
            .get_safety_labels(
                &[1],
                Some(second_start + Duration::from_millis(100)),
                TEST_LABEL,
            )
            .await
            .unwrap();
        assert_eq!(second_start.elapsed(), Duration::from_millis(80));
        assert_eq!(recorded.lock().unwrap().len(), 3);
        assert_eq!(
            recording.take(),
            [
                (TEST_LABEL, HedgeOutcome::Fired),
                (TEST_LABEL, HedgeOutcome::Won),
                (TEST_LABEL, HedgeOutcome::Exhausted),
            ]
        );

        let attempts = AtomicUsize::new(0);
        let (client, recorded) = serve(HedgePolicy::funded(SLS_HEDGE_DELAY, 1), move |_| {
            let attempt = attempts.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(2)).await;
                    Err(Status::unavailable("pod restarting"))
                } else {
                    sleep(Duration::from_millis(1)).await;
                    Ok(scored(1, 0.8))
                }
            })
        });
        let start = Instant::now();
        let results = by_id(
            client
                .get_safety_labels(&[1], Some(start + Duration::from_millis(100)), TEST_LABEL)
                .await
                .unwrap(),
        );
        assert_eq!(start.elapsed(), Duration::from_millis(3));
        assert_eq!(results[&1].as_ref().unwrap().labels[&4].score, Some(0.8));
        assert_eq!(recorded.lock().unwrap().len(), 2);

        for (status, expect_expired) in [
            (Status::cancelled("caller cancelled"), false),
            (Status::invalid_argument("bad request"), false),
            (Status::deadline_exceeded("admission shed"), true),
        ] {
            let (client, recorded) = serve(HedgePolicy::funded(SLS_HEDGE_DELAY, 1), move |_| {
                let status = status.clone();
                Box::pin(async move {
                    sleep(Duration::from_millis(2)).await;
                    Err(status)
                })
            });
            let result = client
                .get_safety_labels(
                    &[1],
                    Some(Instant::now() + Duration::from_millis(100)),
                    TEST_LABEL,
                )
                .await;
            assert_eq!(result.is_err(), expect_expired);
            assert_eq!(recorded.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn sends_uncompressed_request_and_accepts_zstd_response() {
        struct InspectHeaders {
            request_encoding: Arc<Mutex<Option<String>>>,
            accept_encoding: Arc<Mutex<Option<String>>>,
        }

        #[tonic::async_trait]
        impl SafetyLabelStoreService for InspectHeaders {
            async fn get_safety_labels(
                &self,
                request: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                *self.request_encoding.lock().unwrap() = request
                    .metadata()
                    .get("grpc-encoding")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                *self.accept_encoding.lock().unwrap() = request
                    .metadata()
                    .get("grpc-accept-encoding")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                Ok(Response::new(scored(1, 0.9)))
            }

            async fn get_safety_label_presence(
                &self,
                _: Request<sls_pb::GetSafetyLabelPresenceRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
                Err(Status::unimplemented(
                    "presence not configured in InspectHeaders",
                ))
            }
        }

        let request_encoding = Arc::new(Mutex::new(None));
        let accept_encoding = Arc::new(Mutex::new(None));
        let client = SlsSafetyLabelsClient::loopback(
            InspectHeaders {
                request_encoding: Arc::clone(&request_encoding),
                accept_encoding: Arc::clone(&accept_encoding),
            },
            HedgePolicy::unfunded(SLS_HEDGE_DELAY),
        );

        let results = by_id(
            client
                .get_safety_labels(&[1], None, TEST_LABEL)
                .await
                .unwrap(),
        );

        assert_eq!(*request_encoding.lock().unwrap(), None);
        let accept = accept_encoding.lock().unwrap();
        assert!(
            accept
                .as_deref()
                .is_some_and(|v| v.split(',').any(|enc| enc.trim() == "zstd")),
            "expected zstd in grpc-accept-encoding, got {accept:?}"
        );
        assert_eq!(results[&1].as_ref().unwrap().labels[&4].score, Some(0.9));
    }

    #[tokio::test(start_paused = true)]
    async fn get_safety_label_presence_dedups_chunks_normalizes_and_hedges() {
        let (client, recorded) =
            serve_presence(HedgePolicy::unfunded(SLS_HEDGE_DELAY), |tweet_ids, _| {
                Box::pin(async move {
                    let mut failed_ids = Vec::new();
                    let presence_masks = tweet_ids
                        .iter()
                        .map(|&id| {
                            if id == 7 || id == 255 {
                                failed_ids.push(id);
                                0b11
                            } else if id % 2 == 0 {
                                0b10
                            } else {
                                0b01
                            }
                        })
                        .collect();
                    Ok(sls_pb::GetSafetyLabelPresenceResponse {
                        presence_masks,
                        failed_ids,
                    })
                })
            });

        let mut ids: Vec<u64> = (1..=270).collect();
        ids.extend([1, 125, 270]);
        let results: HashMap<u64, Option<u64>> = client
            .get_safety_label_presence(&ids, &[3, 19], None, TEST_LABEL)
            .await
            .unwrap()
            .into_iter()
            .collect();
        assert_eq!(results.len(), 270);
        assert_eq!(results[&1], Some(0b01));
        assert_eq!(results[&2], Some(0b10));
        assert_eq!(results[&7], None);
        assert_eq!(results[&255], None);
        {
            let calls = recorded.lock().unwrap();
            let mut sizes: Vec<usize> = calls.iter().map(|(ids, _)| ids.len()).collect();
            sizes.sort_unstable();
            assert_eq!(sizes, vec![20, 250]);
            assert!(calls.iter().all(|(_, lt)| lt == &[3, 19]));
        }

        let (mismatch_client, _) =
            serve_presence(HedgePolicy::unfunded(SLS_HEDGE_DELAY), |_, _| {
                Box::pin(async {
                    Ok(sls_pb::GetSafetyLabelPresenceResponse {
                        presence_masks: vec![0b01],
                        failed_ids: Vec::new(),
                    })
                })
            });
        let mismatch = mismatch_client
            .get_safety_label_presence(&[1, 2], &[3], None, TEST_LABEL)
            .await
            .unwrap();
        assert_eq!(mismatch, vec![(1, None), (2, None)]);

        let attempts = AtomicUsize::new(0);
        let (hedge_client, _) =
            serve_presence(HedgePolicy::funded(SLS_HEDGE_DELAY, 1), move |_, _| {
                let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    if attempt == 0 {
                        sleep(Duration::from_millis(80)).await;
                        Ok(sls_pb::GetSafetyLabelPresenceResponse {
                            presence_masks: vec![0b01],
                            failed_ids: Vec::new(),
                        })
                    } else {
                        sleep(Duration::from_millis(2)).await;
                        Ok(sls_pb::GetSafetyLabelPresenceResponse {
                            presence_masks: vec![0b10],
                            failed_ids: Vec::new(),
                        })
                    }
                })
            });
        let start = Instant::now();
        let hedged = hedge_client
            .get_safety_label_presence(
                &[1],
                &[3, 19],
                Some(start + Duration::from_millis(100)),
                TEST_LABEL,
            )
            .await
            .unwrap();
        assert_eq!(start.elapsed(), SLS_HEDGE_DELAY + Duration::from_millis(2));
        assert_eq!(hedged, vec![(1, Some(0b10))]);

        let recording = Arc::new(RecordingHedgeMetrics::default());
        let retry_attempts = AtomicUsize::new(0);
        let (retry_client, retry_recorded) = serve_presence(
            HedgePolicy::funded_with(SLS_HEDGE_DELAY, 1, Arc::clone(&recording) as _),
            move |_, _| {
                let attempt = retry_attempts.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    if attempt == 0 {
                        sleep(Duration::from_millis(2)).await;
                        Ok(sls_pb::GetSafetyLabelPresenceResponse {
                            presence_masks: vec![0b01],
                            failed_ids: Vec::new(),
                        })
                    } else {
                        sleep(Duration::from_millis(1)).await;
                        Ok(sls_pb::GetSafetyLabelPresenceResponse {
                            presence_masks: vec![0b01, 0b10],
                            failed_ids: Vec::new(),
                        })
                    }
                })
            },
        );
        let start = Instant::now();
        let rescued = retry_client
            .get_safety_label_presence(
                &[1, 2],
                &[3, 19],
                Some(start + Duration::from_millis(100)),
                TEST_LABEL,
            )
            .await
            .unwrap();
        assert_eq!(start.elapsed(), Duration::from_millis(3));
        assert_eq!(rescued, vec![(1, Some(0b01)), (2, Some(0b10))]);
        assert_eq!(retry_recorded.lock().unwrap().len(), 2);
        assert_eq!(
            recording.take(),
            [
                (TEST_LABEL, HedgeOutcome::Fired),
                (TEST_LABEL, HedgeOutcome::Won),
            ]
        );

        let calls = Arc::new(AtomicUsize::new(0));
        let (unfunded_client, _) = serve_presence(HedgePolicy::unfunded(SLS_HEDGE_DELAY), {
            let calls = Arc::clone(&calls);
            move |tweet_ids, _| {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    if n < 25 {
                        Ok(sls_pb::GetSafetyLabelPresenceResponse {
                            presence_masks: vec![0b01],
                            failed_ids: Vec::new(),
                        })
                    } else {
                        sleep(Duration::from_millis(80)).await;
                        Ok(sls_pb::GetSafetyLabelPresenceResponse {
                            presence_masks: vec![0b01; tweet_ids.len()],
                            failed_ids: Vec::new(),
                        })
                    }
                })
            }
        });
        for _ in 0..25 {
            let res = unfunded_client
                .get_safety_label_presence(&[1, 2], &[3], None, TEST_LABEL)
                .await
                .unwrap();
            assert_eq!(res, vec![(1, None), (2, None)]);
        }
        let slow_start = Instant::now();
        let slow = unfunded_client
            .get_safety_label_presence(
                &[1, 2],
                &[3],
                Some(slow_start + Duration::from_millis(100)),
                TEST_LABEL,
            )
            .await
            .unwrap();
        assert_eq!(slow_start.elapsed(), Duration::from_millis(80));
        assert_eq!(slow, vec![(1, Some(0b01)), (2, Some(0b01))]);
        assert_eq!(calls.load(Ordering::SeqCst), 26);

        let (limit_client, limit_recorded) =
            serve_presence(HedgePolicy::unfunded(SLS_HEDGE_DELAY), |_, _| {
                Box::pin(async { unreachable!("oversized label_types must not send an RPC") })
            });
        let too_many: Vec<i32> = (0..=MAX_PRESENCE_LABEL_TYPES as i32).collect();
        assert!(
            limit_client
                .get_safety_label_presence(&[], &too_many, None, TEST_LABEL)
                .await
                .unwrap()
                .is_empty()
        );
        let rejected = limit_client
            .get_safety_label_presence(&[1, 2, 1], &too_many, None, TEST_LABEL)
            .await
            .unwrap();
        assert_eq!(rejected, vec![(1, None), (2, None)]);
        assert!(limit_recorded.lock().unwrap().is_empty());
    }
}
