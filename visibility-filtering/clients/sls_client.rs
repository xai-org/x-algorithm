use super::hedge::{HedgeLabel, HedgePolicy, is_retryable_status, status_expired};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;
use tonic::codec::CompressionEncoding;
use tracing::warn;
use xai_safety_label_store_proto as sls_pb;
use xai_safety_label_store_proto::safety_label_store_service_client::SafetyLabelStoreServiceClient;
use xai_visibility_common::client_rpc::{ChannelParams, XdsChannelBuilder};
use xai_visibility_common::safety_label_wire::{
    DEFAULT_MAX_BATCH_SIZE, UniqueChunk, UniqueTweetIds,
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

enum ChunkOutcome {
    Ok(sls_pb::GetSafetyLabelsResponse),
    Expired,
    Failed,
}

fn wrap_client(channel: SlsChannel) -> SafetyLabelStoreServiceClient<SlsChannel> {
    SafetyLabelStoreServiceClient::new(channel).accept_compressed(CompressionEncoding::Zstd)
}

fn record_chunk_results(
    chunk: UniqueChunk<'_>,
    outcome: ChunkOutcome,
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

    async fn send_chunk(
        &self,
        batch_index: usize,
        chunk: UniqueChunk<'_>,
        effective_deadline: Instant,
        label: HedgeLabel,
    ) -> ChunkOutcome {
        let result = self
            .hedge
            .run_unary(
                label,
                |status| is_retryable_status(status) && Instant::now() < effective_deadline,
                status_expired,
                || {
                    let mut client = self.client.clone();
                    let tweet_ids = chunk.to_vec();
                    async move {
                        let remaining =
                            effective_deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            return Err(tonic::Status::deadline_exceeded("SLS deadline expired"));
                        }
                        let mut request =
                            tonic::Request::new(sls_pb::GetSafetyLabelsRequest { tweet_ids });
                        request.set_timeout(remaining);
                        match tokio::time::timeout_at(
                            effective_deadline,
                            client.get_safety_labels(request),
                        )
                        .await
                        {
                            Ok(response) => response.map(tonic::Response::into_inner),
                            Err(_) => Err(tonic::Status::deadline_exceeded("SLS deadline expired")),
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
                    "SLS GetSafetyLabels batch failed"
                );
                ChunkOutcome::Failed
            }
        }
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
        let now = Instant::now();
        let effective_deadline = match deadline {
            Some(deadline) if deadline <= now => return Err(SlsDeadlineExpired),
            Some(deadline) => deadline,
            None => now + SLS_DEFAULT_TIMEOUT,
        };

        let mut chunks = unique.chunks(DEFAULT_MAX_BATCH_SIZE);
        if chunks.len() == 1
            && let Some(chunk) = chunks.next()
        {
            return match self.send_chunk(0, chunk, effective_deadline, label).await {
                ChunkOutcome::Expired => Err(SlsDeadlineExpired),
                outcome @ (ChunkOutcome::Ok(_) | ChunkOutcome::Failed) => {
                    let mut results = Vec::with_capacity(unique.len());
                    record_chunk_results(chunk, outcome, &mut results);
                    Ok(results)
                }
            };
        }

        let outcomes = futures::future::join_all(
            chunks
                .clone()
                .enumerate()
                .map(|(i, chunk)| self.send_chunk(i, chunk, effective_deadline, label)),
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
            record_chunk_results(chunk, outcome, &mut results);
        }
        Ok(results)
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
    use tonic::{Request, Response, Status};
    use xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreService;

    const TEST_LABEL: HedgeLabel = ("safety_labels", "tweet_safety_labels");

    type ResponseFuture =
        futures::future::BoxFuture<'static, Result<sls_pb::GetSafetyLabelsResponse, Status>>;
    type Recorded = Arc<Mutex<Vec<(Vec<u64>, Option<Duration>)>>>;

    struct TestSlsServer {
        recorded: Recorded,
        handler: Arc<dyn Fn(Vec<u64>) -> ResponseFuture + Send + Sync>,
    }

    #[tonic::async_trait]
    impl SafetyLabelStoreService for TestSlsServer {
        async fn get_safety_labels(
            &self,
            request: Request<sls_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
            let grpc_timeout = xai_x_rpc::parse_grpc_timeout(request.metadata());
            let tweet_ids = request.into_inner().tweet_ids;
            self.recorded
                .lock()
                .unwrap()
                .push((tweet_ids.clone(), grpc_timeout));
            (self.handler)(tweet_ids).await.map(Response::new)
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
                handler: Arc::new(handler),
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
}
