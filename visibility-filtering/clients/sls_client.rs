use super::hedge::{status_expired, HedgeBudget};
use crate::metrics::Metrics;
use anyhow::Context as _;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;
use tonic::codec::CompressionEncoding;
use tonic::Code;
use tracing::{info, warn};
use xai_safety_label_source::dedup_tweet_ids;
use xai_visibility_filtering_proto as vf_pb;
use xai_visibility_filtering_proto::safety_label_store_service_client::SafetyLabelStoreServiceClient;
use xai_x_rpc::balanced_channel::LbPolicy;
use xai_x_rpc::grpc_client::{ChannelBuilder, TlsMode};
use xai_x_rpc::timed_buffer::DEFAULT_BUFFER_MAX_WAIT;
use xai_x_rpc::total_timeout::DEFAULT_TOTAL_TIMEOUT;
use xai_xds_client::StartFrom;

#[cfg(not(test))]
use xai_x_rpc::balanced_channel::LoadBalancedChannel;
#[cfg(test)]
use {
    std::task::{Context, Poll},
    tonic::body::Body,
    tonic::codegen::{http, Service, StdError},
    tower::util::BoxCloneSyncService,
    tower::ServiceBuilder,
};

const SLS_CHANNEL_NAME: &str = "safety-label-store-xds";
const SLS_READINESS_PROBE_PORT: u16 = 9090;
const SLS_READINESS_PROBE_PATH: &str = "/readyz";
const SLS_DEFAULT_TIMEOUT: Duration = Duration::from_secs(1);
const SLS_CONNECT_TIMEOUT: Duration = Duration::from_millis(400);
const SLS_EAGER_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(5);
const SLS_APERTURE_SIZE: usize = 16;
const SLS_MAX_BATCH_SIZE: usize = 50;
const SLS_HEDGE_DELAY: Duration = Duration::from_millis(10);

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
    Ok(vf_pb::GetSafetyLabelsResponse),
    Expired,
    Failed,
}

fn is_retryable_status(status: &tonic::Status) -> bool {
    matches!(
        status.code(),
        Code::Unavailable | Code::Internal | Code::Unknown | Code::Aborted
    )
}

fn wrap_client(channel: SlsChannel) -> SafetyLabelStoreServiceClient<SlsChannel> {
    SafetyLabelStoreServiceClient::new(channel)
        .send_compressed(CompressionEncoding::Zstd)
        .accept_compressed(CompressionEncoding::Zstd)
}

fn record_chunk_results(
    ids: &[u64],
    outcome: ChunkOutcome,
    results: &mut Vec<(u64, Option<Arc<vf_pb::SafetyLabelMap>>)>,
) {
    match outcome {
        ChunkOutcome::Ok(mut response) => {
            for id in &response.failed_ids {
                response.results.remove(id);
            }
            for &id in ids {
                results.push((id, response.results.remove(&id).map(Arc::new)));
            }
        }
        ChunkOutcome::Expired | ChunkOutcome::Failed => {
            results.extend(ids.iter().map(|&id| (id, None)));
        }
    }
}

pub(crate) struct SlsSafetyLabelsClient {
    client: SafetyLabelStoreServiceClient<SlsChannel>,
    hedge_budget: HedgeBudget,
}

impl SlsSafetyLabelsClient {
    pub(crate) async fn new(
        xds_listener: &str,
        tls_domain: &str,
        deterministic_aperture: bool,
    ) -> anyhow::Result<Self> {
        let mut builder = ChannelBuilder::new(SLS_CHANNEL_NAME)
            .tls(
                TlsMode::mtls_from_env()
                    .context("S2S cert env vars required for mTLS")?
                    .with_domain_override(tls_domain.to_owned()),
            )
            .request_timeout(SLS_DEFAULT_TIMEOUT)
            .connect_timeout(SLS_CONNECT_TIMEOUT)
            .xds(StartFrom::Lds(xds_listener.to_owned()))
            .await
            .with_context(|| format!("failed to initialize xDS for {xds_listener}"))?
            .eager_resolution(SLS_EAGER_RESOLUTION_TIMEOUT)
            .readiness_probe(SLS_READINESS_PROBE_PORT, SLS_READINESS_PROBE_PATH)
            .aperture(SLS_APERTURE_SIZE)
            .buffer_max_wait(DEFAULT_BUFFER_MAX_WAIT)
            .total_timeout(DEFAULT_TOTAL_TIMEOUT);
        if deterministic_aperture {
            builder = builder.deterministic();
        }
        let channel = builder
            .build_load_balanced(LbPolicy::penalized_peak_ewma())
            .await
            .with_context(|| {
                format!("failed to build xDS LoadBalancedChannel for {xds_listener}")
            })?;
        #[cfg(test)]
        let channel = SlsChannel(BoxCloneSyncService::new(channel));

        info!(
            channel = SLS_CHANNEL_NAME,
            xds_listener,
            tls_domain,
            aperture_size = SLS_APERTURE_SIZE,
            deterministic_aperture,
            "SLS xDS client ready"
        );
        Ok(Self {
            client: wrap_client(channel),
            hedge_budget: HedgeBudget::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn loopback<S>(service: S) -> Self
    where
        S: xai_visibility_filtering_proto::safety_label_store_service_server::SafetyLabelStoreService,
{
        use xai_visibility_filtering_proto::safety_label_store_service_server::SafetyLabelStoreServiceServer;

        let server = SafetyLabelStoreServiceServer::new(service)
            .accept_compressed(CompressionEncoding::Zstd)
            .send_compressed(CompressionEncoding::Zstd);
        let channel = SlsChannel(BoxCloneSyncService::new(
            ServiceBuilder::new()
                .map_err(|never: std::convert::Infallible| -> StdError { match never {} })
                .service(server),
        ));
        Self {
            client: wrap_client(channel),
            hedge_budget: HedgeBudget::new(),
        }
    }

    async fn send_chunk(
        &self,
        batch_index: usize,
        ids: &[u64],
        effective_deadline: Instant,
        metrics: &Metrics,
        label: (&'static str, &'static str),
    ) -> ChunkOutcome {
        let result = self
            .hedge_budget
            .run_unary(
                SLS_HEDGE_DELAY,
                metrics,
                label,
                |status| is_retryable_status(status) && Instant::now() < effective_deadline,
                status_expired,
                || {
                    let mut client = self.client.clone();
                    let tweet_ids = ids.to_vec();
                    async move {
                        let remaining =
                            effective_deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            return Err(tonic::Status::deadline_exceeded("SLS deadline expired"));
                        }
                        let mut request =
                            tonic::Request::new(vf_pb::GetSafetyLabelsRequest { tweet_ids });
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
        metrics: &Metrics,
        label: (&'static str, &'static str),
    ) -> Result<Vec<(u64, Option<Arc<vf_pb::SafetyLabelMap>>)>, SlsDeadlineExpired> {
        if tweet_ids.is_empty() {
            return Ok(Vec::new());
        }
        let now = Instant::now();
        let effective_deadline = match deadline {
            Some(deadline) if deadline <= now => return Err(SlsDeadlineExpired),
            Some(deadline) => deadline,
            None => now + SLS_DEFAULT_TIMEOUT,
        };

        let mut unique = tweet_ids.to_vec();
        dedup_tweet_ids(&mut unique);

        if unique.len() <= SLS_MAX_BATCH_SIZE {
            return match self
                .send_chunk(0, &unique, effective_deadline, metrics, label)
                .await
            {
                ChunkOutcome::Expired => Err(SlsDeadlineExpired),
                outcome @ (ChunkOutcome::Ok(_) | ChunkOutcome::Failed) => {
                    let mut results = Vec::with_capacity(unique.len());
                    record_chunk_results(&unique, outcome, &mut results);
                    Ok(results)
                }
            };
        }

        let outcomes = futures::future::join_all(
            unique
                .chunks(SLS_MAX_BATCH_SIZE)
                .enumerate()
                .map(|(i, chunk)| self.send_chunk(i, chunk, effective_deadline, metrics, label)),
        )
        .await;

        if outcomes
            .iter()
            .all(|outcome| matches!(outcome, ChunkOutcome::Expired))
        {
            return Err(SlsDeadlineExpired);
        }
        let mut results = Vec::with_capacity(unique.len());
        for (chunk, outcome) in unique.chunks(SLS_MAX_BATCH_SIZE).zip(outcomes) {
            record_chunk_results(chunk, outcome, &mut results);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::families::HEDGE_ATTEMPTS;
    use std::collections::{HashMap, HashSet};
    use std::future::pending;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use tokio::time::sleep;
    use tonic::{Request, Response, Status};
    use xai_visibility_filtering_proto::safety_label_store_service_server::SafetyLabelStoreService;

    const TEST_LABEL: (&str, &str) = ("safety_labels", "tweet_safety_labels");

    type ResponseFuture =
        futures::future::BoxFuture<'static, Result<vf_pb::GetSafetyLabelsResponse, Status>>;
    type Recorded = Arc<Mutex<Vec<(Vec<u64>, Option<Duration>)>>>;

    struct TestSlsServer {
        recorded: Recorded,
        handler: Arc<dyn Fn(Vec<u64>) -> ResponseFuture + Send + Sync>,
    }

    #[tonic::async_trait]
    impl SafetyLabelStoreService for TestSlsServer {
        async fn get_safety_labels(
            &self,
            request: Request<vf_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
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
        hedge_budget: HedgeBudget,
        handler: impl Fn(Vec<u64>) -> ResponseFuture + Send + Sync + 'static,
    ) -> (SlsSafetyLabelsClient, Recorded) {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mut client = SlsSafetyLabelsClient::loopback(TestSlsServer {
            recorded: Arc::clone(&recorded),
            handler: Arc::new(handler),
        });
        client.hedge_budget = hedge_budget;
        (client, recorded)
    }

    fn scored(id: u64, score: f64) -> vf_pb::GetSafetyLabelsResponse {
        let label = vf_pb::SafetyLabel {
            score: Some(score),
            ..Default::default()
        };
        vf_pb::GetSafetyLabelsResponse {
            results: HashMap::from([(
                id,
                vf_pb::SafetyLabelMap {
                    labels: HashMap::from([(4, label)]),
                },
            )]),
            failed_ids: Vec::new(),
        }
    }

    fn by_id(
        results: Vec<(u64, Option<Arc<vf_pb::SafetyLabelMap>>)>,
    ) -> HashMap<u64, Option<Arc<vf_pb::SafetyLabelMap>>> {
        let len = results.len();
        let map: HashMap<_, _> = results.into_iter().collect();
        assert_eq!(map.len(), len, "results must not contain duplicate ids");
        map
    }

    #[tokio::test(start_paused = true)]
    async fn get_safety_labels_dedups_chunks_and_maps_results() {
        let (client, recorded) = serve(HedgeBudget::new(), |tweet_ids| {
            Box::pin(async move {
                let mut results = HashMap::new();
                let mut failed_ids = Vec::new();
                for id in tweet_ids {
                    match id {
                        7 | 63 | 107 => {
                            failed_ids.push(id);
                            if id == 7 {
                                results.insert(id, vf_pb::SafetyLabelMap::default());
                            }
                        }
                        8 | 64 | 108 => {}
                        1 | 101 => {
                            results.extend(scored(id, 0.9).results);
                        }
                        _ => {
                            results.insert(id, vf_pb::SafetyLabelMap::default());
                        }
                    }
                }
                Ok(vf_pb::GetSafetyLabelsResponse {
                    results,
                    failed_ids,
                })
            })
        });

        let none = Metrics::none();
        assert!(client
            .get_safety_labels(&[], None, &none, TEST_LABEL)
            .await
            .unwrap()
            .is_empty());
        let expired = Instant::now()
            .checked_sub(Duration::from_millis(1))
            .unwrap_or_else(Instant::now);
        assert_eq!(
            client
                .get_safety_labels(&[1, 2], Some(expired), &none, TEST_LABEL)
                .await
                .err(),
            Some(SlsDeadlineExpired)
        );
        assert!(recorded.lock().unwrap().is_empty());

        let mut ids: Vec<u64> = (1..=120).collect();
        ids.extend([1, 50, 120]);
        let results = by_id(
            client
                .get_safety_labels(&ids, None, &none, TEST_LABEL)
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
            Some(&vf_pb::SafetyLabelMap::default())
        );
    }

    #[tokio::test(start_paused = true)]
    async fn get_safety_labels_classifies_errors_and_deadlines() {
        let none = Metrics::none();
        let (client, recorded) = serve(HedgeBudget::new(), |tweet_ids| {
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
                .get_safety_labels(&ids, None, &none, TEST_LABEL)
                .await
                .unwrap(),
        );
        assert_eq!(recorded.lock().unwrap().len(), 2);
        assert_eq!(results[&1], None);

        let (client, recorded) = serve(HedgeBudget::new(), |_| Box::pin(pending()));
        let start = Instant::now();
        let err = client
            .get_safety_labels(
                &[1, 2],
                Some(start + Duration::from_millis(60)),
                &none,
                TEST_LABEL,
            )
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
        let (metrics, recording) = Metrics::recording();
        let attempts = AtomicUsize::new(0);
        let (client, recorded) = serve(HedgeBudget::funded(1), move |_| {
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
        });

        let start = Instant::now();
        let results = by_id(
            client
                .get_safety_labels(
                    &[1, 1],
                    Some(start + Duration::from_millis(100)),
                    &metrics,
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
                &metrics,
                TEST_LABEL,
            )
            .await
            .unwrap();
        assert_eq!(second_start.elapsed(), Duration::from_millis(80));
        assert_eq!(recorded.lock().unwrap().len(), 3);
        assert_eq!(
            recording.take_rendered(&HEDGE_ATTEMPTS.family),
            [
                "vf_hedge_attempts{backend=safety_labels,call=tweet_safety_labels,outcome=fired} 1",
                "vf_hedge_attempts{backend=safety_labels,call=tweet_safety_labels,outcome=won} 1",
                "vf_hedge_attempts{backend=safety_labels,call=tweet_safety_labels,outcome=exhausted} 1",
            ]
        );

        let none = Metrics::none();
        let attempts = AtomicUsize::new(0);
        let (client, recorded) = serve(HedgeBudget::funded(1), move |_| {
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
                .get_safety_labels(
                    &[1],
                    Some(start + Duration::from_millis(100)),
                    &none,
                    TEST_LABEL,
                )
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
            let (client, recorded) = serve(HedgeBudget::funded(1), move |_| {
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
                    &none,
                    TEST_LABEL,
                )
                .await;
            assert_eq!(result.is_err(), expect_expired);
            assert_eq!(recorded.lock().unwrap().len(), 1);
        }
    }
}
