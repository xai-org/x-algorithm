use std::convert::Infallible;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use enum_map::EnumMap;
use tokio::sync::watch;
use tokio::time::Instant;
use tonic::body::Body;
use tonic::codec::{Codec, CompressionEncoding, Decoder, EncodeBuf, Encoder};
use tonic::codegen::{http, BoxFuture, Service};
use tonic::server::{Grpc, NamedService};
use tonic::service::RoutesBuilder;
use tonic::{Request, Response, Status};
use tonic_prost::{ProstCodec, ProstDecoder};
use tracing::{info, warn};
use xai_safety_label_store_proto as sls_pb;
use xai_visibility_common::deadline::INBOUND_ALLOWANCE;
use xai_visibility_common::safety_label_wire::UniqueTweetIds;
use xai_x_rpc::{caller_identity, parse_grpc_timeout};
use xai_x_service_builder::{ServiceContext, XService};

use crate::config::StoreConfig;
use crate::encoded::PresenceLabelTypes;
use crate::l1_invalidator;
use crate::metrics::{Metrics, RpcKind};
use crate::remote::FailureKind;
use crate::response::GetSafetyLabelsBatch;
use crate::server_deps::{connect_backends, global_metrics, BackendConnectConfig};
use crate::store::{LabelStore, PresenceTweetIds};

const CLIENT_INIT_RETRY_BUDGET: Duration = Duration::from_secs(240);

#[derive(Clone)]
struct StartupReadiness {
    ready_rx: watch::Receiver<bool>,
    timeout: Duration,
}

#[derive(Clone)]
pub struct SafetyLabelStoreServer {
    store: Arc<LabelStore>,
    metrics: Metrics,
    startup_readiness: Option<StartupReadiness>,
}

impl SafetyLabelStoreServer {
    #[cfg(test)]
    pub(crate) fn for_test(store: Arc<LabelStore>) -> Self {
        Self {
            store,
            metrics: Metrics::new(None),
            startup_readiness: None,
        }
    }
}

#[tonic::async_trait]
impl XService for SafetyLabelStoreServer {
    type Config = StoreConfig;

    async fn build(ctx: ServiceContext<StoreConfig>) -> Self {
        let StoreConfig {
            app_env,
            s2s,
            twemcache_client_name,
            warm_strato,
            l1_cache,
            outage_manhattan_keys_per_sec,
            consistency_check,
            l1_invalidation,
        } = ctx.config;
        let metrics = global_metrics();
        let init_deadline = Instant::now() + CLIENT_INIT_RETRY_BUDGET;
        #[expect(
            clippy::expect_used,
            reason = "startup fails closed after the client-init retry budget"
        )]
        let backends = connect_backends(BackendConnectConfig {
            datacenter: ctx.datacenter,
            app_env,
            s2s,
            twemcache_client_name,
            warm_strato,
            init_deadline,
        })
        .await
        .expect("label backends connect");
        let store = Arc::new(LabelStore::from_backends(
            backends,
            l1_cache,
            outage_manhattan_keys_per_sec,
            consistency_check,
            metrics.clone(),
        ));
        let startup_readiness = l1_invalidation.and_then(|l1_invalidation| {
            let Some(local) = store.local_cache() else {
                warn!("L1 invalidation enabled with LABEL_CACHE_CAPACITY=0; skipping consumer");
                return None;
            };
            let ready_rx = l1_invalidator::spawn(
                *l1_invalidation.kafka,
                l1_invalidation.lookback,
                local,
                metrics.clone(),
                l1_invalidation.drain_deadline,
            );
            Some(StartupReadiness {
                ready_rx,
                timeout: l1_invalidation.ready_timeout,
            })
        });
        Self {
            store,
            metrics,
            startup_readiness,
        }
    }

    fn register(self: Arc<Self>, routes: &mut RoutesBuilder) {
        routes.add_service((*self).clone());
    }

    async fn until_ready(&self) {
        let Some(readiness) = &self.startup_readiness else {
            return;
        };
        let mut ready_rx = readiness.ready_rx.clone();
        if *ready_rx.borrow() {
            return;
        }
        let started = Instant::now();
        match tokio::time::timeout(readiness.timeout, ready_rx.wait_for(|&ready| ready)).await {
            Ok(Ok(_)) => {
                info!(
                    elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    "L1 invalidation initial catch-up complete; marking ready"
                );
            }
            Ok(Err(_)) => {
                warn!(
                    elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                    "L1 invalidation readiness channel closed before catch-up; failing open"
                );
            }
            Err(_) => {
                warn!(
                    timeout_secs = readiness.timeout.as_secs(),
                    "L1 invalidation did not finish initial catch-up before readiness timeout; failing open"
                );
            }
        }
    }
}

const GET_SAFETY_LABELS_PATH: &str =
    "/xai.visibility_filtering.v1.SafetyLabelStoreService/GetSafetyLabels";
const GET_SAFETY_LABEL_PRESENCE_PATH: &str =
    "/xai.visibility_filtering.v1.SafetyLabelStoreService/GetSafetyLabelPresence";

impl NamedService for SafetyLabelStoreServer {
    const NAME: &'static str = sls_pb::safety_label_store_service_server::SERVICE_NAME;
}

fn unary_route<C, F, Fut>(
    server: SafetyLabelStoreServer,
    codec: C,
    request: http::Request<Body>,
    handler: F,
) -> BoxFuture<http::Response<Body>, Infallible>
where
    C: Codec + Send + 'static,
    C::Encoder: Encoder<Error = Status> + Send + 'static,
    C::Decoder: Decoder<Error = Status> + Send + 'static,
    C::Encode: Send + 'static,
    C::Decode: Send + 'static,
    F: Fn(SafetyLabelStoreServer, Request<C::Decode>) -> Fut + Send + Sync + Clone + 'static,
    Fut: Future<Output = Result<Response<C::Encode>, Status>> + Send + 'static,
{
    Box::pin(async move {
        let method = tower::service_fn(move |request| {
            let server = server.clone();
            let handler = handler.clone();
            async move { handler(server, request).await }
        });
        let mut grpc = Grpc::new(codec).accept_compressed(CompressionEncoding::Zstd);
        Ok(grpc.unary(method, request).await)
    })
}

impl Service<http::Request<Body>> for SafetyLabelStoreServer {
    type Response = http::Response<Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<Body>) -> Self::Future {
        let server = self.clone();
        match request.uri().path() {
            GET_SAFETY_LABELS_PATH => unary_route(
                server,
                GetSafetyLabelsCodec,
                request,
                |server, req| async move { server.handle(req).await },
            ),
            GET_SAFETY_LABEL_PRESENCE_PATH => unary_route(
                server,
                ProstCodec::<
                    sls_pb::GetSafetyLabelPresenceResponse,
                    sls_pb::GetSafetyLabelPresenceRequest,
                >::default(),
                request,
                |server, req| async move { server.handle_presence(req).await },
            ),
            _ => {
                let status =
                    Status::unimplemented(format!("unknown path: {}", request.uri().path()));
                Box::pin(async move { Ok(status.into_http()) })
            }
        }
    }
}

struct PreparedRequest<P> {
    unique_count: usize,
    duplicate_count: usize,
    payload: P,
}

struct LookupOutcome<Resp> {
    response: Resp,
    succeeded: usize,
    failed: usize,
    failure_counts: EnumMap<FailureKind, usize>,
}

impl SafetyLabelStoreServer {
    async fn serve_rpc<Req, Prep, Resp, Fut>(
        &self,
        rpc: RpcKind,
        request: Request<Req>,
        prepare: impl FnOnce(Req) -> Result<PreparedRequest<Prep>, Status>,
        execute: impl FnOnce(Prep, Option<Instant>) -> Fut,
    ) -> Result<Response<Resp>, Status>
    where
        Fut: Future<Output = Result<LookupOutcome<Resp>, Status>>,
    {
        let entered = Instant::now();
        let grpc_timeout = parse_grpc_timeout(request.metadata());
        let deadline = grpc_timeout
            .and_then(|timeout| entered.checked_add(timeout.saturating_sub(INBOUND_ALLOWANCE)));
        let caller = caller_identity::identity(&request);
        let mut guard = self
            .metrics
            .start_request(rpc, caller, grpc_timeout, entered);
        let prepared = match prepare(request.into_inner()) {
            Ok(prepared) => prepared,
            Err(status) => {
                guard.set_failure();
                return Err(status);
            }
        };
        guard.record_request_ids(prepared.unique_count, prepared.duplicate_count);
        match execute(prepared.payload, deadline).await {
            Ok(outcome) => {
                self.metrics
                    .lookup_tweet_ids(outcome.succeeded, outcome.failed);
                for (kind, count) in outcome.failure_counts {
                    self.metrics.lookup_failures(kind, count);
                }
                guard.set_success();
                Ok(Response::new(outcome.response))
            }
            Err(status) => {
                guard.set_failure();
                Err(status)
            }
        }
    }

    async fn handle(
        &self,
        request: Request<sls_pb::GetSafetyLabelsRequest>,
    ) -> Result<Response<GetSafetyLabelsBatch>, Status> {
        self.serve_rpc(
            RpcKind::GetSafetyLabels,
            request,
            |req| {
                let raw_count = req.tweet_ids.len();
                let unique = UniqueTweetIds::from_vec(req.tweet_ids);
                let unique_count = unique.len();
                Ok(PreparedRequest {
                    unique_count,
                    duplicate_count: raw_count.saturating_sub(unique_count),
                    payload: unique,
                })
            },
            |unique, deadline| async move {
                let (response, failure_counts) = self
                    .store
                    .get_batch(unique.as_slice(), deadline)
                    .await
                    .map_err(|err| Status::internal(err.to_string()))?;
                let succeeded = response.results_len();
                let failed = response.failed_ids().len();
                Ok(LookupOutcome {
                    response,
                    succeeded,
                    failed,
                    failure_counts,
                })
            },
        )
        .await
    }

    async fn handle_presence(
        &self,
        request: Request<sls_pb::GetSafetyLabelPresenceRequest>,
    ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
        self.serve_rpc(
            RpcKind::GetSafetyLabelPresence,
            request,
            |req| {
                let label_types = PresenceLabelTypes::try_new(req.label_types)
                    .map_err(Status::invalid_argument)?;
                let tweet_ids = PresenceTweetIds::new(req.tweet_ids);
                Ok(PreparedRequest {
                    unique_count: tweet_ids.unique_count(),
                    duplicate_count: tweet_ids.duplicate_count(),
                    payload: (tweet_ids, label_types),
                })
            },
            |(tweet_ids, label_types), deadline| async move {
                let batch = self
                    .store
                    .get_presence(&tweet_ids, &label_types, deadline)
                    .await
                    .map_err(|err| Status::internal(err.to_string()))?;
                let failed = batch.response.failed_ids.len();
                Ok(LookupOutcome {
                    response: batch.response,
                    succeeded: batch.succeeded,
                    failed,
                    failure_counts: batch.failure_counts,
                })
            },
        )
        .await
    }
}

#[derive(Clone, Copy)]
struct GetSafetyLabelsCodec;

impl Codec for GetSafetyLabelsCodec {
    type Encode = GetSafetyLabelsBatch;
    type Decode = sls_pb::GetSafetyLabelsRequest;
    type Encoder = Self;
    type Decoder = ProstDecoder<sls_pb::GetSafetyLabelsRequest>;

    fn encoder(&mut self) -> Self {
        *self
    }

    fn decoder(&mut self) -> Self::Decoder {
        ProstDecoder::default()
    }
}

impl Encoder for GetSafetyLabelsCodec {
    type Item = GetSafetyLabelsBatch;
    type Error = Status;

    fn encode(
        &mut self,
        response: GetSafetyLabelsBatch,
        buf: &mut EncodeBuf<'_>,
    ) -> Result<(), Status> {
        response.encode(buf);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use thrift::OrderedFloat;
    use xai_x_thrift::tweet_safety_label::{SafetyLabel, SafetyLabelType};

    use super::*;
    use crate::testing::FakeLabels;

    #[tokio::test]
    async fn get_safety_labels_answers_each_post_once_and_lists_failures_in_order() {
        let (metrics, stats) = Metrics::recording();
        let server = SafetyLabelStoreServer {
            store: Arc::new(
                FakeLabels::default()
                    .label(
                        1,
                        SafetyLabelType::SPAM,
                        SafetyLabel {
                            score: Some(OrderedFloat(0.5)),
                            ..SafetyLabel::default()
                        },
                    )
                    .failing(9)
                    .failing(3)
                    .into_store(),
            ),
            metrics,
            startup_readiness: None,
        };

        let response = server
            .handle(Request::new(sls_pb::GetSafetyLabelsRequest {
                tweet_ids: vec![1, 9, 2, 1, 3],
            }))
            .await
            .unwrap()
            .into_inner();

        let results_map: HashMap<_, _> = response.decoded_results().into_iter().collect();
        assert_eq!(
            results_map,
            HashMap::from([
                (
                    1,
                    sls_pb::SafetyLabelMap {
                        labels: HashMap::from([(
                            i32::from(SafetyLabelType::SPAM),
                            sls_pb::SafetyLabel {
                                score: Some(0.5),
                                ..sls_pb::SafetyLabel::default()
                            },
                        )]),
                    },
                ),
                (2, sls_pb::SafetyLabelMap::default()),
            ])
        );
        assert_eq!(response.failed_ids(), &[3, 9]);
        let ids = |result| stats.count("vf_label_store_lookup_tweets", &[("result", result)]);
        assert_eq!(ids("success"), 2);
        assert_eq!(ids("failed"), 2);
        assert_eq!(
            stats.count(
                "vf_label_store_lookup_failures",
                &[("kind", "manhattan_fetch")]
            ),
            2
        );
    }

    #[tokio::test(start_paused = true)]
    async fn answers_by_the_callers_deadline_failing_only_posts_manhattan_still_owes() {
        let server = SafetyLabelStoreServer {
            store: Arc::new(
                FakeLabels::default()
                    .label(
                        1,
                        SafetyLabelType::SPAM,
                        SafetyLabel {
                            score: Some(OrderedFloat(0.75)),
                            ..SafetyLabel::default()
                        },
                    )
                    .not_found(3)
                    .hanging(2)
                    .into_cached_store(),
            ),
            metrics: Metrics::new(None),
            startup_readiness: None,
        };
        let mut client =
            sls_pb::safety_label_store_service_client::SafetyLabelStoreServiceClient::new(server);
        let warm = client
            .get_safety_labels(Request::new(sls_pb::GetSafetyLabelsRequest {
                tweet_ids: vec![1],
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(
            warm.results[&1].labels[&i32::from(SafetyLabelType::SPAM)].score,
            Some(0.75)
        );
        for _ in 0..2 {
            let mut request = Request::new(sls_pb::GetSafetyLabelsRequest {
                tweet_ids: vec![1, 2, 3],
            });
            request.set_timeout(Duration::from_millis(100));

            let response = tokio::time::timeout(
                Duration::from_millis(100),
                client.get_safety_labels(request),
            )
            .await
            .expect("answered before the caller gave up")
            .unwrap()
            .into_inner();

            assert_eq!(
                response.results[&1].labels[&i32::from(SafetyLabelType::SPAM)].score,
                Some(0.75)
            );
            assert!(response.results[&3].labels.is_empty());
            assert_eq!(response.failed_ids, vec![2]);
        }
    }

    #[tokio::test]
    async fn handle_accepts_max_8_digit_hour_grpc_timeout_without_overflow_or_panic() {
        let server = SafetyLabelStoreServer {
            store: Arc::new(FakeLabels::default().not_found(1).into_store()),
            metrics: Metrics::new(None),
            startup_readiness: None,
        };
        let mut req = Request::new(sls_pb::GetSafetyLabelsRequest { tweet_ids: vec![1] });
        req.metadata_mut()
            .insert("grpc-timeout", "99999999H".parse().unwrap());
        let resp = server.handle(req).await.unwrap().into_inner();
        assert_eq!(resp.results_len(), 1);
        assert!(resp.failed_ids().is_empty());
    }

    #[tokio::test]
    async fn get_safety_labels_deduplicates_input_ids() {
        let (metrics, stats) = Metrics::recording();
        let server = SafetyLabelStoreServer {
            store: Arc::new(FakeLabels::default().not_found(1).failing(2).into_store()),
            metrics,
            startup_readiness: None,
        };

        let response = server
            .handle(Request::new(sls_pb::GetSafetyLabelsRequest {
                tweet_ids: vec![1, 1, 2, 1, 2],
            }))
            .await
            .unwrap()
            .into_inner();

        assert_eq!(response.results_len(), 1);
        assert_eq!(response.result_ids().collect::<Vec<_>>(), vec![1]);
        assert_eq!(response.failed_ids(), &[2]);
        assert_eq!(
            stats.count("vf_label_store_lookup_tweets", &[("result", "success")]),
            1
        );
        assert_eq!(
            stats.count("vf_label_store_lookup_tweets", &[("result", "failed")]),
            1
        );
        assert_eq!(
            stats.count(
                "vf_label_store_duplicate_ids_by_caller",
                &[("caller_identity", "unknown")]
            ),
            3
        );
    }

    #[tokio::test(start_paused = true)]
    async fn get_safety_labels_conserves_distinct_ids_and_metrics_across_mixed_outcomes() {
        let (metrics, stats) = Metrics::recording();
        let server = SafetyLabelStoreServer {
            store: Arc::new(
                FakeLabels::default()
                    .label(10, SafetyLabelType::SPAM, SafetyLabel::default())
                    .not_found(20)
                    .failing(40)
                    .failing(15)
                    .hanging(30)
                    .into_store(),
            ),
            metrics,
            startup_readiness: None,
        };

        let empty = server
            .handle(Request::new(sls_pb::GetSafetyLabelsRequest {
                tweet_ids: Vec::new(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(empty.results_len(), 0);
        assert!(empty.failed_ids().is_empty());

        let response = server
            .handle(Request::new(sls_pb::GetSafetyLabelsRequest {
                tweet_ids: vec![40, 10, 20, 15, 10, 40],
            }))
            .await
            .unwrap()
            .into_inner();

        assert_eq!(response.results_len() + response.failed_ids().len(), 4);
        assert!(response
            .failed_ids()
            .iter()
            .all(|id| !response.result_ids().any(|rid| rid == *id)));
        assert!(response.failed_ids().windows(2).all(|w| w[0] < w[1]));
        assert_eq!(response.failed_ids(), &[15, 40]);

        let mut timed_req = Request::new(sls_pb::GetSafetyLabelsRequest {
            tweet_ids: vec![20, 30, 30],
        });
        timed_req
            .metadata_mut()
            .insert("grpc-timeout", "50m".parse().unwrap());
        let timed = server.handle(timed_req).await.unwrap().into_inner();
        assert_eq!(timed.results_len() + timed.failed_ids().len(), 2);
        assert_eq!(timed.failed_ids(), &[30]);

        let success = stats.count("vf_label_store_lookup_tweets", &[("result", "success")]);
        let failed = stats.count("vf_label_store_lookup_tweets", &[("result", "failed")]);
        assert_eq!(
            success,
            (response.results_len() + timed.results_len()) as u64
        );
        assert_eq!(
            failed,
            (response.failed_ids().len() + timed.failed_ids().len()) as u64
        );
        let failure_sum: u64 = [
            "manhattan_fetch",
            "manhattan_decode",
            "label_cache_unavailable",
            "deadline",
        ]
        .into_iter()
        .map(|kind| stats.count("vf_label_store_lookup_failures", &[("kind", kind)]))
        .sum();
        assert_eq!(failure_sum, failed);
        assert_eq!(
            stats.count(
                "vf_label_store_lookup_failures",
                &[("kind", "manhattan_fetch")]
            ),
            2
        );
        assert_eq!(
            stats.count("vf_label_store_lookup_failures", &[("kind", "deadline")]),
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn handle_records_request_latency_deadline_and_cancellation_metrics() {
        let (metrics, recording) = Metrics::recording();
        let server = SafetyLabelStoreServer {
            store: Arc::new(FakeLabels::default().not_found(1).hanging(2).into_store()),
            metrics,
            startup_readiness: None,
        };

        let mut within_req = Request::new(sls_pb::GetSafetyLabelsRequest { tweet_ids: vec![1] });
        within_req
            .metadata_mut()
            .insert("grpc-timeout", "100m".parse().unwrap());
        let within_resp = server.handle(within_req).await.unwrap().into_inner();
        assert_eq!(within_resp.results_len(), 1);

        let mut timed_out_req = Request::new(sls_pb::GetSafetyLabelsRequest { tweet_ids: vec![2] });
        timed_out_req
            .metadata_mut()
            .insert("grpc-timeout", "100m".parse().unwrap());
        let timed_out_resp = server.handle(timed_out_req).await.unwrap().into_inner();
        assert_eq!(timed_out_resp.failed_ids(), &[2]);

        let mut overrun_req = Request::new(sls_pb::GetSafetyLabelsRequest { tweet_ids: vec![2] });
        overrun_req
            .metadata_mut()
            .insert("grpc-timeout", "100m".parse().unwrap());
        let mut fut = std::pin::pin!(server.handle(overrun_req));
        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        tokio::time::advance(Duration::from_millis(120)).await;
        let overrun_resp = fut.await.unwrap().into_inner();
        assert_eq!(overrun_resp.failed_ids(), &[2]);

        for advance_ms in [50u64, 96] {
            let mut req = Request::new(sls_pb::GetSafetyLabelsRequest { tweet_ids: vec![2] });
            req.metadata_mut()
                .insert("grpc-timeout", "100m".parse().unwrap());
            let mut fut = std::pin::pin!(server.handle(req));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            assert!(fut.as_mut().poll(&mut cx).is_pending());
            tokio::time::advance(Duration::from_millis(advance_ms)).await;
        }

        assert_eq!(
            recording.take_rendered("vf_label_store_requests"),
            [
                "vf_label_store_requests{outcome=started} 1",
                "vf_label_store_requests{outcome=success} 1",
                "vf_label_store_requests{outcome=started} 1",
                "vf_label_store_requests{outcome=success} 1",
                "vf_label_store_requests{outcome=started} 1",
                "vf_label_store_requests{outcome=success} 1",
                "vf_label_store_requests{outcome=started} 1",
                "vf_label_store_requests{outcome=cancelled} 1",
                "vf_label_store_requests{outcome=started} 1",
                "vf_label_store_requests{outcome=cancelled} 1",
            ]
        );
        assert_eq!(
            recording.take_rendered("vf_label_store_requests_by_deadline"),
            [
                "vf_label_store_requests_by_deadline{outcome=within} 1",
                "vf_label_store_requests_by_deadline{outcome=within} 1",
                "vf_label_store_requests_by_deadline{outcome=overrun} 1",
                "vf_label_store_requests_by_deadline{outcome=cancelled_early} 1",
                "vf_label_store_requests_by_deadline{outcome=cancelled_at_deadline} 1",
            ]
        );
        assert_eq!(
            recording.take_rendered("vf_label_store_request_latency_ms"),
            [
                "vf_label_store_request_latency_ms{} 0",
                "vf_label_store_request_latency_ms{} 90",
                "vf_label_store_request_latency_ms{} 120",
            ]
        );
        assert_eq!(
            recording.take_rendered("vf_label_store_request_entries"),
            ["vf_label_store_request_entries{} 1"; 5]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn get_safety_label_presence_round_trip_handles_validation_duplicates_expiry_deadlines_and_cancellation(
    ) {
        use std::sync::atomic::{AtomicI64, Ordering};

        let now = Arc::new(AtomicI64::new(10_000));
        let now_ms = Arc::clone(&now);
        let (metrics, stats) = Metrics::recording();
        let store = FakeLabels::default()
            .label(
                1,
                SafetyLabelType::SPAM,
                SafetyLabel {
                    expires_at_msec: Some(20_000),
                    ..SafetyLabel::default()
                },
            )
            .label(1, SafetyLabelType::from(120), SafetyLabel::default())
            .label(
                1,
                SafetyLabelType::BOUNCE,
                SafetyLabel {
                    expires_at_msec: Some(5_000),
                    ..SafetyLabel::default()
                },
            )
            .not_found(2)
            .failing(9)
            .failing(3)
            .hanging(7)
            .into_store_with_now_ms(Some(64), Arc::new(move || now_ms.load(Ordering::Relaxed)));
        let server = SafetyLabelStoreServer {
            store: Arc::new(store),
            metrics,
            startup_readiness: None,
        };
        let mut client =
            sls_pb::safety_label_store_service_client::SafetyLabelStoreServiceClient::new(
                SafetyLabelStoreServer {
                    store: Arc::clone(&server.store),
                    metrics: server.metrics.clone(),
                    startup_readiness: None,
                },
            );
        let spam = i32::from(SafetyLabelType::SPAM);
        let bounce = i32::from(SafetyLabelType::BOUNCE);

        let too_many = client
            .get_safety_label_presence(Request::new(sls_pb::GetSafetyLabelPresenceRequest {
                tweet_ids: vec![1],
                label_types: (0..65).collect(),
            }))
            .await
            .unwrap_err();
        assert_eq!(too_many.code(), tonic::Code::InvalidArgument);

        let empty_tweets = client
            .get_safety_label_presence(Request::new(sls_pb::GetSafetyLabelPresenceRequest {
                tweet_ids: Vec::new(),
                label_types: vec![spam],
            }))
            .await
            .unwrap()
            .into_inner();
        assert!(empty_tweets.presence_masks.is_empty() && empty_tweets.failed_ids.is_empty());

        let empty_labels = client
            .get_safety_label_presence(Request::new(sls_pb::GetSafetyLabelPresenceRequest {
                tweet_ids: vec![9, 3, 9],
                label_types: Vec::new(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(empty_labels.presence_masks, vec![0, 0, 0]);
        assert!(empty_labels.failed_ids.is_empty());

        let resp = client
            .get_safety_label_presence(Request::new(sls_pb::GetSafetyLabelPresenceRequest {
                tweet_ids: vec![1, 9, 2, 1, 3],
                label_types: vec![spam, 120, bounce, 120],
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(resp.presence_masks, vec![0b1011, 0, 0, 0b1011, 0]);
        assert_eq!(resp.failed_ids, vec![3, 9]);

        now.store(20_000, Ordering::Relaxed);
        let after_expiry = client
            .get_safety_label_presence(Request::new(sls_pb::GetSafetyLabelPresenceRequest {
                tweet_ids: vec![1],
                label_types: vec![spam, 120, bounce],
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(after_expiry.presence_masks, vec![0b010]);

        let mut timed_req = Request::new(sls_pb::GetSafetyLabelPresenceRequest {
            tweet_ids: vec![1, 7],
            label_types: vec![spam, 120, bounce],
        });
        timed_req.set_timeout(Duration::from_millis(100));
        let timed = tokio::time::timeout(
            Duration::from_millis(100),
            client.get_safety_label_presence(timed_req),
        )
        .await
        .expect("answered before the caller deadline")
        .unwrap()
        .into_inner();
        assert_eq!(timed.presence_masks, vec![0b010, 0]);
        assert_eq!(timed.failed_ids, vec![7]);

        {
            let mut cancel_req = Request::new(sls_pb::GetSafetyLabelPresenceRequest {
                tweet_ids: vec![7],
                label_types: vec![spam],
            });
            cancel_req
                .metadata_mut()
                .insert("grpc-timeout", "100m".parse().unwrap());
            let mut fut = std::pin::pin!(server.handle_presence(cancel_req));
            let mut cx = Context::from_waker(std::task::Waker::noop());
            assert!(fut.as_mut().poll(&mut cx).is_pending());
            tokio::time::advance(Duration::from_millis(50)).await;
        }

        assert_eq!(
            stats.count(
                "vf_label_store_presence_requests",
                &[("outcome", "started")]
            ),
            7
        );
        assert_eq!(
            stats.count(
                "vf_label_store_presence_requests",
                &[("outcome", "failure")]
            ),
            1
        );
        assert_eq!(
            stats.count(
                "vf_label_store_presence_requests",
                &[("outcome", "success")]
            ),
            5
        );
        assert_eq!(
            stats.count(
                "vf_label_store_presence_requests",
                &[("outcome", "cancelled")]
            ),
            1
        );
        assert_eq!(
            stats.count(
                "vf_label_store_presence_requests_by_deadline",
                &[("outcome", "cancelled_early")]
            ),
            1
        );
        assert_eq!(
            stats.vm_observations("vf_label_store_presence_request_entries", &[]),
            vec![0.0, 2.0, 4.0, 1.0, 2.0, 1.0]
        );
        assert_eq!(
            stats.count(
                "vf_label_store_presence_duplicate_ids_by_caller",
                &[("caller_identity", "unknown")]
            ),
            2
        );
        assert_eq!(
            stats.count("vf_label_store_lookup_tweets", &[("result", "success")]),
            4
        );
        assert_eq!(
            stats.count("vf_label_store_lookup_tweets", &[("result", "failed")]),
            3
        );
        assert_eq!(
            stats.count("vf_label_store_lookup_failures", &[("kind", "deadline")]),
            1
        );
    }

    #[tokio::test(start_paused = true)]
    async fn until_ready_awaits_catch_up_and_fails_open_on_timeout_or_disabled() {
        let base_store = Arc::new(FakeLabels::default().not_found(1).into_store());

        let disabled = SafetyLabelStoreServer {
            store: Arc::clone(&base_store),
            metrics: Metrics::new(None),
            startup_readiness: None,
        };
        disabled.until_ready().await;

        let (ready_tx, ready_rx) = watch::channel(false);
        let catching_up = SafetyLabelStoreServer {
            store: Arc::clone(&base_store),
            metrics: Metrics::new(None),
            startup_readiness: Some(StartupReadiness {
                ready_rx,
                timeout: Duration::from_secs(10),
            }),
        };
        let mut fut = std::pin::pin!(catching_up.until_ready());
        let mut cx = Context::from_waker(std::task::Waker::noop());
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        tokio::time::advance(Duration::from_secs(3)).await;
        assert!(fut.as_mut().poll(&mut cx).is_pending());
        ready_tx.send_replace(true);
        fut.await;

        let (_never_tx, never_rx) = watch::channel(false);
        let timed_out = SafetyLabelStoreServer {
            store: Arc::clone(&base_store),
            metrics: Metrics::new(None),
            startup_readiness: Some(StartupReadiness {
                ready_rx: never_rx,
                timeout: Duration::from_secs(10),
            }),
        };
        let start = Instant::now();
        timed_out.until_ready().await;
        assert_eq!(start.elapsed(), Duration::from_secs(10));

        let (dropped_tx, dropped_rx) = watch::channel(false);
        drop(dropped_tx);
        let closed = SafetyLabelStoreServer {
            store: base_store,
            metrics: Metrics::new(None),
            startup_readiness: Some(StartupReadiness {
                ready_rx: dropped_rx,
                timeout: Duration::from_secs(10),
            }),
        };
        let start = Instant::now();
        closed.until_ready().await;
        assert_eq!(start.elapsed(), Duration::ZERO);
    }
}
