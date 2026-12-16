use std::time::Duration;

use anyhow::{bail, Result};
use xai_visibility_filtering_proto as vf_pb;
use xai_visibility_filtering_proto::visibility_filtering_service_client::VisibilityFilteringServiceClient;
use xai_x_thrift::safety_level::SafetyLevel;

use crate::vf_client::XAI_VF_MAX_BATCH_SIZE;
use crate::vf_rpc::{
    connect_vf_client, decode_exact, CallConfig, ClientRpc, VfChannel, VfChannelParams,
    DEFAULT_VF_TIMEOUT_MS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchPreferences {
    pub safe_search: bool,
    pub hide_blocked_and_muted: bool,
}

impl Default for SearchPreferences {
    fn default() -> Self {
        Self {
            safe_search: true,
            hide_blocked_and_muted: true,
        }
    }
}

impl SearchPreferences {
    pub fn from_proto(proto: Option<vf_pb::SearchPreferences>, logged_in: bool) -> Self {
        let safe_search = if logged_in {
            proto.and_then(|p| p.safe_search).unwrap_or(true)
        } else {
            true
        };
        let hide_blocked_and_muted = proto.and_then(|p| p.hide_blocked_and_muted).unwrap_or(true);
        Self {
            safe_search,
            hide_blocked_and_muted,
        }
    }

    fn into_proto(self) -> vf_pb::SearchPreferences {
        vf_pb::SearchPreferences {
            safe_search: Some(self.safe_search),
            hide_blocked_and_muted: Some(self.hide_blocked_and_muted),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SearchQueryScope {
    #[default]
    Unspecified,
    FromAuthor,
}

impl SearchQueryScope {
    pub fn from_proto(proto: vf_pb::SearchQueryScope) -> Self {
        match proto {
            vf_pb::SearchQueryScope::Unspecified => Self::Unspecified,
            vf_pb::SearchQueryScope::FromAuthor => Self::FromAuthor,
        }
    }

    fn into_proto(self) -> vf_pb::SearchQueryScope {
        match self {
            Self::Unspecified => vf_pb::SearchQueryScope::Unspecified,
            Self::FromAuthor => vf_pb::SearchQueryScope::FromAuthor,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchContext {
    pub preferences: SearchPreferences,
    pub query_scope: SearchQueryScope,
}

impl SearchContext {
    pub fn from_proto(proto: Option<vf_pb::SearchContext>, logged_in: bool) -> Self {
        let query_scope = proto
            .map(|ctx| SearchQueryScope::from_proto(ctx.query_scope()))
            .unwrap_or_default();
        let preferences =
            SearchPreferences::from_proto(proto.and_then(|ctx| ctx.preferences), logged_in);
        Self {
            preferences,
            query_scope,
        }
    }

    fn into_proto(self) -> vf_pb::SearchContext {
        vf_pb::SearchContext {
            preferences: Some(self.preferences.into_proto()),
            query_scope: self.query_scope.into_proto() as i32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchRequest<'a> {
    pub safety_level: SafetyLevel,
    pub viewer_id: Option<u64>,
    pub post_ids: &'a [u64],
    pub search_context: SearchContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchOutcome {
    Allowed,
    Dropped {
        reason: Option<vf_pb::SearchDropReason>,
    },
    NotFound,
    Failed,
}

impl SearchOutcome {
    fn decode(outcome: Option<vf_pb::search_visibility_result::Outcome>) -> Result<Self> {
        use vf_pb::search_visibility_result::Outcome;
        Ok(match outcome {
            Some(Outcome::Allowed(_)) => Self::Allowed,
            Some(Outcome::Dropped(dropped)) => Self::Dropped {
                reason: dropped
                    .reason
                    .map(|reason| vf_pb::SearchDropReason::try_from(reason).unwrap_or_default()),
            },
            Some(Outcome::NotFound(_)) => Self::NotFound,
            Some(Outcome::Failed(_)) => Self::Failed,
            None => bail!("missing VF search outcome"),
        })
    }
}

pub struct SearchClient {
    client: VisibilityFilteringServiceClient<VfChannel>,
    config: CallConfig,
}

impl SearchClient {
    pub async fn connect(datacenter: &str) -> Result<Self> {
        let params = VfChannelParams::vf_from_env("vf-search", datacenter);
        Ok(Self {
            client: connect_vf_client(&params).await?,
            config: CallConfig::new(Duration::from_millis(DEFAULT_VF_TIMEOUT_MS)),
        })
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.config.set_timeout_ms(timeout_ms);
        self
    }

    #[cfg(test)]
    fn with_stats(
        mut self,
        stats: std::sync::Arc<dyn xai_stats_receiver::StatsReceiverExt>,
    ) -> Self {
        self.config.set_stats(stats);
        self
    }

    pub async fn filter_search(
        &self,
        request: SearchRequest<'_>,
        metadata: &tonic::metadata::MetadataMap,
    ) -> Result<Vec<SearchOutcome>> {
        if request.post_ids.is_empty() {
            return Ok(Vec::new());
        }
        if request.safety_level == SafetyLevel::FILTER_NONE {
            return Ok(vec![SearchOutcome::Allowed; request.post_ids.len()]);
        }
        let call = self.config.start(&ClientRpc::FILTER_SEARCH);
        let search_context = Some(request.search_context.into_proto());
        let chunks = request.post_ids.chunks(XAI_VF_MAX_BATCH_SIZE).map(|chunk| {
            let mut client = self.client.clone();
            let call = &call;
            let mut rpc = tonic::Request::new(vf_pb::FilterSearchRequest {
                safety_level: request.safety_level.0,
                viewer_id: request.viewer_id,
                post_ids: chunk.to_vec(),
                search_context,
            });
            *rpc.metadata_mut() = metadata.clone();
            async move {
                let response = call.send(rpc, |req| client.filter_search(req)).await?;
                decode_exact(
                    chunk.len(),
                    response.results,
                    "VF search count mismatch",
                    |result| SearchOutcome::decode(result.outcome),
                )
            }
        });
        let outcomes = futures::future::try_join_all(chunks)
            .await
            .map(|chunks| chunks.into_iter().flatten().collect());
        call.finish(outcomes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::RecordingReceiver;
    use crate::vf_rpc::make_vf_client;
    use std::sync::{Arc, Mutex};
    use tokio::sync::watch;
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::codec::CompressionEncoding;
    use tonic::transport::Server;
    use tonic::{Request, Response, Status};
    use vf_pb::search_visibility_result::Outcome;
    use vf_pb::visibility_filtering_service_server::{
        VisibilityFilteringService, VisibilityFilteringServiceServer,
    };
    use xai_x_rpc::balanced_channel::{LbPolicy, LoadBalancedChannel};
    use xai_x_rpc::endpoint_source::{Endpoint, EndpointSource};
    use xai_x_rpc::retry::RetryConfig;

    type Answer = fn(&vf_pb::FilterSearchRequest) -> Vec<vf_pb::SearchVisibilityResult>;

    struct AnswerStub {
        requests: Arc<Mutex<Vec<vf_pb::FilterSearchRequest>>>,
        answer: Answer,
    }

    #[tonic::async_trait]
    impl VisibilityFilteringService for AnswerStub {
        async fn filter_search(
            &self,
            request: Request<vf_pb::FilterSearchRequest>,
        ) -> Result<Response<vf_pb::FilterSearchResponse>, Status> {
            let request = request.into_inner();
            let results = (self.answer)(&request);
            self.requests.lock().unwrap().push(request);
            Ok(Response::new(vf_pb::FilterSearchResponse { results }))
        }
    }

    struct HangStub;

    #[tonic::async_trait]
    impl VisibilityFilteringService for HangStub {
        async fn filter_search(
            &self,
            _: Request<vf_pb::FilterSearchRequest>,
        ) -> Result<Response<vf_pb::FilterSearchResponse>, Status> {
            std::future::pending().await
        }
    }

    struct UnimplementedStub;

    impl VisibilityFilteringService for UnimplementedStub {}

    struct FixedEndpoints(watch::Receiver<Vec<Endpoint>>);

    impl EndpointSource for FixedEndpoints {
        fn watch(self) -> watch::Receiver<Vec<Endpoint>> {
            self.0
        }
    }

    async fn serve<S: VisibilityFilteringService>(
        stub: S,
        timeout_ms: u64,
    ) -> (
        SearchClient,
        tokio::task::JoinHandle<Result<(), tonic::transport::Error>>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(
            Server::builder()
                .add_service(
                    VisibilityFilteringServiceServer::new(stub)
                        .accept_compressed(CompressionEncoding::Zstd)
                        .send_compressed(CompressionEncoding::Zstd),
                )
                .serve_with_incoming(TcpListenerStream::new(listener)),
        );
        let (_endpoints, rx) = watch::channel(vec![Endpoint::single(addr, 1.0)]);
        let channel = LoadBalancedChannel::builder(FixedEndpoints(rx))
            .lb_policy(LbPolicy::penalized_peak_ewma())
            .channel()
            .await
            .unwrap()
            .with_retries(RetryConfig::for_idempotent());
        let client = SearchClient {
            client: make_vf_client(VfChannel::Xds(channel)),
            config: CallConfig::new(Duration::from_millis(timeout_ms)),
        };
        (client, server)
    }

    fn by_post_id(request: &vf_pb::FilterSearchRequest) -> Vec<vf_pb::SearchVisibilityResult> {
        request
            .post_ids
            .iter()
            .map(|&id| vf_pb::SearchVisibilityResult {
                outcome: Some(match id {
                    10 => Outcome::Allowed(vf_pb::Allowed {}),
                    11 => Outcome::Dropped(vf_pb::SearchDropped {
                        reason: Some(vf_pb::SearchDropReason::SafeSearch as i32),
                    }),
                    12 => Outcome::Dropped(vf_pb::SearchDropped { reason: Some(99) }),
                    13 => Outcome::NotFound(vf_pb::NotFound {}),
                    _ => Outcome::Failed(vf_pb::Failed {}),
                }),
            })
            .collect()
    }

    #[tokio::test]
    async fn encodes_context_chunks_batches_and_decodes_all_outcomes() {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let (client, server) = serve(
            AnswerStub {
                requests: requests.clone(),
                answer: by_post_id,
            },
            1_000,
        )
        .await;
        let sr = Arc::new(RecordingReceiver::default());
        let mut post_ids = vec![10, 11, 12, 13, 14];
        post_ids.resize(XAI_VF_MAX_BATCH_SIZE + 2, 10);
        let search_context = SearchContext {
            preferences: SearchPreferences {
                safe_search: false,
                hide_blocked_and_muted: true,
            },
            query_scope: SearchQueryScope::FromAuthor,
        };
        let outcomes = client
            .with_stats(sr.clone())
            .filter_search(
                SearchRequest {
                    safety_level: SafetyLevel::SEARCH_TOP,
                    viewer_id: Some(7),
                    post_ids: &post_ids,
                    search_context,
                },
                &tonic::metadata::MetadataMap::new(),
            )
            .await
            .unwrap();
        server.abort();

        assert_eq!(outcomes.len(), post_ids.len());
        assert_eq!(
            &outcomes[..5],
            &[
                SearchOutcome::Allowed,
                SearchOutcome::Dropped {
                    reason: Some(vf_pb::SearchDropReason::SafeSearch)
                },
                SearchOutcome::Dropped {
                    reason: Some(vf_pb::SearchDropReason::Unspecified)
                },
                SearchOutcome::NotFound,
                SearchOutcome::Failed,
            ]
        );
        {
            let sent = requests.lock().unwrap();
            assert_eq!(sent.len(), 2);
            assert_eq!(sent[0].safety_level, SafetyLevel::SEARCH_TOP.0);
            assert_eq!(sent[0].search_context, Some(search_context.into_proto()));
        }
        assert_eq!(
            sr.series(),
            [
                "incr vf_client_filter_search_requests|outcome=completed",
                "observe_vm vf_client_filter_search_latency_ms",
            ]
        );

        let (no_filter_client, no_filter_server) = serve(UnimplementedStub, 1_000).await;
        let no_filter_sr = Arc::new(RecordingReceiver::default());
        let allowed = no_filter_client
            .with_stats(no_filter_sr.clone())
            .filter_search(
                SearchRequest {
                    safety_level: SafetyLevel::FILTER_NONE,
                    viewer_id: None,
                    post_ids: &[10, 11],
                    search_context: SearchContext::default(),
                },
                &tonic::metadata::MetadataMap::new(),
            )
            .await
            .unwrap();
        no_filter_server.abort();
        assert_eq!(
            allowed,
            vec![SearchOutcome::Allowed, SearchOutcome::Allowed]
        );
        assert!(no_filter_sr.series().is_empty());
    }

    #[tokio::test]
    async fn short_response_missing_outcome_rpc_error_and_deadline_fail() {
        let req = SearchRequest {
            safety_level: SafetyLevel::SEARCH_LATEST,
            viewer_id: Some(7),
            post_ids: &[10, 11],
            search_context: SearchContext::default(),
        };
        let meta = tonic::metadata::MetadataMap::new();

        let (client, server) = serve(
            AnswerStub {
                requests: Arc::default(),
                answer: |r| {
                    let mut out = by_post_id(r);
                    out.pop();
                    out
                },
            },
            1_000,
        )
        .await;
        let err = client.filter_search(req, &meta).await.unwrap_err();
        server.abort();
        assert_eq!(err.to_string(), "VF search count mismatch");

        let (client, server) = serve(
            AnswerStub {
                requests: Arc::default(),
                answer: |r| {
                    let mut out = by_post_id(r);
                    out[1].outcome = None;
                    out
                },
            },
            1_000,
        )
        .await;
        let err = client.filter_search(req, &meta).await.unwrap_err();
        server.abort();
        assert_eq!(err.to_string(), "missing VF search outcome");

        let (client, server) = serve(UnimplementedStub, 1_000).await;
        let sr = Arc::new(RecordingReceiver::default());
        let err = client
            .with_stats(sr.clone())
            .filter_search(req, &meta)
            .await
            .unwrap_err();
        server.abort();
        assert_eq!(
            err.downcast_ref::<Status>().map(Status::code),
            Some(tonic::Code::Unimplemented)
        );
        assert_eq!(
            sr.series(),
            [
                "incr vf_client_filter_search_batch_errors|code=other",
                "incr vf_client_filter_search_requests|outcome=failed",
                "observe_vm vf_client_filter_search_latency_ms",
            ]
        );

        let (client, server) = serve(HangStub, 50).await;
        let err = client.filter_search(req, &meta).await.unwrap_err();
        server.abort();
        assert_eq!(
            err.downcast_ref::<Status>().map(Status::code),
            Some(tonic::Code::DeadlineExceeded)
        );
    }
}
