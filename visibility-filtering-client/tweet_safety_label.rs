use crate::discovery::{
    build_vf_channel, env_override, visibility_tls_domain, VfChannel, VfChannelError,
    VfChannelParams, VfDiscovery, XdsTarget,
};
use crate::metrics::ClientRpc;
use crate::vf_client::make_vf_client;
use crate::vf_rpc::RpcCall;
use anyhow::anyhow;
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::time::Duration;
use tonic::codec::CompressionEncoding;
use tonic::{async_trait, Status};
use tracing::warn;
use xai_safety_label_store::types::SafetyLabelMap;
use xai_visibility_filtering_proto as vf_pb;
use xai_visibility_filtering_proto::safety_label_store_service_client::SafetyLabelStoreServiceClient;
use xai_visibility_filtering_proto::visibility_filtering_service_client::VisibilityFilteringServiceClient;
use xai_x_thrift::tweet_safety_label::{
    AgentTool, BotMakerAction, GrokAnnotationAction, GrokAnnotationSource, SafetyLabel,
    SafetyLabelSource, SafetyLabelType, ToolAction,
};

const DEFAULT_TIMEOUT_MS: u64 = 200;
const DEFAULT_MAX_BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(50).unwrap();

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SafetyLabelFailure {
    LookupFailed,
    BatchFailed,
}

#[derive(Clone, Debug, Default)]
pub struct SafetyLabelsBatch {
    pub labels: HashMap<u64, SafetyLabelMap>,
    pub failures: HashMap<u64, SafetyLabelFailure>,
}

#[async_trait]
pub trait TweetSafetyLabelClient: Send + Sync {
    async fn get_safety_labels(&self, tweet_ids: Vec<u64>) -> Result<SafetyLabelsBatch, Status>;
}

pub struct ProdTweetSafetyLabelClient {
    client: SafetyLabelsRpc,
    max_batch_size: NonZeroUsize,
    timeout: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SafetyLabelsBackend {
    Vf,
    Store,
}

#[derive(Clone)]
enum SafetyLabelsRpc {
    Vf(VisibilityFilteringServiceClient<VfChannel>),
    Store(SafetyLabelStoreServiceClient<VfChannel>),
}

impl SafetyLabelsRpc {
    fn new(backend: SafetyLabelsBackend, channel: VfChannel) -> Self {
        match backend {
            SafetyLabelsBackend::Vf => Self::Vf(make_vf_client(channel)),
            SafetyLabelsBackend::Store => Self::Store(
                SafetyLabelStoreServiceClient::new(channel)
                    .send_compressed(CompressionEncoding::Zstd)
                    .accept_compressed(CompressionEncoding::Zstd),
            ),
        }
    }

    async fn get_safety_labels(
        &mut self,
        request: tonic::Request<vf_pb::GetSafetyLabelsRequest>,
    ) -> Result<tonic::Response<vf_pb::GetSafetyLabelsResponse>, Status> {
        match self {
            Self::Vf(c) => c.get_safety_labels(request).await,
            Self::Store(c) => c.get_safety_labels(request).await,
        }
    }
}

const VF_SAFETY_LABELS_BACKEND_ENV: &str = "VF_SAFETY_LABELS_BACKEND";
const VF_SAFETY_LABELS_DISCOVERY_ENV: &str = "VF_SAFETY_LABELS_DISCOVERY";
const STORE_XDS_LISTENER_ENV: &str = "SAFETY_LABEL_STORE_CLIENT_XDS_LISTENER";
const STORE_TLS_NAME_ENV: &str = "SAFETY_LABEL_STORE_CLIENT_TLS_NAME";
const DEFAULT_STORE_XDS_LISTENER: &str = "xai-safety-label-store.prod.visibility:grpc";

fn channel_params(
    dc: &str,
    env: impl Fn(&str) -> Option<String>,
) -> Result<(SafetyLabelsBackend, VfChannelParams<'_>), VfChannelError> {
    let backend = match env(VF_SAFETY_LABELS_BACKEND_ENV)
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        None | Some("" | "vf") => SafetyLabelsBackend::Vf,
        Some("store") => SafetyLabelsBackend::Store,
        Some(other) => {
            return Err(VfChannelError::Config(anyhow!(
                "unknown {VF_SAFETY_LABELS_BACKEND_ENV} value {other:?}; expected vf or store"
            )));
        }
    };
    let discovery_env = env(VF_SAFETY_LABELS_DISCOVERY_ENV);
    let discovery_or = |default| {
        VfDiscovery::parse(
            VF_SAFETY_LABELS_DISCOVERY_ENV,
            discovery_env.as_deref(),
            default,
        )
    };
    let (name, discovery, xds) = match backend {
        SafetyLabelsBackend::Vf => (
            "vf-safety-labels",
            discovery_or(VfDiscovery::Wily),
            XdsTarget::vf(dc),
        ),
        SafetyLabelsBackend::Store => {
            if discovery_or(VfDiscovery::Xds) == VfDiscovery::Wily {
                return Err(VfChannelError::Config(anyhow!(
                    "{VF_SAFETY_LABELS_BACKEND_ENV}=store is reached only over xDS; \
                     unset {VF_SAFETY_LABELS_DISCOVERY_ENV} or set it to xds"
                )));
            }
            let store = XdsTarget {
                listener: env_override(
                    env(STORE_XDS_LISTENER_ENV).as_deref(),
                    DEFAULT_STORE_XDS_LISTENER.to_string(),
                ),
                tls_domain: env_override(
                    env(STORE_TLS_NAME_ENV).as_deref(),
                    visibility_tls_domain("xai-safety-label-store", dc),
                ),
            };
            ("safety-label-store", VfDiscovery::Xds, store)
        }
    };
    let params = VfChannelParams {
        name,
        dc,
        discovery,
        xds,
    };
    Ok((backend, params))
}

fn channel_error_to_status(e: VfChannelError) -> Status {
    match e {
        VfChannelError::Config(e) => Status::internal(format!("{e:#}")),
        VfChannelError::Connect(e) => Status::unavailable(format!("failed to connect: {e:#}")),
    }
}

impl ProdTweetSafetyLabelClient {
    pub async fn new(dc: &str) -> Result<Self, Status> {
        let (backend, params) =
            channel_params(dc, |name| std::env::var(name).ok()).map_err(channel_error_to_status)?;
        let channel = build_vf_channel(&params)
            .await
            .map_err(channel_error_to_status)?;
        Ok(Self {
            client: SafetyLabelsRpc::new(backend, channel),
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            timeout: Duration::from_millis(DEFAULT_TIMEOUT_MS),
        })
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout = if timeout_ms == 0 {
            Duration::from_millis(DEFAULT_TIMEOUT_MS)
        } else {
            Duration::from_millis(timeout_ms)
        };
        self
    }

    pub fn with_max_batch_size(mut self, size: usize) -> Self {
        self.max_batch_size = NonZeroUsize::new(size).unwrap_or(DEFAULT_MAX_BATCH_SIZE);
        self
    }
}

fn proto_to_safety_label(label: vf_pb::SafetyLabel) -> SafetyLabel {
    use xai_x_thrift::tweet_safety_label::PerspectivalUser;
    SafetyLabel {
        score: label.score.map(thrift::OrderedFloat::from),
        applicable_users: if label.applicable_users.is_empty() {
            None
        } else {
            Some(
                label
                    .applicable_users
                    .into_iter()
                    .map(PerspectivalUser::new)
                    .collect(),
            )
        },
        holdback_experiment: label.holdback_experiment,
        source: label.source,
        safety_label_source: label.safety_label_source.map(|src| match src {
            vf_pb::safety_label::SafetyLabelSource::BotmakerAction(a) => {
                SafetyLabelSource::BotMakerAction(BotMakerAction::new(a.rule_id))
            }
            vf_pb::safety_label::SafetyLabelSource::ToolAction(a) => SafetyLabelSource::ToolAction(
                ToolAction::new(AgentTool::from(a.agent_tool), a.actor_ldap),
            ),
            vf_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(a) => {
                SafetyLabelSource::GrokAnnotationAction(GrokAnnotationAction::new(
                    GrokAnnotationSource::from(a.source),
                ))
            }
        }),
        created_at_msec: label.created_at_msec,
        expires_at_msec: label.expires_at_msec,
        label_metadata: None,
        applicable_countries: if label.applicable_countries.is_empty() {
            None
        } else {
            Some(label.applicable_countries)
        },
    }
}

pub(crate) fn proto_to_safety_label_map(proto: vf_pb::SafetyLabelMap) -> SafetyLabelMap {
    proto
        .labels
        .into_iter()
        .map(|(type_id, label)| (SafetyLabelType::from(type_id), proto_to_safety_label(label)))
        .collect()
}

#[async_trait]
impl TweetSafetyLabelClient for ProdTweetSafetyLabelClient {
    async fn get_safety_labels(&self, tweet_ids: Vec<u64>) -> Result<SafetyLabelsBatch, Status> {
        if tweet_ids.is_empty() {
            return Ok(SafetyLabelsBatch::default());
        }

        let call = RpcCall::start(&ClientRpc::GET_SAFETY_LABELS, self.timeout);
        let batches = tweet_ids.chunks(self.max_batch_size.get());
        let responses = futures::future::join_all(batches.clone().map(|batch| {
            let mut client = self.client.clone();
            let call = &call;
            async move {
                let request = tonic::Request::new(vf_pb::GetSafetyLabelsRequest {
                    tweet_ids: batch.to_vec(),
                });
                call.send(request, |req| client.get_safety_labels(req))
                    .await
                    .map(|response| {
                        let labels = response
                            .results
                            .into_iter()
                            .map(|(id, proto)| (id, proto_to_safety_label_map(proto)))
                            .collect::<Vec<(u64, SafetyLabelMap)>>();
                        (labels, response.failed_ids)
                    })
            }
        }))
        .await;

        let mut labels = HashMap::with_capacity(tweet_ids.len());
        let mut failures = HashMap::new();
        for (i, (batch, response)) in batches.zip(responses).enumerate() {
            match response {
                Ok((answered, failed_ids)) => {
                    labels.extend(answered);
                    failures.extend(
                        failed_ids
                            .into_iter()
                            .map(|id| (id, SafetyLabelFailure::LookupFailed)),
                    );
                }
                Err(status) => {
                    warn!(batch = i, %status, "get_safety_labels batch failed");
                    failures.extend(
                        batch
                            .iter()
                            .map(|&id| (id, SafetyLabelFailure::BatchFailed)),
                    );
                }
            }
        }
        failures.retain(|id, _| !labels.contains_key(id));

        call.answered(failures.len());
        Ok(SafetyLabelsBatch { labels, failures })
    }
}

pub struct MockTweetSafetyLabelClient;

#[async_trait]
impl TweetSafetyLabelClient for MockTweetSafetyLabelClient {
    async fn get_safety_labels(&self, tweet_ids: Vec<u64>) -> Result<SafetyLabelsBatch, Status> {
        Ok(SafetyLabelsBatch {
            labels: tweet_ids
                .into_iter()
                .map(|id| (id, SafetyLabelMap::default()))
                .collect(),
            failures: HashMap::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::net::SocketAddr;
    use std::sync::Arc;
    use tokio::sync::Mutex;
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::service::Routes;
    use tonic::transport::Server;
    use tonic::{Request, Response};
    use xai_visibility_filtering_proto::safety_label_store_service_server::{
        SafetyLabelStoreService, SafetyLabelStoreServiceServer,
    };
    use xai_visibility_filtering_proto::visibility_filtering_service_server::{
        VisibilityFilteringService, VisibilityFilteringServiceServer,
    };

    #[derive(Clone, Default)]
    struct TestVisibilityFilteringService {
        requests: Arc<Mutex<Vec<Vec<u64>>>>,
        responses: Arc<Mutex<Vec<Result<vf_pb::GetSafetyLabelsResponse, Status>>>>,
        hang: bool,
    }

    #[tonic::async_trait]
    impl VisibilityFilteringService for TestVisibilityFilteringService {
        async fn get_safety_labels(
            &self,
            request: Request<vf_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
            if self.hang {
                std::future::pending::<()>().await;
            }
            let tweet_ids = request.into_inner().tweet_ids;
            self.requests.lock().await.push(tweet_ids.clone());

            let mut responses = self.responses.lock().await;
            if !responses.is_empty() {
                return responses.remove(0).map(Response::new);
            }

            let results = tweet_ids
                .into_iter()
                .map(|id| (id, vf_pb::SafetyLabelMap::default()))
                .collect();
            Ok(Response::new(vf_pb::GetSafetyLabelsResponse {
                results,
                failed_ids: Vec::new(),
            }))
        }
    }

    #[tonic::async_trait]
    impl SafetyLabelStoreService for TestVisibilityFilteringService {
        async fn get_safety_labels(
            &self,
            request: Request<vf_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
            VisibilityFilteringService::get_safety_labels(self, request).await
        }
    }

    async fn serve(routes: Routes) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let incoming = TcpListenerStream::new(listener);
        let handle = tokio::spawn(async move {
            Server::builder()
                .add_routes(routes)
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });
        (addr, handle)
    }

    async fn start_test_server(
        service: TestVisibilityFilteringService,
    ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        serve(Routes::new(
            VisibilityFilteringServiceServer::new(service)
                .accept_compressed(CompressionEncoding::Zstd)
                .send_compressed(CompressionEncoding::Zstd),
        ))
        .await
    }

    async fn test_client_for(
        backend: SafetyLabelsBackend,
        addr: SocketAddr,
    ) -> ProdTweetSafetyLabelClient {
        let endpoint = format!("http://{addr}");
        let channel = tonic::transport::Endpoint::from_shared(endpoint)
            .unwrap()
            .connect()
            .await
            .unwrap();
        client_over(backend, channel)
    }

    fn client_over(
        backend: SafetyLabelsBackend,
        channel: tonic::transport::Channel,
    ) -> ProdTweetSafetyLabelClient {
        ProdTweetSafetyLabelClient {
            client: SafetyLabelsRpc::new(backend, VfChannel::Wily(channel)),
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            timeout: Duration::from_millis(DEFAULT_TIMEOUT_MS),
        }
    }

    async fn test_client(addr: SocketAddr) -> ProdTweetSafetyLabelClient {
        test_client_for(SafetyLabelsBackend::Vf, addr).await
    }

    fn env_of<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    #[test]
    fn channel_params_pick_the_backend_discovery_and_target_from_env() {
        let vf_target = XdsTarget {
            listener: "xai-vf-service.prod.visibility:grpc".to_string(),
            tls_domain: "visibility.visibility-filtering-service.prod.atla.s2s.twttr.net"
                .to_string(),
        };
        for vars in [&[][..], &[("VF_SAFETY_LABELS_BACKEND", " VF ")][..]] {
            let (backend, params) = channel_params("atla", env_of(vars)).unwrap();
            assert_eq!(backend, SafetyLabelsBackend::Vf);
            assert_eq!(params.name, "vf-safety-labels");
            assert_eq!(params.discovery, VfDiscovery::Wily);
            assert_eq!(params.xds, vf_target);
        }
        let (_, params) =
            channel_params("atla", env_of(&[("VF_SAFETY_LABELS_DISCOVERY", "xds")])).unwrap();
        assert_eq!(params.discovery, VfDiscovery::Xds);

        for vars in [
            &[("VF_SAFETY_LABELS_BACKEND", "store")][..],
            &[
                ("VF_SAFETY_LABELS_BACKEND", "store"),
                ("VF_SAFETY_LABELS_DISCOVERY", "xds"),
                (
                    "VF_CLIENT_XDS_LISTENER",
                    "xai-vf-service.staging.visibility:grpc",
                ),
            ][..],
        ] {
            let (backend, params) = channel_params("pdxa", env_of(vars)).unwrap();
            assert_eq!(backend, SafetyLabelsBackend::Store);
            assert_eq!(params.name, "safety-label-store");
            assert_eq!(params.discovery, VfDiscovery::Xds);
            assert_eq!(
                params.xds,
                XdsTarget {
                    listener: "xai-safety-label-store.prod.visibility:grpc".to_string(),
                    tls_domain: "visibility.xai-safety-label-store.prod.pdxa.s2s.twttr.net"
                        .to_string(),
                }
            );
        }
        let store_overrides = XdsTarget {
            listener: "xai-safety-label-store.staging.visibility:grpc".to_string(),
            tls_domain: "visibility.xai-safety-label-store.staging.atla.s2s.twttr.net".to_string(),
        };
        let (_, params) = channel_params(
            "atla",
            env_of(&[
                ("VF_SAFETY_LABELS_BACKEND", "store"),
                (
                    "SAFETY_LABEL_STORE_CLIENT_XDS_LISTENER",
                    store_overrides.listener.as_str(),
                ),
                (
                    "SAFETY_LABEL_STORE_CLIENT_TLS_NAME",
                    store_overrides.tls_domain.as_str(),
                ),
            ]),
        )
        .unwrap();
        assert_eq!(params.xds, store_overrides);

        let Err(VfChannelError::Config(e)) =
            channel_params("atla", env_of(&[("VF_SAFETY_LABELS_BACKEND", "stroe")]))
        else {
            panic!("an unknown backend is a config error");
        };
        let message = format!("{e:#}");
        assert!(message.contains("VF_SAFETY_LABELS_BACKEND"), "{message}");
        assert!(message.contains("stroe"), "{message}");

        let Err(VfChannelError::Config(e)) = channel_params(
            "atla",
            env_of(&[
                ("VF_SAFETY_LABELS_BACKEND", "store"),
                ("VF_SAFETY_LABELS_DISCOVERY", "wily"),
            ]),
        ) else {
            panic!("the store is reached only over xDS");
        };
        assert!(format!("{e:#}").contains("xDS"), "{e:#}");
    }

    #[tokio::test]
    async fn store_backend_calls_safety_label_store_service() {
        let store = TestVisibilityFilteringService::default();
        let requests = store.requests.clone();
        let (addr, handle) = serve(Routes::new(
            SafetyLabelStoreServiceServer::new(store)
                .accept_compressed(CompressionEncoding::Zstd)
                .send_compressed(CompressionEncoding::Zstd),
        ))
        .await;
        let client = test_client_for(SafetyLabelsBackend::Store, addr).await;

        let result = client.get_safety_labels(vec![1, 2]).await.unwrap();

        assert_eq!(*requests.lock().await, vec![vec![1, 2]]);
        assert_eq!(result.labels.len(), 2);
        assert!(result.failures.is_empty());
        handle.abort();
    }

    #[test]
    fn proto_botmaker_action_to_thrift() {
        let proto = vf_pb::SafetyLabel {
            safety_label_source: Some(vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                vf_pb::BotmakerAction { rule_id: 42 },
            )),
            ..Default::default()
        };
        let label = proto_to_safety_label(proto);
        assert_eq!(
            label.safety_label_source,
            Some(SafetyLabelSource::BotMakerAction(BotMakerAction::new(42)))
        );
    }

    #[test]
    fn proto_tool_action_to_thrift() {
        let proto = vf_pb::SafetyLabel {
            safety_label_source: Some(vf_pb::safety_label::SafetyLabelSource::ToolAction(
                vf_pb::ToolAction {
                    agent_tool: 15,
                    actor_ldap: "someone".to_string(),
                },
            )),
            ..Default::default()
        };
        let label = proto_to_safety_label(proto);
        assert_eq!(
            label.safety_label_source,
            Some(SafetyLabelSource::ToolAction(ToolAction::new(
                AgentTool::BME,
                "someone".to_string(),
            )))
        );
    }

    #[test]
    fn proto_grok_annotation_action_to_thrift() {
        let proto = vf_pb::SafetyLabel {
            safety_label_source: Some(
                vf_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                    vf_pb::GrokAnnotationAction { source: 1 },
                ),
            ),
            ..Default::default()
        };
        let label = proto_to_safety_label(proto);
        assert_eq!(
            label.safety_label_source,
            Some(SafetyLabelSource::GrokAnnotationAction(
                GrokAnnotationAction::new(GrokAnnotationSource::GROX_PTOS)
            ))
        );
    }

    #[test]
    fn proto_no_source_to_thrift() {
        let proto = vf_pb::SafetyLabel::default();
        let label = proto_to_safety_label(proto);
        assert_eq!(label.safety_label_source, None);
    }

    #[test]
    fn proto_label_map_converts_every_field() {
        use xai_x_thrift::tweet_safety_label::PerspectivalUser;
        let full = vf_pb::SafetyLabel {
            score: Some(0.75),
            applicable_users: vec![7, 8],
            holdback_experiment: Some(true),
            source: Some("model".to_string()),
            created_at_msec: Some(100),
            expires_at_msec: Some(200),
            applicable_countries: vec!["us".to_string(), "de".to_string()],
            safety_label_source: Some(vf_pb::safety_label::SafetyLabelSource::ToolAction(
                vf_pb::ToolAction {
                    agent_tool: 15,
                    actor_ldap: "someone".to_string(),
                },
            )),
        };
        let proto = vf_pb::SafetyLabelMap {
            labels: HashMap::from([(1, full), (2, vf_pb::SafetyLabel::default())]),
        };

        let map = proto_to_safety_label_map(proto);

        assert_eq!(
            map,
            SafetyLabelMap::from([
                (
                    SafetyLabelType::from(1),
                    SafetyLabel {
                        score: Some(thrift::OrderedFloat::from(0.75)),
                        applicable_users: Some(vec![
                            PerspectivalUser::new(7),
                            PerspectivalUser::new(8),
                        ]),
                        holdback_experiment: Some(true),
                        source: Some("model".to_string()),
                        safety_label_source: Some(SafetyLabelSource::ToolAction(ToolAction::new(
                            AgentTool::BME,
                            "someone".to_string(),
                        ))),
                        created_at_msec: Some(100),
                        expires_at_msec: Some(200),
                        label_metadata: None,
                        applicable_countries: Some(vec!["us".to_string(), "de".to_string()]),
                    }
                ),
                (SafetyLabelType::from(2), SafetyLabel::default()),
            ])
        );
    }

    #[tokio::test]
    async fn get_safety_labels_returns_empty_map_for_empty_input() {
        let service = TestVisibilityFilteringService::default();
        let requests = service.requests.clone();
        let (addr, handle) = start_test_server(service).await;
        let client = test_client(addr).await;

        let result = client.get_safety_labels(vec![]).await.unwrap();

        assert!(result.labels.is_empty());
        assert!(result.failures.is_empty());
        assert!(requests.lock().await.is_empty());
        handle.abort();
    }

    #[tokio::test]
    async fn get_safety_labels_uses_custom_batch_size() {
        let service = TestVisibilityFilteringService::default();
        let requests = service.requests.clone();
        let (addr, handle) = start_test_server(service).await;
        let client = test_client(addr).await.with_max_batch_size(3);

        let tweet_ids: Vec<u64> = (1..=10).collect();
        let result = client.get_safety_labels(tweet_ids.clone()).await.unwrap();

        let requests = requests.lock().await.clone();
        let request_sets: HashSet<Vec<u64>> = requests.into_iter().collect();
        let expected_sets: HashSet<Vec<u64>> =
            [vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9], vec![10]]
                .into_iter()
                .collect();

        assert_eq!(request_sets, expected_sets);
        assert_eq!(result.labels.len(), tweet_ids.len());
        assert!(result.failures.is_empty());
        for id in tweet_ids {
            assert!(result.labels.contains_key(&id));
        }
        handle.abort();
    }

    #[tokio::test]
    async fn with_max_batch_size_zero_falls_back_to_default_batch_size() {
        let service = TestVisibilityFilteringService::default();
        let requests = service.requests.clone();
        let (addr, handle) = start_test_server(service).await;
        let client = test_client(addr).await.with_max_batch_size(0);

        let tweet_ids: Vec<u64> = (1..=(DEFAULT_MAX_BATCH_SIZE.get() as u64 + 1)).collect();
        let result = client.get_safety_labels(tweet_ids.clone()).await.unwrap();

        let requests = requests.lock().await.clone();
        let request_sets: HashSet<Vec<u64>> = requests.into_iter().collect();
        let expected_sets: HashSet<Vec<u64>> = [
            (1..=DEFAULT_MAX_BATCH_SIZE.get() as u64).collect(),
            vec![DEFAULT_MAX_BATCH_SIZE.get() as u64 + 1],
        ]
        .into_iter()
        .collect();

        assert_eq!(request_sets, expected_sets);
        assert_eq!(result.labels.len(), tweet_ids.len());
        assert!(result.failures.is_empty());
        for id in tweet_ids {
            assert!(result.labels.contains_key(&id));
        }
        handle.abort();
    }

    #[tokio::test]
    async fn get_safety_labels_marks_transport_failed_batch_ids() {
        let service = TestVisibilityFilteringService {
            responses: Arc::new(Mutex::new(vec![Err(Status::unavailable("vf down"))])),
            ..Default::default()
        };
        let (addr, handle) = start_test_server(service).await;
        let client = test_client(addr).await;

        let result = client.get_safety_labels(vec![1, 2]).await.unwrap();

        assert!(result.labels.is_empty());
        assert_eq!(
            result.failures,
            HashMap::from([
                (1, SafetyLabelFailure::BatchFailed),
                (2, SafetyLabelFailure::BatchFailed),
            ])
        );
        handle.abort();
    }

    #[tokio::test]
    async fn a_batch_waiting_for_an_endpoint_fails_at_the_client_deadline() {
        let (channel, _endpoints) = tonic::transport::Channel::balance_channel::<u8>(1);
        let client = client_over(SafetyLabelsBackend::Vf, channel).with_timeout_ms(50);

        let result =
            tokio::time::timeout(Duration::from_secs(5), client.get_safety_labels(vec![1, 2]))
                .await
                .expect("the client deadline bounds a batch")
                .unwrap();

        assert!(result.labels.is_empty());
        assert_eq!(
            result.failures,
            HashMap::from([
                (1, SafetyLabelFailure::BatchFailed),
                (2, SafetyLabelFailure::BatchFailed),
            ])
        );
    }

    #[tokio::test]
    async fn get_safety_labels_marks_batch_failed_when_rpc_exceeds_timeout() {
        let (addr, handle) = start_test_server(TestVisibilityFilteringService {
            hang: true,
            ..Default::default()
        })
        .await;
        let client = test_client(addr).await.with_timeout_ms(50);

        let result = client.get_safety_labels(vec![1, 2]).await.unwrap();
        handle.abort();

        assert!(result.labels.is_empty());
        assert_eq!(
            result.failures,
            HashMap::from([
                (1, SafetyLabelFailure::BatchFailed),
                (2, SafetyLabelFailure::BatchFailed),
            ])
        );
    }

    #[tokio::test]
    async fn an_id_labelled_by_one_batch_is_not_failed_by_another() {
        let service = TestVisibilityFilteringService {
            responses: Arc::new(Mutex::new(vec![Err(Status::unavailable("vf down"))])),
            ..Default::default()
        };
        let (addr, handle) = start_test_server(service).await;
        let client = test_client(addr).await.with_max_batch_size(1);

        let result = client.get_safety_labels(vec![1, 1]).await.unwrap();

        assert!(result.labels.contains_key(&1));
        assert!(result.failures.is_empty());
        handle.abort();
    }

    #[tokio::test]
    async fn get_safety_labels_merges_batches() {
        let service = TestVisibilityFilteringService {
            responses: Arc::new(Mutex::new(vec![
                Ok(vf_pb::GetSafetyLabelsResponse {
                    results: HashMap::from([(1, vf_pb::SafetyLabelMap::default())]),
                    failed_ids: vec![2],
                }),
                Ok(vf_pb::GetSafetyLabelsResponse {
                    results: HashMap::from([(3, vf_pb::SafetyLabelMap::default())]),
                    failed_ids: vec![4],
                }),
            ])),
            ..Default::default()
        };
        let (addr, handle) = start_test_server(service).await;
        let client = test_client(addr).await.with_max_batch_size(2);

        let result = client.get_safety_labels(vec![1, 2, 3, 4]).await.unwrap();

        assert_eq!(result.labels.len(), 2);
        assert!(result.labels.contains_key(&1));
        assert!(result.labels.contains_key(&3));
        assert_eq!(
            result.failures,
            HashMap::from([
                (2, SafetyLabelFailure::LookupFailed),
                (4, SafetyLabelFailure::LookupFailed),
            ])
        );
        handle.abort();
    }
}
