use std::time::Duration;
use std::time::Instant;
use tonic::codec::CompressionEncoding;
use tonic::{async_trait, Status};
use tracing::info;
use xai_candidate_pipeline::component_library::utils::SuccessRateRouter;
use xai_recsys_proto::{
    user_action_aggregation_service_client::UserActionAggregationServiceClient,
    FetchAggregatedUserActionRequest, FetchAggregatedUserActionRequests, ResponseFormat,
    UaasModelType, UaasProductSurface, UserActionAggregationType, UserActionSequence,
    UserActionSequenceSourceDataType,
};
use xai_stats_receiver::{global_stats_receiver, HistogramBuckets};
use xai_x_rpc::balanced_channel::{LbPolicy, LoadBalancedChannel};
use xai_x_rpc::grpc_client::{ChannelBuilder, TlsMode};
use xai_x_rpc::xds_endpoint_source::XdsEndpointSource;
use xai_xds_client::{StartFrom, XdsClient};

pub struct AggregatedSequenceResult {
    pub sequence: UserActionSequence,
    pub columnar_bytes: Option<bytes::Bytes>,
}

const TIMEOUT_MS: u64 = 200;
const MAX_RETRIES: u32 = 1;
const METRIC_NAME: &str = "UserActionAggregationClient.fetch";

const UAS_XDS_LISTENER: &str = "recsys-user-action-aggregation.prod.recsys-infra:grpc";
const UAS_XDS_APERTURE_SIZE: usize = 16;
const XDS_BUILD_TIMEOUT: Duration = Duration::from_secs(30);

type XdsUasClient = UserActionAggregationServiceClient<LoadBalancedChannel>;

fn uas_xds_eds_resource(dc: &str) -> String {
    format!(
        "xdstp://discovery-{dc}/envoy.config.endpoint.v3.ClusterLoadAssignment/{UAS_XDS_LISTENER}"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UserActionsCluster {
    Atla,
    Pdxa,
}

impl UserActionsCluster {
    pub const ALL: &[UserActionsCluster] = &[Self::Atla, Self::Pdxa];

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|c| c.dc().eq_ignore_ascii_case(s))
    }

    pub fn dc(&self) -> &'static str {
        match self {
            Self::Atla => "atla",
            Self::Pdxa => "pdxa",
        }
    }

    pub fn peer(&self) -> Self {
        match self {
            Self::Atla => Self::Pdxa,
            Self::Pdxa => Self::Atla,
        }
    }
}

struct XdsClients {
    local_cluster: UserActionsCluster,
    local: XdsUasClient,
    remote: XdsUasClient,
    router: SuccessRateRouter<UserActionsCluster>,
}

impl XdsClients {
    fn pick(&self, requested: Option<UserActionsCluster>) -> (UserActionsCluster, &XdsUasClient) {
        let target = self.router.route(requested.unwrap_or(self.local_cluster));
        if target == self.local_cluster {
            (target, &self.local)
        } else {
            (target, &self.remote)
        }
    }
}

#[async_trait]
pub trait UserActionAggregationClient {
    async fn fetch_aggregated_sequence(
        &self,
        cluster: Option<UserActionsCluster>,
        user_id: u64,
        window_time_ms: u32,
        max_sequence_length: u32,
        aggregation_type: UserActionAggregationType,
        source_data_type: UserActionSequenceSourceDataType,
        response_format: ResponseFormat,
        request_id: Option<i64>,
        model_type: UaasModelType,
    ) -> Result<AggregatedSequenceResult, Status>;
}

pub struct ProdUserActionAggregationClient {
    xds: XdsClients,
}

impl ProdUserActionAggregationClient {
    pub async fn new() -> Result<Self, Status> {
        let dc = std::env::var("DATACENTER").unwrap_or_default();
        let local_cluster = UserActionsCluster::parse(&dc).ok_or_else(|| {
            Status::failed_precondition(format!(
                "UAS client: DATACENTER must be atla or pdxa, got {dc:?}"
            ))
        })?;
        let (local, remote) = tokio::try_join!(
            Self::build_xds_client(StartFrom::Lds(UAS_XDS_LISTENER.to_string())),
            Self::build_xds_client(StartFrom::Eds(uas_xds_eds_resource(
                local_cluster.peer().dc()
            ))),
        )?;

        Ok(Self {
            xds: XdsClients {
                local_cluster,
                local,
                remote,
                router: SuccessRateRouter::new(local_cluster, local_cluster.peer()),
            },
        })
    }

    async fn build_xds_client(start_from: StartFrom) -> Result<XdsUasClient, Status> {
        let resource = start_from.resource_name().to_string();
        tokio::time::timeout(XDS_BUILD_TIMEOUT, Self::build_xds_channel(start_from))
            .await
            .map_err(|_| {
                Status::deadline_exceeded(format!(
                    "UAS XDS: {resource} not ready after {XDS_BUILD_TIMEOUT:?}"
                ))
            })?
    }

    async fn build_xds_channel(start_from: StartFrom) -> Result<XdsUasClient, Status> {
        let resource = start_from.resource_name().to_string();
        info!(
            %resource,
            aperture_size = UAS_XDS_APERTURE_SIZE,
            lb_policy = "penalized_peak_ewma",
            "UAS client: building XDS channel"
        );

        let xds_client = XdsClient::from_bootstrap()
            .map_err(|e| {
                Status::failed_precondition(format!("UAS XDS: bootstrap not available: {e}"))
            })?
            .start_from(start_from)
            .build()
            .await
            .map_err(|e| {
                Status::unavailable(format!("UAS XDS: failed to build XDS client: {e}"))
            })?;

        let source = XdsEndpointSource::new(xds_client);

        let channel = ChannelBuilder::new("user-action-aggregation-xds")
            .tls(TlsMode::Plaintext)
            .request_timeout(Duration::from_millis(TIMEOUT_MS))
            .endpoint_source(source)
            .aperture(UAS_XDS_APERTURE_SIZE)
            .deterministic()
            .build_load_balanced(LbPolicy::penalized_peak_ewma())
            .await
            .map_err(|e| Status::unavailable(format!("UAS XDS: failed to build channel: {e}")))?;

        let client = UserActionAggregationServiceClient::new(channel)
            .send_compressed(CompressionEncoding::Zstd)
            .accept_compressed(CompressionEncoding::Zstd);

        Self::warm_connection(&client).await;
        info!(%resource, "UAS XDS: channel ready");
        Ok(client)
    }

    async fn warm_connection(client: &XdsUasClient) {
        let request = FetchAggregatedUserActionRequests {
            requests: vec![FetchAggregatedUserActionRequest {
                user_id: 0,
                window_time_ms: 1,
                max_sequence_length: 1,
                aggregation_type: UserActionAggregationType::Dense as i32,
                source_data_type: UserActionSequenceSourceDataType::Arrow as i32,
                response_format: ResponseFormat::Proto as i32,
                ..Default::default()
            }],
            client_id: "xai-home-mixer-warmup".to_string(),
            model_type: UaasModelType::Unspecified as i32,
            product_surface: UaasProductSurface::Home as i32,
            ..Default::default()
        };

        let start = Instant::now();
        match client.clone().fetch_aggregated_user_actions(request).await {
            Ok(_) => {
                info!(
                    latency_ms = start.elapsed().as_millis() as u64,
                    "UAS XDS: warmup request succeeded"
                );
            }
            Err(e) => {
                tracing::warn!(
                    latency_ms = start.elapsed().as_millis() as u64,
                    error = %e,
                    "UAS XDS: warmup request failed (non-fatal)"
                );
            }
        }
    }

    fn record_stats(cluster: UserActionsCluster, success: bool, latency_ms: f64) {
        if let Some(receiver) = global_stats_receiver() {
            let cluster_label = format!("{:?}", cluster);
            let result_label = if success { "success" } else { "failure" };
            let scope = [
                ("user_actions_cluster", cluster_label.as_str()),
                ("result", result_label),
            ];
            receiver.incr(METRIC_NAME, &scope, 1);
            receiver.observe(
                METRIC_NAME,
                &[("user_actions_cluster", cluster_label.as_str())],
                latency_ms,
                HistogramBuckets::Bucket500To1000,
            );
        }
    }
}

#[async_trait]
impl UserActionAggregationClient for ProdUserActionAggregationClient {
    async fn fetch_aggregated_sequence(
        &self,
        cluster: Option<UserActionsCluster>,
        user_id: u64,
        window_time_ms: u32,
        max_sequence_length: u32,
        aggregation_type: UserActionAggregationType,
        source_data_type: UserActionSequenceSourceDataType,
        response_format: ResponseFormat,
        request_id: Option<i64>,
        model_type: UaasModelType,
    ) -> Result<AggregatedSequenceResult, Status> {
        let (cluster, client) = self.xds.pick(cluster);

        let request = FetchAggregatedUserActionRequests {
            requests: vec![FetchAggregatedUserActionRequest {
                user_id: user_id as i64,
                window_time_ms,
                aggregation_type: aggregation_type as i32,
                max_sequence_length,
                source_data_type: source_data_type as i32,
                response_format: response_format as i32,
                request_id,
                seed_post_id: None,
                client_video_watches: Vec::new(),
            }],
            client_id: "xai-home-mixer".to_string(),
            model_type: model_type as i32,
            product_surface: UaasProductSurface::Home as i32,
            ..Default::default()
        };

        let mut last_err = None;
        for attempt in 0..=MAX_RETRIES {
            let start = Instant::now();
            let result = client
                .clone()
                .fetch_aggregated_user_actions(request.clone())
                .await
                .map(|response| response.into_inner());
            let latency_ms = start.elapsed().as_millis() as f64;

            self.xds.router.record(cluster, result.is_ok());
            Self::record_stats(cluster, result.is_ok(), latency_ms);

            match result {
                Ok(mut response) => {
                    let columnar_bytes = match response_format {
                        ResponseFormat::Arrow => {
                            response.columnar_sequences.pop().filter(|b| !b.is_empty())
                        }
                        _ => None,
                    };
                    let sequence = response.sequences.into_iter().next().unwrap_or_default();
                    return Ok(AggregatedSequenceResult {
                        sequence,
                        columnar_bytes,
                    });
                }
                Err(e) => {
                    tracing::warn!(
                        attempt = attempt + 1,
                        max_retries = MAX_RETRIES,
                        error = %e,
                        "UserActionAggregationClient fetch failed, {}",
                        if attempt < MAX_RETRIES { "retrying" } else { "no more retries" }
                    );
                    last_err = Some(e);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| Status::internal("All retries exhausted")))
    }
}

pub struct MockUserActionAggregationClient;

#[async_trait]
impl UserActionAggregationClient for MockUserActionAggregationClient {
    async fn fetch_aggregated_sequence(
        &self,
        _cluster: Option<UserActionsCluster>,
        _user_id: u64,
        _window_time_ms: u32,
        _max_sequence_length: u32,
        _aggregation_type: UserActionAggregationType,
        _source_data_type: UserActionSequenceSourceDataType,
        _response_format: ResponseFormat,
        _request_id: Option<i64>,
        _model_type: UaasModelType,
    ) -> Result<AggregatedSequenceResult, Status> {
        Ok(AggregatedSequenceResult {
            sequence: UserActionSequence::default(),
            columnar_bytes: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_parse_from_dc_names() {
        assert_eq!(
            UserActionsCluster::parse("atla"),
            Some(UserActionsCluster::Atla)
        );
        assert_eq!(
            UserActionsCluster::parse("PDXA"),
            Some(UserActionsCluster::Pdxa)
        );
        assert_eq!(UserActionsCluster::parse("sjc"), None);
        assert_eq!(UserActionsCluster::parse(""), None);
        assert_eq!(UserActionsCluster::Atla.peer().dc(), "pdxa");
        assert_eq!(UserActionsCluster::Pdxa.peer().dc(), "atla");
    }

    #[test]
    fn remote_eds_resource_names_the_peer_authority() {
        assert_eq!(
            uas_xds_eds_resource("pdxa"),
            "xdstp://discovery-pdxa/envoy.config.endpoint.v3.ClusterLoadAssignment/recsys-user-action-aggregation.prod.recsys-infra:grpc"
        );
    }
}
