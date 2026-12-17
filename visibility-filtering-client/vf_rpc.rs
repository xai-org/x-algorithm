use anyhow::Result;
use tonic::codec::CompressionEncoding;
use xai_visibility_filtering_proto::visibility_filtering_service_client::VisibilityFilteringServiceClient;

pub(crate) use xai_visibility_common::client_rpc::{
    build_channel as build_vf_channel, env_override, visibility_tls_domain, CallConfig,
    ChannelError as VfChannelError, ChannelParams as VfChannelParams, ClientRpc,
    VisibilityChannel as VfChannel,
};
#[cfg(test)]
pub(crate) use xai_visibility_common::client_rpc::{
    grpc_timeout_expired, RpcCall, EVALUATION_DEADLINE_EXCEEDED,
};

pub(crate) const DEFAULT_VF_TIMEOUT_MS: u64 = 400;

const DEFAULT_VF_XDS_LISTENER: &str = "xai-vf-service.prod.visibility:grpc";
const VF_XDS_LISTENER_ENV: &str = "VF_CLIENT_XDS_LISTENER";

pub(crate) const FILTER_TWEETS: ClientRpc = ClientRpc {
    requests: "vf_client_filter_tweets_requests",
    latency_ms: "vf_client_filter_tweets_latency_ms",
    batch_errors: "vf_client_filter_tweets_batch_errors",
    batch_latency_ms: None,
    failed_tweets: Some("vf_client_filter_tweets_failed_tweets"),
};

pub(crate) const EVALUATE_TWEETS: ClientRpc = ClientRpc {
    requests: "vf_client_evaluate_tweets_requests",
    latency_ms: "vf_client_evaluate_tweets_latency_ms",
    batch_errors: "vf_client_evaluate_tweets_batch_errors",
    batch_latency_ms: None,
    failed_tweets: None,
};

pub(crate) const FILTER_NOTIFICATIONS: ClientRpc = ClientRpc {
    requests: "vf_client_filter_notifications_requests",
    latency_ms: "vf_client_filter_notifications_latency_ms",
    batch_errors: "vf_client_filter_notifications_batch_errors",
    batch_latency_ms: None,
    failed_tweets: None,
};

pub(crate) const FILTER_SEARCH: ClientRpc = ClientRpc {
    requests: "vf_client_filter_search_requests",
    latency_ms: "vf_client_filter_search_latency_ms",
    batch_errors: "vf_client_filter_search_batch_errors",
    batch_latency_ms: None,
    failed_tweets: None,
};

fn vf_xds_listener(override_value: Option<&str>) -> String {
    env_override(override_value, DEFAULT_VF_XDS_LISTENER.to_owned())
}

pub(crate) fn vf_channel_params(name: &'static str, dc: &str) -> VfChannelParams {
    VfChannelParams {
        name,
        listener: vf_xds_listener(std::env::var(VF_XDS_LISTENER_ENV).ok().as_deref()),
        tls_domain: visibility_tls_domain("visibility-filtering-service", dc),
    }
}

pub(crate) fn make_vf_client(channel: VfChannel) -> VisibilityFilteringServiceClient<VfChannel> {
    VisibilityFilteringServiceClient::new(channel)
        .send_compressed(CompressionEncoding::Zstd)
        .accept_compressed(CompressionEncoding::Zstd)
}

pub(crate) async fn connect_vf_client(
    params: &VfChannelParams,
) -> Result<VisibilityFilteringServiceClient<VfChannel>> {
    let channel = build_vf_channel(params).await.map_err(|e| match e {
        VfChannelError::Config(e) | VfChannelError::Connect(e) => e,
    })?;
    Ok(make_vf_client(channel))
}

pub(crate) fn decode_exact<In, Out>(
    expected: usize,
    items: Vec<In>,
    count_err: &str,
    decode: impl FnMut(In) -> Result<Out>,
) -> Result<Vec<Out>> {
    anyhow::ensure!(items.len() == expected, "{count_err}");
    items.into_iter().map(decode).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xds_listener_matches_live_registration() {
        assert_eq!(
            DEFAULT_VF_XDS_LISTENER,
            "xai-vf-service.prod.visibility:grpc"
        );
        assert_eq!(vf_xds_listener(None), DEFAULT_VF_XDS_LISTENER);
        assert_eq!(vf_xds_listener(Some("")), DEFAULT_VF_XDS_LISTENER);
        assert_eq!(vf_xds_listener(Some("  ")), DEFAULT_VF_XDS_LISTENER);
    }

    #[test]
    fn xds_listener_override() {
        assert_eq!(
            vf_xds_listener(Some("xai-vf-service.staging.visibility:grpc")),
            "xai-vf-service.staging.visibility:grpc"
        );
    }

    #[tokio::test]
    async fn send_normalizes_tonic_timeout_expired_to_deadline_exceeded() {
        use std::sync::Arc;
        use std::time::Duration;
        use tokio_stream::wrappers::TcpListenerStream;
        use tonic::transport::Server;
        use xai_stats_receiver::StatsReceiverExt;
        use xai_visibility_common::testing::Recording;
        use xai_visibility_filtering_proto as vf_pb;
        use xai_visibility_filtering_proto::visibility_filtering_service_server::{
            VisibilityFilteringService, VisibilityFilteringServiceServer,
        };

        struct HangService;

        #[tonic::async_trait]
        impl VisibilityFilteringService for HangService {
            async fn evaluate_tweets(
                &self,
                _: tonic::Request<vf_pb::EvaluateTweetsRequest>,
            ) -> Result<tonic::Response<vf_pb::EvaluateTweetsResponse>, tonic::Status> {
                std::future::pending().await
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(
            Server::builder()
                .add_service(VisibilityFilteringServiceServer::new(HangService))
                .serve_with_incoming(TcpListenerStream::new(listener)),
        );
        let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut rpc = tonic::Request::new(vf_pb::EvaluateTweetsRequest::default());
        rpc.set_timeout(Duration::from_millis(10));
        let timeout_status = VisibilityFilteringServiceClient::new(channel)
            .evaluate_tweets(rpc)
            .await
            .unwrap_err();
        server.abort();
        assert_eq!(timeout_status.code(), tonic::Code::Cancelled);
        assert!(grpc_timeout_expired(&timeout_status));

        let sr = Arc::new(Recording::default());
        let call = RpcCall::with_receiver(
            &FILTER_TWEETS,
            Some(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>),
            Duration::from_secs(5),
        );
        let err = call
            .send(tonic::Request::new(()), |_| async {
                Err::<tonic::Response<()>, _>(timeout_status)
            })
            .await
            .unwrap_err();
        let plain_cancel = call
            .send(tonic::Request::new(()), |_| async {
                Err::<tonic::Response<()>, _>(tonic::Status::cancelled("caller aborted"))
            })
            .await
            .unwrap_err();
        call.answered(2);

        assert_eq!(err.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(err.message(), EVALUATION_DEADLINE_EXCEEDED);
        assert_eq!(plain_cancel.code(), tonic::Code::Cancelled);
        assert_eq!(plain_cancel.message(), "caller aborted");
        let errors = sr.take("vf_client_filter_tweets_batch_errors");
        assert_eq!(
            errors
                .iter()
                .filter(|sample| sample.label("code") == Some("deadline_exceeded"))
                .count(),
            1
        );
        assert_eq!(
            errors
                .iter()
                .filter(|sample| sample.label("code") == Some("cancelled"))
                .count(),
            1
        );
    }
}
