use tokio::sync::watch;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::codec::CompressionEncoding;
use tonic::transport::Server;
use xai_visibility_filtering_proto::visibility_filtering_service_server::{
    VisibilityFilteringService, VisibilityFilteringServiceServer,
};
use xai_x_rpc::balanced_channel::{LbPolicy, LoadBalancedChannel};
use xai_x_rpc::endpoint_source::{Endpoint, EndpointSource};
use xai_x_rpc::retry::RetryConfig;

use crate::vf_client::XaiVfClient;

struct FixedEndpoints(watch::Receiver<Vec<Endpoint>>);

impl EndpointSource for FixedEndpoints {
    fn watch(self) -> watch::Receiver<Vec<Endpoint>> {
        self.0
    }
}

pub(crate) async fn serve_xds_stub<S: VisibilityFilteringService>(
    stub: S,
    timeout_ms: u64,
) -> (
    XaiVfClient,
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
    let client = XaiVfClient::from_xds_channel(channel, timeout_ms);
    (client, server)
}
