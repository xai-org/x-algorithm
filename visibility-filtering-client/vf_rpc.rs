use std::time::{Duration, Instant};

use crate::metrics::{ClientRpc, RequestMetrics};

pub(crate) const EVALUATION_DEADLINE_EXCEEDED: &str = "VF evaluation deadline exceeded";

pub(crate) struct RpcCall {
    timeout: Duration,
    deadline: tokio::time::Instant,
    metrics: RequestMetrics,
}

impl RpcCall {
    pub(crate) fn start(rpc: &'static ClientRpc, timeout: Duration) -> Self {
        Self::with_metrics(RequestMetrics::start(rpc), timeout)
    }

    pub(crate) fn with_metrics(metrics: RequestMetrics, timeout: Duration) -> Self {
        Self {
            timeout,
            deadline: tokio::time::Instant::now() + timeout,
            metrics,
        }
    }

    pub(crate) async fn send<Req, Resp, Fut>(
        &self,
        mut request: tonic::Request<Req>,
        call: impl FnOnce(tonic::Request<Req>) -> Fut,
    ) -> Result<Resp, tonic::Status>
    where
        Fut: Future<Output = Result<tonic::Response<Resp>, tonic::Status>>,
    {
        request.set_timeout(self.timeout);
        let start = Instant::now();
        let response = tokio::time::timeout_at(self.deadline, call(request))
            .await
            .unwrap_or_else(|_| {
                Err(tonic::Status::deadline_exceeded(
                    EVALUATION_DEADLINE_EXCEEDED,
                ))
            })
            .map_err(timeout_as_deadline_exceeded);
        self.metrics.batch(start.elapsed(), response.as_ref().err());
        response.map(tonic::Response::into_inner)
    }

    pub(crate) fn finish<T, E>(mut self, result: Result<T, E>) -> Result<T, E> {
        match &result {
            Ok(_) => self.metrics.answered(0),
            Err(_) => self.metrics.failed(),
        }
        result
    }

    pub(crate) fn answered(mut self, failed_ids: usize) {
        self.metrics.answered(failed_ids);
    }
}

fn timeout_as_deadline_exceeded(status: tonic::Status) -> tonic::Status {
    if grpc_timeout_expired(&status) {
        tonic::Status::deadline_exceeded(EVALUATION_DEADLINE_EXCEEDED)
    } else {
        status
    }
}

pub(crate) fn grpc_timeout_expired(status: &tonic::Status) -> bool {
    let mut source = std::error::Error::source(status);
    while let Some(err) = source {
        if err.is::<tonic::TimeoutExpired>() {
            return true;
        }
        source = err.source();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::RecordingReceiver;
    use std::sync::Arc;

    #[tokio::test]
    async fn local_deadline_expiry_records_batch_metric_and_sets_grpc_timeout() {
        let sr = Arc::new(RecordingReceiver::default());
        let call = RpcCall::with_metrics(
            RequestMetrics::with_receiver(&ClientRpc::GET_SAFETY_LABELS, Some(sr.clone())),
            Duration::from_millis(20),
        );

        let mut saw_timeout = None;
        let err = call
            .send(tonic::Request::new(()), |req| {
                saw_timeout = req.metadata().get("grpc-timeout").cloned();
                std::future::pending::<Result<tonic::Response<()>, tonic::Status>>()
            })
            .await
            .unwrap_err();
        call.answered(1);

        assert_eq!(saw_timeout.unwrap(), "20000000n");
        assert_eq!(err.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(err.message(), EVALUATION_DEADLINE_EXCEEDED);
        assert_eq!(
            sr.series(),
            [
                "incr vf_client_get_safety_labels_batch_errors|code=deadline_exceeded",
                "incr vf_client_get_safety_labels_failed_tweets",
                "incr vf_client_get_safety_labels_requests|outcome=degraded",
                "observe_vm vf_client_get_safety_labels_batch_latency_ms|result=error",
                "observe_vm vf_client_get_safety_labels_latency_ms",
            ]
        );
    }

    #[tokio::test]
    async fn send_normalizes_tonic_timeout_expired_to_deadline_exceeded() {
        use tokio_stream::wrappers::TcpListenerStream;
        use tonic::transport::Server;
        use xai_visibility_filtering_proto as vf_pb;
        use xai_visibility_filtering_proto::visibility_filtering_service_client::VisibilityFilteringServiceClient;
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

        let sr = Arc::new(RecordingReceiver::default());
        let call = RpcCall::with_metrics(
            RequestMetrics::with_receiver(&ClientRpc::FILTER_TWEETS, Some(sr.clone())),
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
        assert_eq!(
            sr.counter("vf_client_filter_tweets_batch_errors|code=deadline_exceeded"),
            1
        );
        assert_eq!(
            sr.counter("vf_client_filter_tweets_batch_errors|code=cancelled"),
            1
        );
    }
}
