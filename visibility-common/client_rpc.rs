use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use futures::TryFutureExt as _;
use futures::future::{Either, ErrInto};
use tonic::body::Body;
use tonic::codegen::{Service, StdError, http};
use tonic::transport::Channel;
use tracing::{info, warn};
use xai_stats_receiver::{StatsReceiverExt, global_stats_receiver};
use xai_x_rpc::balanced_channel::{LbPolicy, LoadBalancedChannel};
use xai_x_rpc::grpc_client::{ChannelBuilder, TlsMode};
use xai_x_rpc::retry::{RetryConfig, RetryingChannel};
use xai_x_rpc::timed_buffer::DEFAULT_BUFFER_MAX_WAIT;
use xai_x_rpc::total_timeout::DEFAULT_TOTAL_TIMEOUT;
use xai_x_rpc::xds_channel_builder::XdsChannelBuildError;
use xai_xds_client::StartFrom;

pub const EVALUATION_DEADLINE_EXCEEDED: &str = "VF evaluation deadline exceeded";
pub const HTTP2_INITIAL_STREAM_WINDOW_SIZE: u32 = 1024 * 1024;
pub const HTTP2_INITIAL_CONNECTION_WINDOW_SIZE: u32 = 4 * 1024 * 1024;

const MAX_RPC_TIMEOUT: Duration = Duration::from_secs(365 * 24 * 60 * 60);
const XDS_BUILD_TIMEOUT: Duration = Duration::from_secs(10);
const READINESS_PROBE_PORT: u16 = 9090;
const READINESS_PROBE_PATH: &str = "/readyz";
const APERTURE_SIZE: usize = 16;

#[derive(Debug)]
pub enum ChannelError {
    Config(anyhow::Error),
    Connect(anyhow::Error),
}

impl std::fmt::Display for ChannelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Config(err) | Self::Connect(err)) = self;
        write!(f, "{err:#}")
    }
}

impl std::error::Error for ChannelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        let (Self::Config(err) | Self::Connect(err)) = self;
        Some(err.as_ref())
    }
}

pub fn env_override(value: Option<&str>, default: String) -> String {
    match value.map(str::trim) {
        Some(trimmed) if !trimmed.is_empty() => trimmed.to_owned(),
        _ => default,
    }
}

pub fn visibility_tls_domain(service: &str, dc: &str) -> String {
    format!("visibility.{service}.prod.{dc}.s2s.twttr.net")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelParams {
    pub name: &'static str,
    pub listener: String,
    pub tls_domain: String,
}

#[derive(Clone)]
pub enum VisibilityChannel {
    Direct(Channel),
    Xds(RetryingChannel<LoadBalancedChannel>),
}

type GrpcRequest = http::Request<Body>;

impl Service<GrpcRequest> for VisibilityChannel {
    type Response = http::Response<Body>;
    type Error = StdError;
    type Future = Either<
        ErrInto<<Channel as Service<GrpcRequest>>::Future, StdError>,
        <RetryingChannel<LoadBalancedChannel> as Service<GrpcRequest>>::Future,
    >;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), StdError>> {
        match self {
            Self::Direct(channel) => channel.poll_ready(cx).map_err(Into::into),
            Self::Xds(channel) => channel.poll_ready(cx),
        }
    }

    fn call(&mut self, request: GrpcRequest) -> Self::Future {
        match self {
            Self::Direct(channel) => Either::Left(channel.call(request).err_into()),
            Self::Xds(channel) => Either::Right(channel.call(request)),
        }
    }
}

fn incr_build_metric(name: &str, result: &str) {
    if let Some(sr) = global_stats_receiver() {
        sr.incr(
            "vf_client_channel_builds",
            &[("channel", name), ("transport", "xds"), ("result", result)],
            1,
        );
    }
}

#[derive(Debug, Clone)]
pub struct XdsChannelBuilder<'a> {
    params: &'a ChannelParams,
    deterministic_aperture: bool,
    connect_timeout: Option<Duration>,
    request_timeout: Option<Duration>,
    eager_resolution: Option<Duration>,
}

impl<'a> XdsChannelBuilder<'a> {
    #[must_use]
    pub fn new(params: &'a ChannelParams) -> Self {
        Self {
            params,
            deterministic_aperture: false,
            connect_timeout: None,
            request_timeout: None,
            eager_resolution: None,
        }
    }

    #[must_use]
    pub fn deterministic_aperture(mut self, enabled: bool) -> Self {
        self.deterministic_aperture = enabled;
        self
    }

    #[must_use]
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = Some(timeout);
        self
    }

    #[must_use]
    pub fn request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = Some(timeout);
        self
    }

    #[must_use]
    pub fn eager_resolution(mut self, timeout: Duration) -> Self {
        self.eager_resolution = Some(timeout);
        self
    }

    pub async fn build(self) -> Result<LoadBalancedChannel, ChannelError> {
        let name = self.params.name;
        let listener = &self.params.listener;
        let lb_policy = LbPolicy::penalized_peak_ewma();
        info!(
            channel = name,
            xds_listener = listener,
            aperture_size = APERTURE_SIZE,
            deterministic_aperture = self.deterministic_aperture,
            lb_policy = ?lb_policy,
            "building Visibility channel over xDS"
        );

        let tls = TlsMode::mtls_from_env()
            .context("failed to load mTLS certs (S2S cert env vars required)")
            .map_err(ChannelError::Config)?
            .with_domain_override(self.params.tls_domain.clone());
        let mut base = ChannelBuilder::new(name)
            .tls(tls)
            .http2_initial_stream_window_size(HTTP2_INITIAL_STREAM_WINDOW_SIZE)
            .http2_initial_connection_window_size(HTTP2_INITIAL_CONNECTION_WINDOW_SIZE)
            .http2_adaptive_window(false);
        if let Some(timeout) = self.request_timeout {
            base = base.request_timeout(timeout);
        }
        if let Some(timeout) = self.connect_timeout {
            base = base.connect_timeout(timeout);
        }
        let mut builder = base
            .xds(StartFrom::Lds(listener.clone()))
            .await
            .map_err(|err| match err {
                XdsChannelBuildError::Bootstrap { .. } => ChannelError::Config(err.into()),
                XdsChannelBuildError::ClientBuild { .. } => ChannelError::Connect(err.into()),
                _ => ChannelError::Connect(err.into()),
            })?
            .readiness_probe(READINESS_PROBE_PORT, READINESS_PROBE_PATH)
            .buffer_max_wait(DEFAULT_BUFFER_MAX_WAIT)
            .total_timeout(DEFAULT_TOTAL_TIMEOUT)
            .aperture(APERTURE_SIZE);
        if let Some(timeout) = self.eager_resolution {
            builder = builder.eager_resolution(timeout);
        }
        if self.deterministic_aperture {
            builder = builder.deterministic();
        }
        let channel = builder
            .build_load_balanced(lb_policy)
            .await
            .with_context(|| format!("{name}: failed to build xDS channel for {listener}"))
            .map_err(ChannelError::Connect)?;

        info!(
            channel = name,
            xds_listener = listener,
            "Visibility xDS channel built"
        );
        Ok(channel)
    }
}

pub async fn build_channel(params: &ChannelParams) -> Result<VisibilityChannel, ChannelError> {
    let deterministic = std::env::var("APP_ENV").as_deref() == Ok("prod");
    let result = match tokio::time::timeout(
        XDS_BUILD_TIMEOUT,
        XdsChannelBuilder::new(params)
            .deterministic_aperture(deterministic)
            .build(),
    )
    .await
    {
        Ok(Ok(channel)) => Ok(channel.with_retries(RetryConfig::for_idempotent())),
        Ok(Err(err)) => Err(err),
        Err(_) => Err(ChannelError::Connect(anyhow::anyhow!(
            "timed out after {}s",
            XDS_BUILD_TIMEOUT.as_secs()
        ))),
    };
    match result {
        Ok(channel) => {
            incr_build_metric(params.name, "built");
            Ok(VisibilityChannel::Xds(channel))
        }
        Err(err) => {
            warn!(
                channel = params.name,
                listener = %params.listener,
                error = %err,
                "VF xDS channel build failed"
            );
            incr_build_metric(params.name, "failed");
            Err(err)
        }
    }
}

pub struct ClientRpc {
    pub requests: &'static str,
    pub latency_ms: &'static str,
    pub batch_errors: &'static str,
    pub batch_latency_ms: Option<&'static str>,
    pub failed_tweets: Option<&'static str>,
}

pub struct RpcCall {
    rpc: &'static ClientRpc,
    receiver: Option<Arc<dyn StatsReceiverExt>>,
    start: Instant,
    deadline: tokio::time::Instant,
    status: &'static str,
    timeout: Duration,
}

impl RpcCall {
    pub fn start(rpc: &'static ClientRpc, timeout: Duration) -> Self {
        Self::with_receiver(rpc, global_stats_receiver(), timeout)
    }

    pub fn with_receiver(
        rpc: &'static ClientRpc,
        receiver: Option<Arc<dyn StatsReceiverExt>>,
        timeout: Duration,
    ) -> Self {
        let timeout = timeout.min(MAX_RPC_TIMEOUT);
        Self {
            rpc,
            receiver,
            start: Instant::now(),
            deadline: tokio::time::Instant::now() + timeout,
            status: "cancelled",
            timeout,
        }
    }

    pub fn batch(&self, elapsed: Duration, error: Option<&tonic::Status>) {
        let Some(sr) = &self.receiver else {
            return;
        };
        let result = match error {
            None => "success",
            Some(status) => {
                sr.incr(self.rpc.batch_errors, &[("code", error_code(status))], 1);
                "error"
            }
        };
        if let Some(metric) = self.rpc.batch_latency_ms {
            sr.observe_vm(
                metric,
                &[("result", result)],
                elapsed.as_secs_f64() * 1000.0,
            );
        }
    }

    pub async fn send<Req, Resp, Fut>(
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
        self.batch(start.elapsed(), response.as_ref().err());
        response.map(tonic::Response::into_inner)
    }

        pub fn answered(mut self, failed_ids: usize) {
        self.status = if failed_ids > 0 {
            "degraded"
        } else {
            "completed"
        };
        self.observe_latency();
        if let Ok(count) = u64::try_from(failed_ids)
            && count > 0
            && let (Some(sr), Some(metric)) = (&self.receiver, self.rpc.failed_tweets)
        {
            sr.incr(metric, &[], count);
        }
    }

        pub fn failed(mut self) {
        self.status = "failed";
        self.observe_latency();
    }

    pub fn finish<T, E>(self, result: Result<T, E>) -> Result<T, E> {
        match &result {
            Ok(_) => self.answered(0),
            Err(_) => self.failed(),
        }
        result
    }

    fn observe_latency(&self) {
        if let Some(sr) = &self.receiver {
            sr.observe_vm(
                self.rpc.latency_ms,
                &[],
                self.start.elapsed().as_secs_f64() * 1000.0,
            );
        }
    }
}

impl Drop for RpcCall {
    fn drop(&mut self) {
        if let Some(sr) = &self.receiver {
            sr.incr(self.rpc.requests, &[("outcome", self.status)], 1);
        }
    }
}

#[derive(Clone)]
pub struct CallConfig {
    timeout: Duration,
    default_timeout: Duration,
    stats: Option<Arc<dyn StatsReceiverExt>>,
}

impl CallConfig {
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            default_timeout: timeout,
            stats: None,
        }
    }

    pub fn set_timeout_ms(&mut self, timeout_ms: u64) {
        self.timeout = if timeout_ms == 0 {
            self.default_timeout
        } else {
            Duration::from_millis(timeout_ms)
        };
    }

    pub fn set_stats(&mut self, stats: Arc<dyn StatsReceiverExt>) {
        self.stats = Some(stats);
    }

    pub fn start(&self, rpc: &'static ClientRpc) -> RpcCall {
        if let Some(sr) = &self.stats {
            return RpcCall::with_receiver(rpc, Some(Arc::clone(sr)), self.timeout);
        }
        RpcCall::start(rpc, self.timeout)
    }
}

fn error_code(status: &tonic::Status) -> &'static str {
    if grpc_timeout_expired(status) {
        return "deadline_exceeded";
    }
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "buckets all remaining gRPC status codes under other"
    )]
    match status.code() {
        tonic::Code::DeadlineExceeded => "deadline_exceeded",
        tonic::Code::Cancelled => "cancelled",
        tonic::Code::Unavailable => "unavailable",
        _ => "other",
    }
}

fn timeout_as_deadline_exceeded(status: tonic::Status) -> tonic::Status {
    if grpc_timeout_expired(&status) {
        tonic::Status::deadline_exceeded(EVALUATION_DEADLINE_EXCEEDED)
    } else {
        status
    }
}

pub fn grpc_timeout_expired(status: &tonic::Status) -> bool {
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
    use crate::testing::Recording;

    const TEST_RPC: ClientRpc = ClientRpc {
        requests: "test_requests",
        latency_ms: "test_latency_ms",
        batch_errors: "test_batch_errors",
        batch_latency_ms: Some("test_batch_latency_ms"),
        failed_tweets: Some("test_failed_tweets"),
    };

    fn series_names(sr: &Recording) -> Vec<String> {
        let mut out: Vec<String> = sr
            .snapshot()
            .into_iter()
            .map(|sample| {
                let mut key = sample.name;
                for (k, v) in sample.labels {
                    key.push('|');
                    key.push_str(&k);
                    key.push('=');
                    key.push_str(&v);
                }
                key
            })
            .collect();
        out.sort();
        out.dedup();
        out
    }

    #[test]
    fn rpc_call_emits_expected_series_for_completed_degraded_and_cancelled() {
        let sr = Arc::new(Recording::default());
        let call = RpcCall::with_receiver(
            &TEST_RPC,
            Some(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>),
            Duration::from_secs(5),
        );
        call.batch(Duration::from_millis(5), None);
        call.answered(0);
        assert_eq!(
            series_names(&sr),
            [
                "test_batch_latency_ms|result=success",
                "test_latency_ms",
                "test_requests|outcome=completed",
            ]
        );

        let sr = Arc::new(Recording::default());
        let call = RpcCall::with_receiver(
            &TEST_RPC,
            Some(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>),
            Duration::from_secs(5),
        );
        call.batch(Duration::from_millis(5), None);
        call.batch(
            Duration::from_millis(5),
            Some(&tonic::Status::unavailable("")),
        );
        call.answered(50);
        assert_eq!(
            series_names(&sr),
            [
                "test_batch_errors|code=unavailable",
                "test_batch_latency_ms|result=error",
                "test_batch_latency_ms|result=success",
                "test_failed_tweets",
                "test_latency_ms",
                "test_requests|outcome=degraded",
            ]
        );

        let sr = Arc::new(Recording::default());
        drop(RpcCall::with_receiver(
            &TEST_RPC,
            Some(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>),
            Duration::from_secs(5),
        ));
        assert_eq!(series_names(&sr), ["test_requests|outcome=cancelled"]);
    }

    #[test]
    fn batch_error_buckets_grpc_codes() {
        let sr = Arc::new(Recording::default());
        let call = RpcCall::with_receiver(
            &TEST_RPC,
            Some(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>),
            Duration::from_secs(5),
        );
        for code in [
            tonic::Code::DeadlineExceeded,
            tonic::Code::Cancelled,
            tonic::Code::Unavailable,
            tonic::Code::Internal,
            tonic::Code::Unknown,
        ] {
            call.batch(Duration::ZERO, Some(&tonic::Status::new(code, "")));
        }
        drop(call);
        let errors = sr.take("test_batch_errors");
        for (code, expected) in [
            ("deadline_exceeded", 1),
            ("cancelled", 1),
            ("unavailable", 1),
            ("other", 2),
        ] {
            let count = errors
                .iter()
                .filter(|sample| sample.label("code") == Some(code))
                .count();
            assert_eq!(count, expected, "code={code}");
        }
    }

    #[tokio::test]
    async fn local_deadline_expiry_records_batch_metric_and_sets_grpc_timeout() {
        let sr = Arc::new(Recording::default());
        let call = RpcCall::with_receiver(
            &TEST_RPC,
            Some(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>),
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
        drop(call);

        assert_eq!(saw_timeout.unwrap(), "20000000n");
        assert_eq!(err.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(err.message(), EVALUATION_DEADLINE_EXCEEDED);
        let errors = sr.take("test_batch_errors");
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].label("code"), Some("deadline_exceeded"));
        let batch_latencies = sr.take("test_batch_latency_ms");
        assert_eq!(batch_latencies.len(), 1);
        assert_eq!(batch_latencies[0].label("result"), Some("error"));
    }
}
