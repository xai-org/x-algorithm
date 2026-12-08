use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use futures::TryFutureExt;
use futures::future::{Either, ErrInto};
use tonic::body::Body;
use tonic::codec::CompressionEncoding;
use tonic::codegen::{Service, StdError, http};
use tonic::transport::Channel;
use tracing::{info, warn};
use xai_stats_receiver::{StatsReceiverExt, global_stats_receiver};
use xai_visibility_filtering_proto::visibility_filtering_service_client::VisibilityFilteringServiceClient;
use xai_wily::WilyNs;
use xai_x_rpc::balanced_channel::{LbPolicy, LoadBalancedChannel};
use xai_x_rpc::endpoint_source::PollingEndpointSource;
use xai_x_rpc::endpoint_weights::EndpointWeights;
use xai_x_rpc::grpc_client::{ChannelBuilder, TlsMode};
use xai_x_rpc::lookup_service::LookupService;
use xai_x_rpc::retry::{RetryConfig, RetryingChannel};
use xai_x_rpc::timed_buffer::DEFAULT_BUFFER_MAX_WAIT;
use xai_x_rpc::total_timeout::DEFAULT_TOTAL_TIMEOUT;
use xai_x_rpc::wily_lookup_service::WilyNsLookup;
use xai_x_rpc::xds_channel_builder::XdsChannelBuildError;
use xai_xds_client::StartFrom;

pub(crate) const DEFAULT_VF_TIMEOUT_MS: u64 = 400;
pub(crate) const EVALUATION_DEADLINE_EXCEEDED: &str = "VF evaluation deadline exceeded";

const MAX_RPC_TIMEOUT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

const VF_WILY_PATH: &str = "/s/visibility/xai-vf-service:grpc";
const DEFAULT_VF_XDS_LISTENER: &str = "xai-vf-service.prod.visibility:grpc";
pub(crate) const VF_XDS_LISTENER_ENV: &str = "VF_CLIENT_XDS_LISTENER";
const VF_DNS_POLL_INTERVAL: Duration = Duration::from_millis(5_000);
const VF_XDS_BUILD_TIMEOUT: Duration = Duration::from_secs(10);
const VF_XDS_EAGER_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(5);
const VF_READINESS_PROBE_PORT: u16 = 9090;
const VF_READINESS_PROBE_PATH: &str = "/readyz";
const VF_APERTURE_SIZE: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VfDiscovery {
    Wily,
    Xds,
}

impl VfDiscovery {
    pub(crate) fn parse(env_name: &str, value: Option<&str>, default: Self) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("xds") => Self::Xds,
            Some("wily") => Self::Wily,
            None | Some("") => default,
            Some(other) => {
                warn!(
                    value = other,
                    env = env_name,
                    "unrecognized VF discovery mode; defaulting to {default:?}"
                );
                default
            }
        }
    }

    pub(crate) fn from_env(env_name: &str, default: Self) -> Self {
        Self::parse(env_name, std::env::var(env_name).ok().as_deref(), default)
    }
}

#[derive(Debug)]
pub(crate) enum VfChannelError {
    Config(anyhow::Error),
    Connect(anyhow::Error),
}

impl std::fmt::Display for VfChannelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Config(e) | Self::Connect(e)) = self;
        write!(f, "{e:#}")
    }
}

pub(crate) fn env_override(value: Option<&str>, default: String) -> String {
    match value.map(str::trim) {
        Some(v) if !v.is_empty() => v.to_string(),
        _ => default,
    }
}

fn vf_xds_listener(override_value: Option<&str>) -> String {
    env_override(override_value, DEFAULT_VF_XDS_LISTENER.to_string())
}

pub(crate) fn visibility_tls_domain(service: &str, dc: &str) -> String {
    format!("visibility.{service}.prod.{dc}.s2s.twttr.net")
}

fn vf_tls_domain(dc: &str) -> String {
    visibility_tls_domain("visibility-filtering-service", dc)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VfChannelParams<'a> {
    pub name: &'a str,
    pub dc: &'a str,
    pub discovery: VfDiscovery,
        pub listener: String,
    pub tls_domain: String,
}

impl<'a> VfChannelParams<'a> {
    pub(crate) fn vf(
        name: &'a str,
        dc: &'a str,
        discovery: VfDiscovery,
        env: impl Fn(&str) -> Option<String>,
    ) -> Self {
        Self {
            name,
            dc,
            discovery,
            listener: vf_xds_listener(env(VF_XDS_LISTENER_ENV).as_deref()),
            tls_domain: vf_tls_domain(dc),
        }
    }

    pub(crate) fn vf_from_env(name: &'a str, dc: &'a str, discovery: VfDiscovery) -> Self {
        Self::vf(name, dc, discovery, |k| std::env::var(k).ok())
    }
}

#[derive(Clone)]
pub(crate) enum VfChannel {
    Wily(Channel),
    Xds(RetryingChannel<LoadBalancedChannel>),
}

type GrpcRequest = http::Request<Body>;

impl Service<GrpcRequest> for VfChannel {
    type Response = http::Response<Body>;
    type Error = StdError;
    type Future = Either<
        ErrInto<<Channel as Service<GrpcRequest>>::Future, StdError>,
        <RetryingChannel<LoadBalancedChannel> as Service<GrpcRequest>>::Future,
    >;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), StdError>> {
        match self {
            Self::Wily(c) => c.poll_ready(cx).map_err(Into::into),
            Self::Xds(c) => c.poll_ready(cx),
        }
    }

    fn call(&mut self, request: GrpcRequest) -> Self::Future {
        match self {
            Self::Wily(c) => Either::Left(c.call(request).err_into()),
            Self::Xds(c) => Either::Right(c.call(request)),
        }
    }
}

pub(crate) fn make_vf_client(channel: VfChannel) -> VisibilityFilteringServiceClient<VfChannel> {
    VisibilityFilteringServiceClient::new(channel)
        .send_compressed(CompressionEncoding::Zstd)
        .accept_compressed(CompressionEncoding::Zstd)
}

pub(crate) async fn connect_vf_client(
    params: &VfChannelParams<'_>,
) -> Result<VisibilityFilteringServiceClient<VfChannel>> {
    let channel = build_vf_channel(params).await.map_err(|e| match e {
        VfChannelError::Config(e) | VfChannelError::Connect(e) => e,
    })?;
    Ok(make_vf_client(channel))
}

fn s2s_tls(tls_domain: &str) -> Result<TlsMode, VfChannelError> {
    Ok(TlsMode::mtls_from_env()
        .context("failed to load mTLS certs (S2S cert env vars required)")
        .map_err(VfChannelError::Config)?
        .with_domain_override(tls_domain.to_string()))
}

fn incr_build_metric(name: &str, transport: &str, result: &str) {
    if let Some(sr) = global_stats_receiver() {
        sr.incr(
            "vf_client_channel_builds",
            &[
                ("channel", name),
                ("transport", transport),
                ("result", result),
            ],
            1,
        );
    }
}

fn deterministic_aperture() -> bool {
    std::env::var("APP_ENV").as_deref() == Ok("prod")
}

pub(crate) async fn build_vf_channel(
    params: &VfChannelParams<'_>,
) -> Result<VfChannel, VfChannelError> {
    match params.discovery {
        VfDiscovery::Wily => {
            let channel = build_wily_channel(params).await?;
            incr_build_metric(params.name, "wily", "built");
            Ok(VfChannel::Wily(channel))
        }
        VfDiscovery::Xds => {
            let result =
                match tokio::time::timeout(VF_XDS_BUILD_TIMEOUT, build_xds_channel(params)).await {
                    Ok(result) => result,
                    Err(_) => Err(VfChannelError::Connect(anyhow::anyhow!(
                        "timed out after {}s",
                        VF_XDS_BUILD_TIMEOUT.as_secs()
                    ))),
                };
            match result {
                Ok(channel) => {
                    incr_build_metric(params.name, "xds", "built");
                    Ok(VfChannel::Xds(channel))
                }
                Err(e) => {
                    warn!(
                        channel = params.name,
                        listener = %params.listener,
                        error = %e,
                        "VF xDS channel build failed"
                    );
                    incr_build_metric(params.name, "xds", "failed");
                    Err(e)
                }
            }
        }
    }
}

struct NamedWilyLookup {
    name: String,
    inner: WilyNsLookup,
}

#[tonic::async_trait]
impl LookupService for NamedWilyLookup {
    async fn resolve_service_endpoints(&self) -> Result<EndpointWeights, anyhow::Error> {
        self.inner
            .resolve_service_endpoints()
            .await
            .with_context(|| format!("{}: WilyNS lookup failed for {VF_WILY_PATH}", self.name))
    }
}

async fn build_wily_channel(params: &VfChannelParams<'_>) -> Result<Channel, VfChannelError> {
    let name = params.name;
    let wilyns = WilyNs::new(xai_wily::WilyConfig::local_zone(params.dc))
        .with_context(|| format!("{name}: failed to create WilyNs"))
        .map_err(VfChannelError::Config)?;
    let source = PollingEndpointSource::new(
        NamedWilyLookup {
            name: name.to_string(),
            inner: WilyNsLookup {
                wilyns,
                wily_path: VF_WILY_PATH.to_string(),
                num_endpoints: None,
                shard_coordinate: None,
                filter_to_k8s_only: false,
            },
        },
        VF_DNS_POLL_INTERVAL,
    );
    let mut builder = ChannelBuilder::new(name)
        .tls(s2s_tls(&vf_tls_domain(params.dc))?)
        .endpoint_source(source)
        .aperture(VF_APERTURE_SIZE);
    if deterministic_aperture() {
        builder = builder.deterministic();
    }
    builder
        .build()
        .await
        .with_context(|| format!("{name}: failed to connect to vf-service via WilyNS"))
        .map_err(VfChannelError::Connect)
}

async fn build_xds_channel(
    params: &VfChannelParams<'_>,
) -> Result<RetryingChannel<LoadBalancedChannel>, VfChannelError> {
    let name = params.name;
    let listener = &params.listener;
    let deterministic = deterministic_aperture();
    let lb_policy = LbPolicy::penalized_peak_ewma();
    info!(
        channel = name,
        xds_listener = listener,
        aperture_size = VF_APERTURE_SIZE,
        deterministic_aperture = deterministic,
        lb_policy = ?lb_policy,
        "building VF channel over xDS"
    );

    let mut builder = ChannelBuilder::new(name)
        .tls(s2s_tls(&params.tls_domain)?)
        .xds(StartFrom::Lds(listener.to_string()))
        .await
        .map_err(|e| match e {
            e @ XdsChannelBuildError::Bootstrap { .. } => VfChannelError::Config(e.into()),
            e => VfChannelError::Connect(e.into()),
        })?
        .eager_resolution(VF_XDS_EAGER_RESOLUTION_TIMEOUT)
        .readiness_probe(VF_READINESS_PROBE_PORT, VF_READINESS_PROBE_PATH)
        .buffer_max_wait(DEFAULT_BUFFER_MAX_WAIT)
        .total_timeout(DEFAULT_TOTAL_TIMEOUT)
        .aperture(VF_APERTURE_SIZE);
    if deterministic {
        builder = builder.deterministic();
    }
    let channel = builder
        .build_load_balanced(lb_policy)
        .await
        .with_context(|| format!("{name}: failed to build xDS channel for {listener}"))
        .map_err(VfChannelError::Connect)?
        .with_retries(RetryConfig::for_idempotent());

    info!(
        channel = name,
        xds_listener = listener,
        "VF xDS channel ready"
    );
    Ok(channel)
}

pub(crate) struct ClientRpc {
    requests: &'static str,
    latency_ms: &'static str,
    batch_errors: &'static str,
        batch_latency_ms: Option<&'static str>,
    failed_tweets: Option<&'static str>,
}

impl ClientRpc {
    pub(crate) const GET_SAFETY_LABELS: Self = Self {
        requests: "vf_client_get_safety_labels_requests",
        latency_ms: "vf_client_get_safety_labels_latency_ms",
        batch_errors: "vf_client_get_safety_labels_batch_errors",
        batch_latency_ms: Some("vf_client_get_safety_labels_batch_latency_ms"),
        failed_tweets: Some("vf_client_get_safety_labels_failed_tweets"),
    };
    pub(crate) const FILTER_TWEETS: Self = Self {
        requests: "vf_client_filter_tweets_requests",
        latency_ms: "vf_client_filter_tweets_latency_ms",
        batch_errors: "vf_client_filter_tweets_batch_errors",
        batch_latency_ms: None,
        failed_tweets: Some("vf_client_filter_tweets_failed_tweets"),
    };
    pub(crate) const EVALUATE_TWEETS: Self = Self {
        requests: "vf_client_evaluate_tweets_requests",
        latency_ms: "vf_client_evaluate_tweets_latency_ms",
        batch_errors: "vf_client_evaluate_tweets_batch_errors",
        batch_latency_ms: None,
        failed_tweets: None,
    };
    pub(crate) const FILTER_NOTIFICATIONS: Self = Self {
        requests: "vf_client_filter_notifications_requests",
        latency_ms: "vf_client_filter_notifications_latency_ms",
        batch_errors: "vf_client_filter_notifications_batch_errors",
        batch_latency_ms: None,
        failed_tweets: None,
    };
}

pub(crate) struct RpcCall {
    rpc: &'static ClientRpc,
    receiver: Option<Arc<dyn StatsReceiverExt>>,
    start: Instant,
    deadline: tokio::time::Instant,
    status: &'static str,
    timeout: Duration,
}

impl RpcCall {
    pub(crate) fn start(rpc: &'static ClientRpc, timeout: Duration) -> Self {
        Self::with_receiver(rpc, global_stats_receiver(), timeout)
    }

    pub(crate) fn with_receiver(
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

    pub(crate) fn batch(&self, elapsed: Duration, error: Option<&tonic::Status>) {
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
        self.batch(start.elapsed(), response.as_ref().err());
        response.map(tonic::Response::into_inner)
    }

        pub(crate) fn answered(mut self, failed_ids: usize) {
        self.status = if failed_ids > 0 {
            "degraded"
        } else {
            "completed"
        };
        self.observe_latency();
        if failed_ids > 0
            && let (Some(sr), Some(metric)) = (&self.receiver, self.rpc.failed_tweets)
        {
            sr.incr(metric, &[], failed_ids as u64);
        }
    }

        pub(crate) fn failed(mut self) {
        self.status = "failed";
        self.observe_latency();
    }

    pub(crate) fn finish<T, E>(self, result: Result<T, E>) -> Result<T, E> {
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

pub(crate) struct CallConfig {
    timeout: Duration,
    default_timeout: Duration,
    #[cfg(test)]
    stats: Option<Arc<dyn StatsReceiverExt>>,
}

impl CallConfig {
    pub(crate) fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            default_timeout: timeout,
            #[cfg(test)]
            stats: None,
        }
    }

    pub(crate) fn set_timeout_ms(&mut self, timeout_ms: u64) {
        self.timeout = if timeout_ms == 0 {
            self.default_timeout
        } else {
            Duration::from_millis(timeout_ms)
        };
    }

    #[cfg(test)]
    pub(crate) fn set_stats(&mut self, stats: Arc<dyn StatsReceiverExt>) {
        self.stats = Some(stats);
    }

    pub(crate) fn start(&self, rpc: &'static ClientRpc) -> RpcCall {
        #[cfg(test)]
        if let Some(sr) = &self.stats {
            return RpcCall::with_receiver(rpc, Some(sr.clone()), self.timeout);
        }
        RpcCall::start(rpc, self.timeout)
    }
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

fn error_code(status: &tonic::Status) -> &'static str {
    if grpc_timeout_expired(status) {
        return "deadline_exceeded";
    }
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

    const ENV: &str = "VF_TEST_DISCOVERY";

    #[test]
    fn discovery_parse_uses_default_unless_mode_is_explicit() {
        for default in [VfDiscovery::Wily, VfDiscovery::Xds] {
            assert_eq!(VfDiscovery::parse(ENV, None, default), default);
            assert_eq!(VfDiscovery::parse(ENV, Some(""), default), default);
            assert_eq!(VfDiscovery::parse(ENV, Some("bogus"), default), default);
        }
        assert_eq!(
            VfDiscovery::parse(ENV, Some("wily"), VfDiscovery::Xds),
            VfDiscovery::Wily
        );
        assert_eq!(
            VfDiscovery::parse(ENV, Some(" XDS "), VfDiscovery::Wily),
            VfDiscovery::Xds
        );
    }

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

    #[test]
    fn tls_domain_matches_wily_path_sni() {
        assert_eq!(
            vf_tls_domain("atla"),
            "visibility.visibility-filtering-service.prod.atla.s2s.twttr.net"
        );
    }

    fn series(rpc: &'static ClientRpc, call: impl FnOnce(RpcCall)) -> Vec<String> {
        let sr = Arc::new(RecordingReceiver::default());
        call(RpcCall::with_receiver(
            rpc,
            Some(sr.clone()),
            Duration::from_secs(5),
        ));
        sr.series()
    }

    fn completed(request: RpcCall) {
        request.batch(Duration::from_millis(5), None);
        request.answered(0);
    }

    fn degraded(request: RpcCall) {
        request.batch(Duration::from_millis(5), None);
        request.batch(
            Duration::from_millis(5),
            Some(&tonic::Status::unavailable("")),
        );
        request.answered(50);
    }

    fn cancelled(request: RpcCall) {
        drop(request);
    }

    #[test]
    fn each_rpc_emits_these_series_when_completed_degraded_or_cancelled() {
        assert_eq!(
            series(&ClientRpc::GET_SAFETY_LABELS, completed),
            [
                "incr vf_client_get_safety_labels_requests|outcome=completed",
                "observe_vm vf_client_get_safety_labels_batch_latency_ms|result=success",
                "observe_vm vf_client_get_safety_labels_latency_ms",
            ]
        );
        assert_eq!(
            series(&ClientRpc::GET_SAFETY_LABELS, degraded),
            [
                "incr vf_client_get_safety_labels_batch_errors|code=unavailable",
                "incr vf_client_get_safety_labels_failed_tweets",
                "incr vf_client_get_safety_labels_requests|outcome=degraded",
                "observe_vm vf_client_get_safety_labels_batch_latency_ms|result=error",
                "observe_vm vf_client_get_safety_labels_batch_latency_ms|result=success",
                "observe_vm vf_client_get_safety_labels_latency_ms",
            ]
        );
        assert_eq!(
            series(&ClientRpc::GET_SAFETY_LABELS, cancelled),
            ["incr vf_client_get_safety_labels_requests|outcome=cancelled"]
        );
        assert_eq!(
            series(&ClientRpc::FILTER_TWEETS, completed),
            [
                "incr vf_client_filter_tweets_requests|outcome=completed",
                "observe_vm vf_client_filter_tweets_latency_ms",
            ]
        );
        assert_eq!(
            series(&ClientRpc::FILTER_TWEETS, degraded),
            [
                "incr vf_client_filter_tweets_batch_errors|code=unavailable",
                "incr vf_client_filter_tweets_failed_tweets",
                "incr vf_client_filter_tweets_requests|outcome=degraded",
                "observe_vm vf_client_filter_tweets_latency_ms",
            ]
        );
        assert_eq!(
            series(&ClientRpc::FILTER_TWEETS, cancelled),
            ["incr vf_client_filter_tweets_requests|outcome=cancelled"]
        );
    }

    #[test]
    fn a_batch_error_counts_its_grpc_code() {
        let sr = Arc::new(RecordingReceiver::default());
        let request = RpcCall::with_receiver(
            &ClientRpc::FILTER_TWEETS,
            Some(sr.clone()),
            Duration::from_secs(5),
        );
        for code in [
            tonic::Code::DeadlineExceeded,
            tonic::Code::Cancelled,
            tonic::Code::Unavailable,
            tonic::Code::Internal,
            tonic::Code::Unknown,
        ] {
            request.batch(Duration::ZERO, Some(&tonic::Status::new(code, "")));
        }
        for (code, count) in [
            ("deadline_exceeded", 1),
            ("cancelled", 1),
            ("unavailable", 1),
            ("other", 2),
        ] {
            let key = format!("vf_client_filter_tweets_batch_errors|code={code}");
            assert_eq!(sr.counter(&key), count, "{key}");
        }
    }

    #[tokio::test]
    async fn local_deadline_expiry_records_batch_metric_and_sets_grpc_timeout() {
        let sr = Arc::new(RecordingReceiver::default());
        let call = RpcCall::with_receiver(
            &ClientRpc::GET_SAFETY_LABELS,
            Some(sr.clone()),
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
        let call = RpcCall::with_receiver(
            &ClientRpc::FILTER_TWEETS,
            Some(sr.clone()),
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
