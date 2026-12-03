use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use tokio::task::JoinHandle;
use tracing::info;
use xai_abuse_thrift_codec::{DeclaredException, Transcoder, SCHEMA_AIS};
use xai_kafka::CancellationToken;
use xai_thrift_mux::{
    EndpointStats, FailureAccrual, ThriftMuxClient, ThriftMuxConfig, ThriftMuxError,
};

use crate::metrics;
use crate::service::{classify_ais_failure, parse_ais_response};

const AIS_SERVICE: &str = "com.twitter.agenttools.ais.thriftscala.ActionIntakeService";

const INTAKE_RESPONSE_TYPE: &str = "com.twitter.agenttools.ais.thriftscala.ActionIntakeResponse";

const MULTI_RESPONSE_TYPE: &str =
    "com.twitter.agenttools.ais.thriftscala.MultiEntityActionIntakeResponse";

#[derive(Clone, Copy, Debug)]
pub struct AisMetricLabels<'a> {
    pub source: &'a str,
    pub topic: &'a str,
    pub entity_type: &'a str,
    pub action: &'a str,
}

impl AisMetricLabels<'static> {
    pub const HTTP: Self = Self {
        source: "http",
        topic: "",
        entity_type: "",
        action: "",
    };
}

#[derive(Clone)]
struct ExceptionMeta {
    field_id: i16,
    name: String,
    type_class: String,
}

#[derive(Clone)]
struct MethodMeta {
    thrift_method_name: String,
    arg_field_id: i16,
    request_type: String,
    response_type: String,
    exceptions: Vec<ExceptionMeta>,
}

#[derive(Debug, Clone)]
pub struct AisClientConfig {
    pub wily_path: String,
    pub tls_server_name: String,
    pub zone: String,
    pub s2s_cert_path: String,
    pub s2s_key_path: String,
    pub s2s_ca_path: String,
    pub request_timeout: Duration,
    pub call_deadline: Duration,
    pub connect_timeout: Duration,
    pub tls_handshake_timeout: Duration,
    pub pool_size: usize,
    pub connect_retries: u32,
    pub client_id: Option<String>,
}

impl AisClientConfig {
    pub fn prod_defaults() -> Self {
        Self {
            wily_path: "/s/action-intake-service/action-intake-service:thrift".into(),
            tls_server_name: "action-intake-service.action-intake-service.prod.atla.s2s.twttr.net"
                .into(),
            zone: "atla".into(),
            s2s_cert_path: "/etc/strato-tls/client/tls.crt".into(),
            s2s_key_path: "/etc/strato-tls/client/tls.key".into(),
            s2s_ca_path: "/etc/strato-tls/ca/ca-bundle.crt".into(),
            request_timeout: Duration::from_millis(2000),
            call_deadline: Duration::from_millis(3000),
            connect_timeout: Duration::from_millis(500),
            tls_handshake_timeout: Duration::from_millis(750),
            pool_size: 64,
            connect_retries: 2,
            client_id: None,
        }
    }

    fn mux_config(&self) -> ThriftMuxConfig {
        ThriftMuxConfig {
            wily_path: self.wily_path.clone(),
            zone: self.zone.clone(),
            tls_server_name: Some(self.tls_server_name.clone()),
            refresh_interval: Some(Duration::from_secs(30)),
            request_timeout: self.request_timeout,
            connect_timeout: self.connect_timeout,
            tls_handshake_timeout: Some(self.tls_handshake_timeout),
            pool_size: self.pool_size,
            connect_retries: self.connect_retries,
            check_pooled_connections: true,
            failure_accrual: Some(FailureAccrual::default()),
            client_id: self.client_id.clone(),
            ..Default::default()
        }
    }
}

pub const CALL_DEADLINE: &str = "call_deadline";

pub fn error_class(e: &ThriftMuxError) -> &'static str {
    match e {
        ThriftMuxError::RequestTimeout => "request_timeout",
        ThriftMuxError::ConnectTimeout => "connect_timeout",
        ThriftMuxError::Io(io) if io.kind() == std::io::ErrorKind::ConnectionRefused => {
            "connection_refused"
        }
        ThriftMuxError::Io(_) => "io",
        ThriftMuxError::Tls(_) => "tls",
        ThriftMuxError::Nack => "nack",
        ThriftMuxError::WilyNs(_) => "wily_ns",
        ThriftMuxError::Protocol(_) => "protocol",
        ThriftMuxError::ServerError(_) => "server_error",
        ThriftMuxError::Thrift(_) => "thrift",
        ThriftMuxError::ThriftApplication(_) => "thrift_application",
        ThriftMuxError::FrameTooLarge(_) => "frame_too_large",
    }
}

pub const ENDPOINT_STATS_INTERVAL: Duration = Duration::from_secs(15);

pub fn spawn_endpoint_stats_export(
    client: AisClient,
    interval: Duration,
    cancel: CancellationToken,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut export = EndpointStatsExport::default();
        let mut tick = tokio::time::interval(interval);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tick.tick() => export.record(client.endpoint_stats().await),
            }
        }
    })
}

#[derive(Default)]
struct EndpointStatsExport {
    last: EndpointStats,
}

impl EndpointStatsExport {
    fn record(&mut self, now: EndpointStats) {
        metrics::AIS_ENDPOINTS_LISTED.set(i64::try_from(now.listed).unwrap_or(i64::MAX));
        metrics::AIS_ENDPOINT_LIST_CHANGES_TOTAL
            .inc_by(now.list_changes.saturating_sub(self.last.list_changes));
        metrics::AIS_ENDPOINT_REFRESHES_TOTAL
            .with_label_values(&["ok"])
            .inc_by(now.refreshes_ok.saturating_sub(self.last.refreshes_ok));
        metrics::AIS_ENDPOINT_REFRESHES_TOTAL
            .with_label_values(&["failed"])
            .inc_by(
                now.refreshes_failed
                    .saturating_sub(self.last.refreshes_failed),
            );
        self.last = now;
    }
}

#[derive(Clone)]
pub struct AisClient {
    transcoder: Arc<Transcoder>,
    mux: Arc<ThriftMuxClient>,
    call_deadline: Duration,
    seq: Arc<AtomicI32>,
    intake: MethodMeta,
    multi: MethodMeta,
    #[cfg(test)]
    recorder: Option<Arc<AisRecorder>>,
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct AisRecorder {
    pub calls: std::sync::Mutex<Vec<(String, Value)>>,
    pub delay_ms: std::sync::atomic::AtomicU64,
    in_flight: std::sync::atomic::AtomicUsize,
    pub peak_in_flight: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl AisRecorder {
    pub(crate) fn take(&self) -> Vec<(String, Value)> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }

    async fn call(&self, method: &str, request: Value) -> Value {
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_in_flight.fetch_max(now, Ordering::SeqCst);
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.answer(method, request)
    }

    fn answer(&self, method: &str, request: Value) -> Value {
        let n = request
            .get("actions")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        self.calls
            .lock()
            .unwrap()
            .push((method.to_owned(), request));
        if n > 0 {
            let ok: serde_json::Map<String, Value> =
                (0..n).map(|i| (i.to_string(), json!({}))).collect();
            json!({ "successesfulActions": ok, "failedActions": {} })
        } else {
            json!({ "outcome": { "success": { "actionId": "test" } } })
        }
    }
}

impl AisClient {
    pub fn connect(cfg: &AisClientConfig) -> Result<Self> {
        let transcoder = Transcoder::from_schema_bytes(SCHEMA_AIS)
            .context("failed to load AIS thrift schema")?;

        let intake = resolve_method(&transcoder, "intakeAction", INTAKE_RESPONSE_TYPE)?;
        let multi = resolve_method(&transcoder, "multiEntityIntakeAction", MULTI_RESPONSE_TYPE)?;

        let mux = ThriftMuxClient::new_mtls(
            cfg.mux_config(),
            &cfg.s2s_cert_path,
            &cfg.s2s_key_path,
            &cfg.s2s_ca_path,
        )
        .with_context(|| {
            format!(
                "failed to create AIS ThriftMux client for {}",
                cfg.wily_path
            )
        })?;

        info!(
            wily = %cfg.wily_path,
            tls = %cfg.tls_server_name,
            request_timeout_ms = cfg.request_timeout.as_millis() as u64,
            call_deadline_ms = cfg.call_deadline.as_millis() as u64,
            connect_timeout_ms = cfg.connect_timeout.as_millis() as u64,
            tls_handshake_timeout_ms = cfg.tls_handshake_timeout.as_millis() as u64,
            pool_size = cfg.pool_size,
            connect_retries = cfg.connect_retries,
            client_id = cfg.client_id.as_deref().unwrap_or(""),
            "AIS ThriftMux client initialised"
        );

        Ok(Self {
            transcoder: Arc::new(transcoder),
            mux: Arc::new(mux),
            call_deadline: cfg.call_deadline,
            seq: Arc::new(AtomicI32::new(0)),
            intake,
            multi,
            #[cfg(test)]
            recorder: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn unconnected() -> Self {
        let transcoder = Transcoder::from_schema_bytes(SCHEMA_AIS).expect("AIS thrift schema");
        let intake = resolve_method(&transcoder, "intakeAction", INTAKE_RESPONSE_TYPE)
            .expect("intakeAction");
        let multi = resolve_method(&transcoder, "multiEntityIntakeAction", MULTI_RESPONSE_TYPE)
            .expect("multiEntityIntakeAction");
        Self {
            transcoder: Arc::new(transcoder),
            mux: Arc::new(ThriftMuxClient::new(ThriftMuxConfig::default())),
            call_deadline: AisClientConfig::prod_defaults().call_deadline,
            seq: Arc::new(AtomicI32::new(0)),
            intake,
            multi,
            recorder: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn recording(recorder: Arc<AisRecorder>) -> Self {
        Self {
            recorder: Some(recorder),
            ..Self::unconnected()
        }
    }

    #[cfg(test)]
    pub(crate) fn over(mux: ThriftMuxConfig, call_deadline: Duration) -> Self {
        Self {
            mux: Arc::new(ThriftMuxClient::new(mux)),
            call_deadline,
            ..Self::unconnected()
        }
    }

    pub async fn endpoint_stats(&self) -> EndpointStats {
        self.mux.endpoint_stats().await
    }

    #[tracing::instrument(skip_all, fields(topic = labels.topic, action = labels.action))]
    pub async fn intake_action(
        &self,
        request: Value,
        labels: AisMetricLabels<'_>,
    ) -> Result<Value> {
        let decoded = self.call_method(&self.intake, request, labels).await?;
        Ok(normalize_intake_response(decoded))
    }

    #[tracing::instrument(skip_all, fields(topic = labels.topic, action = labels.action))]
    pub async fn multi_entity_intake_action(
        &self,
        request: Value,
        labels: AisMetricLabels<'_>,
    ) -> Result<Value> {
        self.call_method(&self.multi, request, labels).await
    }

    async fn call_method(
        &self,
        meta: &MethodMeta,
        request: Value,
        labels: AisMetricLabels<'_>,
    ) -> Result<Value> {
        #[cfg(test)]
        if let Some(recorder) = &self.recorder {
            return Ok(recorder.call(&meta.thrift_method_name, request).await);
        }
        let start = Instant::now();
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);

        let payload = self
            .transcoder
            .encode_call(
                &meta.thrift_method_name,
                "",
                meta.arg_field_id,
                &meta.request_type,
                &request,
                seq,
            )
            .with_context(|| format!("AIS thrift encode failed ({})", meta.thrift_method_name))?;

        let call = self.mux.call_raw_once(&payload, &[]);
        let (class, detail) = match tokio::time::timeout(self.call_deadline, call).await {
            Ok(Ok(bytes)) => {
                record_ais_metrics(&meta.thrift_method_name, "ok", labels, start.elapsed());
                return self.decode(meta, &bytes);
            }
            Ok(Err(e)) => (error_class(&e), e.to_string()),
            Err(_) => (
                CALL_DEADLINE,
                format!(
                    "no answer within the {:?} call deadline",
                    self.call_deadline
                ),
            ),
        };
        record_ais_metrics(&meta.thrift_method_name, "error", labels, start.elapsed());
        metrics::AIS_ERRORS_TOTAL
            .with_label_values(&[
                meta.thrift_method_name.as_str(),
                labels.action,
                labels.topic,
                class,
            ])
            .inc();
        Err(anyhow::anyhow!(
            "AIS thriftmux {} failed ({class}): {detail}",
            meta.thrift_method_name
        ))
    }

    fn decode(&self, meta: &MethodMeta, response_bytes: &[u8]) -> Result<Value> {
        let exceptions: Vec<DeclaredException<'_>> = meta
            .exceptions
            .iter()
            .map(|e| DeclaredException {
                field_id: e.field_id,
                name: e.name.as_str(),
                type_class: e.type_class.as_str(),
            })
            .collect();

        self.transcoder
            .decode_response_with_exceptions(response_bytes, &meta.response_type, &exceptions)
            .with_context(|| format!("AIS thrift decode failed ({})", meta.thrift_method_name))
    }
}

fn resolve_method(
    transcoder: &Transcoder,
    method_name: &str,
    default_response: &str,
) -> Result<MethodMeta> {
    let method = transcoder
        .lookup_method(AIS_SERVICE, method_name)
        .or_else(|| transcoder.lookup_method("ais", method_name))
        .or_else(|| transcoder.lookup_method("ActionIntakeService", method_name))
        .with_context(|| {
            format!("AIS schema missing {method_name} (expected ActionIntakeService in schema-ais)")
        })?;
    Ok(MethodMeta {
        thrift_method_name: method.thrift_method_name.to_owned(),
        arg_field_id: method.arg_field_id,
        request_type: method.request_type.to_owned(),
        response_type: method.response_type.unwrap_or(default_response).to_owned(),
        exceptions: method
            .exceptions
            .iter()
            .map(|e| ExceptionMeta {
                field_id: e.field_id,
                name: e.name.to_owned(),
                type_class: e.type_class.to_owned(),
            })
            .collect(),
    })
}

fn record_ais_metrics(method: &str, status: &str, labels: AisMetricLabels<'_>, elapsed: Duration) {
    metrics::AIS_LATENCY
        .with_label_values(&[
            method,
            status,
            labels.source,
            labels.topic,
            labels.entity_type,
            labels.action,
        ])
        .observe(elapsed.as_secs_f64());
}

fn normalize_intake_response(decoded: Value) -> Value {
    if decoded.get("outcome").is_some() {
        return json!({ "success": decoded });
    }
    decoded
}

pub async fn call_ais(
    client: &AisClient,
    entity_id: i64,
    action_name: &str,
    request: Value,
    labels: AisMetricLabels<'_>,
) -> Result<Value> {
    let resp = client.intake_action(request, labels).await?;
    classify_ais_response(entity_id, action_name, resp)
}

pub fn classify_ais_response(entity_id: i64, action_name: &str, resp: Value) -> Result<Value> {
    if resp.get("aisException").is_some() {
        let msg = resp
            .pointer("/aisException/message")
            .and_then(Value::as_str)
            .unwrap_or("aisException");
        return Err(classify_ais_failure(action_name, msg, &resp));
    }
    let parsed = parse_ais_response(entity_id, &resp);
    if !parsed.success {
        return Err(classify_ais_failure(action_name, &parsed.message, &resp));
    }
    Ok(resp)
}

pub fn build_intake_request(
    actor_header: Value,
    action: Value,
    tool: &str,
    audit_note: Option<&str>,
) -> Value {
    let mut req = json!({
        "actorHeader": actor_header,
        "action": action,
        "tool": tool,
    });
    if let Some(note) = audit_note {
        req["auditHeader"] = json!({ "note": note });
    }
    req
}

pub fn build_multi_entity_request(
    actor_header: Value,
    actions: Vec<Value>,
    tool: &str,
    audit_note: Option<&str>,
) -> Value {
    let mut req = json!({
        "actorHeader": actor_header,
        "actions": actions,
        "tool": tool,
    });
    if let Some(note) = audit_note {
        req["auditHeader"] = json!({ "note": note });
    }
    req
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MultiEntityCounts {
    pub ok: usize,
    pub failed: usize,
}

impl MultiEntityCounts {
    pub fn from_response(resp: &Value) -> Self {
        Self {
            ok: map_len(
                resp.get("successesfulActions")
                    .or_else(|| resp.get("successfulActions")),
            ),
            failed: map_len(resp.get("failedActions")),
        }
    }

    pub fn all_ok(self) -> bool {
        self.ok > 0 && self.failed == 0
    }

    pub fn all_failed(self) -> bool {
        self.ok == 0 && self.failed > 0
    }

    pub fn partial(self) -> bool {
        self.ok > 0 && self.failed > 0
    }

    pub fn empty(self) -> bool {
        self.ok == 0 && self.failed == 0
    }

    pub fn outcome_label(self) -> &'static str {
        if self.all_ok() {
            "all_ok"
        } else if self.partial() {
            "partial"
        } else {
            "all_failed"
        }
    }
}

fn map_len(v: Option<&Value>) -> usize {
    match v {
        Some(Value::Object(m)) => m.len(),
        Some(Value::Array(a)) => a.len(),
        _ => 0,
    }
}

pub fn coerce_intake_request(body: Value) -> Result<Value> {
    if body.get("action").is_some() && body.get("actorHeader").is_some() {
        return Ok(body);
    }
    if let Some(inner) = body.get("actionIntakeRequest").cloned() {
        return Ok(inner);
    }
    bail!(
        "body must be an ActionIntakeRequest (actorHeader + action + tool) \
         or legacy {{\"actionIntakeRequest\": …}}"
    );
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::service::PermanentAisFailure;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpSocket, TcpStream};
    use xai_thrift_mux::{Resolve, ResolveFuture};

    struct FakeAis {
        addr: SocketAddr,
        connections: Arc<AtomicUsize>,
        requests: Arc<AtomicUsize>,
    }

    async fn fake_ais(answered: usize) -> FakeAis {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let connections = Arc::new(AtomicUsize::new(0));
        let requests = Arc::new(AtomicUsize::new(0));
        let (c, r) = (connections.clone(), requests.clone());
        tokio::spawn(async move {
            while let Ok((conn, _)) = listener.accept().await {
                c.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(serve(conn, r.clone(), answered));
            }
        });
        FakeAis {
            addr,
            connections,
            requests,
        }
    }

    async fn serve(mut conn: TcpStream, requests: Arc<AtomicUsize>, answered: usize) {
        loop {
            let mut size = [0u8; 4];
            if conn.read_exact(&mut size).await.is_err() {
                return;
            }
            let mut frame = vec![0u8; u32::from_be_bytes(size) as usize];
            if conn.read_exact(&mut frame).await.is_err() {
                return;
            }
            if requests.fetch_add(1, Ordering::SeqCst) >= answered {
                continue;
            }
            let mut reply = vec![0xFEu8];
            reply.extend_from_slice(&frame[1..4]);
            reply.push(0);
            reply.extend_from_slice(&0u16.to_be_bytes());
            reply.extend_from_slice(&frame[10..]);
            let _ = conn.write_all(&(reply.len() as u32).to_be_bytes()).await;
            let _ = conn.write_all(&reply).await;
        }
    }

    fn mux_to(addr: SocketAddr, request_timeout: Duration) -> ThriftMuxConfig {
        ThriftMuxConfig {
            service_addr: addr.to_string(),
            request_timeout,
            check_pooled_connections: true,
            ..Default::default()
        }
    }

    fn suspend_request() -> Value {
        build_intake_request(
            json!({"plugin": {"pluginId": "xai-abuse-enforcement-service"}}),
            json!({"suspendUser": {
                "userId": 42,
                "perm": false,
                "policy": "PlatformManipulation",
                "additionalInfo": []
            }}),
            "RtpPlugin",
            None,
        )
    }

    fn labels(topic: &'static str) -> AisMetricLabels<'static> {
        AisMetricLabels {
            source: "kafka",
            topic,
            entity_type: "user",
            action: "suspendUser",
        }
    }

    fn errors(topic: &str, class: &str) -> u64 {
        metrics::AIS_ERRORS_TOTAL
            .with_label_values(&["intakeAction", "suspendUser", topic, class])
            .get()
    }

    #[test]
    fn error_classes_name_each_thriftmux_failure() {
        let refused = std::io::Error::from(std::io::ErrorKind::ConnectionRefused);
        let reset = std::io::Error::from(std::io::ErrorKind::ConnectionReset);
        let cases: Vec<(ThriftMuxError, &str)> = vec![
            (ThriftMuxError::RequestTimeout, "request_timeout"),
            (ThriftMuxError::ConnectTimeout, "connect_timeout"),
            (ThriftMuxError::Io(refused), "connection_refused"),
            (ThriftMuxError::Io(reset), "io"),
            (ThriftMuxError::Tls("handshake".into()), "tls"),
            (ThriftMuxError::Nack, "nack"),
            (ThriftMuxError::WilyNs("no instances".into()), "wily_ns"),
            (ThriftMuxError::Protocol("short".into()), "protocol"),
            (ThriftMuxError::ServerError("boom".into()), "server_error"),
            (ThriftMuxError::FrameTooLarge(1 << 30), "frame_too_large"),
        ];
        for (e, want) in cases {
            assert_eq!(error_class(&e), want, "{e}");
        }
    }

    #[test]
    fn the_mux_config_carries_every_ais_setting() {
        let cfg = AisClientConfig {
            client_id: Some("svc.test".into()),
            ..AisClientConfig::prod_defaults()
        };
        let mux = cfg.mux_config();
        assert_eq!(mux.wily_path, cfg.wily_path);
        assert_eq!(mux.zone, "atla");
        assert_eq!(
            mux.tls_server_name.as_deref(),
            Some(cfg.tls_server_name.as_str())
        );
        assert_eq!(mux.refresh_interval, Some(Duration::from_secs(30)));
        assert_eq!(mux.request_timeout, Duration::from_millis(2000));
        assert_eq!(mux.connect_timeout, Duration::from_millis(500));
        assert_eq!(mux.tls_handshake_timeout, Some(Duration::from_millis(750)));
        assert!(
            cfg.connect_timeout + cfg.tls_handshake_timeout < cfg.call_deadline,
            "a stalled connect or handshake must fail before the call deadline"
        );
        assert_eq!(mux.pool_size, 64);
        assert_eq!(mux.connect_retries, 2);
        assert!(mux.check_pooled_connections);
        assert_eq!(mux.failure_accrual, Some(FailureAccrual::default()));
        assert_eq!(mux.client_id.as_deref(), Some("svc.test"));
        assert_eq!(cfg.call_deadline, Duration::from_millis(3000));
    }

    #[tokio::test]
    async fn a_call_with_no_answer_ends_at_the_call_deadline() {
        let ais = fake_ais(0).await;
        let client = AisClient::over(
            mux_to(ais.addr, Duration::from_secs(30)),
            Duration::from_millis(300),
        );
        let topic = "ais-test-call-deadline";
        let started = Instant::now();
        let err = client
            .intake_action(suspend_request(), labels(topic))
            .await
            .expect_err("no answer");
        let took = started.elapsed();
        assert!(
            took >= Duration::from_millis(300) && took < Duration::from_secs(3),
            "{took:?}"
        );
        assert!(err.to_string().contains("(call_deadline)"), "{err}");
        assert_eq!(errors(topic, "call_deadline"), 1);
        assert_eq!(errors(topic, "request_timeout"), 0);
        let failed = metrics::AIS_LATENCY
            .with_label_values(&[
                "intakeAction",
                "error",
                "kafka",
                topic,
                "user",
                "suspendUser",
            ])
            .get_sample_count();
        assert_eq!(failed, 1);
    }

    #[tokio::test]
    async fn an_exchange_past_the_request_timeout_is_a_request_timeout() {
        let ais = fake_ais(0).await;
        let client = AisClient::over(
            mux_to(ais.addr, Duration::from_millis(200)),
            Duration::from_secs(5),
        );
        let topic = "ais-test-request-timeout";
        let err = client
            .intake_action(suspend_request(), labels(topic))
            .await
            .expect_err("no answer");
        assert!(err.to_string().contains("(request_timeout)"), "{err}");
        assert_eq!(errors(topic, "request_timeout"), 1);
        assert_eq!(errors(topic, "call_deadline"), 0);
    }

    #[tokio::test]
    async fn a_refused_connect_is_connection_refused() {
        let addr = {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            listener.local_addr().unwrap()
        };
        let client = AisClient::over(mux_to(addr, Duration::from_secs(2)), Duration::from_secs(3));
        let topic = "ais-test-refused";
        let err = client
            .intake_action(suspend_request(), labels(topic))
            .await
            .expect_err("nothing listens");
        assert!(err.to_string().contains("(connection_refused)"), "{err}");
        assert_eq!(errors(topic, "connection_refused"), 1);
    }

    #[derive(Debug)]
    struct Endpoints(Vec<SocketAddr>);

    impl Resolve for Endpoints {
        fn resolve(&self) -> ResolveFuture<'_> {
            let addrs = self.0.clone();
            Box::pin(async move { Ok(addrs) })
        }
    }

    async fn stalled_endpoint() -> (SocketAddr, Vec<TcpStream>, TcpListener) {
        let socket = TcpSocket::new_v4().unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(1).unwrap();
        let addr = listener.local_addr().unwrap();
        let mut held = Vec::new();
        for _ in 0..16 {
            match tokio::time::timeout(Duration::from_millis(200), TcpStream::connect(addr)).await {
                Ok(Ok(conn)) => held.push(conn),
                Ok(Err(e)) => panic!("connect to the full listener failed fast: {e}"),
                Err(_) => return (addr, held, listener),
            }
        }
        panic!("connects to a listener with a full accept queue never stalled");
    }

    fn client_for(endpoints: Vec<SocketAddr>, connect: Duration, deadline: Duration) -> AisClient {
        let cfg = AisClientConfig {
            connect_timeout: connect,
            tls_handshake_timeout: connect,
            request_timeout: Duration::from_secs(1),
            call_deadline: deadline,
            connect_retries: 1,
            ..AisClientConfig::prod_defaults()
        };
        let mux = ThriftMuxConfig {
            wily_path: String::new(),
            tls_server_name: None,
            refresh_interval: None,
            resolver: Some(Arc::new(Endpoints(endpoints))),
            ..cfg.mux_config()
        };
        AisClient::over(mux, cfg.call_deadline)
    }

    #[tokio::test]
    async fn a_stalled_connect_fails_in_the_client_and_the_next_endpoint_answers() {
        let (stalled, _held, _listener) = stalled_endpoint().await;
        let healthy = fake_ais(1).await;
        let client = client_for(
            vec![stalled, healthy.addr],
            Duration::from_millis(100),
            Duration::from_millis(800),
        );
        let topic = "ais-test-stalled-connect";
        let started = Instant::now();
        let _ = client.intake_action(suspend_request(), labels(topic)).await;
        let took = started.elapsed();
        assert!(took < Duration::from_millis(800), "{took:?}");
        assert_eq!(healthy.connections.load(Ordering::SeqCst), 1);
        assert_eq!(healthy.requests.load(Ordering::SeqCst), 1);
        assert_eq!(errors(topic, CALL_DEADLINE), 0);
        assert_eq!(errors(topic, "connect_timeout"), 0);
        let answered = metrics::AIS_LATENCY
            .with_label_values(&["intakeAction", "ok", "kafka", topic, "user", "suspendUser"])
            .get_sample_count();
        assert_eq!(answered, 1);
    }

    #[tokio::test]
    async fn a_connect_limit_past_the_call_deadline_hides_the_stall_from_the_client() {
        let (stalled, _held, _listener) = stalled_endpoint().await;
        let healthy = fake_ais(1).await;
        let client = client_for(
            vec![stalled, healthy.addr],
            Duration::from_secs(2),
            Duration::from_millis(300),
        );
        let topic = "ais-test-connect-past-deadline";
        let err = client
            .intake_action(suspend_request(), labels(topic))
            .await
            .expect_err("cut off at the deadline");
        assert!(err.to_string().contains("(call_deadline)"), "{err}");
        assert_eq!(healthy.connections.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_write_with_no_reply_on_a_pooled_connection_is_sent_once() {
        let ais = fake_ais(1).await;
        let client = AisClient::over(
            mux_to(ais.addr, Duration::from_millis(200)),
            Duration::from_secs(5),
        );
        let topic = "ais-test-sent-once";
        let _ = client.intake_action(suspend_request(), labels(topic)).await;
        assert_eq!(ais.requests.load(Ordering::SeqCst), 1);
        assert_eq!(ais.connections.load(Ordering::SeqCst), 1);
        assert_eq!(errors(topic, "request_timeout"), 0);

        let err = client
            .intake_action(suspend_request(), labels(topic))
            .await
            .expect_err("no reply");
        assert!(err.to_string().contains("(request_timeout)"), "{err}");
        assert_eq!(ais.requests.load(Ordering::SeqCst), 2, "one request each");
        assert_eq!(
            ais.connections.load(Ordering::SeqCst),
            1,
            "no fresh connection"
        );
    }

    static ENDPOINT_METRICS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[test]
    fn endpoint_stats_export_sets_the_list_size_and_adds_only_growth() {
        let _serial = ENDPOINT_METRICS.blocking_lock();
        let listed = || metrics::AIS_ENDPOINTS_LISTED.get();
        let changes = || metrics::AIS_ENDPOINT_LIST_CHANGES_TOTAL.get();
        let refreshes = |o: &str| {
            metrics::AIS_ENDPOINT_REFRESHES_TOTAL
                .with_label_values(&[o])
                .get()
        };
        let (c0, ok0, failed0) = (changes(), refreshes("ok"), refreshes("failed"));
        let mut export = EndpointStatsExport::default();
        export.record(EndpointStats {
            listed: 5,
            list_changes: 3,
            refreshes_ok: 10,
            refreshes_failed: 1,
        });
        assert_eq!(listed(), 5);
        assert_eq!(changes() - c0, 3);
        export.record(EndpointStats {
            listed: 4,
            list_changes: 34,
            refreshes_ok: 12,
            refreshes_failed: 1,
        });
        assert_eq!(listed(), 4);
        assert_eq!(changes() - c0, 34);
        assert_eq!(refreshes("ok") - ok0, 12);
        assert_eq!(refreshes("failed") - failed0, 1);
    }

    #[tokio::test]
    async fn endpoint_stats_export_runs_until_cancelled() {
        let _serial = ENDPOINT_METRICS.lock().await;
        let ais = fake_ais(0).await;
        let client = AisClient::over(
            mux_to(ais.addr, Duration::from_secs(1)),
            Duration::from_secs(1),
        );
        assert_eq!(client.endpoint_stats().await.listed, 0);
        let cancel = CancellationToken::new();
        let task = spawn_endpoint_stats_export(client, Duration::from_millis(10), cancel.clone());
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!task.is_finished());
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("stops on cancel")
            .unwrap();
    }

    #[test]
    fn normalize_wraps_thrift_outcome() {
        let thrift = json!({"outcome": {"success": {"actionId": "abc"}}});
        let n = normalize_intake_response(thrift);
        assert_eq!(
            n.pointer("/success/outcome/success/actionId")
                .and_then(|v| v.as_str()),
            Some("abc")
        );
    }

    #[test]
    fn coerce_accepts_inner_and_legacy_wrap() {
        let inner = json!({
            "actorHeader": {"plugin": {"pluginId": "x"}},
            "action": {"suspendUser": {"userId": 1}},
            "tool": "RtpPlugin",
        });
        assert!(coerce_intake_request(inner.clone()).is_ok());
        assert_eq!(
            coerce_intake_request(json!({"actionIntakeRequest": inner.clone()})).unwrap(),
            inner
        );
    }

    #[test]
    fn schema_has_intake_and_multi_entity() {
        let t = Transcoder::from_schema_bytes(SCHEMA_AIS).unwrap();
        assert!(
            t.lookup_method(AIS_SERVICE, "intakeAction").is_some()
                || t.lookup_method("ActionIntakeService", "intakeAction")
                    .is_some()
        );
        assert!(
            t.lookup_method(AIS_SERVICE, "multiEntityIntakeAction")
                .is_some()
                || t.lookup_method("ActionIntakeService", "multiEntityIntakeAction")
                    .is_some()
        );
    }

    #[test]
    fn encode_suspend_user_smoke() {
        let t = Transcoder::from_schema_bytes(SCHEMA_AIS).unwrap();
        let method = t
            .lookup_method(AIS_SERVICE, "intakeAction")
            .or_else(|| t.lookup_method("ActionIntakeService", "intakeAction"))
            .expect("intakeAction");
        let body = json!({
            "actorHeader": {"plugin": {"pluginId": "xai-abuse-enforcement-service"}},
            "action": {
                "suspendUser": {
                    "userId": 42,
                    "perm": false,
                    "policy": "PlatformManipulation",
                    "additionalInfo": ["note"]
                }
            },
            "tool": "RtpPlugin",
            "auditHeader": {"note": "test"}
        });
        let bytes = t
            .encode_call(
                method.thrift_method_name,
                method.arg_field_name,
                method.arg_field_id,
                method.request_type,
                &body,
                1,
            )
            .expect("encode");
        assert!(
            bytes.len() > 16,
            "encoded payload too small: {}",
            bytes.len()
        );
    }

    #[test]
    fn encode_multi_entity_smoke() {
        let t = Transcoder::from_schema_bytes(SCHEMA_AIS).unwrap();
        let method = t
            .lookup_method(AIS_SERVICE, "multiEntityIntakeAction")
            .or_else(|| t.lookup_method("ActionIntakeService", "multiEntityIntakeAction"))
            .expect("multiEntityIntakeAction");
        let body = build_multi_entity_request(
            json!({"plugin": {"pluginId": "xai-abuse-enforcement-service"}}),
            vec![
                json!({"suspendUser": {
                    "userId": 1,
                    "perm": false,
                    "policy": "PlatformManipulation",
                    "additionalInfo": []
                }}),
                json!({"bounceViaSelection": {
                    "target": {"user": {"userId": 1}},
                    "tags": [],
                    "uncheckedTags": ["FAKE"],
                    "bounceActor": {"simpleService": {"serviceName": "xai-abuse-enforcement-service"}}
                }}),
            ],
            "RtpPlugin",
            Some("audit"),
        );
        let bytes = t
            .encode_call(
                method.thrift_method_name,
                method.arg_field_name,
                method.arg_field_id,
                method.request_type,
                &body,
                1,
            )
            .expect("encode multiEntity");
        assert!(
            bytes.len() > 32,
            "encoded multi payload too small: {}",
            bytes.len()
        );
    }

    #[test]
    fn thrift_ais_exception_validation_failed_is_permanent() {
        let t = Transcoder::from_schema_bytes(SCHEMA_AIS).unwrap();
        let method = t
            .lookup_method(AIS_SERVICE, "intakeAction")
            .or_else(|| t.lookup_method("ActionIntakeService", "intakeAction"))
            .expect("intakeAction in schema");

        assert!(
            method
                .exceptions
                .iter()
                .any(|e| e.field_id == 4 && e.name == "aisException"),
            "schema must declare aisException as result field 4: {:?}",
            method
                .exceptions
                .iter()
                .map(|e| (e.field_id, e.name))
                .collect::<Vec<_>>()
        );

        let exception_type = "com.twitter.agenttools.ais.thriftscala.AISException";
        let body = json!({
            "kind": "Internal",
            "message": "Processor chain: 'add_labels_v2_processor_chain' threw an unhandled exception (Throwable) with message: 'User could not be successfully validated.'",
            "underlyingDetails": {
                "exceptionClass": "com.twitter.gizmoduck.thriftscala.ValidationFailed",
                "message": "User could not be successfully validated.",
                "stackTrace": [
                    "com.twitter.gizmoduck.thriftscala.ValidationFailed$.decodeInternal(ValidationFailed.scala:195)"
                ]
            }
        });
        let bytes = t
            .encode_exception_reply("intakeAction", 4, exception_type, &body, 1)
            .expect("encode exception reply");

        let decoded = t
            .decode_method_response(&bytes, &method)
            .expect("declared aisException must decode, not hard-fail");

        assert!(
            decoded.get("aisException").is_some(),
            "expected {{aisException: …}}, got {decoded}"
        );
        assert_eq!(
            decoded
                .pointer("/aisException/underlyingDetails/exceptionClass")
                .and_then(|v| v.as_str()),
            Some("com.twitter.gizmoduck.thriftscala.ValidationFailed")
        );

        let err = classify_ais_response(1672364227921682433, "addLabelsV2", decoded)
            .expect_err("ValidationFailed must not be Ok");
        let permanent = err
            .downcast_ref::<PermanentAisFailure>()
            .expect("must be PermanentAisFailure so Kafka path does not retry");
        assert!(
            permanent.0.contains("ValidationFailed"),
            "permanent message should name the class: {}",
            permanent.0
        );
    }

    #[test]
    fn multi_entity_counts_from_response() {
        let resp = json!({
            "successesfulActions": {"a": {}, "b": {}},
            "failedActions": {"c": {}}
        });
        let c = MultiEntityCounts::from_response(&resp);
        assert_eq!(c.ok, 2);
        assert_eq!(c.failed, 1);
        assert!(c.partial());
        assert_eq!(c.outcome_label(), "partial");

        let all_ok = MultiEntityCounts::from_response(&json!({
            "successesfulActions": {"a": {}},
            "failedActions": {}
        }));
        assert!(all_ok.all_ok());
        assert_eq!(all_ok.outcome_label(), "all_ok");

        let alt = MultiEntityCounts::from_response(&json!({
            "successfulActions": {"x": {}, "y": {}},
            "failedActions": {}
        }));
        assert_eq!(alt.ok, 2);

        let empty = MultiEntityCounts::from_response(&json!({
            "successesfulActions": {},
            "failedActions": {}
        }));
        assert!(empty.empty());
        assert!(!empty.all_ok());
        assert_eq!(empty.outcome_label(), "all_failed");
    }
}
