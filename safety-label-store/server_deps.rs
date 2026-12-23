use std::fmt::Display;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use tracing::{error, info, warn};
use xai_cache::discovery::WilyDiscovery;
use xai_cache::{
    CacheClient, ClientBuilder, ClientConfig, HashAlgorithm, KVCacheError, Key, Protocol, TlsConfig,
};
use xai_manhattan::s2s::S2sConfig;
use xai_strato::StratoGrpc;
use xai_x_rpc::balanced_channel::LbPolicy;
use xai_x_rpc::grpc_client::{ChannelBuilder, TlsMode};
use xai_x_rpc::timed_buffer::DEFAULT_BUFFER_MAX_WAIT;
use xai_xds_client::StartFrom;

use crate::config::{S2sPaths, SERVICE_NAME};
use crate::metrics::Metrics;
use crate::remote::{
    CacheRead, ManhattanLabelFetcher, MhLabelClient, WarmFetcher, MANHATTAN_TIMEOUT,
};
use crate::strato_warm::StratoWarmFetcher;

pub(crate) fn global_metrics() -> Metrics {
    Metrics::new(xai_stats_receiver::global_stats_receiver())
}

const CACHE_PATH: &str = "/s/cache/safety_label_store:twemcaches";
const TWEMCACHE_READ_TIMEOUT: Duration = Duration::from_millis(10);
const TWEMCACHE_CONNECT_TIMEOUT: Duration = Duration::from_millis(500);
const INIT_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(30);
const INIT_MAX_BACKOFF: Duration = Duration::from_secs(15);

const STRATOSERVER_XDS_LISTENER: &str = "stratoserver.prod.stratostore:grpc";
const STRATO_WARM_INIT_BUDGET: Duration = Duration::from_secs(30);
const STRATO_WARM_INIT_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(10);
const STRATO_WARM_INIT_MAX_BACKOFF: Duration = Duration::from_secs(5);
const STRATO_WARM_REQUEST_TIMEOUT: Duration = Duration::from_millis(250);
const STRATO_WARM_CONNECT_TIMEOUT: Duration = Duration::from_millis(400);
const STRATO_WARM_TOTAL_TIMEOUT: Duration = Duration::from_millis(500);
const STRATO_WARM_APERTURE_SIZE: usize = 32;
const STRATO_WARM_READINESS_PROBE_PORT: u16 = 8081;
const STRATO_WARM_MAX_BATCH_SIZE: usize = 250;
const XDS_EAGER_RESOLUTION_TIMEOUT: Duration = Duration::from_secs(5);

const _: () = {
    let one_sec = Duration::from_secs(1).as_nanos();
    assert!(
        TWEMCACHE_READ_TIMEOUT.as_nanos()
            + MANHATTAN_TIMEOUT.as_nanos()
            + crate::store::REPLY_ALLOWANCE.as_nanos()
            <= one_sec
    );
};

impl S2sPaths {
    fn tls_config(&self) -> TlsConfig {
        TlsConfig {
            ca_cert_path: self.ca_chain.clone(),
            client_cert_path: self.cert.clone(),
            client_key_path: self.key.clone(),
        }
    }

    fn manhattan_config(&self) -> S2sConfig {
        S2sConfig {
            client_cert_path: self.cert.clone(),
            client_key_path: self.key.clone(),
            ca_cert_path: self.ca_chain.clone(),
        }
    }
}

pub(crate) struct BackendConnectConfig {
    pub(crate) datacenter: String,
    pub(crate) app_env: String,
    pub(crate) s2s: S2sPaths,
    pub(crate) twemcache_client_name: String,
    pub(crate) warm_strato: bool,
    pub(crate) init_deadline: tokio::time::Instant,
}

pub(crate) struct StorageBackends {
    pub(crate) label_cache: Option<Arc<dyn CacheRead>>,
    pub(crate) manhattan: Arc<dyn ManhattanLabelFetcher>,
    pub(crate) warmer: Option<Arc<dyn WarmFetcher>>,
}

pub(crate) async fn connect_backends(cfg: BackendConnectConfig) -> anyhow::Result<StorageBackends> {
    let BackendConnectConfig {
        datacenter,
        app_env,
        s2s,
        twemcache_client_name,
        warm_strato,
        init_deadline,
    } = cfg;
    let deterministic_aperture = app_env == "prod";

    let manhattan = async {
        let manhattan = retry_until(
            "manhattan",
            init_deadline,
            INIT_ATTEMPT_TIMEOUT,
            INIT_MAX_BACKOFF,
            || MhLabelClient::new(&datacenter, s2s.manhattan_config(), deterministic_aperture),
        )
        .await?;
        warm_manhattan(&manhattan).await;
        Ok::<_, String>(Arc::new(manhattan) as Arc<dyn ManhattanLabelFetcher>)
    };

    let twemcache = async {
        let twemcache = retry_until(
            "twemcache",
            init_deadline,
            INIT_ATTEMPT_TIMEOUT,
            INIT_MAX_BACKOFF,
            || twemcache_client(&datacenter, twemcache_client_name.clone(), &s2s),
        )
        .await?;
        let start = Instant::now();
        let server_count = twemcache.warm_up().await;
        info!(
            server_count,
            latency_ms = elapsed_ms(start),
            "Cache client connected to {CACHE_PATH}"
        );
        warm_cache(&twemcache).await;
        Ok::<_, String>(Arc::new(twemcache) as Arc<dyn CacheRead>)
    };

    let warmer = async {
        if !warm_strato {
            return None;
        }
        let client_id = format!("twtr:svc:{SERVICE_NAME}:visibility:{app_env}:{datacenter}");
        let warmer_deadline =
            init_deadline.min(tokio::time::Instant::now() + STRATO_WARM_INIT_BUDGET);
        match retry_until(
            "strato_warmer",
            warmer_deadline,
            STRATO_WARM_INIT_ATTEMPT_TIMEOUT,
            STRATO_WARM_INIT_MAX_BACKOFF,
            || build_warmer_strato(&datacenter, &s2s, client_id.clone(), deterministic_aperture),
        )
        .await
        {
            Ok(strato) => Some(Arc::new(StratoWarmFetcher(strato)) as Arc<dyn WarmFetcher>),
            Err(err) => {
                error!(
                    error = %err,
                    "Strato warmer failed to connect; starting without cache warming"
                );
                None
            }
        }
    };

    let (manhattan, twemcache, warmer) =
        Box::pin(async { tokio::join!(manhattan, twemcache, warmer) }).await;

    match (manhattan, twemcache) {
        (Ok(manhattan), Ok(twemcache)) => Ok(StorageBackends {
            label_cache: Some(twemcache),
            manhattan,
            warmer,
        }),
        (manhattan, twemcache) => {
            let errors: Vec<String> = [manhattan.err(), twemcache.err()]
                .into_iter()
                .flatten()
                .collect();
            anyhow::bail!("{}", errors.join("; "))
        }
    }
}

async fn retry_until<T, E, Fut>(
    client: &str,
    deadline: tokio::time::Instant,
    max_attempt_timeout: Duration,
    max_backoff: Duration,
    mut build: impl FnMut() -> Fut,
) -> Result<T, String>
where
    Fut: Future<Output = Result<T, E>>,
    E: Display,
{
    let mut backoff = Duration::from_secs(1);
    let mut attempt = 1u32;
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            error!(
                client,
                attempt, "Client init skipped; init deadline exhausted"
            );
            return Err(format!("{client}: init deadline exhausted before attempt"));
        }
        let attempt_timeout = max_attempt_timeout.min(deadline.saturating_duration_since(now));
        let error = match tokio::time::timeout(attempt_timeout, build()).await {
            Ok(Ok(t)) => {
                if attempt > 1 {
                    info!(client, attempt, "Client init succeeded after retry");
                }
                return Ok(t);
            }
            Ok(Err(e)) => e.to_string(),
            Err(_) => format!("init attempt timed out after {attempt_timeout:?}"),
        };
        if deadline.saturating_duration_since(tokio::time::Instant::now()) <= backoff {
            error!(
                client,
                attempt,
                error = %error,
                "Client init failed; retry budget exhausted"
            );
            return Err(format!("{client}: {error}"));
        }
        warn!(
            client,
            attempt,
            backoff_secs = backoff.as_secs(),
            error = %error,
            "Client init failed; retrying"
        );
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(max_backoff);
        attempt += 1;
    }
}

async fn build_warmer_strato(
    datacenter: &str,
    s2s: &S2sPaths,
    client_id: String,
    deterministic_aperture: bool,
) -> anyhow::Result<StratoGrpc> {
    let tls_domain = format!("stratostore.stratoserver.prod.{datacenter}.s2s.twttr.net");
    let mut builder = ChannelBuilder::new("stratoserver-warmer-xds")
        .tls(TlsMode::mtls(&s2s.ca_chain, &s2s.cert, &s2s.key).with_domain_override(tls_domain))
        .request_timeout(STRATO_WARM_REQUEST_TIMEOUT)
        .connect_timeout(STRATO_WARM_CONNECT_TIMEOUT)
        .xds(StartFrom::Lds(STRATOSERVER_XDS_LISTENER.to_owned()))
        .await
        .with_context(|| format!("failed to initialize xDS for {STRATOSERVER_XDS_LISTENER}"))?
        .eager_resolution(XDS_EAGER_RESOLUTION_TIMEOUT)
        .aperture(STRATO_WARM_APERTURE_SIZE)
        .buffer_max_wait(DEFAULT_BUFFER_MAX_WAIT)
        .total_timeout(STRATO_WARM_TOTAL_TIMEOUT)
        .connections_per_endpoint(1)
        .readiness_probe(STRATO_WARM_READINESS_PROBE_PORT, "/ready");
    if deterministic_aperture {
        builder = builder.deterministic();
    }
    let channel = builder
        .build_load_balanced(LbPolicy::penalized_peak_ewma())
        .await
        .context("failed to build xDS LoadBalancedChannel for stratoserver-warmer-xds")?;
    Ok(StratoGrpc::from_load_balanced_channel(
        channel,
        None,
        Some(client_id),
        None,
        STRATO_WARM_MAX_BATCH_SIZE,
    ))
}

async fn twemcache_client(
    datacenter: &str,
    client_name: String,
    s2s: &S2sPaths,
) -> Result<CacheClient, KVCacheError> {
    let discovery = Arc::new(WilyDiscovery::new(CACHE_PATH, client_name, datacenter).await?);
    let config = ClientConfig::builder()
        .request_timeout(TWEMCACHE_READ_TIMEOUT)
        .connect_timeout(TWEMCACHE_CONNECT_TIMEOUT)
        .hash_algorithm(HashAlgorithm::FNV1)
        .connections_per_endpoint(2)
        .depth_cap(100)
        .failure_accrual_enabled(false)
        .build();
    ClientBuilder::new(Protocol::Memcached, discovery, config)
        .with_tls(s2s.tls_config())
        .build()
        .await
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

async fn warm_cache(cache: &CacheClient) {
    let start = Instant::now();
    let key = Key::from_bytes(b"slm_warmup".to_vec());
    match cache
        .multi_get(std::slice::from_ref(&key))
        .await
        .map(|mut map| map.remove(&key))
    {
        Ok(Some(Ok(_))) => info!(latency_ms = elapsed_ms(start), "Cache warmup succeeded"),
        Ok(None) => warn!(
            latency_ms = elapsed_ms(start),
            "Cache warmup returned no response (non-fatal)"
        ),
        Ok(Some(Err(e))) | Err(e) => warn!(
            latency_ms = elapsed_ms(start),
            error = %e,
            "Cache warmup failed (non-fatal)"
        ),
    }
}

async fn warm_manhattan(manhattan: &dyn ManhattanLabelFetcher) {
    let start = Instant::now();
    match manhattan.fetch_labels(&[0]).await {
        Ok(_) => info!(latency_ms = elapsed_ms(start), "Manhattan warmup succeeded"),
        Err(e) => warn!(
            latency_ms = elapsed_ms(start),
            error = %e,
            "Manhattan warmup failed (non-fatal)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn retry_clamps_in_flight_attempt_to_init_deadline() {
        let start = tokio::time::Instant::now();
        let budget = Duration::from_secs(5);
        let result: Result<(), String> = retry_until(
            "twemcache",
            start + budget,
            INIT_ATTEMPT_TIMEOUT,
            INIT_MAX_BACKOFF,
            || async { std::future::pending::<Result<(), &str>>().await },
        )
        .await;

        assert!(result.is_err());
        assert_eq!(
            start.elapsed(),
            budget,
            "retry overran init_deadline by {:?}",
            start.elapsed().saturating_sub(budget)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn retry_formats_subsecond_timeout_without_truncating_to_zero() {
        let start = tokio::time::Instant::now();
        let budget = Duration::from_millis(250);
        let err = retry_until(
            "twemcache",
            start + budget,
            INIT_ATTEMPT_TIMEOUT,
            INIT_MAX_BACKOFF,
            || async { std::future::pending::<Result<(), &str>>().await },
        )
        .await
        .unwrap_err();

        assert!(err.contains("250ms"), "expected 250ms in error: {err}");
    }
}
