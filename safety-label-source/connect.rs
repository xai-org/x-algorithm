use std::fmt::Display;
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tracing::{error, info, warn};
use xai_cache::discovery::{WilyDiscovery, XdsDiscovery};
use xai_cache::{
    CacheClient, ClientBuilder, ClientConfig, HashAlgorithm, KVCacheError, Key, Protocol, RingHash,
    TlsConfig,
};
use xai_manhattan::s2s::S2sConfig;
use xai_stats_receiver::StatsReceiverExt;

use crate::dragonfly::{LabelCacheInvalidator, ServingMode};
use crate::metrics::LabelMetrics;
use crate::remote::{
    CacheRead, CacheWarmer, ManhattanLabelFetcher, MhLabelClient, RemoteSource, WarmFetcher,
    MANHATTAN_TIMEOUT,
};
use crate::source::SafetyLabelSource;

const CACHE_PATH: &str = "/s/cache/safety_label_store:twemcaches";
const TWEMCACHE_READ_TIMEOUT: Duration = Duration::from_millis(10);
const TWEMCACHE_CONNECT_TIMEOUT: Duration = Duration::from_millis(500);
const DRAGONFLY_READ_TIMEOUT: Duration = Duration::from_millis(20);
const DRAGONFLY_INVALIDATE_TIMEOUT: Duration = Duration::from_millis(250);
const INIT_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(30);
const INIT_MAX_BACKOFF: Duration = Duration::from_secs(15);

const _: () = {
    let one_sec = Duration::from_secs(1).as_nanos();
    assert!(
        TWEMCACHE_READ_TIMEOUT.as_nanos()
            + MANHATTAN_TIMEOUT.as_nanos()
            + crate::source::REPLY_ALLOWANCE.as_nanos()
            <= one_sec
    );
    assert!(
        DRAGONFLY_READ_TIMEOUT.as_nanos()
            + MANHATTAN_TIMEOUT.as_nanos()
            + crate::source::REPLY_ALLOWANCE.as_nanos()
            <= one_sec
    );
};

pub struct LabelSourceConfig {
    pub datacenter: String,
    pub s2s: S2sPaths,
    pub deterministic_aperture: bool,
    pub twemcache_client_name: Option<String>,
    pub label_cache_eds: Option<String>,
    pub cache_capacity: Option<usize>,
    pub outage_manhattan_keys_per_sec: Option<u32>,
    pub stats: Option<Arc<dyn StatsReceiverExt>>,
    pub init_deadline: tokio::time::Instant,
}

#[derive(Clone)]
pub struct S2sPaths {
    pub cert: String,
    pub key: String,
    pub ca_chain: String,
}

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

#[derive(Debug, thiserror::Error)]
#[error("{}", .0.join("; "))]
pub struct ConnectError(Vec<String>);

pub struct LabelClients {
    manhattan: Arc<MhLabelClient>,
    twemcache: Option<Arc<CacheClient>>,
    dragonfly: Option<Arc<CacheClient>>,
    cache_capacity: Option<usize>,
    encoded_l1: bool,
    outage_manhattan_keys_per_sec: Option<u32>,
    metrics: LabelMetrics,
}

impl LabelClients {
    pub async fn connect(config: LabelSourceConfig) -> Result<Self, ConnectError> {
        let LabelSourceConfig {
            datacenter,
            s2s,
            deterministic_aperture,
            twemcache_client_name,
            label_cache_eds,
            cache_capacity,
            outage_manhattan_keys_per_sec,
            stats,
            init_deadline,
        } = config;
        let manhattan = async {
            let manhattan = retry("manhattan", init_deadline, || {
                MhLabelClient::new(&datacenter, s2s.manhattan_config(), deterministic_aperture)
            })
            .await?;
            warm_manhattan(&manhattan).await;
            Ok::<_, String>(manhattan)
        };
        let twemcache = async {
            let Some(client_name) = &twemcache_client_name else {
                return Ok(None);
            };
            let twemcache = retry("twemcache", init_deadline, || {
                twemcache_client(&datacenter, client_name.clone(), &s2s)
            })
            .await?;
            let start = Instant::now();
            let server_count = twemcache.warm_up().await;
            info!(
                server_count,
                latency_ms = elapsed_ms(start),
                "Cache client connected to {CACHE_PATH}"
            );
            warm_cache(&twemcache).await;
            Ok::<_, String>(Some(Arc::new(twemcache)))
        };
        let dragonfly = async {
            let Some(eds) = &label_cache_eds else {
                return Ok(None);
            };
            let dragonfly =
                connect_label_cache(eds, &s2s, DRAGONFLY_READ_TIMEOUT, init_deadline).await?;
            Ok::<_, String>(Some(Arc::new(dragonfly)))
        };
        match tokio::join!(manhattan, twemcache, dragonfly) {
            (Ok(manhattan), Ok(twemcache), Ok(dragonfly)) => Ok(Self {
                manhattan: Arc::new(manhattan),
                twemcache,
                dragonfly,
                cache_capacity,
                encoded_l1: false,
                outage_manhattan_keys_per_sec,
                metrics: LabelMetrics::new(stats),
            }),
            (manhattan, twemcache, dragonfly) => Err(ConnectError(
                [manhattan.err(), twemcache.err(), dragonfly.err()]
                    .into_iter()
                    .flatten()
                    .collect(),
            )),
        }
    }

    #[must_use]
    pub fn with_encoded_l1(mut self) -> Self {
        self.encoded_l1 = true;
        self
    }

    pub fn into_source(
        self,
        warm_fetcher: Option<Arc<dyn WarmFetcher>>,
        serving_mode: ServingMode,
    ) -> SafetyLabelSource {
        let Self {
            manhattan,
            twemcache,
            dragonfly,
            cache_capacity,
            encoded_l1,
            outage_manhattan_keys_per_sec,
            metrics,
        } = self;
        let twemcache = twemcache.map(|twemcache| -> Arc<dyn CacheRead> { twemcache });
        let warmer = warm_fetcher.map(|fetcher| {
            info!("Twemcache warmer enabled");
            CacheWarmer::spawn(fetcher, metrics.clone())
        });
        let mut remote = RemoteSource::new(twemcache, warmer, manhattan, metrics.clone());
        if let Some(budget) = outage_manhattan_keys_per_sec {
            remote = remote.with_outage_budget(budget);
        }
        if let Some(dragonfly) = dragonfly {
            remote = remote.with_dragonfly(dragonfly, serving_mode);
        }
        if encoded_l1 {
            SafetyLabelSource::new_encoded(Arc::new(remote), cache_capacity, metrics)
        } else {
            SafetyLabelSource::new(Arc::new(remote), cache_capacity, metrics)
        }
    }
}

impl LabelCacheInvalidator {
    pub async fn connect(
        label_cache_eds: &str,
        s2s: &S2sPaths,
        stats: Option<Arc<dyn StatsReceiverExt>>,
        init_deadline: tokio::time::Instant,
    ) -> Result<Self, ConnectError> {
        let dragonfly = connect_label_cache(
            label_cache_eds,
            s2s,
            DRAGONFLY_INVALIDATE_TIMEOUT,
            init_deadline,
        )
        .await
        .map_err(|e| ConnectError(vec![e]))?;
        Ok(Self::spawn(Arc::new(dragonfly), LabelMetrics::new(stats)))
    }
}

async fn connect_label_cache(
    eds: &str,
    s2s: &S2sPaths,
    request_timeout: Duration,
    init_deadline: tokio::time::Instant,
) -> Result<CacheClient, String> {
    let dragonfly = retry("dragonfly", init_deadline, || {
        dragonfly_client(eds, s2s, request_timeout)
    })
    .await?;
    warm_cache(&dragonfly).await;
    Ok(dragonfly)
}

async fn retry<T, E, Fut>(
    client: &str,
    deadline: tokio::time::Instant,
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
        let attempt_timeout = INIT_ATTEMPT_TIMEOUT.min(deadline.saturating_duration_since(now));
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
        backoff = (backoff * 2).min(INIT_MAX_BACKOFF);
        attempt += 1;
    }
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

async fn dragonfly_client(
    eds: &str,
    s2s: &S2sPaths,
    request_timeout: Duration,
) -> Result<CacheClient, String> {
    let start = Instant::now();
    let discovery = Arc::new(XdsDiscovery::new(eds).await.map_err(|e| e.to_string())?);
    let config = ClientConfig::builder()
        .request_timeout(request_timeout)
        .connect_timeout(Duration::from_secs(5))
        .ring_hash(RingHash::XXHash64)
        .hash_algorithm(HashAlgorithm::MurmurHash2)
        .connections_per_endpoint(2)
        .failure_accrual_enabled(false)
        .build();
    let client = ClientBuilder::new(Protocol::Redis, discovery, config)
        .with_tls(s2s.tls_config())
        .build()
        .await
        .map_err(|e| e.to_string())?;
    let server_count = client.warm_up().await;
    if server_count == 0 {
        return Err(format!("xDS discovered no label-cache servers for {eds}"));
    }
    info!(
        server_count,
        latency_ms = elapsed_ms(start),
        "Label cache client connected to {eds}"
    );
    Ok(client)
}

fn elapsed_ms(start: Instant) -> u64 {
    crate::dragonfly::millis(start.elapsed())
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
        let result: Result<(), String> = retry("dragonfly", start + budget, || async {
            std::future::pending::<Result<(), &str>>().await
        })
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
        let err = retry("dragonfly", start + budget, || async {
            std::future::pending::<Result<(), &str>>().await
        })
        .await
        .unwrap_err();

        assert!(err.contains("250ms"), "expected 250ms in error: {err}");
    }
}
