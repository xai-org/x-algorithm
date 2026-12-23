use std::time::Duration;

use anyhow::Context;
use clap::Parser;
use tokio::sync::watch;
use tokio::time::Instant;
use xai_kafka::{KafkaConsumerConfig, KafkaConsumerConfigBuilder};

use crate::consistency::{
    ConsistencyCheckConfig, ConsistencyCooldownConfig, DEFAULT_CONSISTENCY_COOLDOWN_DURATION_SECS,
    DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_MISMATCHES,
    DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_SAMPLES, DEFAULT_CONSISTENCY_COOLDOWN_FAST_WINDOW_SECS,
    DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_MISMATCHES,
    DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_PPM,
    DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_SAMPLES,
    DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_WINDOW_SECS, DEFAULT_CONSISTENCY_COOLDOWN_TTL_SECS,
    DEFAULT_CONSISTENCY_MAX_KEYS_PER_SEC,
};
use crate::l1_cache::{
    HealthyTtl, L1CacheConfig, L1InvalidationGuardConfig, PostAgeTtlTiers,
    DEFAULT_ANTI_REPOISON_WINDOW_SECS, DEFAULT_INVALIDATION_COOLDOWN_TTL_SECS,
    DEFAULT_INVALIDATION_COOLDOWN_WINDOW_SECS, DEFAULT_L1_GHOST_ALLOCATION, DEFAULT_LOCAL_TTL_SECS,
    DEFAULT_POST_AGE_TTL_TIERS_SPEC, DEFAULT_RECENT_INVALIDATION_CAPACITY,
};

pub const SERVICE_NAME: &str = "xai-safety-label-store";
const DEFAULT_LABEL_CACHE_CAPACITY: usize = 4_000_000;
pub(crate) const DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC: u32 = 5_000;
const POLL_TIMEOUT_MS: u64 = 10;

const _: () = {
    assert!(POLL_TIMEOUT_MS > 0 && POLL_TIMEOUT_MS < 1_000);
};

#[derive(Clone)]
pub struct S2sPaths {
    pub cert: String,
    pub key: String,
    pub ca_chain: String,
}

pub struct L1Invalidation {
    pub kafka: Box<KafkaConsumerConfig>,
    pub ready_timeout: Duration,
    pub lookback: Duration,
    pub drain_deadline: watch::Receiver<Option<Instant>>,
}

pub struct StoreConfig {
    pub app_env: String,
    pub s2s: S2sPaths,
    pub twemcache_client_name: String,
    pub warm_strato: bool,
    pub(crate) l1_cache: L1CacheConfig,
    pub outage_manhattan_keys_per_sec: u32,
    pub(crate) consistency_check: ConsistencyCheckConfig,
    pub l1_invalidation: Option<L1Invalidation>,
}

#[derive(Parser, Debug)]
#[command(about = "Safety Label Store gRPC server")]
pub struct Args {
    #[arg(long, default_value_t = 50051u16)]
    pub grpc_port: u16,
    #[arg(long, default_value_t = 9090u16)]
    pub metrics_port: u16,
    #[arg(long)]
    pub datacenter: String,
    #[arg(long, default_value = "")]
    pub otel_endpoint: String,
    #[arg(long, env = "APP_ENV")]
    pub app_env: String,
    #[arg(long, env = "TWEMCACHE_CLIENT_NAME")]
    pub twemcache_client_name: String,
    #[arg(
        long,
        env = "STRATO_WARM_ENABLED",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    pub strato_warm_enabled: bool,
    #[arg(
        long,
        env = "LABEL_CACHE_CAPACITY",
        default_value_t = DEFAULT_LABEL_CACHE_CAPACITY
    )]
    pub label_cache_capacity: usize,
    #[arg(
        long,
        env = "L1_GHOST_ALLOCATION",
        default_value_t = DEFAULT_L1_GHOST_ALLOCATION
    )]
    pub l1_ghost_allocation: f64,
    #[arg(
        long,
        env = "OUTAGE_MANHATTAN_KEYS_PER_SEC",
        default_value_t = DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC
    )]
    pub outage_manhattan_keys_per_sec: u32,
    #[arg(
        long,
        env = "L1_INVALIDATION_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    pub l1_invalidation_enabled: bool,
    #[arg(long, env = "L1_TTL_SECS", default_value_t = DEFAULT_LOCAL_TTL_SECS)]
    pub l1_ttl_secs: u64,
    #[arg(long, env = "L1_HEALTHY_TTL_SECS", default_value_t = 900)]
    pub l1_healthy_ttl_secs: u64,
    #[arg(
        long,
        env = "L1_POST_AGE_TTL_TIERS",
        default_value = DEFAULT_POST_AGE_TTL_TIERS_SPEC
    )]
    pub l1_post_age_ttl_tiers: String,
    #[arg(
        long,
        env = "L1_RECENT_INVALIDATION_CAPACITY",
        default_value_t = DEFAULT_RECENT_INVALIDATION_CAPACITY
    )]
    pub l1_recent_invalidation_capacity: usize,
    #[arg(
        long,
        env = "L1_ANTI_REPOISON_WINDOW_SECS",
        default_value_t = DEFAULT_ANTI_REPOISON_WINDOW_SECS
    )]
    pub l1_anti_repoison_window_secs: u64,
    #[arg(
        long,
        env = "L1_INVALIDATION_COOLDOWN_WINDOW_SECS",
        default_value_t = DEFAULT_INVALIDATION_COOLDOWN_WINDOW_SECS
    )]
    pub l1_invalidation_cooldown_window_secs: u64,
    #[arg(
        long,
        env = "L1_INVALIDATION_COOLDOWN_TTL_SECS",
        default_value_t = DEFAULT_INVALIDATION_COOLDOWN_TTL_SECS
    )]
    pub l1_invalidation_cooldown_ttl_secs: u64,
    #[arg(long, env = "L1_INVALIDATION_READY_TIMEOUT_SECS", default_value_t = 10)]
    pub l1_invalidation_ready_timeout_secs: u64,
    #[arg(long, env = "L1_INVALIDATION_LOOKBACK_SECS", default_value_t = 60)]
    pub l1_invalidation_lookback_secs: u64,
    #[arg(long, env = "L1_CONSISTENCY_CHECK_ONE_IN", default_value_t = 0)]
    pub l1_consistency_check_one_in: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_CHECK_MAX_KEYS_PER_SEC",
        default_value_t = DEFAULT_CONSISTENCY_MAX_KEYS_PER_SEC
    )]
    pub l1_consistency_check_max_keys_per_sec: u32,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_TTL_SECS",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_TTL_SECS
    )]
    pub l1_consistency_cooldown_ttl_secs: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_DURATION_SECS",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_DURATION_SECS
    )]
    pub l1_consistency_cooldown_duration_secs: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_FAST_WINDOW_SECS",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_FAST_WINDOW_SECS
    )]
    pub l1_consistency_cooldown_fast_window_secs: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_FAST_MIN_MISMATCHES",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_MISMATCHES
    )]
    pub l1_consistency_cooldown_fast_min_mismatches: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_FAST_MIN_SAMPLES",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_FAST_MIN_SAMPLES
    )]
    pub l1_consistency_cooldown_fast_min_samples: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_SUSTAINED_WINDOW_SECS",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_WINDOW_SECS
    )]
    pub l1_consistency_cooldown_sustained_window_secs: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_MISMATCHES",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_MISMATCHES
    )]
    pub l1_consistency_cooldown_sustained_min_mismatches: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_SAMPLES",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_SAMPLES
    )]
    pub l1_consistency_cooldown_sustained_min_samples: u64,
    #[arg(
        long,
        env = "L1_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_PPM",
        default_value_t = DEFAULT_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_PPM
    )]
    pub l1_consistency_cooldown_sustained_min_ppm: u64,
    #[arg(long, env = "KAFKA_CLUSTER")]
    pub kafka_cluster: Option<String>,
    #[arg(long, env = "KAFKA_SASL_USERNAME")]
    pub kafka_sasl_username: Option<String>,
    #[arg(long, env = "KAFKA_SASL_PASSWORD", hide_env_values = true)]
    pub kafka_sasl_password: Option<String>,
    #[arg(long, env = "KAFKA_TOPIC")]
    pub kafka_topic: Option<String>,
    #[arg(long, env = "S2S_CRT_PATH")]
    pub s2s_crt_path: String,
    #[arg(long, env = "S2S_KEY_PATH")]
    pub s2s_key_path: String,
    #[arg(long, env = "S2S_CHAIN_PATH")]
    pub s2s_chain_path: String,
}

pub fn store_config(
    args: Args,
    drain_deadline: watch::Receiver<Option<Instant>>,
) -> anyhow::Result<StoreConfig> {
    if args.twemcache_client_name.trim().is_empty() {
        anyhow::bail!("TWEMCACHE_CLIENT_NAME must be non-empty");
    }
    if args.l1_consistency_check_max_keys_per_sec == 0 {
        anyhow::bail!("L1_CONSISTENCY_CHECK_MAX_KEYS_PER_SEC must be at least 1");
    }
    let consistency_cooldown = ConsistencyCooldownConfig {
        ttl: Duration::from_secs(args.l1_consistency_cooldown_ttl_secs),
        duration: Duration::from_secs(args.l1_consistency_cooldown_duration_secs),
        fast_window_secs: args.l1_consistency_cooldown_fast_window_secs,
        fast_min_mismatches: args.l1_consistency_cooldown_fast_min_mismatches,
        fast_min_samples: args.l1_consistency_cooldown_fast_min_samples,
        sustained_window_secs: args.l1_consistency_cooldown_sustained_window_secs,
        sustained_min_mismatches: args.l1_consistency_cooldown_sustained_min_mismatches,
        sustained_min_samples: args.l1_consistency_cooldown_sustained_min_samples,
        sustained_min_ppm: args.l1_consistency_cooldown_sustained_min_ppm,
    };
    consistency_cooldown.validate()?;
    let consistency_check = ConsistencyCheckConfig {
        sample_one_in: args.l1_consistency_check_one_in,
        max_keys_per_sec: args.l1_consistency_check_max_keys_per_sec,
        cooldown: consistency_cooldown,
    };
    let post_age_ttl_tiers = PostAgeTtlTiers::parse(&args.l1_post_age_ttl_tiers)
        .map_err(|err| anyhow::anyhow!("L1_POST_AGE_TTL_TIERS: {err}"))?;
    let invalidation_guard = L1InvalidationGuardConfig {
        recent_invalidation_capacity: args.l1_recent_invalidation_capacity,
        anti_repoison_window: Duration::from_secs(args.l1_anti_repoison_window_secs),
        cooldown_window: Duration::from_secs(args.l1_invalidation_cooldown_window_secs),
        cooldown_ttl: Duration::from_secs(args.l1_invalidation_cooldown_ttl_secs),
    };
    let healthy_ttl = if args.l1_invalidation_enabled {
        HealthyTtl::from_invalidation(
            (args.l1_healthy_ttl_secs > 0).then(|| Duration::from_secs(args.l1_healthy_ttl_secs)),
        )
    } else {
        HealthyTtl::Disabled
    };
    let l1_cache = L1CacheConfig {
        capacity: (args.label_cache_capacity > 0).then_some(args.label_cache_capacity),
        ghost_allocation: args.l1_ghost_allocation,
        local_ttl: Duration::from_secs(args.l1_ttl_secs),
        healthy_ttl,
        post_age_ttl_tiers,
        invalidation_guard,
    };
    l1_cache.validate()?;
    let l1_invalidation = if args.l1_invalidation_enabled {
        Some(L1Invalidation {
            kafka: Box::new(l1_kafka_config(&args)?),
            ready_timeout: Duration::from_secs(args.l1_invalidation_ready_timeout_secs),
            lookback: Duration::from_secs(args.l1_invalidation_lookback_secs),
            drain_deadline,
        })
    } else {
        None
    };
    let Args {
        app_env,
        twemcache_client_name,
        strato_warm_enabled,
        outage_manhattan_keys_per_sec,
        s2s_crt_path,
        s2s_key_path,
        s2s_chain_path,
        ..
    } = args;
    Ok(StoreConfig {
        app_env,
        s2s: S2sPaths {
            cert: s2s_crt_path,
            key: s2s_key_path,
            ca_chain: s2s_chain_path,
        },
        twemcache_client_name,
        warm_strato: strato_warm_enabled,
        l1_cache,
        outage_manhattan_keys_per_sec,
        consistency_check,
        l1_invalidation,
    })
}

fn l1_kafka_config(args: &Args) -> anyhow::Result<KafkaConsumerConfig> {
    let cluster = args
        .kafka_cluster
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .context("KAFKA_CLUSTER is required when L1 invalidation is enabled")?;
    let topic = args
        .kafka_topic
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .context("KAFKA_TOPIC is required when L1 invalidation is enabled")?;
    let group_id = format!("{SERVICE_NAME}-l1-{}-{}", args.app_env, args.datacenter);
    let builder = match sasl_credentials(
        args.kafka_sasl_username.as_deref(),
        args.kafka_sasl_password.as_deref(),
    )? {
        Some((username, password)) => KafkaConsumerConfigBuilder::for_cluster_sasl(
            cluster, topic, group_id, username, password,
        )?
        .with_dc(&args.datacenter),
        None => KafkaConsumerConfigBuilder::for_cluster_mtls_auto(
            cluster,
            topic,
            group_id,
            Some(&args.datacenter),
        )?,
    };
    Ok(builder
        .with_service_name(SERVICE_NAME)
        .with_auto_offset_reset("latest")
        .with_log_connection_close(false)
        .with_fetch_timeout_ms(POLL_TIMEOUT_MS)
        .build()
        .with_skip_to_latest(true)
        .with_enable_auto_commit(false)
        .with_enable_auto_offset_store(false))
}

fn sasl_credentials<'a>(
    username: Option<&'a str>,
    password: Option<&'a str>,
) -> anyhow::Result<Option<(&'a str, &'a str)>> {
    match (username, password) {
        (Some(username), Some(password)) => Ok(Some((username, password))),
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(anyhow::anyhow!(
            "KAFKA_SASL_USERNAME and KAFKA_SASL_PASSWORD must be set together"
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use clap::Parser;
    use tokio::sync::watch;

    use super::{
        sasl_credentials, store_config, Args, StoreConfig, DEFAULT_LABEL_CACHE_CAPACITY,
        DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC,
    };
    use crate::consistency::ConsistencyCheckConfig;
    use crate::l1_cache::{HealthyTtl, L1InvalidationGuardConfig, PostAgeTtlTiers};

    const TWEMCACHE: &str = "--twemcache-client-name=xai-safety-label-store";
    const KAFKA: [&str; 4] = [
        "--kafka-cluster=main-2",
        "--kafka-topic=topic",
        "--kafka-sasl-username=u",
        "--kafka-sasl-password=p",
    ];

    fn args(flags: &[&str]) -> Args {
        let required = [
            "store",
            "--datacenter=atla",
            "--app-env=prod",
            "--s2s-crt-path=crt",
            "--s2s-key-path=key",
            "--s2s-chain-path=chain",
        ];
        Args::try_parse_from(required.iter().chain(flags).copied()).unwrap()
    }

    fn config(flags: &[&str]) -> anyhow::Result<StoreConfig> {
        store_config(args(flags), watch::channel(None).1)
    }

    fn missing(flags: &[&str]) -> String {
        format!("{:#}", config(flags).err().unwrap())
    }

    #[test]
    fn store_config_parses_capacity_warmer_and_outage_budget() {
        let defaults = config(&[TWEMCACHE]).unwrap();
        assert_eq!(defaults.twemcache_client_name, "xai-safety-label-store");
        assert!(defaults.warm_strato);
        assert_eq!(
            defaults.l1_cache.capacity,
            Some(DEFAULT_LABEL_CACHE_CAPACITY)
        );
        assert!(
            (defaults.l1_cache.ghost_allocation - crate::l1_cache::DEFAULT_L1_GHOST_ALLOCATION)
                .abs()
                < f64::EPSILON
        );
        assert_eq!(
            defaults.outage_manhattan_keys_per_sec,
            DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC
        );

        let disabled = config(&[
            TWEMCACHE,
            "--strato-warm-enabled=false",
            "--label-cache-capacity=0",
            "--l1-ghost-allocation=0.25",
        ])
        .unwrap();
        assert!(!disabled.warm_strato);
        assert_eq!(disabled.l1_cache.capacity, None);
        assert!((disabled.l1_cache.ghost_allocation - 0.25).abs() < f64::EPSILON);

        assert!(missing(&[TWEMCACHE, "--l1-ghost-allocation=-0.1"]).contains("L1_GHOST_ALLOCATION"));
        assert!(missing(&[TWEMCACHE, "--l1-ghost-allocation=1.1"]).contains("L1_GHOST_ALLOCATION"));
        assert!(missing(&[TWEMCACHE, "--l1-ghost-allocation=nan"]).contains("L1_GHOST_ALLOCATION"));
        assert!(missing(&["--twemcache-client-name=  "]).contains("TWEMCACHE_CLIENT_NAME"));
    }

    #[test]
    fn both_credentials_select_sasl_and_neither_selects_mtls() {
        assert_eq!(
            sasl_credentials(Some("u"), Some("p")).unwrap(),
            Some(("u", "p"))
        );
        assert_eq!(sasl_credentials(None, None).unwrap(), None);
    }

    #[test]
    fn one_credential_without_the_other_is_an_error() {
        assert!(sasl_credentials(Some("u"), None).is_err());
        assert!(sasl_credentials(None, Some("p")).is_err());
    }

    #[test]
    fn l1_invalidation_and_ttl_flags_validate_and_wire_config() {
        let defaults = config(&[TWEMCACHE]).unwrap();
        assert_eq!(defaults.l1_cache.local_ttl, Duration::from_secs(10));
        assert_eq!(defaults.l1_cache.healthy_ttl, HealthyTtl::Disabled);
        assert_eq!(
            defaults.l1_cache.post_age_ttl_tiers,
            PostAgeTtlTiers::default_refined_safe()
        );
        assert_eq!(
            defaults.l1_cache.invalidation_guard,
            L1InvalidationGuardConfig::default()
        );
        assert!(defaults.l1_invalidation.is_none());

        let full = config(&[
            TWEMCACHE,
            "--l1-ttl-secs=30",
            "--l1-post-age-ttl-tiers=60:20,300:90",
            "--l1-recent-invalidation-capacity=500000",
            "--l1-anti-repoison-window-secs=15",
            "--l1-invalidation-cooldown-window-secs=180",
            "--l1-invalidation-cooldown-ttl-secs=25",
            "--l1-invalidation-enabled=true",
            KAFKA[0],
            KAFKA[1],
            KAFKA[2],
            KAFKA[3],
        ])
        .unwrap();
        assert_eq!(full.l1_cache.local_ttl, Duration::from_secs(30));
        assert_eq!(
            full.l1_cache.healthy_ttl,
            HealthyTtl::from_invalidation(Some(Duration::from_secs(900)))
        );
        assert_eq!(
            full.l1_cache.post_age_ttl_tiers,
            PostAgeTtlTiers::parse("60:20,300:90").unwrap()
        );
        assert_eq!(
            full.l1_cache
                .invalidation_guard
                .recent_invalidation_capacity,
            500_000
        );
        assert_eq!(
            full.l1_cache.invalidation_guard.anti_repoison_window,
            Duration::from_secs(15)
        );
        assert_eq!(
            full.l1_cache.invalidation_guard.cooldown_window,
            Duration::from_secs(180)
        );
        assert_eq!(
            full.l1_cache.invalidation_guard.cooldown_ttl,
            Duration::from_secs(25)
        );
        let l1 = full.l1_invalidation.expect("l1 invalidation wired");
        assert_eq!(l1.ready_timeout, Duration::from_secs(10));
        assert_eq!(l1.lookback, Duration::from_secs(60));
        assert!(l1.kafka.skip_to_latest);
        assert!(!l1.kafka.enable_auto_commit);
        assert!(!l1.kafka.enable_auto_offset_store);
        assert_eq!(l1.kafka.group_id, "xai-safety-label-store-l1-prod-atla");

        assert_eq!(
            config(&[TWEMCACHE, "--l1-post-age-ttl-tiers="])
                .unwrap()
                .l1_cache
                .post_age_ttl_tiers,
            PostAgeTtlTiers::disabled()
        );
        assert!(
            missing(&[TWEMCACHE, "--l1-post-age-ttl-tiers=120:45,60:15"])
                .contains("L1_POST_AGE_TTL_TIERS")
        );
        assert!(
            missing(&[TWEMCACHE, "--l1-post-age-ttl-tiers=30:0"]).contains("L1_POST_AGE_TTL_TIERS")
        );

        let eviction_only = config(&[
            TWEMCACHE,
            "--l1-ttl-secs=30",
            "--l1-invalidation-enabled=true",
            "--l1-healthy-ttl-secs=0",
            "--l1-invalidation-ready-timeout-secs=25",
            "--l1-invalidation-lookback-secs=90",
            KAFKA[0],
            KAFKA[1],
            KAFKA[2],
            KAFKA[3],
        ])
        .unwrap();
        assert_eq!(eviction_only.l1_cache.healthy_ttl, HealthyTtl::EvictionOnly);
        let eviction_l1 = eviction_only.l1_invalidation.expect("wired");
        assert_eq!(eviction_l1.ready_timeout, Duration::from_secs(25));
        assert_eq!(eviction_l1.lookback, Duration::from_secs(90));

        assert!(config(&[
            TWEMCACHE,
            "--l1-ttl-secs=30",
            "--l1-invalidation-enabled=true",
            "--l1-healthy-ttl-secs=30",
            KAFKA[0],
            KAFKA[1],
            KAFKA[2],
            KAFKA[3],
        ])
        .is_ok());
        assert!(missing(&[TWEMCACHE, "--l1-ttl-secs=0"]).contains("L1_TTL_SECS"));
        assert!(missing(&[
            TWEMCACHE,
            "--l1-ttl-secs=30",
            "--l1-invalidation-enabled=true",
            "--l1-healthy-ttl-secs=29",
            KAFKA[0],
            KAFKA[1],
            KAFKA[2],
            KAFKA[3],
        ])
        .contains("L1_HEALTHY_TTL_SECS"));
        assert!(missing(&[TWEMCACHE, "--l1-invalidation-enabled=true"]).contains("KAFKA_CLUSTER"));
    }

    #[test]
    fn consistency_check_and_cooldown_flags_validate_and_wire_config() {
        let defaults = config(&[TWEMCACHE]).unwrap().consistency_check;
        assert_eq!(defaults, ConsistencyCheckConfig::default());

        let custom = config(&[
            TWEMCACHE,
            "--l1-consistency-check-one-in=10000",
            "--l1-consistency-check-max-keys-per-sec=150",
            "--l1-consistency-cooldown-ttl-secs=45",
            "--l1-consistency-cooldown-duration-secs=600",
            "--l1-consistency-cooldown-fast-window-secs=30",
            "--l1-consistency-cooldown-fast-min-mismatches=4",
            "--l1-consistency-cooldown-fast-min-samples=800",
            "--l1-consistency-cooldown-sustained-window-secs=240",
            "--l1-consistency-cooldown-sustained-min-mismatches=5",
            "--l1-consistency-cooldown-sustained-min-samples=4000",
            "--l1-consistency-cooldown-sustained-min-ppm=200",
        ])
        .unwrap()
        .consistency_check;
        assert_eq!(custom.sample_one_in, 10_000);
        assert_eq!(custom.max_keys_per_sec, 150);
        assert_eq!(custom.cooldown.ttl, Duration::from_secs(45));
        assert_eq!(custom.cooldown.duration, Duration::from_secs(600));
        assert_eq!(custom.cooldown.fast_window_secs, 30);
        assert_eq!(custom.cooldown.fast_min_mismatches, 4);
        assert_eq!(custom.cooldown.fast_min_samples, 800);
        assert_eq!(custom.cooldown.sustained_window_secs, 240);
        assert_eq!(custom.cooldown.sustained_min_mismatches, 5);
        assert_eq!(custom.cooldown.sustained_min_samples, 4_000);
        assert_eq!(custom.cooldown.sustained_min_ppm, 200);

        assert!(
            missing(&[TWEMCACHE, "--l1-consistency-check-max-keys-per-sec=0"])
                .contains("L1_CONSISTENCY_CHECK_MAX_KEYS_PER_SEC")
        );
        assert!(
            missing(&[TWEMCACHE, "--l1-consistency-cooldown-fast-window-secs=0"])
                .contains("L1_CONSISTENCY_COOLDOWN_FAST_WINDOW_SECS")
        );
        assert!(missing(&[
            TWEMCACHE,
            "--l1-consistency-cooldown-sustained-window-secs=3601"
        ])
        .contains("L1_CONSISTENCY_COOLDOWN_SUSTAINED_WINDOW_SECS"));
        assert!(
            missing(&[TWEMCACHE, "--l1-consistency-cooldown-fast-min-mismatches=0"])
                .contains("L1_CONSISTENCY_COOLDOWN_FAST_MIN_MISMATCHES")
        );
        assert!(missing(&[
            TWEMCACHE,
            "--l1-consistency-cooldown-sustained-min-mismatches=0"
        ])
        .contains("L1_CONSISTENCY_COOLDOWN_SUSTAINED_MIN_MISMATCHES"));
        assert!(
            !config(&[TWEMCACHE, "--l1-consistency-cooldown-ttl-secs=0"])
                .unwrap()
                .consistency_check
                .cooldown
                .is_enabled()
        );
    }
}
