use clap::Parser;

const MAX_TIMEOUT_MS: u64 = 600_000;

#[derive(Parser, Debug)]
#[command(
    name = env!("CARGO_PKG_NAME"),
    about = "Abuse enforcement HTTP service backed by AIS via ThriftMux"
)]
pub struct Config {
    #[arg(long, default_value_t = 9090, env = "PORT")]
    pub port: u16,

    #[arg(
        long,
        default_value = "/s/action-intake-service/action-intake-service:thrift",
        env = "AIS_WILY_PATH"
    )]
    pub ais_wily_path: String,

    #[arg(
        long,
        default_value = "action-intake-service.action-intake-service.prod.atla.s2s.twttr.net",
        env = "AIS_TLS_SERVER_NAME"
    )]
    pub ais_tls_server_name: String,

    #[arg(long, default_value = "atla", env = "AIS_ZONE")]
    pub ais_zone: String,

    #[arg(
        long,
        default_value_t = 2000,
        env = "AIS_REQUEST_TIMEOUT_MS",
        value_parser = clap::value_parser!(u64).range(1..=MAX_TIMEOUT_MS)
    )]
    pub ais_request_timeout_ms: u64,

    #[arg(
        long,
        default_value_t = 3000,
        env = "AIS_CALL_DEADLINE_MS",
        value_parser = clap::value_parser!(u64).range(1..=MAX_TIMEOUT_MS)
    )]
    pub ais_call_deadline_ms: u64,

    #[arg(
        long,
        default_value_t = 500,
        env = "AIS_CONNECT_TIMEOUT_MS",
        value_parser = clap::value_parser!(u64).range(50..=30_000)
    )]
    pub ais_connect_timeout_ms: u64,

    #[arg(
        long,
        default_value_t = 750,
        env = "AIS_TLS_HANDSHAKE_TIMEOUT_MS",
        value_parser = clap::value_parser!(u64).range(50..=30_000)
    )]
    pub ais_tls_handshake_timeout_ms: u64,

    #[arg(
        long,
        default_value_t = 64,
        env = "AIS_POOL_SIZE",
        value_parser = clap::value_parser!(u32).range(1..=4096)
    )]
    pub ais_pool_size: u32,

    #[arg(
        long,
        default_value_t = 2,
        env = "AIS_CONNECT_RETRIES",
        value_parser = clap::value_parser!(u32).range(0..=16)
    )]
    pub ais_connect_retries: u32,

    #[arg(long, env = "AIS_CLIENT_ID")]
    pub ais_client_id: Option<String>,

    #[arg(
        long,
        default_value_t = 16,
        env = "RETRY_MAX_CONCURRENCY",
        value_parser = clap::value_parser!(u32).range(1..=1024)
    )]
    pub retry_max_concurrency: u32,

    #[arg(long, env = "STRATO_CA_CERT_PATH")]
    pub strato_ca_cert_path: Option<String>,

    #[arg(long, env = "STRATO_CLIENT_CERT_PATH")]
    pub strato_client_cert_path: Option<String>,

    #[arg(long, env = "STRATO_CLIENT_KEY_PATH")]
    pub strato_client_key_path: Option<String>,

    #[arg(long, env = "SOCKS_PROXY")]
    pub socks_proxy: Option<String>,

    #[arg(long, default_value_t = false, env = "KAFKA_CONSUMER_ENABLED")]
    pub kafka_consumer_enabled: bool,

    #[arg(long, default_value = "phoenix", env = "KAFKA_CONSUMER_MTLS_CLUSTER")]
    pub kafka_consumer_mtls_cluster: String,

    #[arg(long, default_value = "atla", env = "KAFKA_CONSUMER_MTLS_ZONE")]
    pub kafka_consumer_mtls_zone: String,

    #[arg(
        long,
        default_value = "/usr/local/etc/resources/topic_labels.json",
        env = "TOPIC_LABELS_CONFIG"
    )]
    pub topic_labels_config: String,

    #[arg(long, env = "BACKFILL_TOPIC")]
    pub backfill_topic: Option<String>,

    #[arg(long, env = "BACKFILL_CLAIMS_PG_DSN", hide_env_values = true)]
    pub backfill_claims_pg_dsn: Option<String>,

    #[arg(long, env = "BACKFILL_PAGE_KEYS", value_delimiter = ',')]
    pub backfill_page_keys: Vec<String>,

    #[arg(long, env = "BACKFILL_SENDER_KEYS", value_delimiter = ',')]
    pub backfill_sender_keys: Vec<String>,

    #[arg(long, default_value_t = 0, env = "BACKFILL_MAX_RATE_PER_SEC")]
    pub backfill_max_rate_per_sec: u32,

    #[arg(long, env = "BACKFILL_SERVICE_CONFIG_JSON")]
    pub backfill_service_config_json: Option<String>,

    #[arg(long, env = "KAFKA_CONSUMER_GROUP_ID")]
    pub kafka_consumer_group_id: Option<String>,

    #[arg(long, default_value_t = 256, env = "KAFKA_MAX_MESSAGES_PER_POLL")]
    pub kafka_max_messages_per_poll: usize,

    #[arg(long, default_value_t = 64, env = "KAFKA_MAX_IN_FLIGHT")]
    pub kafka_max_in_flight: usize,

    #[arg(
        long,
        default_value_t = 35,
        env = "KAFKA_FETCH_TIMEOUT_MS",
        value_parser = clap::value_parser!(u64).range(1..=60_000)
    )]
    pub kafka_fetch_timeout_ms: u64,

    #[arg(
        long,
        default_value = "mltraining",
        env = "KAFKA_PRODUCER_MTLS_CLUSTER"
    )]
    pub kafka_producer_mtls_cluster: String,

    #[arg(long, default_value = "atla", env = "KAFKA_PRODUCER_MTLS_ZONE")]
    pub kafka_producer_mtls_zone: String,

    #[arg(long, default_value_t = true, env = "KAFKA_SELF_DELETE_ENABLED")]
    pub kafka_self_delete_enabled: bool,

    #[arg(long, default_value_t = 15, env = "KAFKA_WATCHDOG_INTERVAL_SECS")]
    pub kafka_watchdog_interval_secs: u64,

    #[arg(long, default_value_t = 120, env = "KAFKA_WATCHDOG_STALE_SECS")]
    pub kafka_watchdog_stale_secs: u64,

    #[arg(long, default_value_t = 240, env = "KAFKA_WATCHDOG_SELF_DELETE_SECS")]
    pub kafka_watchdog_self_delete_secs: u64,

    #[arg(long, default_value_t = 2.0, env = "KAFKA_WATCHDOG_ERROR_RATE_PER_SEC")]
    pub kafka_watchdog_error_rate_per_sec: f64,

    #[arg(
        long,
        default_value_t = 60,
        env = "KAFKA_WATCHDOG_ERROR_SELF_DELETE_SECS"
    )]
    pub kafka_watchdog_error_self_delete_secs: u64,

    #[arg(long, default_value = "atla", env = "GIZMODUCK_ZONE")]
    pub gizmoduck_zone: String,

    #[arg(
        long,
        default_value = "xai-abuse-enforcement-service.prod",
        env = "GIZMODUCK_CLIENT_ID"
    )]
    pub gizmoduck_client_id: String,

    #[arg(long, env = "TEST_ACCOUNT_EMAIL_DOMAINS", value_delimiter = ',')]
    pub test_account_email_domains: Vec<String>,

    #[arg(long, env = "TEST_ACCOUNT_ROLES", value_delimiter = ',')]
    pub test_account_roles: Vec<String>,

    #[arg(long, env = "TEST_ACCOUNT_CREATION_CIDRS", value_delimiter = ',')]
    pub test_account_creation_cidrs: Vec<String>,

    #[arg(long, default_value = "atla", env = "POST_LABELS_ZONE")]
    pub post_labels_zone: String,

    #[arg(
        long,
        default_value = "platform-manipulation/isHighPageRankV2.User",
        env = "HIGH_PAGE_RANK_COLUMN"
    )]
    pub high_page_rank_column: String,

    #[arg(
        long,
        default_value = "platform-manipulation/isGreyBadge.User",
        env = "GREY_BADGE_COLUMN"
    )]
    pub grey_badge_column: String,

    #[arg(
        long,
        default_value_t = 300,
        env = "CRED_CACHE_TTL_SECS",
        value_parser = clap::value_parser!(u64).range(0..=3600)
    )]
    pub cred_cache_ttl_secs: u64,

    #[arg(
        long,
        default_value_t = 200_000,
        env = "CRED_CACHE_CAPACITY",
        value_parser = clap::value_parser!(u64).range(1..=2_000_000)
    )]
    pub cred_cache_capacity: u64,

    #[arg(
        long,
        default_value = "user_activity/uas_by_client.User",
        env = "UAS_COLUMN"
    )]
    pub uas_column: String,

    #[arg(
        long,
        default_value = "tweetypie/federated/tweetForApiTweetV3.Tweet",
        env = "REPLY_PARENT_COLUMN"
    )]
    pub reply_parent_column: String,

    #[arg(
        long,
        default_value = "note_tweet/fields/entitySet.NoteTweet",
        env = "NOTE_TWEET_ENTITY_SET_COLUMN"
    )]
    pub note_tweet_entity_set_column: String,

    #[arg(long, default_value_t = 3000, env = "REPLY_PARENT_TIMEOUT_MS")]
    pub reply_parent_timeout_ms: u64,

    #[arg(long, env = "GROWTHBOOK_URL")]
    pub growthbook_url: Option<String>,

    #[arg(long, env = "GROWTHBOOK_KEY")]
    pub growthbook_key: Option<String>,

    #[arg(
        long,
        default_value = "https://api.growthbook.io",
        env = "GROWTHBOOK_ADMIN_API_HOST"
    )]
    pub growthbook_admin_api_host: String,

    #[arg(long, env = "GROWTHBOOK_ADMIN_API_KEY")]
    pub growthbook_admin_api_key: Option<String>,

    #[arg(
        long,
        default_value = "xai_abuse_enforcement_service_config",
        env = "GROWTHBOOK_FEATURE_KEY"
    )]
    pub growthbook_feature_key: String,

    #[arg(long, default_value = "production", env = "GROWTHBOOK_ENVIRONMENT")]
    pub growthbook_environment: String,

    #[arg(long, default_value = "omega", env = "MH_CLUSTER")]
    pub mh_cluster: String,

    #[arg(
        long,
        default_value = "xai_abuse_enforcement_service",
        env = "MH_APP_ID"
    )]
    pub mh_app_id: String,

    #[arg(
        long,
        default_value = "enforcement_service_staging",
        env = "MH_DATASET"
    )]
    pub mh_dataset: String,

    #[arg(long, default_value = "atla", env = "MH_DATACENTER")]
    pub mh_datacenter: String,

    #[arg(long, env = "LIMITER_DATACENTER")]
    pub limiter_datacenter: Option<String>,

    #[arg(
        long,
        default_value = "xai-abuse-enforcement-service-enforcements-staging",
        env = "LIMITER_FEATURE"
    )]
    pub limiter_feature: String,

    #[arg(
        long,
        default_value = "xai_abuse_enforcement_service",
        env = "LIMITER_CLIENT_ID"
    )]
    pub limiter_client_id: String,

    #[arg(long, default_value_t = true, env = "LIMITER_FAIL_OPEN")]
    pub limiter_fail_open: bool,

    #[arg(long, env = "LIMITER_CA_CERT_PATH")]
    pub limiter_ca_cert_path: Option<String>,

    #[arg(long, env = "LIMITER_CLIENT_CERT_PATH")]
    pub limiter_client_cert_path: Option<String>,

    #[arg(long, env = "LIMITER_CLIENT_KEY_PATH")]
    pub limiter_client_key_path: Option<String>,

    #[arg(long)]
    pub dry_run: bool,

    #[arg(long, default_value_t = 500_000, env = "MAX_ENFORCEMENTS_PER_DAY")]
    pub max_enforcements_per_day: u32,

    #[arg(long, default_value_t = 500_000, env = "MAX_POST_ENFORCEMENTS_PER_DAY")]
    pub max_post_enforcements_per_day: u32,

    #[arg(long, env = "OVERTURN_HOLD_LEDGER_URL")]
    pub overturn_hold_ledger_url: Option<String>,

    #[arg(long, env = "OVERTURN_HOLD_STARTUP_PROBE")]
    pub overturn_hold_startup_probe: Option<String>,

    #[arg(long, env = "OVERTURN_HOLD_ENV")]
    pub overturn_hold_env: Option<String>,

    #[arg(long, default_value_t = 86400, env = "DEDUP_TTL_SECS")]
    pub dedup_ttl_secs: u64,

    #[arg(long, default_value_t = 900, env = "DEDUP_SKIP_TTL_SECS")]
    pub dedup_skip_ttl_secs: u64,

    #[arg(long, default_value_t = 5, env = "DRAIN_PERIOD_SECS")]
    pub drain_period_secs: u64,

    #[arg(long, env = "API_KEYS_JSON")]
    pub api_keys_json: Option<String>,
}

impl Config {
    pub fn kafka_group_id(&self) -> String {
        self.kafka_consumer_group_id
            .clone()
            .unwrap_or_else(|| env!("CARGO_PKG_NAME").to_string())
    }

    pub fn ais_call_deadline_ms(&self) -> u64 {
        self.ais_call_deadline_ms.max(self.ais_request_timeout_ms)
    }

    pub fn ais_timeout_warning(&self) -> Option<String> {
        let (connect, handshake, deadline) = (
            self.ais_connect_timeout_ms,
            self.ais_tls_handshake_timeout_ms,
            self.ais_call_deadline_ms(),
        );
        (connect + handshake >= deadline).then(|| {
            format!(
                "AIS connect timeout ({connect} ms) plus TLS handshake timeout ({handshake} ms) is not below the call deadline ({deadline} ms); a stalled endpoint is cut off by the deadline before the client can eject it or try another"
            )
        })
    }

    pub fn ais_client_id(&self) -> Option<String> {
        self.ais_client_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
    }

    pub fn test_account_policy(&self) -> anyhow::Result<crate::safety_checks::TestAccountPolicy> {
        crate::safety_checks::TestAccountPolicy::new(
            &self.test_account_email_domains,
            &self.test_account_roles,
            &self.test_account_creation_cidrs,
        )
        .map_err(anyhow::Error::msg)
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::Config;

    #[test]
    fn kafka_defaults_preserve_consumer_and_watchdog_behavior() {
        let config = Config::parse_from(["xai-abuse-enforcement-service"]);

        assert!(!config.kafka_consumer_enabled);
        assert_eq!(config.backfill_topic, None);
        assert_eq!(config.kafka_consumer_mtls_cluster, "phoenix");
        assert_eq!(config.kafka_consumer_mtls_zone, "atla");
        assert_eq!(config.kafka_group_id(), "xai-abuse-enforcement-service");
        assert_eq!(config.kafka_max_messages_per_poll, 256);
        assert_eq!(config.kafka_max_in_flight, 64);
        assert!(config.kafka_self_delete_enabled);
        assert_eq!(config.kafka_watchdog_interval_secs, 15);
        assert_eq!(config.kafka_watchdog_stale_secs, 120);
        assert_eq!(config.kafka_watchdog_self_delete_secs, 240);
        assert_eq!(config.kafka_watchdog_error_rate_per_sec, 2.0);
        assert_eq!(config.kafka_watchdog_error_self_delete_secs, 60);
    }

    #[test]
    fn overturn_hold_ledger_url_defaults_unset() {
        let config = Config::parse_from(["xai-abuse-enforcement-service"]);
        assert_eq!(config.overturn_hold_ledger_url, None);
        let config = Config::parse_from([
            "xai-abuse-enforcement-service",
            "--overturn-hold-ledger-url=http://ledger.example.invalid:8080",
        ]);
        assert_eq!(
            config.overturn_hold_ledger_url.as_deref(),
            Some("http://ledger.example.invalid:8080")
        );
        assert!(format!("{config:?}").contains("http://ledger.example.invalid:8080"));
    }

    #[test]
    fn overturn_hold_startup_probe_defaults_off() {
        let config = Config::parse_from(["xai-abuse-enforcement-service"]);
        assert_eq!(config.overturn_hold_startup_probe, None);
        assert!(!crate::overturn_hold::startup_probe_requested(
            config.overturn_hold_startup_probe.as_deref()
        ));
        let config = Config::parse_from([
            "xai-abuse-enforcement-service",
            "--overturn-hold-startup-probe=1",
        ]);
        assert!(crate::overturn_hold::startup_probe_requested(
            config.overturn_hold_startup_probe.as_deref()
        ));
        let config = Config::parse_from([
            "xai-abuse-enforcement-service",
            "--overturn-hold-startup-probe=0",
        ]);
        assert!(!crate::overturn_hold::startup_probe_requested(
            config.overturn_hold_startup_probe.as_deref()
        ));
    }

    #[test]
    fn test_account_lists_default_empty_and_parse_commas() {
        let config = Config::parse_from(["xai-abuse-enforcement-service"]);
        assert!(config.test_account_email_domains.is_empty());
        assert!(config.test_account_roles.is_empty());
        assert!(config.test_account_creation_cidrs.is_empty());
        assert!(config.test_account_policy().unwrap().is_empty());

        let config = Config::parse_from([
            "xai-abuse-enforcement-service",
            "--test-account-email-domains=test.example.com,Other.Example.org",
            "--test-account-roles=qa_test_role,test_role",
            "--test-account-creation-cidrs=203.0.113.0/24,2001:db8::/32",
        ]);
        assert_eq!(
            config.test_account_email_domains,
            ["test.example.com", "Other.Example.org"]
        );
        assert_eq!(config.test_account_roles, ["qa_test_role", "test_role"]);
        assert_eq!(config.test_account_policy().unwrap().sizes(), (2, 2, 2));
    }

    #[test]
    fn a_bad_test_account_network_or_domain_fails_the_boot() {
        for args in [
            [
                "xai-abuse-enforcement-service",
                "--test-account-creation-cidrs=203.0.113.0/33",
            ],
            [
                "xai-abuse-enforcement-service",
                "--test-account-creation-cidrs=not-a-network",
            ],
            [
                "xai-abuse-enforcement-service",
                "--test-account-email-domains=@test.example.com",
            ],
            [
                "xai-abuse-enforcement-service",
                "--test-account-email-domains=test",
            ],
        ] {
            let config = Config::parse_from(args);
            assert!(config.test_account_policy().is_err(), "{args:?}");
        }
    }

    #[test]
    fn ais_client_kafka_fetch_and_retry_defaults() {
        let config = Config::parse_from(["xai-abuse-enforcement-service"]);
        assert_eq!(config.ais_request_timeout_ms, 2000);
        assert_eq!(config.ais_call_deadline_ms(), 3000);
        assert_eq!(config.ais_connect_timeout_ms, 500);
        assert_eq!(config.ais_tls_handshake_timeout_ms, 750);
        assert_eq!(config.ais_timeout_warning(), None);
        assert_eq!(config.ais_pool_size, 64);
        assert_eq!(config.ais_connect_retries, 2);
        assert_eq!(config.ais_client_id(), None);
        assert_eq!(config.kafka_fetch_timeout_ms, 35);
        assert_eq!(config.cred_cache_ttl_secs, 300);
        assert_eq!(config.cred_cache_capacity, 200_000);
        assert_eq!(config.retry_max_concurrency, 16);
    }

    #[test]
    fn ais_client_kafka_fetch_and_retry_settings_parse() {
        let config = Config::parse_from([
            "xai-abuse-enforcement-service",
            "--ais-request-timeout-ms=1500",
            "--ais-call-deadline-ms=4000",
            "--ais-connect-timeout-ms=300",
            "--ais-tls-handshake-timeout-ms=800",
            "--ais-pool-size=128",
            "--ais-connect-retries=0",
            "--ais-client-id= svc.test ",
            "--kafka-fetch-timeout-ms=100",
            "--cred-cache-ttl-secs=120",
            "--cred-cache-capacity=50000",
            "--retry-max-concurrency=4",
        ]);
        assert_eq!(config.ais_request_timeout_ms, 1500);
        assert_eq!(config.ais_call_deadline_ms(), 4000);
        assert_eq!(config.ais_connect_timeout_ms, 300);
        assert_eq!(config.ais_tls_handshake_timeout_ms, 800);
        assert_eq!(config.ais_pool_size, 128);
        assert_eq!(config.ais_connect_retries, 0);
        assert_eq!(config.ais_client_id().as_deref(), Some("svc.test"));
        assert_eq!(config.kafka_fetch_timeout_ms, 100);
        assert_eq!(config.cred_cache_ttl_secs, 120);
        assert_eq!(config.cred_cache_capacity, 50_000);
        assert_eq!(config.retry_max_concurrency, 4);
    }

    #[test]
    fn a_call_deadline_below_the_request_timeout_is_raised_to_it() {
        let config = Config::parse_from([
            "xai-abuse-enforcement-service",
            "--ais-request-timeout-ms=2500",
            "--ais-call-deadline-ms=1000",
        ]);
        assert_eq!(config.ais_call_deadline_ms, 1000);
        assert_eq!(config.ais_call_deadline_ms(), 2500);
    }

    #[test]
    fn connect_and_handshake_timeouts_that_reach_the_call_deadline_are_warned_about() {
        for (args, warned) in [
            (vec![], false),
            (
                vec![
                    "--ais-connect-timeout-ms=1000",
                    "--ais-tls-handshake-timeout-ms=1999",
                ],
                false,
            ),
            (
                vec![
                    "--ais-connect-timeout-ms=1000",
                    "--ais-tls-handshake-timeout-ms=2000",
                ],
                true,
            ),
            (vec!["--ais-connect-timeout-ms=5000"], true),
            (vec!["--ais-tls-handshake-timeout-ms=5000"], true),
            (
                vec![
                    "--ais-tls-handshake-timeout-ms=5000",
                    "--ais-call-deadline-ms=6000",
                ],
                false,
            ),
        ] {
            let config = Config::parse_from(
                std::iter::once("xai-abuse-enforcement-service").chain(args.iter().copied()),
            );
            assert_eq!(config.ais_timeout_warning().is_some(), warned, "{args:?}");
        }
    }

    #[test]
    fn a_blank_ais_client_id_sends_none() {
        let config = Config::parse_from(["xai-abuse-enforcement-service", "--ais-client-id=  "]);
        assert_eq!(config.ais_client_id(), None);
    }

    #[test]
    fn out_of_range_ais_kafka_fetch_and_retry_settings_fail_the_boot() {
        for arg in [
            "--ais-request-timeout-ms=0",
            "--ais-request-timeout-ms=600001",
            "--ais-call-deadline-ms=0",
            "--ais-tls-handshake-timeout-ms=0",
            "--ais-tls-handshake-timeout-ms=30001",
            "--ais-connect-timeout-ms=49",
            "--ais-connect-timeout-ms=30001",
            "--ais-pool-size=0",
            "--ais-pool-size=4097",
            "--ais-connect-retries=17",
            "--ais-connect-retries=-1",
            "--kafka-fetch-timeout-ms=0",
            "--kafka-fetch-timeout-ms=60001",
            "--cred-cache-ttl-secs=3601",
            "--cred-cache-capacity=0",
            "--cred-cache-capacity=2000001",
            "--retry-max-concurrency=0",
            "--retry-max-concurrency=1025",
            "--ais-pool-size=many",
        ] {
            assert!(
                Config::try_parse_from(["xai-abuse-enforcement-service", arg]).is_err(),
                "{arg} must be refused"
            );
        }
    }

    #[test]
    fn ais_client_kafka_fetch_and_retry_settings_read_the_chart_env_names() {
        use clap::CommandFactory;
        let command = Config::command();
        let env_of = |id: &str| {
            command
                .get_arguments()
                .find(|a| a.get_id() == id)
                .and_then(|a| a.get_env())
                .and_then(|e| e.to_str())
                .map(str::to_owned)
        };
        for (field, env) in [
            ("ais_request_timeout_ms", "AIS_REQUEST_TIMEOUT_MS"),
            ("ais_call_deadline_ms", "AIS_CALL_DEADLINE_MS"),
            ("ais_connect_timeout_ms", "AIS_CONNECT_TIMEOUT_MS"),
            (
                "ais_tls_handshake_timeout_ms",
                "AIS_TLS_HANDSHAKE_TIMEOUT_MS",
            ),
            ("ais_pool_size", "AIS_POOL_SIZE"),
            ("ais_connect_retries", "AIS_CONNECT_RETRIES"),
            ("ais_client_id", "AIS_CLIENT_ID"),
            ("kafka_fetch_timeout_ms", "KAFKA_FETCH_TIMEOUT_MS"),
            ("cred_cache_ttl_secs", "CRED_CACHE_TTL_SECS"),
            ("cred_cache_capacity", "CRED_CACHE_CAPACITY"),
            ("retry_max_concurrency", "RETRY_MAX_CONCURRENCY"),
        ] {
            assert_eq!(env_of(field).as_deref(), Some(env), "{field}");
        }
    }

    #[test]
    fn mltraining_producer_defaults_use_mtls() {
        let config = Config::parse_from(["xai-abuse-enforcement-service"]);

        assert_eq!(config.kafka_producer_mtls_cluster, "mltraining");
        assert_eq!(config.kafka_producer_mtls_zone, "atla");
    }
}
