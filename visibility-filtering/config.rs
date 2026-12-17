pub const ENV_AUTHOR_CACHE_CAPACITY: &str = "VF_AUTHOR_CACHE_CAPACITY";
pub const ENV_TWEET_CACHE_CAPACITY: &str = "VF_TWEET_CACHE_CAPACITY";
pub const ENV_SAFETY_LABEL_CACHE_CAPACITY: &str = "VF_SAFETY_LABEL_CACHE_CAPACITY";
pub const ENV_PURE_CORE_READ_THROUGH: &str = "VF_PURE_CORE_READ_THROUGH";
pub const ENV_CACHE_WARM_ENABLED: &str = "VF_CACHE_WARM_ENABLED";
pub const ENV_REFERENCE: &str = "VF_REFERENCE";
pub const ENV_DARK_TRAFFIC_ENABLED: &str = "DARK_TRAFFIC_ENABLED";
pub const ENV_APP_ENV: &str = "APP_ENV";
pub const ENV_FS_PATH: &str = "VF_FS_PATH";
pub const ENV_GIZMODUCK_CLIENT_ID: &str = "VF_GIZMODUCK_CLIENT_ID";
pub const ENV_TWEMCACHE_CLIENT_NAME: &str = "VF_TWEMCACHE_CLIENT_NAME";
pub const ENV_SLS_XDS_LISTENER: &str = "SAFETY_LABEL_STORE_CLIENT_XDS_LISTENER";
pub const ENV_SLS_TLS_NAME: &str = "SAFETY_LABEL_STORE_CLIENT_TLS_NAME";

const DEFAULT_FS_PATH: &str = "/usr/local/config/features/visibility/main/rust_vf.yml";
const DEFAULT_SLS_XDS_LISTENER: &str = "xai-safety-label-store.prod.visibility:grpc";

pub fn fs_path() -> String {
    std::env::var(ENV_FS_PATH).unwrap_or_else(|_| DEFAULT_FS_PATH.to_string())
}

pub(crate) fn gizmoduck_client_id() -> String {
    resolve_gizmoduck_client_id(
        std::env::var(ENV_GIZMODUCK_CLIENT_ID).ok().as_deref(),
        std::env::var(ENV_APP_ENV).ok().as_deref(),
    )
}

pub fn resolve_gizmoduck_client_id(configured: Option<&str>, app_env: Option<&str>) -> String {
    match configured {
        Some(id) => id.to_string(),
        None => format!("visibility-filtering-service.{}", app_env.unwrap_or("prod")),
    }
}

pub fn resolve_twemcache_client_name(configured: Option<&str>) -> String {
    configured
        .unwrap_or("visibility-filtering-service")
        .to_string()
}

#[expect(clippy::panic, reason = "startup fail-fast on misconfiguration")]
pub(crate) fn refuse_reference() {
    if let Ok(reference) = std::env::var(ENV_REFERENCE)
        && reference != "none"
    {
        panic!("{ENV_REFERENCE}={reference} needs the staging binary's serve");
    }
}

pub(crate) fn refuse_test_users_in_prod() {
    refuse_test_users(std::env::var(ENV_APP_ENV).ok().as_deref());
}

#[expect(clippy::panic, reason = "startup fail-fast on misconfiguration")]
fn refuse_test_users(app_env: Option<&str>) {
    if app_env == Some("prod") {
        panic!("--test-users is staging-only, but {ENV_APP_ENV}=prod");
    }
}

pub(crate) fn logs_ddg_impressions() -> bool {
    app_env_logs_ddg_impressions(std::env::var(ENV_APP_ENV).ok().as_deref())
}

pub fn app_env_logs_ddg_impressions(app_env: Option<&str>) -> bool {
    app_env == Some("prod")
}

const DEFAULT_CACHE_CAPACITY: usize = 1_000_000;

pub(crate) fn author_cache_capacity() -> Option<usize> {
    cache_capacity(ENV_AUTHOR_CACHE_CAPACITY)
}

pub(crate) fn tweet_cache_capacity() -> Option<usize> {
    cache_capacity(ENV_TWEET_CACHE_CAPACITY)
}

fn cache_capacity(name: &str) -> Option<usize> {
    let value = std::env::var(name).ok();
    let capacity = parse_capacity(value.as_deref());
    if let Some(value) = value
        && value.trim().parse::<usize>().is_err()
    {
        tracing::warn!(
            name,
            value,
            ?capacity,
            "unparsable cache capacity; keeping the default"
        );
    }
    capacity
}

fn parse_capacity(value: Option<&str>) -> Option<usize> {
    let capacity = value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_CACHE_CAPACITY);
    (capacity > 0).then_some(capacity)
}

pub(crate) fn pure_core_read_through() -> bool {
    parse_env_flag_default(
        std::env::var(ENV_PURE_CORE_READ_THROUGH).ok().as_deref(),
        true,
    )
}

pub(crate) fn sls_xds_listener() -> String {
    xai_visibility_common::client_rpc::env_override(
        std::env::var(ENV_SLS_XDS_LISTENER).ok().as_deref(),
        DEFAULT_SLS_XDS_LISTENER.to_owned(),
    )
}

pub(crate) fn sls_tls_name(datacenter: &str) -> String {
    xai_visibility_common::client_rpc::env_override(
        std::env::var(ENV_SLS_TLS_NAME).ok().as_deref(),
        xai_visibility_common::client_rpc::visibility_tls_domain(
            "xai-safety-label-store",
            datacenter,
        ),
    )
}

pub(crate) fn parse_env_flag_default(value: Option<&str>, default: bool) -> bool {
    match value {
        None => default,
        Some(value) => match value.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => default,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_CACHE_CAPACITY, app_env_logs_ddg_impressions, parse_capacity,
        parse_env_flag_default, refuse_test_users, resolve_gizmoduck_client_id,
        resolve_twemcache_client_name,
    };

    #[test]
    fn only_prod_refuses_test_users() {
        refuse_test_users(Some("staging"));
        refuse_test_users(None);
        assert!(std::panic::catch_unwind(|| refuse_test_users(Some("prod"))).is_err());
    }

    #[test]
    fn only_prod_logs_ddg_impressions() {
        for (app_env, expected) in [
            (Some("prod"), true),
            (Some("staging"), false),
            (Some("devel"), false),
            (Some(""), false),
            (None, false),
        ] {
            assert_eq!(
                app_env_logs_ddg_impressions(app_env),
                expected,
                "{app_env:?}"
            );
        }
    }

    #[test]
    fn zero_turns_a_cache_off_and_an_unparsable_capacity_keeps_the_default() {
        for (value, expected) in [
            (None, Some(DEFAULT_CACHE_CAPACITY)),
            (Some(""), Some(DEFAULT_CACHE_CAPACITY)),
            (Some("-5"), Some(DEFAULT_CACHE_CAPACITY)),
            (Some("-1"), Some(DEFAULT_CACHE_CAPACITY)),
            (Some("2M"), Some(DEFAULT_CACHE_CAPACITY)),
            (Some("0"), None),
            (Some(" 0 "), None),
            (Some(" 2000000 "), Some(2_000_000)),
        ] {
            assert_eq!(parse_capacity(value), expected, "{value:?}");
        }
    }

    #[test]
    fn client_ids_default_to_historical_values_and_overrides_win() {
        assert_eq!(
            resolve_gizmoduck_client_id(None, Some("prod")),
            "visibility-filtering-service.prod"
        );
        assert_eq!(
            resolve_gizmoduck_client_id(None, Some("staging")),
            "visibility-filtering-service.staging"
        );
        assert_eq!(
            resolve_gizmoduck_client_id(None, None),
            "visibility-filtering-service.prod"
        );
        assert_eq!(
            resolve_gizmoduck_client_id(Some("custom-gizmoduck-id"), Some("prod")),
            "custom-gizmoduck-id"
        );
        assert_eq!(
            resolve_twemcache_client_name(None),
            "visibility-filtering-service"
        );
        assert_eq!(
            resolve_twemcache_client_name(Some("custom-twemcache-name")),
            "custom-twemcache-name"
        );
    }

    #[test]
    fn environment_flags_accept_only_enabled_values() {
        for (value, expected) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("false"), false),
            (Some("FALSE"), false),
            (Some("no"), false),
            (Some("off"), false),
            (Some("other"), false),
            (Some("1"), true),
            (Some("true"), true),
            (Some("TRUE"), true),
            (Some("yes"), true),
            (Some("on"), true),
        ] {
            assert_eq!(parse_env_flag_default(value, false), expected, "{value:?}");
        }
    }

    #[test]
    fn default_on_environment_flags_honor_explicit_false_and_keep_default_otherwise() {
        for (value, expected) in [
            (None, true),
            (Some(""), true),
            (Some("other"), true),
            (Some("1"), true),
            (Some("true"), true),
            (Some("0"), false),
            (Some("false"), false),
            (Some("FALSE"), false),
            (Some("no"), false),
            (Some("off"), false),
        ] {
            assert_eq!(parse_env_flag_default(value, true), expected, "{value:?}");
        }
    }
}
