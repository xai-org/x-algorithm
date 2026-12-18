use serde::{Deserialize, Serialize};

pub const MAX_RESOLVE_IDENTIFIERS: usize = 200;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct UserResolveRequest {
            pub identifiers: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "snake_case")]
pub enum UserResolveStatus {
        Ok,
        NotFound,
        Invalid,
        Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct ResolvedUserRow {
        pub input: String,
    pub status: UserResolveStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspended: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deactivated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct UserResolveResponse {
    pub total: usize,
    pub resolved: usize,
    pub not_found: usize,
    pub errors: usize,
    pub results: Vec<ResolvedUserRow>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedIdentifier {
    UserId(i64),
    ScreenName(String),
    Invalid(String),
}

const PROFILE_HOSTS: &[&str] = &[
    "x.com",
    "www.x.com",
    "mobile.x.com",
    "m.x.com",
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
    "m.twitter.com",
];

const RESERVED_URL_PATHS: &[&str] = &[
    "home",
    "explore",
    "search",
    "notifications",
    "messages",
    "settings",
    "compose",
    "intent",
    "hashtag",
    "login",
    "signup",
    "tos",
    "privacy",
    "share",
];

pub fn normalize_user_identifier(raw: &str) -> NormalizedIdentifier {
    let mut s = raw.trim();
    s = s.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | ';'));
    s = s.trim();
    if s.starts_with('<') && s.ends_with('>') && s.len() >= 2 {
        let inner = &s[1..s.len() - 1];
        s = inner.split('|').next().unwrap_or(inner).trim();
    }
    s = s.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | ',' | ';'));
    s = s.trim();

    if s.is_empty() {
        return NormalizedIdentifier::Invalid("empty identifier".to_string());
    }

    if let Some(rest) = strip_profile_url_prefix(s) {
        let path = rest
            .split(['?', '#'])
            .next()
            .unwrap_or("")
            .trim_matches('/');
        let segments: Vec<&str> = path.split('/').filter(|seg| !seg.is_empty()).collect();
        if segments.len() >= 3
            && segments[0].eq_ignore_ascii_case("i")
            && segments[1].eq_ignore_ascii_case("user")
        {
            if let Ok(uid) = segments[2].parse::<i64>()
                && uid > 0
            {
                return NormalizedIdentifier::UserId(uid);
            }
            return NormalizedIdentifier::Invalid(format!("invalid user ID in URL: {raw}"));
        }
        let Some(first) = segments.first().copied() else {
            return NormalizedIdentifier::Invalid(format!("missing username in URL: {raw}"));
        };
        if first.eq_ignore_ascii_case("i")
            || RESERVED_URL_PATHS
                .iter()
                .any(|reserved| first.eq_ignore_ascii_case(reserved))
        {
            return NormalizedIdentifier::Invalid(format!("not a user profile URL: {raw}"));
        }
        s = first;
    }

    let had_at = s.starts_with('@');
    let candidate = s.strip_prefix('@').unwrap_or(s).trim();
    if candidate.is_empty() {
        return NormalizedIdentifier::Invalid(format!("empty username: {raw}"));
    }

    if !had_at && candidate.bytes().all(|b| b.is_ascii_digit()) {
        return match candidate.parse::<i64>() {
            Ok(uid) if uid > 0 => NormalizedIdentifier::UserId(uid),
            _ => NormalizedIdentifier::Invalid(format!("invalid numeric user ID: {raw}")),
        };
    }

    if is_valid_screen_name(candidate) {
        NormalizedIdentifier::ScreenName(candidate.to_string())
    } else {
        NormalizedIdentifier::Invalid(format!("invalid user ID or username: {raw}"))
    }
}

fn strip_profile_url_prefix(s: &str) -> Option<&str> {
    let without_scheme = s
        .strip_prefix("https://")
        .or_else(|| s.strip_prefix("http://"))
        .unwrap_or(s);
    let (host, rest) = without_scheme.split_once('/')?;
    if PROFILE_HOSTS
        .iter()
        .any(|allowed| host.eq_ignore_ascii_case(allowed))
    {
        Some(rest)
    } else {
        None
    }
}

fn is_valid_screen_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 50 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_numeric_ids_and_strips_wrappers() {
        assert_eq!(
            normalize_user_identifier("1854290289680355328"),
            NormalizedIdentifier::UserId(1854290289680355328)
        );
        assert_eq!(
            normalize_user_identifier(" `12345`, "),
            NormalizedIdentifier::UserId(12345)
        );
        assert_eq!(
            normalize_user_identifier("https://x.com/i/user/987654321"),
            NormalizedIdentifier::UserId(987654321)
        );
        assert_eq!(
            normalize_user_identifier("<https://x.com/i/user/987654321|profile>"),
            NormalizedIdentifier::UserId(987654321)
        );
    }

    #[test]
    fn normalizes_usernames_and_profile_urls() {
        assert_eq!(
            normalize_user_identifier("@example_user"),
            NormalizedIdentifier::ScreenName("example_user".into())
        );
        assert_eq!(
            normalize_user_identifier("example_user"),
            NormalizedIdentifier::ScreenName("example_user".into())
        );
        assert_eq!(
            normalize_user_identifier("https://x.com/example_user/status/123456"),
            NormalizedIdentifier::ScreenName("example_user".into())
        );
        assert_eq!(
            normalize_user_identifier(
                "<https://twitter.com/@ExampleMixed?s=20|twitter.com/@ExampleMixed>"
            ),
            NormalizedIdentifier::ScreenName("ExampleMixed".into())
        );
        assert_eq!(
            normalize_user_identifier("<https://x.com/example_user|x.com/example_user>,"),
            NormalizedIdentifier::ScreenName("example_user".into())
        );
        assert_eq!(
            normalize_user_identifier("x.com/user_name_1"),
            NormalizedIdentifier::ScreenName("user_name_1".into())
        );
        assert_eq!(
            normalize_user_identifier("https://m.x.com/example_user"),
            NormalizedIdentifier::ScreenName("example_user".into())
        );
        assert_eq!(
            normalize_user_identifier("https://m.twitter.com/example_user/status/99"),
            NormalizedIdentifier::ScreenName("example_user".into())
        );
        assert_eq!(
            normalize_user_identifier("https://m.x.com/i/user/987654321"),
            NormalizedIdentifier::UserId(987654321)
        );
        assert_eq!(
            normalize_user_identifier("@12345"),
            NormalizedIdentifier::ScreenName("12345".into())
        );
    }

    #[test]
    fn rejects_invalid_inputs_and_non_profile_urls() {
        assert!(matches!(
            normalize_user_identifier(""),
            NormalizedIdentifier::Invalid(_)
        ));
        assert!(matches!(
            normalize_user_identifier("0"),
            NormalizedIdentifier::Invalid(_)
        ));
        assert!(matches!(
            normalize_user_identifier("https://x.com/search?q=spam"),
            NormalizedIdentifier::Invalid(_)
        ));
        assert!(matches!(
            normalize_user_identifier("https://x.com/i/flow/login"),
            NormalizedIdentifier::Invalid(_)
        ));
        assert!(matches!(
            normalize_user_identifier("bad-handle!"),
            NormalizedIdentifier::Invalid(_)
        ));
    }
}
