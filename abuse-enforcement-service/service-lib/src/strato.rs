use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use backon::Retryable;
use futures::future::{BoxFuture, Shared};
use futures::FutureExt;
use serde::de::DeserializeOwned;
use serde::Serialize;
use tracing::{info, warn};
#[allow(deprecated)]
use xai_strato::Strato;

use crate::allowlist::ManhattanAllowlist;
use crate::entities::{self, HighPageRankUser};
use crate::facts::{AllowlistFacts, CredFacts, EntityType, GizmoduckFacts};
use crate::gizmoduck::GizmoduckCoreClient;
use crate::metrics;
use crate::service::{record_strato_metrics, strato_retry_strategy};

type InFlightEntry<V> = (u64, Shared<BoxFuture<'static, V>>);
type InFlightMap<V> = Arc<Mutex<HashMap<i64, InFlightEntry<V>>>>;

struct InFlightGuard<V: Clone + Send + Sync + 'static> {
    map: InFlightMap<V>,
    key: i64,
    generation: u64,
}

impl<V: Clone + Send + Sync + 'static> Drop for InFlightGuard<V> {
    fn drop(&mut self) {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&self.key)
            .is_some_and(|(generation, _)| *generation == self.generation)
        {
            map.remove(&self.key);
        }
    }
}

pub const DEFAULT_CRED_CACHE_TTL: Duration = Duration::from_secs(300);
pub const DEFAULT_CRED_CACHE_CAPACITY: u64 = 200_000;

type CredInFlight = InFlightMap<Result<CredFacts, String>>;

#[derive(Clone)]
struct CredCache {
    entries: moka::sync::Cache<i64, CredFacts>,
    in_flight: CredInFlight,
    next_gen: Arc<AtomicU64>,
}

impl CredCache {
    fn new(ttl: Duration, max_capacity: u64) -> Self {
        Self {
            entries: moka::sync::Cache::builder()
                .max_capacity(max_capacity)
                .time_to_live(ttl)
                .build(),
            in_flight: CredInFlight::default(),
            next_gen: Arc::new(AtomicU64::new(1)),
        }
    }
}

#[derive(Clone)]
#[allow(deprecated)]
pub struct CredClients {
    pub high_page_rank: Arc<Strato>,
    pub grey_badge: Arc<Strato>,
    cache: Option<CredCache>,
}

#[allow(deprecated)]
impl CredClients {
    pub fn new(high_page_rank: Arc<Strato>, grey_badge: Arc<Strato>) -> Self {
        Self::with_cache(
            high_page_rank,
            grey_badge,
            DEFAULT_CRED_CACHE_TTL,
            DEFAULT_CRED_CACHE_CAPACITY,
        )
    }

    pub fn with_cache(
        high_page_rank: Arc<Strato>,
        grey_badge: Arc<Strato>,
        ttl: Duration,
        max_capacity: u64,
    ) -> Self {
        let cache = (!ttl.is_zero() && max_capacity > 0).then(|| CredCache::new(ttl, max_capacity));
        Self {
            high_page_rank,
            grey_badge,
            cache,
        }
    }

    pub fn uncached(high_page_rank: Arc<Strato>, grey_badge: Arc<Strato>) -> Self {
        Self {
            high_page_rank,
            grey_badge,
            cache: None,
        }
    }

    #[cfg(test)]
    fn cache_entry_count(&self) -> u64 {
        self.cache.as_ref().map_or(0, |c| {
            c.entries.run_pending_tasks();
            c.entries.entry_count()
        })
    }

    #[cfg(test)]
    fn in_flight_len(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| {
            c.in_flight.lock().unwrap_or_else(|e| e.into_inner()).len()
        })
    }
}

type UasInFlight = InFlightMap<Result<Option<String>, ()>>;

#[derive(Clone)]
struct UasCache {
    entries: moka::sync::Cache<i64, Option<String>>,
    in_flight: UasInFlight,
    next_gen: Arc<AtomicU64>,
}

impl UasCache {
    fn new(ttl: Duration, max_capacity: u64) -> Self {
        Self {
            entries: moka::sync::Cache::builder()
                .max_capacity(max_capacity)
                .time_to_live(ttl)
                .build(),
            in_flight: UasInFlight::default(),
            next_gen: Arc::new(AtomicU64::new(1)),
        }
    }
}

#[derive(Clone)]
#[allow(deprecated)]
pub struct UasClient {
    pub strato: Arc<Strato>,
    cache: Option<UasCache>,
}

#[allow(deprecated)]
impl UasClient {
    pub fn new(strato: Arc<Strato>) -> Self {
        Self::with_cache(strato, DEFAULT_CRED_CACHE_TTL, DEFAULT_CRED_CACHE_CAPACITY)
    }

    pub fn with_cache(strato: Arc<Strato>, ttl: Duration, max_capacity: u64) -> Self {
        let cache = (!ttl.is_zero() && max_capacity > 0).then(|| UasCache::new(ttl, max_capacity));
        Self { strato, cache }
    }

    pub fn uncached(strato: Arc<Strato>) -> Self {
        Self {
            strato,
            cache: None,
        }
    }

    pub fn peek_cached(&self, user_id: i64) -> Option<Option<String>> {
        let cached = self.cache.as_ref()?.entries.get(&user_id)?;
        metrics::STRATO_CACHE_TOTAL
            .with_label_values(&["uas", "hit"])
            .inc();
        Some(cached)
    }

    #[cfg(test)]
    fn in_flight_len(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| {
            c.in_flight.lock().unwrap_or_else(|e| e.into_inner()).len()
        })
    }

    pub async fn fetch(&self, user_id: i64) -> Option<String> {
        let Some(cache) = &self.cache else {
            return fetch_uas(&self.strato, user_id).await;
        };
        if let Some(cached) = cache.entries.get(&user_id) {
            metrics::STRATO_CACHE_TOTAL
                .with_label_values(&["uas", "hit"])
                .inc();
            return cached;
        }
        let (fut, coalesced) = {
            let mut map = cache.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, existing)) = map.get(&user_id) {
                (existing.clone(), true)
            } else {
                let generation = cache.next_gen.fetch_add(1, Ordering::Relaxed);
                let strato = Arc::clone(&self.strato);
                let entries = cache.entries.clone();
                let in_flight = Arc::clone(&cache.in_flight);
                let task = tokio::spawn(async move {
                    let _guard = InFlightGuard {
                        map: in_flight,
                        key: user_id,
                        generation,
                    };
                    match fetch_uas_checked(&strato, user_id).await {
                        Ok(val) => {
                            entries.insert(user_id, val.clone());
                            Ok(val)
                        }
                        Err(()) => Err(()),
                    }
                });
                let fut: Shared<BoxFuture<'static, Result<Option<String>, ()>>> =
                    async move { task.await.unwrap_or(Err(())) }
                        .boxed()
                        .shared();
                map.insert(user_id, (generation, fut.clone()));
                (fut, false)
            }
        };
        let res = fut.await;
        let label = match (coalesced, &res) {
            (true, _) => "coalesced",
            (false, Ok(_)) => "miss",
            (false, Err(())) => "error",
        };
        metrics::STRATO_CACHE_TOTAL
            .with_label_values(&["uas", label])
            .inc();
        res.ok().flatten()
    }
}

#[allow(deprecated)]
pub(crate) async fn strato_fetch<K, V, T>(
    strato: &Strato,
    key: K,
    view: Option<V>,
    metric_label: &str,
) -> Result<Option<T>>
where
    K: Serialize + Clone + Send + Sync + 'static,
    V: Serialize + Clone + Send + Sync + 'static,
    T: DeserializeOwned,
{
    let start = std::time::Instant::now();
    let mut retries: u32 = 0;
    let result = (|| async { strato.fetch(key.clone(), view.clone()).await })
        .retry(strato_retry_strategy())
        .notify(|err, dur| {
            retries += 1;
            warn!("{metric_label} fetch failed (retrying in {dur:?}): {err}");
        })
        .await;
    match result {
        Ok(resp) => {
            let parsed: entities::StratoResponse<T> = serde_json::from_value(resp)
                .map_err(|e| anyhow::anyhow!("{metric_label} parse error: {e}"))?;
            record_strato_metrics(metric_label, "ok", start.elapsed(), retries);
            Ok(parsed.v)
        }
        Err(e) => {
            record_strato_metrics(metric_label, "error", start.elapsed(), retries);
            Err(anyhow::anyhow!(
                "{metric_label} fetch failed after retries: {e}"
            ))
        }
    }
}

#[tracing::instrument(skip_all, fields(is_allowlisted))]
pub async fn fetch_user_allowlist(
    allowlist: Option<&ManhattanAllowlist>,
    user_id: i64,
) -> AllowlistFacts {
    let span = tracing::Span::current();
    let Some(al) = allowlist else {
        span.record("is_allowlisted", false);
        return AllowlistFacts::default();
    };
    match al.get(user_id).await {
        Some(record) => {
            span.record("is_allowlisted", true);
            warn!(
                added_by = record.added_by,
                ttl_secs = record.ttl_secs,
                reason = record.reason,
                "user is in allowlist; will skip",
            );
            AllowlistFacts {
                is_allowlisted: true,
                added_by: Some(record.added_by),
                reason: Some(record.reason),
                ttl_secs: Some(record.ttl_secs),
            }
        }
        None => {
            span.record("is_allowlisted", false);
            AllowlistFacts::default()
        }
    }
}

#[tracing::instrument(skip_all, fields(entity_type = entity_type.as_str(), is_allowlisted))]
pub async fn fetch_entity_allowlist(
    allowlist: Option<&ManhattanAllowlist>,
    entity_type: EntityType,
    entity_id: i64,
) -> AllowlistFacts {
    let span = tracing::Span::current();
    let Some(al) = allowlist else {
        span.record("is_allowlisted", false);
        return AllowlistFacts::default();
    };
    match al.get_entity(entity_type, entity_id).await {
        Some((entry, ttl_secs)) => {
            span.record("is_allowlisted", true);
            warn!(
                entity_id,
                added_by = entry.added_by,
                ttl_secs,
                reason = entry.reason,
                "entity is in allowlist; will skip",
            );
            AllowlistFacts {
                is_allowlisted: true,
                added_by: Some(entry.added_by),
                reason: Some(entry.reason),
                ttl_secs: Some(ttl_secs),
            }
        }
        None => {
            span.record("is_allowlisted", false);
            AllowlistFacts::default()
        }
    }
}

pub async fn fetch_user(gd: &GizmoduckCoreClient, user_id: i64) -> Result<GizmoduckFacts> {
    gd.fetch_user(user_id).await
}

pub fn compose_cred(hpr: HighPageRankUser, is_grey_badge: bool) -> CredFacts {
    let is_high_page_rank = hpr.is_high_page_rank_user.unwrap_or(false);
    CredFacts {
        is_high: Some(is_grey_badge || is_high_page_rank),
        is_grey_badge: Some(is_grey_badge),
        verified_type: None,
        score: hpr.user_cred_score,
        follower_count: hpr.follower_count,
    }
}

#[allow(deprecated)]
async fn fetch_hpr_column(strato: &Strato, user_id: i64) -> Result<HighPageRankUser> {
    Ok(strato_fetch(strato, user_id, None::<()>, "high_page_rank")
        .await?
        .unwrap_or_default())
}

#[allow(deprecated)]
async fn fetch_grey_column(strato: &Strato, user_id: i64) -> Result<bool> {
    Ok(
        strato_fetch::<_, (), bool>(strato, user_id, None::<()>, "grey_badge")
            .await?
            .unwrap_or(false),
    )
}

#[allow(deprecated)]
async fn fetch_cred_uncached(
    high_page_rank: &Strato,
    grey_badge: &Strato,
    user_id: i64,
) -> Result<CredFacts> {
    let (hpr_res, grey_res) = tokio::join!(
        fetch_hpr_column(high_page_rank, user_id),
        fetch_grey_column(grey_badge, user_id),
    );
    Ok(compose_cred(hpr_res?, grey_res?))
}

#[tracing::instrument(
    skip(clients),
    fields(is_high, is_grey_badge, verified_type, score, follower_count)
)]
pub async fn fetch_cred(clients: &CredClients, user_id: i64) -> Result<CredFacts> {
    let facts = match &clients.cache {
        None => fetch_cred_uncached(&clients.high_page_rank, &clients.grey_badge, user_id).await?,
        Some(cache) => {
            if let Some(cached) = cache.entries.get(&user_id) {
                metrics::STRATO_CACHE_TOTAL
                    .with_label_values(&["cred", "hit"])
                    .inc();
                cached
            } else {
                let (fut, coalesced) = {
                    let mut map = cache.in_flight.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((_, existing)) = map.get(&user_id) {
                        (existing.clone(), true)
                    } else {
                        let generation = cache.next_gen.fetch_add(1, Ordering::Relaxed);
                        let hpr = Arc::clone(&clients.high_page_rank);
                        let grey = Arc::clone(&clients.grey_badge);
                        let entries = cache.entries.clone();
                        let in_flight = Arc::clone(&cache.in_flight);
                        let task = tokio::spawn(async move {
                            let _guard = InFlightGuard {
                                map: in_flight,
                                key: user_id,
                                generation,
                            };
                            match fetch_cred_uncached(&hpr, &grey, user_id).await {
                                Ok(facts) => {
                                    entries.insert(user_id, facts.clone());
                                    Ok(facts)
                                }
                                Err(e) => Err(e.to_string()),
                            }
                        });
                        let fut: Shared<BoxFuture<'static, Result<CredFacts, String>>> =
                            async move {
                                match task.await {
                                    Ok(res) => res,
                                    Err(e) => Err(format!("in-flight cred fetch failed: {e}")),
                                }
                            }
                            .boxed()
                            .shared();
                        map.insert(user_id, (generation, fut.clone()));
                        (fut, false)
                    }
                };
                let res = fut.await;
                let label = match (coalesced, &res) {
                    (true, _) => "coalesced",
                    (false, Ok(_)) => "miss",
                    (false, Err(_)) => "error",
                };
                metrics::STRATO_CACHE_TOTAL
                    .with_label_values(&["cred", label])
                    .inc();
                res.map_err(|msg| anyhow::anyhow!("{msg}"))?
            }
        }
    };

    let span = tracing::Span::current();
    span.record("is_high", tracing::field::debug(&facts.is_high));
    span.record("is_grey_badge", tracing::field::debug(&facts.is_grey_badge));
    span.record("verified_type", tracing::field::debug(&facts.verified_type));
    span.record("score", tracing::field::debug(&facts.score));
    span.record(
        "follower_count",
        tracing::field::debug(&facts.follower_count),
    );

    info!(
        ?facts.is_high,
        ?facts.is_grey_badge,
        ?facts.verified_type,
        follower_count = ?facts.follower_count,
        score = ?facts.score,
        "cred fetch ok",
    );

    Ok(facts)
}

#[tracing::instrument(skip(uas_strato), fields(result))]
#[allow(deprecated)]
async fn fetch_uas_checked(
    uas_strato: &Strato,
    user_id: i64,
) -> std::result::Result<Option<String>, ()> {
    let resp: Result<Option<serde_json::Value>> =
        strato_fetch(uas_strato, user_id, None::<()>, "uas").await;
    let span = tracing::Span::current();
    match resp {
        Ok(Some(v)) => {
            span.record("result", "ok");
            info!("UAS response: {v}");
            Ok(Some(v.to_string()))
        }
        Ok(None) => {
            span.record("result", "empty");
            info!("UAS returned null");
            Ok(None)
        }
        Err(e) => {
            span.record("result", "error");
            warn!("UAS fetch failed: {e}");
            Err(())
        }
    }
}

#[allow(deprecated)]
pub async fn fetch_uas(uas_strato: &Strato, user_id: i64) -> Option<String> {
    fetch_uas_checked(uas_strato, user_id).await.ok().flatten()
}

#[allow(dead_code)]
pub fn empty_info_map() -> BTreeMap<String, String> {
    BTreeMap::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entities::HighPageRankUser;

    #[test]
    fn compose_cred_grey_only() {
        let hpr = HighPageRankUser {
            is_high_page_rank_user: Some(false),
            user_cred_score: Some(12.0),
            follower_count: Some(100),
        };
        let f = compose_cred(hpr, true);
        assert_eq!(f.is_high, Some(true));
        assert_eq!(f.is_grey_badge, Some(true));
        assert_eq!(f.score, Some(12.0));
        assert_eq!(f.follower_count, Some(100));
        assert_eq!(f.verified_type, None);
    }

    #[test]
    fn compose_cred_hpr_only() {
        let hpr = HighPageRankUser {
            is_high_page_rank_user: Some(true),
            user_cred_score: Some(60.0),
            follower_count: Some(50_000),
        };
        let f = compose_cred(hpr, false);
        assert_eq!(f.is_high, Some(true));
        assert_eq!(f.is_grey_badge, Some(false));
        assert_eq!(f.score, Some(60.0));
        assert_eq!(f.follower_count, Some(50_000));
    }

    #[test]
    fn compose_cred_neither() {
        let hpr = HighPageRankUser {
            is_high_page_rank_user: Some(false),
            user_cred_score: None,
            follower_count: Some(10),
        };
        let f = compose_cred(hpr, false);
        assert_eq!(f.is_high, Some(false));
        assert_eq!(f.is_grey_badge, Some(false));
        assert_eq!(f.score, None);
        assert_eq!(f.follower_count, Some(10));
    }

    #[test]
    fn compose_cred_missing_hpr_flag_defaults_false() {
        let hpr = HighPageRankUser::default();
        let f = compose_cred(hpr, false);
        assert_eq!(f.is_high, Some(false));
        assert_eq!(f.is_grey_badge, Some(false));
    }

    #[test]
    fn high_page_rank_user_serde_camel_case() {
        let json = r#"{
            "isHighPageRankUser": true,
            "userCredScore": 61.5,
            "followerCount": "42000"
        }"#;
        let u: HighPageRankUser = serde_json::from_str(json).unwrap();
        assert_eq!(u.is_high_page_rank_user, Some(true));
        assert_eq!(u.user_cred_score, Some(61.5));
        assert_eq!(u.follower_count, Some(42_000));
    }

    #[test]
    fn grey_badge_envelope_serde() {
        let json = r#"{"v": true}"#;
        let r: entities::StratoResponse<bool> = serde_json::from_str(json).unwrap();
        assert_eq!(r.v, Some(true));
    }

    #[allow(deprecated)]
    fn mock_strato(server: &wiremock::MockServer, name: &str) -> Arc<Strato> {
        Arc::new(Strato::with_client(
            name,
            server.uri(),
            Strato::build_default_client(&Default::default()).unwrap(),
        ))
    }

    #[tokio::test]
    async fn cred_cache_hits_on_repeat_author_and_preserves_grey_badge() {
        let server = wiremock::MockServer::start().await;
        for (uid, is_grey, followers) in [(101_i64, true, "500"), (102_i64, false, "25")] {
            wiremock::Mock::given(wiremock::matchers::method("POST"))
                .and(wiremock::matchers::path_regex("/hpr$"))
                .and(wiremock::matchers::body_string_contains(uid.to_string()))
                .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(
                    serde_json::json!({
                        "v": {
                            "isHighPageRankUser": false,
                            "userCredScore": 12.0,
                            "followerCount": followers,
                        }
                    }),
                ))
                .expect(1)
                .mount(&server)
                .await;
            wiremock::Mock::given(wiremock::matchers::method("POST"))
                .and(wiremock::matchers::path_regex("/grey$"))
                .and(wiremock::matchers::body_string_contains(uid.to_string()))
                .respond_with(
                    wiremock::ResponseTemplate::new(200)
                        .set_body_json(serde_json::json!({ "v": is_grey })),
                )
                .expect(1)
                .mount(&server)
                .await;
        }

        let clients = CredClients::with_cache(
            mock_strato(&server, "hpr"),
            mock_strato(&server, "grey"),
            Duration::from_secs(60),
            1_000,
        );

        let g1 = fetch_cred(&clients, 101).await.unwrap();
        let g2 = fetch_cred(&clients, 101).await.unwrap();
        assert_eq!(g1.is_grey_badge, Some(true));
        assert_eq!(g1.is_high, Some(true));
        assert_eq!(g1.follower_count, Some(500));
        assert_eq!(
            (g1.is_high, g1.is_grey_badge, g1.follower_count, g1.score),
            (g2.is_high, g2.is_grey_badge, g2.follower_count, g2.score)
        );

        let n1 = fetch_cred(&clients, 102).await.unwrap();
        let n2 = fetch_cred(&clients, 102).await.unwrap();
        assert_eq!(n1.is_grey_badge, Some(false));
        assert_eq!(n1.is_high, Some(false));
        assert_eq!(n1.follower_count, Some(25));
        assert_eq!(
            (n1.is_high, n1.is_grey_badge, n1.follower_count, n1.score),
            (n2.is_high, n2.is_grey_badge, n2.follower_count, n2.score)
        );
    }

    #[tokio::test]
    async fn cred_cache_expires_after_ttl_and_refetches() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "v": {
                        "isHighPageRankUser": false,
                        "userCredScore": 5.0,
                        "followerCount": "40",
                    }
                })),
            )
            .expect(2)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": false })),
            )
            .up_to_n_times(1)
            .with_priority(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": true })),
            )
            .with_priority(2)
            .mount(&server)
            .await;

        let clients = CredClients::with_cache(
            mock_strato(&server, "hpr"),
            mock_strato(&server, "grey"),
            Duration::from_millis(60),
            1_000,
        );

        let before = fetch_cred(&clients, 201).await.unwrap();
        assert_eq!(before.is_grey_badge, Some(false));

        tokio::time::sleep(Duration::from_millis(90)).await;

        let after = fetch_cred(&clients, 201).await.unwrap();
        assert_eq!(after.is_grey_badge, Some(true));
        assert_eq!(after.is_high, Some(true));
    }

    #[tokio::test]
    async fn cred_cache_is_bounded_and_evicts_over_capacity() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "v": {
                        "isHighPageRankUser": false,
                        "userCredScore": 1.0,
                        "followerCount": "1",
                    }
                })),
            )
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": false })),
            )
            .mount(&server)
            .await;

        let clients = CredClients::with_cache(
            mock_strato(&server, "hpr"),
            mock_strato(&server, "grey"),
            Duration::from_secs(300),
            4,
        );

        for uid in 1..=25_i64 {
            fetch_cred(&clients, uid).await.unwrap();
        }
        assert!(
            clients.cache_entry_count() <= 4,
            "cache entry count {} must remain within capacity 4",
            clients.cache_entry_count()
        );
    }

    #[tokio::test]
    async fn cred_cache_is_fail_closed_and_never_caches_errors() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .and(wiremock::matchers::body_string_contains("301"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "v": {
                        "isHighPageRankUser": false,
                        "userCredScore": 10.0,
                        "followerCount": "10",
                    }
                })),
            )
            .expect(2)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .and(wiremock::matchers::body_string_contains("301"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": "not-a-bool" })),
            )
            .up_to_n_times(1)
            .with_priority(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .and(wiremock::matchers::body_string_contains("301"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": true })),
            )
            .with_priority(2)
            .mount(&server)
            .await;

        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .and(wiremock::matchers::body_string_contains("302"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": "bad-hpr" })),
            )
            .up_to_n_times(1)
            .with_priority(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .and(wiremock::matchers::body_string_contains("302"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "v": {
                        "isHighPageRankUser": true,
                        "userCredScore": 75.0,
                        "followerCount": "5000",
                    }
                })),
            )
            .with_priority(2)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .and(wiremock::matchers::body_string_contains("302"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": false })),
            )
            .expect(2)
            .mount(&server)
            .await;

        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .and(wiremock::matchers::body_string_contains("303"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "v": {
                        "isHighPageRankUser": false,
                        "userCredScore": 10.0,
                        "followerCount": "10",
                    }
                })),
            )
            .expect(2)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .and(wiremock::matchers::body_string_contains("303"))
            .respond_with(wiremock::ResponseTemplate::new(500))
            .up_to_n_times(6)
            .with_priority(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .and(wiremock::matchers::body_string_contains("303"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": true })),
            )
            .with_priority(2)
            .mount(&server)
            .await;

        let clients = CredClients::with_cache(
            mock_strato(&server, "hpr"),
            mock_strato(&server, "grey"),
            Duration::from_secs(300),
            1_000,
        );

        assert!(fetch_cred(&clients, 301).await.is_err());
        assert_eq!(
            clients.cache_entry_count(),
            0,
            "grey_badge error must never enter cache"
        );
        let recovered = fetch_cred(&clients, 301).await.unwrap();
        assert_eq!(recovered.is_grey_badge, Some(true));

        assert!(fetch_cred(&clients, 302).await.is_err());
        assert_eq!(
            clients.cache_entry_count(),
            1,
            "hpr error must never enter cache"
        );
        let recovered_hpr = fetch_cred(&clients, 302).await.unwrap();
        assert_eq!(recovered_hpr.is_high, Some(true));
        assert_eq!(recovered_hpr.follower_count, Some(5_000));

        assert!(fetch_cred(&clients, 303).await.is_err());
        assert_eq!(
            clients.cache_entry_count(),
            2,
            "HTTP 500 grey_badge error must never enter cache"
        );
        let recovered_500 = fetch_cred(&clients, 303).await.unwrap();
        assert_eq!(recovered_500.is_grey_badge, Some(true));
    }

    #[tokio::test]
    async fn cred_cache_coalesces_concurrent_requests_for_same_author() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(40))
                    .set_body_json(serde_json::json!({
                        "v": {
                            "isHighPageRankUser": false,
                            "userCredScore": 15.0,
                            "followerCount": "120",
                        }
                    })),
            )
            .expect(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(40))
                    .set_body_json(serde_json::json!({ "v": true })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let clients = CredClients::with_cache(
            mock_strato(&server, "hpr"),
            mock_strato(&server, "grey"),
            Duration::from_secs(300),
            1_000,
        );

        let futs = (0..8).map(|_| fetch_cred(&clients, 401));
        let results = futures::future::join_all(futs).await;
        for res in results {
            let f = res.unwrap();
            assert_eq!(f.is_grey_badge, Some(true));
            assert_eq!(f.follower_count, Some(120));
        }
    }

    #[tokio::test]
    async fn uas_cache_hits_and_never_caches_errors() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/uas$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!([1, 2, 3])),
            )
            .up_to_n_times(1)
            .with_priority(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/uas$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": {"lastDay": 42} })),
            )
            .expect(1)
            .with_priority(2)
            .mount(&server)
            .await;

        let client =
            UasClient::with_cache(mock_strato(&server, "uas"), Duration::from_secs(60), 1_000);

        assert_eq!(client.fetch(501).await, None);
        assert_eq!(client.peek_cached(501), None);

        let first = client.fetch(501).await;
        assert!(first.as_deref().is_some_and(|s| s.contains("42")));
        assert_eq!(client.peek_cached(501), Some(first.clone()));
        assert_eq!(client.fetch(501).await, first);
    }

    #[tokio::test]
    async fn in_flight_entries_clean_up_when_callers_abort() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(60))
                    .set_body_json(serde_json::json!({
                        "v": {
                            "isHighPageRankUser": false,
                            "userCredScore": 10.0,
                            "followerCount": "50",
                        }
                    })),
            )
            .expect(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(60))
                    .set_body_json(serde_json::json!({ "v": true })),
            )
            .expect(1)
            .mount(&server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/uas$"))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(60))
                    .set_body_json(serde_json::json!({ "v": {"lastDay": 7} })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let cred_clients = CredClients::with_cache(
            mock_strato(&server, "hpr"),
            mock_strato(&server, "grey"),
            Duration::from_secs(60),
            1_000,
        );
        let uas_client =
            UasClient::with_cache(mock_strato(&server, "uas"), Duration::from_secs(60), 1_000);

        let cred_task = tokio::spawn({
            let c = cred_clients.clone();
            async move { fetch_cred(&c, 601).await }
        });
        let uas_task = tokio::spawn({
            let u = uas_client.clone();
            async move { u.fetch(601).await }
        });

        for _ in 0..40 {
            if cred_clients.in_flight_len() == 1 && uas_client.in_flight_len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(cred_clients.in_flight_len(), 1);
        assert_eq!(uas_client.in_flight_len(), 1);
        cred_task.abort();
        uas_task.abort();
        let _ = cred_task.await;
        let _ = uas_task.await;

        for _ in 0..100 {
            if cred_clients.in_flight_len() == 0 && uas_client.in_flight_len() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(cred_clients.in_flight_len(), 0);
        assert_eq!(uas_client.in_flight_len(), 0);

        let cred = fetch_cred(&cred_clients, 601).await.unwrap();
        assert_eq!(cred.is_grey_badge, Some(true));
        assert!(uas_client
            .peek_cached(601)
            .flatten()
            .as_deref()
            .is_some_and(|s| s.contains('7')));
    }
}
