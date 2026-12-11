use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use crate::params::{
    EnableCachedCritic, EnableCachedPosts, RescoreCachedPostsOnExplicitRefresh,
    SkipCachedPostsOnExplicitRefresh,
};
use crate::scorers::phoenix_scorer::record_ranker_vm_rank;
use crate::side_effects::redis_post_candidate_cache_side_effect::{
    cached_critic_key, unpack_cached_critic_entry,
};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tonic::async_trait;
use tracing::warn;
use xai_candidate_pipeline::component_library::clients::redis_client::{self, RedisClient};
use xai_candidate_pipeline::component_library::utils::client_utils::RequestContext;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;

const MIN_CACHED_POSTS_THRESHOLD: usize = 500;
const REDIS_GET_TIMEOUT: Duration = Duration::from_millis(300);

pub struct CachedPostsQueryHydrator {
    pub redis_client: Arc<dyn RedisClient>,
}

fn is_explicit_refresh(query: &ScoredPostsQuery) -> bool {
    matches!(
        RequestContext::parse(&query.request_context),
        RequestContext::PullToRefresh | RequestContext::ManualRefresh
    )
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for CachedPostsQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(EnableCachedPosts)
            && !(query.params.get(SkipCachedPostsOnExplicitRefresh) && is_explicit_refresh(query))
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let cache_key = redis_client::cached_posts_key(
            query.user_id,
            &query.topic_ids,
            query.in_network_only,
            query.exclude_videos,
        );

        let start = Instant::now();
        let rescore =
            query.params.get(RescoreCachedPostsOnExplicitRefresh) && is_explicit_refresh(query);
        let fetch_critic = query.params.get(EnableCachedCritic) && !rescore;
        let posts_fut =
            tokio::time::timeout(REDIS_GET_TIMEOUT, self.redis_client.get(cache_key.clone()));
        let critic_fut = async {
            if !fetch_critic {
                return None;
            }
            match tokio::time::timeout(
                REDIS_GET_TIMEOUT,
                self.redis_client.get(cached_critic_key(&cache_key)),
            )
            .await
            {
                Ok(Ok(bytes)) if !bytes.is_empty() => Some(bytes),
                _ => None,
            }
        };
        let (posts_res, cached_critic_raw) = tokio::join!(posts_fut, critic_fut);
        let payload = match posts_res {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(err)) => {
                warn!(
                    cache_key = %cache_key,
                    latency_ms = %start.elapsed().as_millis(),
                    error = %err,
                    "CachedPostsQueryHydrator redis GET error"
                );
                return Err(err.to_string());
            }
            Err(_) => {
                warn!(
                    cache_key = %cache_key,
                    latency_ms = %start.elapsed().as_millis(),
                    timeout_ms = %REDIS_GET_TIMEOUT.as_millis(),
                    "CachedPostsQueryHydrator redis GET timed out"
                );
                return Err(format!(
                    "Redis GET timed out after {}ms",
                    REDIS_GET_TIMEOUT.as_millis()
                ));
            }
        };

        if payload.is_empty() {
            return Ok(ScoredPostsQuery::default());
        }

        let decompressed = zstd::decode_all(payload.as_slice()).map_err(|err| err.to_string())?;
        let mut cached_posts: Vec<PostCandidate> =
            serde_json::from_slice(&decompressed).map_err(|err| err.to_string())?;
        if rescore {
            for post in &mut cached_posts {
                post.weighted_score = None;
            }
        }

        let has_cached_posts = cached_posts
            .iter()
            .filter(|post| !post.carousel_only)
            .count()
            >= MIN_CACHED_POSTS_THRESHOLD;

        let posts_pid = cached_posts
            .iter()
            .filter(|post| !post.carousel_only)
            .find_map(|post| post.prediction_request_id);
        let cached_critic_blob = if has_cached_posts {
            match (cached_critic_raw, posts_pid) {
                (Some(raw), Some(expected_pid)) => match unpack_cached_critic_entry(&raw) {
                    Some((blob_pid, blob)) if blob_pid == expected_pid => Some(blob),
                    _ => {
                        record_ranker_vm_rank("cached_stale_pid");
                        None
                    }
                },
                (Some(_), None) => {
                    record_ranker_vm_rank("cached_stale_pid");
                    None
                }
                _ => None,
            }
        } else {
            None
        };

        Ok(ScoredPostsQuery {
            cached_posts,
            has_cached_posts,
            rescore_cached_posts: has_cached_posts && rescore,
            cached_critic_blob,
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.cached_posts = hydrated.cached_posts;
        query.has_cached_posts = hydrated.has_cached_posts;
        query.rescore_cached_posts = hydrated.rescore_cached_posts;
        query.cached_critic_blob = hydrated.cached_critic_blob;
    }
}
