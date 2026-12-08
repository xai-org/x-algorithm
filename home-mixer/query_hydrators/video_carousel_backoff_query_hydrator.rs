use crate::models::query::ScoredPostsQuery;
use crate::params::{
    VideoCarouselBackoffIgnoredCount, VideoCarouselBackoffMinutes, VideoCarouselBackoffViewsSinceMs,
};
use crate::util::video_carousel;
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;
use xai_stats_receiver::global_stats_receiver;

pub(crate) const TAP_KEY_PREFIX: &str = "vcct:1:";
pub(crate) const SEEN_KEY_PREFIX: &str = "vcs:1:";
const SEEN_WINDOW_MS: i64 = 3 * 24 * 60 * 60 * 1000;
pub(crate) const CAROUSEL_GAP_MS: i64 = 10 * 60 * 1000;
const MAX_VIEWS: u32 = 2_000;
const BACKED_OFF_METRIC: &str = "VideoCarouselBackoff.backed_off";

pub struct VideoCarouselBackoffQueryHydrator {
    pub redis_client: Arc<dyn RedisClient>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for VideoCarouselBackoffQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        video_carousel::is_enabled(query) && query.params.get(VideoCarouselBackoffIgnoredCount) > 0
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let tapped_ms = self
            .redis_client
            .get_opt(format!("{TAP_KEY_PREFIX}{}", query.user_id))
            .await
            .map_err(|err| err.to_string())?
            .and_then(|value| std::str::from_utf8(&value).ok()?.parse::<i64>().ok());
        let since_ms = (query.request_time_ms - SEEN_WINDOW_MS)
            .max(query.params.get(VideoCarouselBackoffViewsSinceMs))
            .max(tapped_ms.map_or(i64::MIN, |tapped_ms| tapped_ms + CAROUSEL_GAP_MS));
        let seen_ms: Vec<i64> = self
            .redis_client
            .zrevrangebyscore(
                format!("{SEEN_KEY_PREFIX}{}", query.user_id),
                since_ms,
                i64::MAX,
                MAX_VIEWS,
            )
            .await
            .map_err(|err| err.to_string())?
            .into_iter()
            .map(|(seen_ms, _)| seen_ms)
            .collect();
        let backoff_ms = query.params.get(VideoCarouselBackoffMinutes) as i64 * 60_000;
        let backed_off = carousels_seen(&seen_ms)
            >= query.params.get(VideoCarouselBackoffIgnoredCount) as usize
            && seen_ms
                .first()
                .is_some_and(|last_seen_ms| query.request_time_ms - last_seen_ms < backoff_ms);
        if backed_off && let Some(receiver) = global_stats_receiver() {
            receiver.incr(BACKED_OFF_METRIC, &[], 1);
        }
        Ok(ScoredPostsQuery {
            video_carousel_hidden: backed_off,
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.video_carousel_hidden |= hydrated.video_carousel_hidden;
    }
}

fn carousels_seen(seen_ms_newest_first: &[i64]) -> usize {
    match seen_ms_newest_first {
        [] => 0,
        seen_ms => {
            1 + seen_ms
                .windows(2)
                .filter(|pair| pair[0] - pair[1] > CAROUSEL_GAP_MS)
                .count()
        }
    }
}
