use crate::models::query::ScoredPostsQuery;
use crate::params::VideoCarouselTapperFatigueMinutes;
use crate::query_hydrators::served_history_query_hydrator::is_module_eligible;
use crate::query_hydrators::video_carousel_backoff_query_hydrator::{
    CAROUSEL_GAP_MS, SEEN_KEY_PREFIX, TAP_KEY_PREFIX,
};
use crate::util::video_carousel;
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;
use xai_stats_receiver::global_stats_receiver;
use xai_x_thrift::served_history::EntityIdType;

const SHOWN_EARLY_METRIC: &str = "VideoCarouselTapper.shown_early";

pub struct VideoCarouselTapperQueryHydrator {
    pub redis_client: Arc<dyn RedisClient>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for VideoCarouselTapperQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        video_carousel::is_wanted(query)
            && !query.video_carousel_eligible
            && query.params.get(VideoCarouselTapperFatigueMinutes) > 0
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let tapped_ms = self
            .redis_client
            .get_opt(format!("{TAP_KEY_PREFIX}{}", query.user_id))
            .await
            .map_err(|err| err.to_string())?
            .and_then(|value| std::str::from_utf8(&value).ok()?.parse::<i64>().ok());
        let mut eligible = false;
        if let Some(tapped_ms) = tapped_ms {
            let seen_since_tap = self
                .redis_client
                .zrevrangebyscore(
                    format!("{SEEN_KEY_PREFIX}{}", query.user_id),
                    tapped_ms + CAROUSEL_GAP_MS,
                    i64::MAX,
                    1,
                )
                .await
                .map_err(|err| err.to_string())?;
            eligible = seen_since_tap.is_empty()
                && is_module_eligible(
                    &query.served_history,
                    EntityIdType::VIDEO_CAROUSEL_MODULE,
                    query.params.get(VideoCarouselTapperFatigueMinutes) as i64 * 60_000,
                    query.request_time_ms,
                );
        }
        if eligible && let Some(receiver) = global_stats_receiver() {
            receiver.incr(SHOWN_EARLY_METRIC, &[], 1);
        }
        Ok(ScoredPostsQuery {
            video_carousel_eligible: eligible,
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.video_carousel_eligible |= hydrated.video_carousel_eligible;
    }
}
