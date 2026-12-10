use crate::models::query::ScoredPostsQuery;
use crate::params::{EnableVideoCarouselSeeLessOften, VideoCarouselSeeLessOftenHideHours};
use crate::util::video_carousel;
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;

const KEY_PREFIX: &str = "vcsl:1:";

pub struct VideoCarouselSeeLessOftenQueryHydrator {
    pub redis_client: Arc<dyn RedisClient>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for VideoCarouselSeeLessOftenQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        video_carousel::is_enabled(query) && query.params.get(EnableVideoCarouselSeeLessOften)
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let tapped_ms = self
            .redis_client
            .get_opt(format!("{KEY_PREFIX}{}", query.user_id))
            .await
            .map_err(|err| err.to_string())?
            .and_then(|value| std::str::from_utf8(&value).ok()?.parse::<i64>().ok());
        let hide_ms = query.params.get(VideoCarouselSeeLessOftenHideHours) as i64 * 3_600_000;
        Ok(ScoredPostsQuery {
            video_carousel_hidden: tapped_ms
                .is_some_and(|tapped_ms| query.request_time_ms - tapped_ms < hide_ms),
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.video_carousel_hidden |= hydrated.video_carousel_hidden;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_candidate_pipeline::component_library::clients::redis_client::MockRedisClient;
    use xai_feature_switches::{FeatureSwitches, RecipientBuilder};

    const HOUR_MS: i64 = 60 * 60 * 1000;

    #[tokio::test]
    async fn see_less_often_tap_hides_the_carousel_for_the_hide_window() {
        let redis = Arc::new(MockRedisClient::default());
        let hydrator = VideoCarouselSeeLessOftenQueryHydrator {
            redis_client: redis.clone(),
        };
        let mut results = FeatureSwitches::new(vec![])
            .unwrap()
            .match_recipient(&RecipientBuilder::new().build());
        results.override_fs("rust_home_mixer_enable_video_carousel".to_string(), "true");
        let query = ScoredPostsQuery {
            user_id: 7,
            request_time_ms: 1_000 * HOUR_MS,
            video_carousel_eligible: true,
            params: results.into(),
            ..Default::default()
        };

        let hide_hours = query.params.get(VideoCarouselSeeLessOftenHideHours) as i64;
        for (tapped_hours_ago, shown) in [(hide_hours - 1, false), (hide_hours + 1, true)] {
            redis
                .set_ex(
                    format!("{KEY_PREFIX}7"),
                    (query.request_time_ms - tapped_hours_ago * HOUR_MS)
                        .to_string()
                        .into_bytes(),
                    7 * 24 * 60 * 60,
                )
                .await
                .unwrap();
            let mut hydrated = query.clone();
            hydrator.update(&mut hydrated, hydrator.hydrate(&query).await.unwrap());
            assert_eq!(video_carousel::is_enabled(&hydrated), shown);
        }
    }
}
