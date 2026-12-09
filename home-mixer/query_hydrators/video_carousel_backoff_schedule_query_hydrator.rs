use crate::models::query::ScoredPostsQuery;
use crate::params::VideoCarouselBackoffScheduleMinutes;
use crate::util::video_carousel;
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;
use xai_stats_receiver::global_stats_receiver;

const BACKOFF_KEY_PREFIX: &str = "vcbs:1:";
const BACKED_OFF_METRIC: &str = "VideoCarouselBackoffSchedule.backed_off";

pub struct VideoCarouselBackoffScheduleQueryHydrator {
    pub redis_client: Arc<dyn RedisClient>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for VideoCarouselBackoffScheduleQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        video_carousel::is_enabled(query)
            && !query
                .params
                .get(VideoCarouselBackoffScheduleMinutes)
                .is_empty()
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let state = self
            .redis_client
            .get_opt(format!("{BACKOFF_KEY_PREFIX}{}", query.user_id))
            .await
            .map_err(|err| err.to_string())?
            .and_then(|v| BackoffState::parse(&v))
            .unwrap_or_default();

        let schedule = query.params.get(VideoCarouselBackoffScheduleMinutes);
        let step = state.carousels.min(schedule.len());
        let backed_off = step.checked_sub(1).is_some_and(|index| {
            query.request_time_ms - state.last_view_seen_ms < schedule[index] as i64 * 60_000
        });
        if backed_off && let Some(receiver) = global_stats_receiver() {
            receiver.incr(BACKED_OFF_METRIC, &[("step", step.to_string().as_str())], 1);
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

#[derive(Default)]
struct BackoffState {
    carousels: usize,
    last_view_seen_ms: i64,
}

impl BackoffState {
    fn parse(value: &[u8]) -> Option<Self> {
        let fields: Vec<i64> = std::str::from_utf8(value)
            .ok()?
            .split(':')
            .map(|field| field.parse().ok())
            .collect::<Option<_>>()?;
        let &[carousels, _, last_view_seen_ms, _] = fields.as_slice() else {
            return None;
        };
        Some(Self {
            carousels: usize::try_from(carousels).ok()?,
            last_view_seen_ms,
        })
    }
}
