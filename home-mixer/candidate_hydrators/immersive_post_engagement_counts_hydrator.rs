use crate::candidate_hydrators::immersive_author_engagement_counts_hydrator::is_immersive_video_candidate;
use crate::clients::engagement_counts_client::EngagementCountsClient;
use crate::models::candidate::{CandidateHelpers, ImmersivePostCounts, PostCandidate};
use crate::models::query::ScoredPostsQuery;
use crate::params::EnableImmersiveEngagementCounts;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tonic::async_trait;
use tracing::warn;
use xai_candidate_pipeline::candidate_pipeline::PipelineStage;
use xai_candidate_pipeline::component_library::utils::{
    build_moka_cache, MokaCache, MokaCacheConfig,
};
use xai_candidate_pipeline::hydrator::{CacheStore, CachedFetch, TwoPhaseHydrator};
use xai_proto::engagement_counter::EngagementCounts;

const CANDIDATES_METRIC: &str = "ImmersivePostEngagementCountsHydrator.candidates";
const CACHE_SIZE: u64 = 500_000;
const CACHE_TTL: Duration = Duration::from_secs(60);

fn record(result: &'static str, n: u64) {
    if n == 0 {
        return;
    }
    if let Some(receiver) = xai_stats_receiver::global_stats_receiver() {
        receiver.incr(CANDIDATES_METRIC, &[("result", result)], n);
    }
}

fn from_proto(c: &EngagementCounts) -> ImmersivePostCounts {
    ImmersivePostCounts {
        video_playback_start_count: c.video_playback_start_count,
        video_playback_50_count: c.video_playback_50_count,
        video_playback_95_count: c.video_playback_95_count,
        video_playback_complete_count: c.video_playback_complete_count,
        video_quality_view_count_on_immersive_surface: c
            .video_quality_view_count_on_immersive_surface,
        video_playback_start_count_on_immersive_surface: c
            .video_playback_start_count_on_immersive_surface,
        video_playback_50_count_on_immersive_surface: c
            .video_playback_50_count_on_immersive_surface,
        video_playback_95_count_on_immersive_surface: c
            .video_playback_95_count_on_immersive_surface,
        video_playback_complete_count_on_immersive_surface: c
            .video_playback_complete_count_on_immersive_surface,
        linger_lt3s_count_on_immersive_surface: c.linger_lt3s_count_on_immersive_surface,
        linger_3_10s_count_on_immersive_surface: c.linger_3_10s_count_on_immersive_surface,
        linger_10_30s_count_on_immersive_surface: c.linger_10_30s_count_on_immersive_surface,
        linger_30_60s_count_on_immersive_surface: c.linger_30_60s_count_on_immersive_surface,
        linger_60_120s_count_on_immersive_surface: c.linger_60_120s_count_on_immersive_surface,
        linger_2_5min_count_on_immersive_surface: c.linger_2_5min_count_on_immersive_surface,
        linger_5min_plus_count_on_immersive_surface: c.linger_5min_plus_count_on_immersive_surface,
        view_count_on_immersive_surface: c.view_count_on_immersive_surface,
    }
}

pub struct ImmersivePostEngagementCountsHydrator {
    client: Arc<dyn EngagementCountsClient>,
    cache: MokaCache<u64, Option<Arc<ImmersivePostCounts>>>,
}

impl ImmersivePostEngagementCountsHydrator {
    pub fn new(client: Arc<dyn EngagementCountsClient>) -> Self {
        Self {
            client,
            cache: build_moka_cache(MokaCacheConfig {
                size: CACHE_SIZE,
                ttl: CACHE_TTL,
            }),
        }
    }
}

#[async_trait]
impl TwoPhaseHydrator<ScoredPostsQuery, PostCandidate> for ImmersivePostEngagementCountsHydrator {
    type Fetched = Vec<Option<Option<Arc<ImmersivePostCounts>>>>;

    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(EnableImmersiveEngagementCounts)
    }

    async fn fetch(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
    ) -> Result<Self::Fetched, String> {
        self.fetch_cached(query, candidates, PipelineStage::PostSelectionHydrator)
            .await
    }

    async fn fetch_for_stage(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        stage: PipelineStage,
    ) -> Result<Self::Fetched, String> {
        self.fetch_cached(query, candidates, stage).await
    }

    fn apply(
        &self,
        _query: &ScoredPostsQuery,
        candidates: &mut [PostCandidate],
        fetched: Self::Fetched,
    ) {
        for (candidate, counts) in candidates.iter_mut().zip(fetched) {
            if let Some(counts) = counts {
                candidate.immersive_post_counts = counts;
            }
        }
    }

    fn merge(&self, candidate: &mut PostCandidate, hydrated: PostCandidate) {
        candidate.immersive_post_counts = hydrated.immersive_post_counts;
    }
}

#[async_trait]
impl CachedFetch<ScoredPostsQuery, PostCandidate> for ImmersivePostEngagementCountsHydrator {
    type CacheKey = u64;
    type Value = Option<Arc<ImmersivePostCounts>>;

    fn cache_store(&self) -> &dyn CacheStore<u64, Option<Arc<ImmersivePostCounts>>> {
        &self.cache
    }

    fn cache_key(&self, _query: &ScoredPostsQuery, candidate: &PostCandidate) -> u64 {
        candidate.get_original_tweet_id()
    }

    fn existing_value(&self, candidate: &PostCandidate) -> Option<Self::Value> {
        (!is_immersive_video_candidate(candidate)).then_some(None)
    }

    async fn fetch_values(
        &self,
        _query: &ScoredPostsQuery,
        misses: &[&PostCandidate],
    ) -> Vec<Option<Self::Value>> {
        let mut tweet_ids: Vec<u64> = misses
            .iter()
            .map(|c| c.get_original_tweet_id())
            .filter(|&id| id != 0)
            .collect();
        tweet_ids.sort_unstable();
        tweet_ids.dedup();

        let counts: HashMap<u64, Arc<ImmersivePostCounts>> = if tweet_ids.is_empty() {
            HashMap::new()
        } else {
            match self.client.get_engagement_counts(&tweet_ids).await {
                Ok(counts) => counts
                    .into_iter()
                    .map(|(id, c)| (id, Arc::new(from_proto(&c))))
                    .collect(),
                Err(e) => {
                    warn!(error = %e, "immersive_post_engagement_counts_hydration dragonfly_error");
                    record("missing", misses.len() as u64);
                    return vec![None; misses.len()];
                }
            }
        };

        let (mut present, mut absent, mut missing) = (0u64, 0u64, 0u64);
        let values = misses
            .iter()
            .map(|c| {
                let id = c.get_original_tweet_id();
                if id == 0 {
                    missing += 1;
                    return None;
                }
                match counts.get(&id) {
                    Some(counts) => {
                        present += 1;
                        Some(Some(Arc::clone(counts)))
                    }
                    None => {
                        absent += 1;
                        Some(None)
                    }
                }
            })
            .collect();
        record("present", present);
        record("absent", absent);
        record("missing", missing);
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct RecordingClient {
        requested: Mutex<Vec<Vec<u64>>>,
    }

    #[async_trait]
    impl EngagementCountsClient for RecordingClient {
        async fn get_engagement_counts(
            &self,
            tweet_ids: &[u64],
        ) -> Result<HashMap<u64, EngagementCounts>, String> {
            self.requested.lock().unwrap().push(tweet_ids.to_vec());
            Ok(tweet_ids
                .iter()
                .filter(|&&id| id != 40)
                .map(|&id| {
                    (
                        id,
                        EngagementCounts {
                            video_playback_start_count: id,
                            view_count_on_immersive_surface: id + 1,
                            ..Default::default()
                        },
                    )
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn reads_only_video_candidates_posts_and_caches_in_moka() {
        let client = Arc::new(RecordingClient::default());
        let hydrator = ImmersivePostEngagementCountsHydrator::new(client.clone());
        let candidates = vec![
            PostCandidate {
                tweet_id: 10,
                min_video_duration_ms: Some(30_000),
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 20,
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 99,
                retweeted_tweet_id: Some(30),
                min_video_duration_ms: Some(5_000),
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 40,
                min_video_duration_ms: Some(8_000),
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 10,
                min_video_duration_ms: Some(8_000),
                ..Default::default()
            },
        ];
        let query = ScoredPostsQuery::default();
        let first = hydrator.fetch(&query, &candidates).await.unwrap();
        let second = hydrator.fetch(&query, &candidates).await.unwrap();
        assert_eq!(*client.requested.lock().unwrap(), vec![vec![10, 30, 40]]);
        for fetched in [first, second] {
            let starts: Vec<Option<u64>> = fetched
                .iter()
                .map(|c| {
                    c.as_ref()
                        .and_then(|v| v.as_ref())
                        .map(|c| c.video_playback_start_count)
                })
                .collect();
            assert_eq!(starts, vec![Some(10), None, Some(30), None, Some(10)]);
        }
    }
}
