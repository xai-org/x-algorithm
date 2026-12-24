use crate::clients::author_engagement_counts_client::AuthorEngagementCountsClient;
use crate::models::candidate::{CandidateHelpers, PostCandidate};
use crate::models::query::ScoredPostsQuery;
use crate::params::EnableImmersiveEngagementCounts;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tonic::async_trait;
use xai_candidate_pipeline::candidate_pipeline::PipelineStage;
use xai_candidate_pipeline::component_library::utils::{
    build_moka_cache, MokaCache, MokaCacheConfig,
};
use xai_candidate_pipeline::hydrator::{CacheStore, CachedFetch, TwoPhaseHydrator};
use xai_recsys_proto::EngagementCounts;

const CANDIDATES_METRIC: &str = "ImmersiveAuthorEngagementCountsHydrator.candidates";
const CACHE_SIZE: u64 = 500_000;
const CACHE_TTL: Duration = Duration::from_secs(180);

pub fn is_immersive_video_candidate(candidate: &PostCandidate) -> bool {
    candidate.min_video_duration_ms.is_some_and(|ms| ms > 0)
}

fn record(result: &'static str, n: u64) {
    if n == 0 {
        return;
    }
    if let Some(receiver) = xai_stats_receiver::global_stats_receiver() {
        receiver.incr(CANDIDATES_METRIC, &[("result", result)], n);
    }
}

pub struct ImmersiveAuthorEngagementCountsHydrator {
    client: Arc<dyn AuthorEngagementCountsClient>,
    cache: MokaCache<u64, Option<Arc<EngagementCounts>>>,
}

impl ImmersiveAuthorEngagementCountsHydrator {
    pub fn new(client: Arc<dyn AuthorEngagementCountsClient>) -> Self {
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
impl TwoPhaseHydrator<ScoredPostsQuery, PostCandidate> for ImmersiveAuthorEngagementCountsHydrator {
    type Fetched = Vec<Option<Option<Arc<EngagementCounts>>>>;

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
                candidate.immersive_author_engagement_counts = counts;
            }
        }
    }

    fn merge(&self, candidate: &mut PostCandidate, hydrated: PostCandidate) {
        candidate.immersive_author_engagement_counts = hydrated.immersive_author_engagement_counts;
    }
}

#[async_trait]
impl CachedFetch<ScoredPostsQuery, PostCandidate> for ImmersiveAuthorEngagementCountsHydrator {
    type CacheKey = u64;
    type Value = Option<Arc<EngagementCounts>>;

    fn cache_store(&self) -> &dyn CacheStore<u64, Option<Arc<EngagementCounts>>> {
        &self.cache
    }

    fn cache_key(&self, _query: &ScoredPostsQuery, candidate: &PostCandidate) -> u64 {
        candidate.get_original_author_id()
    }

    fn existing_value(&self, candidate: &PostCandidate) -> Option<Self::Value> {
        (!is_immersive_video_candidate(candidate)).then_some(None)
    }

    async fn fetch_values(
        &self,
        query: &ScoredPostsQuery,
        misses: &[&PostCandidate],
    ) -> Vec<Option<Self::Value>> {
        let mut index: HashMap<u64, usize> = HashMap::new();
        let mut author_ids: Vec<i64> = Vec::new();
        for c in misses {
            let author = c.get_original_author_id();
            if author != 0 {
                index.entry(author).or_insert_with(|| {
                    author_ids.push(author as i64);
                    author_ids.len() - 1
                });
            }
        }
        let reads: Vec<Option<Arc<EngagementCounts>>> = if author_ids.is_empty() {
            Vec::new()
        } else {
            self.client
                .read_immersive_video(&author_ids, query.request_time_ms)
                .await
                .into_iter()
                .map(|read| read.ok().map(Arc::new))
                .collect()
        };

        let (mut present, mut absent, mut missing) = (0u64, 0u64, 0u64);
        let values = misses
            .iter()
            .map(|c| {
                let value = index
                    .get(&c.get_original_author_id())
                    .and_then(|&i| reads.get(i))
                    .cloned()
                    .flatten();
                match &value {
                    Some(counts) if counts.present => present += 1,
                    Some(_) => absent += 1,
                    None => missing += 1,
                }
                value.map(Some)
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
        requested: Mutex<Vec<Vec<i64>>>,
    }

    #[async_trait]
    impl AuthorEngagementCountsClient for RecordingClient {
        async fn read(
            &self,
            _author_ids: &[i64],
            _now_ms: i64,
        ) -> Vec<Result<EngagementCounts, String>> {
            panic!("expected read_immersive_video")
        }

        async fn read_immersive_video(
            &self,
            author_ids: &[i64],
            _now_ms: i64,
        ) -> Vec<Result<EngagementCounts, String>> {
            self.requested.lock().unwrap().push(author_ids.to_vec());
            author_ids
                .iter()
                .map(|&id| {
                    Ok(EngagementCounts {
                        present: true,
                        updated_at_ms: id,
                        ..Default::default()
                    })
                })
                .collect()
        }
    }

    #[tokio::test]
    async fn reads_only_video_candidates_authors_and_caches_in_moka() {
        let client = Arc::new(RecordingClient::default());
        let hydrator = ImmersiveAuthorEngagementCountsHydrator::new(client.clone());
        let candidates = vec![
            PostCandidate {
                tweet_id: 1,
                author_id: 10,
                min_video_duration_ms: Some(30_000),
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 2,
                author_id: 20,
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 3,
                author_id: 99,
                retweeted_tweet_id: Some(30),
                retweeted_user_id: Some(30),
                min_video_duration_ms: Some(5_000),
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 4,
                author_id: 10,
                min_video_duration_ms: Some(8_000),
                ..Default::default()
            },
        ];
        let query = ScoredPostsQuery::default();
        let first = hydrator.fetch(&query, &candidates).await.unwrap();
        let second = hydrator.fetch(&query, &candidates).await.unwrap();
        assert_eq!(*client.requested.lock().unwrap(), vec![vec![10, 30]]);
        for fetched in [first, second] {
            let updated: Vec<Option<i64>> = fetched
                .iter()
                .map(|c| c.as_ref().and_then(|v| v.as_ref()).map(|c| c.updated_at_ms))
                .collect();
            assert_eq!(updated, vec![Some(10), None, Some(30), Some(10)]);
        }
    }
}
