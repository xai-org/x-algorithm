use crate::clients::author_engagement_counts_client::AuthorEngagementCountsClient;
use crate::models::candidate::{CandidateHelpers, PostCandidate};
use crate::models::query::ScoredPostsQuery;
use crate::params::EnableAuthorEngagementCountsHydration;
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

const CANDIDATES_METRIC: &str = "AuthorEngagementCountsHydrator.candidates";

pub struct AuthorEngagementCountsHydrator {
    client: Arc<dyn AuthorEngagementCountsClient>,
    cache: MokaCache<u64, Arc<EngagementCounts>>,
}

impl AuthorEngagementCountsHydrator {
    pub fn new(client: Arc<dyn AuthorEngagementCountsClient>) -> Self {
        Self {
            client,
            cache: build_moka_cache(MokaCacheConfig {
                size: 1_000_000,
                ttl: Duration::from_secs(180),
            }),
        }
    }
}

fn record(result: &'static str, n: u64) {
    if n == 0 {
        return;
    }
    if let Some(receiver) = xai_stats_receiver::global_stats_receiver() {
        receiver.incr(CANDIDATES_METRIC, &[("result", result)], n);
    }
}

#[async_trait]
impl TwoPhaseHydrator<ScoredPostsQuery, PostCandidate> for AuthorEngagementCountsHydrator {
    type Fetched = Vec<Option<Arc<EngagementCounts>>>;

    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(EnableAuthorEngagementCountsHydration)
    }

    async fn fetch(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
    ) -> Result<Self::Fetched, String> {
        self.fetch_cached(query, candidates, PipelineStage::Hydrator)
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
            if counts.is_some() {
                candidate.author_engagement_counts = counts;
            }
        }
    }

    fn merge(&self, candidate: &mut PostCandidate, hydrated: PostCandidate) {
        candidate.author_engagement_counts = hydrated.author_engagement_counts;
    }
}

#[async_trait]
impl CachedFetch<ScoredPostsQuery, PostCandidate> for AuthorEngagementCountsHydrator {
    type CacheKey = u64;
    type Value = Arc<EngagementCounts>;

    fn cache_store(&self) -> &dyn CacheStore<u64, Arc<EngagementCounts>> {
        &self.cache
    }

    fn cache_key(&self, _query: &ScoredPostsQuery, candidate: &PostCandidate) -> u64 {
        candidate.get_original_author_id()
    }

    async fn fetch_values(
        &self,
        query: &ScoredPostsQuery,
        misses: &[&PostCandidate],
    ) -> Vec<Option<Arc<EngagementCounts>>> {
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
                .read(&author_ids, query.request_time_ms)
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
                value
            })
            .collect();
        record("present", present);
        record("absent", absent);
        record("missing", missing);
        values
    }
}
