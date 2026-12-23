use crate::filters::new_user_soft_nsfw_filter::new_user_soft_nsfw_filter_enabled;
use crate::filters::non_nsfw_consumer_soft_nsfw_filter::non_nsfw_consumer_soft_nsfw_filter_enabled;
use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tonic::async_trait;
use xai_candidate_pipeline::candidate_pipeline::PipelineStage;
use xai_candidate_pipeline::component_library::utils::{
    build_moka_cache_tweet_age, MokaCache, TweetAgeExpiry,
};
use xai_candidate_pipeline::hydrator::{CacheStore, TwoPhaseHydrator};
use xai_safety_label_store_client::{
    SafetyLabelType, TweetSafetyLabelClient, TweetSafetyLabelClientExt,
};
use xai_stats_receiver::global_stats_receiver;

const CACHE_SIZE: u64 = 2_000_000;
const COMPONENT: &str = "SoftNsfwLabelHydrator";
const CACHE_METRIC: &str = "SoftNsfwLabelHydrator.cache";

pub struct SoftNsfwLabelHydrator {
    pub client: Arc<dyn TweetSafetyLabelClient>,
    pub cache: MokaCache<u64, bool>,
}

impl SoftNsfwLabelHydrator {
    pub fn new(client: Arc<dyn TweetSafetyLabelClient>) -> Self {
        Self {
            client,
            cache: build_moka_cache_tweet_age(
                CACHE_SIZE,
                TweetAgeExpiry {
                    age_threshold: Duration::from_secs(5 * 60),
                    new_tweet_ttl: Duration::from_secs(30),
                    old_tweet_ttl: Duration::from_secs(5 * 60),
                },
            ),
        }
    }

    async fn fetch_labels(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        stage: PipelineStage,
    ) -> Result<Vec<Option<bool>>, String> {
        let in_network_authors = followed_or_self(query);
        let needs_label =
            |c: &PostCandidate| c.soft_nsfw.is_none() && !in_network_authors.contains(&c.author_id);
        let mut soft_nsfw = vec![None; candidates.len()];
        let mut misses = Vec::new();
        let mut hits = 0;
        for (index, candidate) in candidates.iter().enumerate() {
            if !needs_label(candidate) {
                continue;
            }
            match self.cache.get(&candidate.tweet_id).await {
                Some(cached) => {
                    hits += 1;
                    soft_nsfw[index] = Some(cached);
                }
                None => misses.push(index),
            }
        }
        record_cache(stage, hits, misses.len());
        if misses.is_empty() {
            return Ok(soft_nsfw);
        }

        let tweet_ids: Vec<u64> = misses
            .iter()
            .map(|&index| candidates[index].tweet_id)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let batch = self
            .client
            .has_safety_label(&tweet_ids, SafetyLabelType::SOFT_NSFW)
            .await
            .map_err(|e| format!("SoftNsfw label lookup failed: {e}"))?;
        let mut fetched = HashMap::with_capacity(tweet_ids.len());
        for (&tweet_id, result) in tweet_ids.iter().zip(batch.results()) {
            let Ok(soft) = result else {
                continue;
            };
            self.cache.insert(tweet_id, soft).await;
            fetched.insert(tweet_id, soft);
        }
        for index in misses {
            soft_nsfw[index] = fetched.get(&candidates[index].tweet_id).copied();
        }
        Ok(soft_nsfw)
    }
}

fn record_cache(stage: PipelineStage, hits: usize, misses: usize) {
    if let Some(receiver) = global_stats_receiver() {
        for (outcome, count) in [("cache_hit", hits), ("cache_miss", misses)] {
            if count > 0 {
                receiver.incr(
                    CACHE_METRIC,
                    &stage.stat_labels(COMPONENT, outcome),
                    count as u64,
                );
            }
        }
    }
}

fn followed_or_self(query: &ScoredPostsQuery) -> HashSet<u64> {
    query
        .user_features
        .followed_user_ids
        .iter()
        .map(|&id| id as u64)
        .chain(std::iter::once(query.user_id))
        .collect()
}

#[async_trait]
impl TwoPhaseHydrator<ScoredPostsQuery, PostCandidate> for SoftNsfwLabelHydrator {
    type Fetched = Vec<Option<bool>>;

    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        new_user_soft_nsfw_filter_enabled(query)
            || non_nsfw_consumer_soft_nsfw_filter_enabled(query)
    }

    async fn fetch(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
    ) -> Result<Vec<Option<bool>>, String> {
        self.fetch_labels(query, candidates, PipelineStage::Hydrator)
            .await
    }

    async fn fetch_for_stage(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        stage: PipelineStage,
    ) -> Result<Vec<Option<bool>>, String> {
        self.fetch_labels(query, candidates, stage).await
    }

    fn apply(
        &self,
        _query: &ScoredPostsQuery,
        candidates: &mut [PostCandidate],
        soft_nsfw: Vec<Option<bool>>,
    ) {
        for (candidate, soft_nsfw) in candidates.iter_mut().zip(soft_nsfw) {
            if soft_nsfw.is_some() {
                candidate.soft_nsfw = soft_nsfw;
            }
        }
    }

    fn merge(&self, candidate: &mut PostCandidate, hydrated: PostCandidate) {
        candidate.soft_nsfw = hydrated.soft_nsfw;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filters::new_user_soft_nsfw_filter::tests::{
        candidate, enabled_query, new_user_id, old_user_id, query,
    };
    use crate::filters::new_user_soft_nsfw_filter::NewUserSoftNsfwFilter;
    use xai_candidate_pipeline::filter::Filter;
    use xai_safety_label_store_client::{
        InMemoryTweetSafetyLabelClient, LabelPresenceSpec, SafetyLabelFailure,
    };

    fn client_with_soft_nsfw(ids: &[u64]) -> InMemoryTweetSafetyLabelClient {
        ids.iter()
            .fold(InMemoryTweetSafetyLabelClient::new(), |client, &id| {
                client.with_tweet_labels(id, [SafetyLabelType::SOFT_NSFW])
            })
    }

    fn requested_ids(client: &InMemoryTweetSafetyLabelClient) -> Vec<u64> {
        let mut ids: Vec<u64> = client.presence_tweet_ids().into_iter().flatten().collect();
        ids.sort();
        ids
    }

    fn hydrator(client: Arc<InMemoryTweetSafetyLabelClient>) -> SoftNsfwLabelHydrator {
        SoftNsfwLabelHydrator::new(client)
    }

    async fn hydrate_then_filter(
        client: Arc<InMemoryTweetSafetyLabelClient>,
        query: &ScoredPostsQuery,
        mut candidates: Vec<PostCandidate>,
    ) -> Vec<u64> {
        let h = hydrator(client);
        if let Ok(fetched) = h.fetch(query, &candidates).await {
            h.apply(query, &mut candidates, fetched);
        }
        NewUserSoftNsfwFilter
            .filter(query, candidates)
            .kept
            .iter()
            .map(|c| c.tweet_id)
            .collect()
    }

    #[tokio::test]
    async fn out_of_network_soft_nsfw_post_is_removed() {
        let kept = hydrate_then_filter(
            Arc::new(client_with_soft_nsfw(&[1])),
            &enabled_query(),
            vec![
                candidate(1, Some(false), None),
                candidate(2, Some(false), None),
            ],
        )
        .await;
        assert_eq!(kept, vec![2]);
    }

    #[tokio::test]
    async fn in_network_post_is_kept_and_not_looked_up() {
        let followed = 42;
        let mut query = enabled_query();
        query.user_features.followed_user_ids = vec![followed as i64];
        let in_network = PostCandidate {
            author_id: followed,
            ..candidate(1, Some(true), None)
        };
        let client = Arc::new(client_with_soft_nsfw(&[1]));
        let kept = hydrate_then_filter(client.clone(), &query, vec![in_network]).await;
        assert_eq!(kept, vec![1]);
        assert!(requested_ids(&client).is_empty());
    }

    #[tokio::test]
    async fn lookup_failure_keeps_the_post() {
        let client = Arc::new(
            InMemoryTweetSafetyLabelClient::new().with_failure(1, SafetyLabelFailure::BatchFailed),
        );
        let kept = hydrate_then_filter(
            client,
            &enabled_query(),
            vec![candidate(1, Some(false), None)],
        )
        .await;
        assert_eq!(kept, vec![1]);
    }

    #[tokio::test]
    async fn failed_call_keeps_every_post() {
        let kept = hydrate_then_filter(
            Arc::new(InMemoryTweetSafetyLabelClient::failing_unavailable("down")),
            &enabled_query(),
            vec![
                candidate(1, Some(false), None),
                candidate(2, Some(false), None),
            ],
        )
        .await;
        assert_eq!(kept, vec![1, 2]);
    }

    #[tokio::test]
    async fn cached_candidates_are_labeled_only_when_unlabeled() {
        let mut cached = enabled_query();
        cached.has_cached_posts = true;
        let h = hydrator(Arc::new(InMemoryTweetSafetyLabelClient::new()));
        assert!(h.enable(&cached));

        let client = Arc::new(client_with_soft_nsfw(&[2]));
        let kept = hydrate_then_filter(
            client.clone(),
            &cached,
            vec![
                candidate(1, Some(false), Some(true)),
                candidate(2, Some(false), None),
                candidate(3, Some(false), Some(false)),
            ],
        )
        .await;
        assert_eq!(kept, vec![3]);
        assert_eq!(requested_ids(&client), vec![2]);
    }

    #[tokio::test]
    async fn skips_the_call_when_nothing_needs_a_label() {
        let client = Arc::new(InMemoryTweetSafetyLabelClient::failing_unavailable(
            "unused",
        ));
        let h = hydrator(client.clone());
        let query = enabled_query();
        let mut candidates = vec![candidate(1, Some(false), Some(false))];
        let fetched = h.fetch(&query, &candidates).await.unwrap();
        h.apply(&query, &mut candidates, fetched);
        assert_eq!(candidates[0].soft_nsfw, Some(false));
        assert!(requested_ids(&client).is_empty());
    }

    #[test]
    fn gated_like_the_filter() {
        let h = hydrator(Arc::new(InMemoryTweetSafetyLabelClient::new()));
        assert!(h.enable(&query(new_user_id(), true, 86_400)));
        assert!(!h.enable(&query(new_user_id(), false, 86_400)));
        assert!(!h.enable(&query(old_user_id(), true, 86_400)));
    }

    #[tokio::test]
    async fn uses_presence_rpc_and_maps_flags_failures_and_cache() {
        let client = Arc::new(
            InMemoryTweetSafetyLabelClient::new()
                .with_tweet_labels(1, [SafetyLabelType::SOFT_NSFW])
                .with_failure(3, SafetyLabelFailure::LookupFailed),
        );
        let h = hydrator(client.clone());
        let query = enabled_query();
        let mut candidates = vec![
            candidate(1, Some(false), None),
            candidate(2, Some(false), None),
            candidate(3, Some(false), None),
        ];

        let fetched = h.fetch(&query, &candidates).await.unwrap();
        h.apply(&query, &mut candidates, fetched);

        assert!(client.label_requests().is_empty());
        assert_eq!(
            client.presence_specs(),
            vec![LabelPresenceSpec::for_label(SafetyLabelType::SOFT_NSFW)]
        );
        assert_eq!(candidates[0].soft_nsfw, Some(true));
        assert_eq!(candidates[1].soft_nsfw, Some(false));
        assert_eq!(candidates[2].soft_nsfw, None);

        let mut second = vec![
            candidate(1, Some(false), None),
            candidate(2, Some(false), None),
            candidate(3, Some(false), None),
        ];
        let fetched = h.fetch(&query, &second).await.unwrap();
        h.apply(&query, &mut second, fetched);

        assert_eq!(second[0].soft_nsfw, Some(true));
        assert_eq!(second[1].soft_nsfw, Some(false));
        assert_eq!(second[2].soft_nsfw, None);
        assert!(client.label_requests().is_empty());
        let calls = client.presence_tweet_ids();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1], vec![3]);
    }
}
