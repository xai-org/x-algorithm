use crate::models::query::ScoredPostsQuery;
use crate::params::RescoreCachedPostsAfterDontLike;
use crate::util::viewer_history::latest_dont_liked_impression_ms;
use tonic::async_trait;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;
use xai_stats_receiver::global_stats_receiver;

pub struct DontLikeRescoreQueryHydrator;

fn dont_liked_since_cached_scoring(query: &ScoredPostsQuery) -> bool {
    let cached_scored_at_ms = query
        .cached_posts
        .iter()
        .filter_map(|post| post.last_scored_at_ms)
        .max();
    let dont_liked_impression_ms = query
        .columnar_scoring_sequence
        .as_ref()
        .and_then(latest_dont_liked_impression_ms);
    matches!(
        (cached_scored_at_ms, dont_liked_impression_ms),
        (Some(scored_at_ms), Some(impression_ms)) if impression_ms > scored_at_ms as i64
    )
}

fn record_outcome(rescore: bool) {
    if let Some(receiver) = global_stats_receiver() {
        let outcome = if rescore { "rescored" } else { "reused" };
        receiver.incr(
            "DontLikeRescoreQueryHydrator.cached_posts",
            &[("outcome", outcome)],
            1,
        );
    }
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for DontLikeRescoreQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.reuses_cached_scores() && query.params.get(RescoreCachedPostsAfterDontLike)
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let rescore = dont_liked_since_cached_scoring(query);
        record_outcome(rescore);
        Ok(ScoredPostsQuery {
            rescore_cached_posts: rescore,
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        if !hydrated.rescore_cached_posts {
            return;
        }
        query.rescore_cached_posts = true;
        query.cached_critic_blob = None;
        for post in &mut query.cached_posts {
            post.weighted_score = None;
        }
    }
}
