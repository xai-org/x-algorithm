use std::sync::Arc;

use tonic::async_trait;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;

use crate::clients::user_history_labels_client::UserHistoryLabelsClient;
use crate::filters::non_nsfw_consumer_soft_nsfw_filter::non_nsfw_consumer_soft_nsfw_filter_requested;
use crate::models::query::ScoredPostsQuery;

pub struct UserNsfwConsumptionQueryHydrator {
    pub client: Arc<dyn UserHistoryLabelsClient>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for UserNsfwConsumptionQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        non_nsfw_consumer_soft_nsfw_filter_requested(query)
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        Ok(ScoredPostsQuery {
            viewer_nsfw_consumption: self.client.nsfw_consumption(query.user_id).await?,
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.viewer_nsfw_consumption = hydrated.viewer_nsfw_consumption;
    }
}
