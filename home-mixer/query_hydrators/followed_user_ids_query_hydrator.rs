use crate::models::query::ScoredPostsQuery;
use crate::models::user_features::UserFeatures;
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::SocialGraphClientOps;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;

pub struct FollowedUserIdsQueryHydrator {
    pub socialgraph_client: Arc<dyn SocialGraphClientOps>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for FollowedUserIdsQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.user_features.followed_user_ids.is_empty()
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let followed_user_ids = self
            .socialgraph_client
            .get_followed_user_ids(query.user_id)
            .await
            .map_err(|e| e.to_string())?;

        Ok(ScoredPostsQuery {
            user_features: UserFeatures {
                followed_user_ids,
                ..Default::default()
            },
            followed_user_ids_hydrated: true,
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.user_features.followed_user_ids = hydrated.user_features.followed_user_ids;
        query.followed_user_ids_hydrated = hydrated.followed_user_ids_hydrated;
    }
}
