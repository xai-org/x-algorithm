use std::sync::Arc;

use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::StratoClient;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;

use crate::models::query::ScoredPostsQuery;
use crate::params::EnableViewerColdStart;

pub struct UnderstoodLanguagesQueryHydrator {
    pub strato_client: Arc<dyn StratoClient + Send + Sync>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for UnderstoodLanguagesQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(EnableViewerColdStart)
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let understood_languages = self
            .strato_client
            .get_understandable_languages(query.user_id)
            .await
            .map_err(|e| e.to_string())?;
        Ok(ScoredPostsQuery {
            understood_languages: Some(understood_languages),
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.understood_languages = hydrated.understood_languages;
    }
}
