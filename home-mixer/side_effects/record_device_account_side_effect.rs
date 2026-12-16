use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use crate::query_hydrators::cross_account_seen_query_hydrator::{
    device_accounts_key, DEVICE_ACCOUNTS_WINDOW_MS, DEVICE_ACCOUNT_REFRESH_MS,
};
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;
use xai_candidate_pipeline::component_library::utils::is_prod;
use xai_candidate_pipeline::side_effect::{SideEffect, SideEffectInput};

pub struct RecordDeviceAccountSideEffect {
    redis_client: Arc<dyn RedisClient>,
}

impl RecordDeviceAccountSideEffect {
    pub fn new(redis_client: Arc<dyn RedisClient>) -> Self {
        Self { redis_client }
    }
}

#[async_trait]
impl SideEffect<ScoredPostsQuery, PostCandidate> for RecordDeviceAccountSideEffect {
    fn enable(&self, query: Arc<ScoredPostsQuery>) -> bool {
        is_prod()
            && query.device_accounts_read
            && device_accounts_key(&query).is_some()
            && !query
                .device_account_seen_ms
                .is_some_and(|seen_ms| query.request_time_ms - seen_ms < DEVICE_ACCOUNT_REFRESH_MS)
    }

    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<ScoredPostsQuery, PostCandidate>>,
    ) -> Result<(), String> {
        let query = &input.query;
        let Some(key) = device_accounts_key(query) else {
            return Ok(());
        };
        self.redis_client
            .zadd_prune_expire(
                key,
                query.request_time_ms,
                query.user_id.to_string().into_bytes(),
                query.request_time_ms - DEVICE_ACCOUNTS_WINDOW_MS,
                (DEVICE_ACCOUNTS_WINDOW_MS / 1000) as u64,
            )
            .await
            .map_err(|err| err.to_string())
    }
}
