use crate::models::query::{ImpressionBloomFilterEntry, ScoredPostsQuery};
use crate::params::{self, EnableCrossAccountSeenFilter};
use crate::query_hydrators::impression_bloom_filter_query_hydrator::thrift_entry_to_proto;
use futures::future::join_all;
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;
use xai_candidate_pipeline::component_library::clients::ImpressionBloomFilterClient;
use xai_candidate_pipeline::query_hydrator::QueryHydrator;
use xai_x_thrift::impression_bloom_filter::SurfaceArea;

pub(crate) const DEVICE_ACCOUNTS_WINDOW_MS: i64 = params::MAX_POST_AGE as i64 * 1000;
pub(crate) const DEVICE_ACCOUNT_REFRESH_MS: i64 = 6 * 60 * 60 * 1000;
const MAX_OTHER_ACCOUNTS: usize = 5;

pub(crate) fn device_accounts_key(query: &ScoredPostsQuery) -> Option<String> {
    (!query.device_id.is_empty()).then(|| format!("hda:1:{}", query.device_id))
}

pub struct CrossAccountSeenQueryHydrator {
    pub redis_client: Arc<dyn RedisClient>,
    pub bloom_filter_client: Arc<dyn ImpressionBloomFilterClient>,
}

#[async_trait]
impl QueryHydrator<ScoredPostsQuery> for CrossAccountSeenQueryHydrator {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.cross_account_bloom_filter_entries.is_empty() && device_accounts_key(query).is_some()
    }

    async fn hydrate(&self, query: &ScoredPostsQuery) -> Result<ScoredPostsQuery, String> {
        let Some(key) = device_accounts_key(query) else {
            return Ok(ScoredPostsQuery::default());
        };
        let rows = self
            .redis_client
            .zrevrangebyscore(
                key,
                query.request_time_ms - DEVICE_ACCOUNTS_WINDOW_MS,
                i64::MAX,
                u32::MAX,
            )
            .await
            .map_err(|err| err.to_string())?;
        let accounts: Vec<(i64, u64)> = rows
            .into_iter()
            .filter_map(|(seen_ms, member)| {
                Some((seen_ms, std::str::from_utf8(&member).ok()?.parse().ok()?))
            })
            .collect();
        let device_account_seen_ms = accounts
            .iter()
            .find(|&&(_, user_id)| user_id == query.user_id)
            .map(|&(seen_ms, _)| seen_ms);

        let other_user_ids: Vec<i64> = if query.params.get(EnableCrossAccountSeenFilter) {
            accounts
                .iter()
                .map(|&(_, user_id)| user_id)
                .filter(|&user_id| user_id != query.user_id)
                .take(MAX_OTHER_ACCOUNTS)
                .map(|user_id| user_id as i64)
                .collect()
        } else {
            Vec::new()
        };

        let filters = join_all(other_user_ids.into_iter().map(|user_id| {
            self.bloom_filter_client
                .get(user_id, SurfaceArea::HOME_TIMELINE)
        }))
        .await;
        let entries: Vec<ImpressionBloomFilterEntry> = filters
            .into_iter()
            .filter_map(|result| result.ok().flatten()?.entries)
            .flatten()
            .map(|entry| thrift_entry_to_proto(&entry))
            .collect();

        Ok(ScoredPostsQuery {
            cross_account_bloom_filter_entries: entries,
            device_account_seen_ms,
            device_accounts_read: true,
            ..Default::default()
        })
    }

    fn update(&self, query: &mut ScoredPostsQuery, hydrated: ScoredPostsQuery) {
        query.cross_account_bloom_filter_entries = hydrated.cross_account_bloom_filter_entries;
        query.device_account_seen_ms = hydrated.device_account_seen_ms;
        query.device_accounts_read = hydrated.device_accounts_read;
    }
}
