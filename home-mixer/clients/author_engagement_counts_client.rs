use std::sync::Arc;
use std::time::Duration;

use tonic::async_trait;
use tracing::warn;
use xai_engagement_counts::config::AggregationConfig;
use xai_engagement_counts::cpu_pool::CpuPool;
use xai_engagement_counts::feature_group::{FeatureGroup, FeatureGroupReader};
use xai_engagement_counts::keys::Key;
use xai_engagement_counts::reader::{BytesCache, CachedCountsStore, CountsStore, ReadOptions};
use xai_engagement_counts::store::dragonfly_eds_resource;
use xai_organic_engagement_counts::shipped;
use xai_recsys_proto::EngagementCounts;
use xai_redis_client::{MgetRaw, XdsRedisClient, XdsRedisConfig};

const MGET_NODE_TIMEOUT: Duration = Duration::from_millis(150);
const DECODE_THREADS: usize = 8;

pub fn immersive_video_author_counts_group() -> FeatureGroup {
    let home = shipped::feature_groups::home_author_organic_engagement_counts();
    let immersive = shipped::feature_groups::immersive_author_organic_engagement_counts();
    let mut windows: Vec<_> = home
        .windows
        .iter()
        .chain(&immersive.windows)
        .copied()
        .collect();
    windows.sort();
    windows.dedup();
    let actions = match (&home.actions, &immersive.actions) {
        (Some(home_actions), Some(immersive_actions)) => {
            let mut actions: Vec<_> = home_actions
                .iter()
                .chain(immersive_actions)
                .copied()
                .collect();
            actions.sort_by_key(|action| action.0 as i32);
            actions.dedup();
            Some(actions)
        }
        _ => None,
    };
    FeatureGroup {
        name: "home_immersive_video_author_organic_engagement_counts".to_string(),
        windows,
        actions,
        ..home
    }
}

#[async_trait]
pub trait AuthorEngagementCountsClient: Send + Sync {
    async fn read(&self, author_ids: &[i64], now_ms: i64) -> Vec<Result<EngagementCounts, String>>;

    async fn read_immersive_video(
        &self,
        author_ids: &[i64],
        now_ms: i64,
    ) -> Vec<Result<EngagementCounts, String>> {
        self.read(author_ids, now_ms).await
    }
}

struct DragonflyCountsCache {
    xds: Arc<XdsRedisClient>,
}

fn classify(raw: MgetRaw) -> Vec<Result<Option<Vec<u8>>, String>> {
    let unanswered = if raw.stats.is_empty() {
        "no endpoints"
    } else {
        "shard failed"
    };
    let mut out: Vec<Result<Option<Vec<u8>>, String>> = raw.values.into_iter().map(Ok).collect();
    for i in raw.failed {
        out[i] = Err(unanswered.into());
    }
    out
}

#[async_trait]
impl BytesCache for DragonflyCountsCache {
    async fn mget(
        &self,
        keys: &[Vec<u8>],
        _shard_timeout: Duration,
    ) -> Vec<Result<Option<Vec<u8>>, String>> {
        classify(self.xds.mget_raw_detailed(keys, MGET_NODE_TIMEOUT).await)
    }
}

fn build_reader(
    group: FeatureGroup,
    aggs: &[AggregationConfig],
    tier: &Arc<dyn BytesCache>,
    cpu: Arc<CpuPool>,
) -> anyhow::Result<FeatureGroupReader> {
    let stores: Vec<Box<dyn CountsStore>> = group
        .resolve(aggs)?
        .iter()
        .map(|agg| {
            CachedCountsStore::new(agg, "", Arc::clone(tier))
                .map(|s| Box::new(s) as Box<dyn CountsStore>)
        })
        .collect::<anyhow::Result<_>>()?;
    Ok(FeatureGroupReader::with_stores(group, aggs, stores, cpu)?.with_parallel_decode())
}

async fn read_with(
    reader: &FeatureGroupReader,
    author_ids: &[i64],
    now_ms: i64,
) -> Vec<Result<EngagementCounts, String>> {
    let keys: Vec<Key> = author_ids.iter().map(|&id| Key::from(id)).collect();
    reader
        .read_batch_within_with(
            &keys,
            now_ms,
            reader.timeout(),
            ReadOptions { history: false },
        )
        .await
        .into_iter()
        .map(|read| read.counts.map_err(|e| e.to_string()))
        .collect()
}

pub struct ProdAuthorEngagementCountsClient {
    reader: FeatureGroupReader,
    immersive_video_reader: FeatureGroupReader,
}

impl ProdAuthorEngagementCountsClient {
    pub async fn new(datacenter: &str) -> anyhow::Result<Self> {
        let group = shipped::feature_groups::home_author_organic_engagement_counts();
        let aggs = shipped::aggregations();
        let resolved = group.resolve(&aggs)?;
        let agg = resolved[0];
        let sink = agg
            .sink
            .dragonfly
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("{}: no sink.dragonfly", agg.name))?;
        anyhow::ensure!(
            sink.datacenters.iter().any(|dc| dc == datacenter),
            "{}: sink.dragonfly.datacenters {:?} lacks {datacenter}",
            agg.name,
            sink.datacenters
        );
        let eds_resource_name = dragonfly_eds_resource(datacenter, sink);
        let xds = XdsRedisClient::new(XdsRedisConfig {
            eds_resource_name: eds_resource_name.clone(),
        })
        .await
        .map_err(|e| anyhow::anyhow!("author counts cache {eds_resource_name}: {e}"))?;
        if !xds.is_ready() {
            warn!("author counts cache {eds_resource_name} has no ready endpoints after warmup");
        }
        let tier: Arc<dyn BytesCache> = Arc::new(DragonflyCountsCache { xds: Arc::new(xds) });
        let cpu = CpuPool::with_threads(DECODE_THREADS);
        let reader = build_reader(group, &aggs, &tier, Arc::clone(&cpu))?;
        let immersive_video_reader =
            build_reader(immersive_video_author_counts_group(), &aggs, &tier, cpu)?;
        Ok(Self {
            reader,
            immersive_video_reader,
        })
    }
}

#[async_trait]
impl AuthorEngagementCountsClient for ProdAuthorEngagementCountsClient {
    async fn read(&self, author_ids: &[i64], now_ms: i64) -> Vec<Result<EngagementCounts, String>> {
        read_with(&self.reader, author_ids, now_ms).await
    }

    async fn read_immersive_video(
        &self,
        author_ids: &[i64],
        now_ms: i64,
    ) -> Vec<Result<EngagementCounts, String>> {
        read_with(&self.immersive_video_reader, author_ids, now_ms).await
    }
}

pub struct MockAuthorEngagementCountsClient;

#[async_trait]
impl AuthorEngagementCountsClient for MockAuthorEngagementCountsClient {
    async fn read(
        &self,
        author_ids: &[i64],
        _now_ms: i64,
    ) -> Vec<Result<EngagementCounts, String>> {
        author_ids
            .iter()
            .map(|_| Ok(EngagementCounts::default()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_covers_home_and_immersive_counters_and_windows() {
        let home = shipped::feature_groups::home_author_organic_engagement_counts();
        let immersive = shipped::feature_groups::immersive_author_organic_engagement_counts();
        let group = immersive_video_author_counts_group();
        let actions = group.actions.clone().unwrap();
        for action in home
            .actions
            .iter()
            .flatten()
            .chain(immersive.actions.iter().flatten())
        {
            assert!(actions.contains(action));
        }
        for window in home.windows.iter().chain(&immersive.windows) {
            assert!(group.windows.contains(window));
        }
        assert!(group.windows.windows(2).all(|w| w[0] < w[1]));
        assert!(group.resolve(&shipped::aggregations()).is_ok());
    }
}
