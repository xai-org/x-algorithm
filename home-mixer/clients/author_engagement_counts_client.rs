use std::sync::Arc;
use std::time::Duration;

use tonic::async_trait;
use tracing::warn;
use xai_engagement_counts::cpu_pool::CpuPool;
use xai_engagement_counts::feature_group::FeatureGroupReader;
use xai_engagement_counts::reader::{BytesCache, CachedCountsStore, CountsStore, ReadOptions};
use xai_engagement_counts::store::dragonfly_eds_resource;
use xai_organic_engagement_counts::shipped;
use xai_recsys_proto::EngagementCounts;
use xai_redis_client::{MgetRaw, XdsRedisClient, XdsRedisConfig};

const MGET_NODE_TIMEOUT: Duration = Duration::from_millis(150);
const DECODE_THREADS: usize = 8;

#[async_trait]
pub trait AuthorEngagementCountsClient: Send + Sync {
    async fn read(&self, author_ids: &[i64], now_ms: i64) -> Vec<Result<EngagementCounts, String>>;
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
    async fn mget(&self, keys: &[Vec<u8>]) -> Vec<Result<Option<Vec<u8>>, String>> {
        classify(self.xds.mget_raw_detailed(keys, MGET_NODE_TIMEOUT).await)
    }
}

pub struct ProdAuthorEngagementCountsClient {
    reader: FeatureGroupReader,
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
        let stores: Vec<Box<dyn CountsStore>> = resolved
            .iter()
            .map(|agg| {
                CachedCountsStore::new(agg, "", Arc::clone(&tier))
                    .map(|s| Box::new(s) as Box<dyn CountsStore>)
            })
            .collect::<anyhow::Result<_>>()?;
        let reader = FeatureGroupReader::with_stores(
            group,
            &aggs,
            stores,
            CpuPool::with_threads(DECODE_THREADS),
        )?
        .with_parallel_decode();
        Ok(Self { reader })
    }
}

#[async_trait]
impl AuthorEngagementCountsClient for ProdAuthorEngagementCountsClient {
    async fn read(&self, author_ids: &[i64], now_ms: i64) -> Vec<Result<EngagementCounts, String>> {
        self.reader
            .read_batch_within_with(
                author_ids,
                now_ms,
                self.reader.timeout(),
                ReadOptions { history: false },
            )
            .await
            .into_iter()
            .map(|read| read.counts.map_err(|e| e.to_string()))
            .collect()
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
