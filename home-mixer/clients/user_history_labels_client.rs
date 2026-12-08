use std::time::Duration;

use thrift::protocol::{TCompactInputProtocol, TSerializable};
use tonic::async_trait;
use xai_manhattan::{s2s::S2sConfig, NativeManhattanClient, Tenant};
use xai_x_thrift::content_understanding::{NsfwConsumptionLevel, UserHistoryLabels};

use crate::clients::s2s::{S2S_CHAIN_PATH, S2S_CRT_PATH, S2S_KEY_PATH};

const MH_CLUSTER: &str = "iceberg";
const MH_APP_ID: &str = "home_user_understanding";
const MH_DATASET: &str = "user_history_labels";
const MH_TIMEOUT: Duration = Duration::from_millis(60);

#[async_trait]
pub trait UserHistoryLabelsClient: Send + Sync {
    async fn nsfw_consumption(&self, user_id: u64) -> Result<Option<NsfwConsumptionLevel>, String>;
}

pub struct NoopUserHistoryLabelsClient;

#[async_trait]
impl UserHistoryLabelsClient for NoopUserHistoryLabelsClient {
    async fn nsfw_consumption(
        &self,
        _user_id: u64,
    ) -> Result<Option<NsfwConsumptionLevel>, String> {
        Ok(None)
    }
}

pub struct ManhattanUserHistoryLabelsClient {
    mh: NativeManhattanClient,
}

impl ManhattanUserHistoryLabelsClient {
    pub async fn new(datacenter: &str) -> anyhow::Result<Self> {
        let s2s = S2sConfig {
            client_cert_path: S2S_CRT_PATH.clone(),
            client_key_path: S2S_KEY_PATH.clone(),
            ca_cert_path: S2S_CHAIN_PATH.clone(),
        };
        let mh = NativeManhattanClient::builder_from_tenant_s2s(&tenant(), datacenter, s2s)
            .timeout(MH_TIMEOUT)
            .retries(1)
            .multiplexed()
            .no_batch()
            .build()
            .await
            .map_err(|e| anyhow::anyhow!("user history labels Manhattan build failed: {e}"))?;
        Ok(Self { mh })
    }
}

#[async_trait]
impl UserHistoryLabelsClient for ManhattanUserHistoryLabelsClient {
    async fn nsfw_consumption(&self, user_id: u64) -> Result<Option<NsfwConsumptionLevel>, String> {
        let pkey = vec![((user_id as i64) ^ i64::MIN).to_be_bytes().to_vec()];
        let lkey: Vec<Vec<u8>> = vec![];
        let item = self
            .mh
            .get(tenant(), pkey, lkey)
            .await
            .map_err(|e| format!("user history labels fetch failed: {e}"))?;
        let Some(item) = item else {
            return Ok(None);
        };
        let labels = UserHistoryLabels::read_from_in_protocol(&mut TCompactInputProtocol::new(
            item.value().as_bytes(),
        ))
        .map_err(|e| format!("user history labels decode failed: {e}"))?;
        Ok(labels.nsfw_consumption.map(|label| label.level))
    }
}

fn tenant() -> Tenant {
    Tenant {
        cluster: MH_CLUSTER.to_string(),
        app_id: MH_APP_ID.to_string(),
        dataset: MH_DATASET.to_string(),
    }
}
