use std::time::Duration;

use redis::cluster::ClusterClient;
use redis::cluster_async::ClusterConnection;
use redis::{AsyncCommands, ClientTlsConfig, TlsCertificates};
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;

use crate::clients::s2s::{S2S_CHAIN_PATH, S2S_CRT_PATH, S2S_KEY_PATH};

pub struct ValkeyClusterClient {
    connection: ClusterConnection,
}

impl ValkeyClusterClient {
    pub async fn connect(
        cluster: &str,
        datacenter: &str,
        response_timeout: Duration,
    ) -> anyhow::Result<Self> {
        let url = format!(
            "rediss://valkey-{cluster}.valkey.svc.{datacenter}-prod-storage.cluster.kube.int-x.ai:6379"
        );
        let certificates = TlsCertificates {
            client_tls: Some(ClientTlsConfig {
                client_cert: tokio::fs::read(&*S2S_CRT_PATH).await?,
                client_key: tokio::fs::read(&*S2S_KEY_PATH).await?,
            }),
            root_cert: Some(tokio::fs::read(&*S2S_CHAIN_PATH).await?),
        };
        let client = ClusterClient::builder(vec![url])
            .certs(certificates)
            .connection_timeout(Duration::from_secs(2))
            .response_timeout(response_timeout)
            .retries(1)
            .build()?;
        Ok(Self {
            connection: client.get_async_connection().await?,
        })
    }
}

#[async_trait]
impl RedisClient for ValkeyClusterClient {
    async fn set_ex(&self, key: String, value: Vec<u8>, ttl: u64) -> redis::RedisResult<()> {
        self.connection.clone().set_ex(key, value, ttl).await
    }

    async fn get(&self, key: String) -> redis::RedisResult<Vec<u8>> {
        self.connection.clone().get(key).await
    }

    async fn get_opt(&self, key: String) -> redis::RedisResult<Option<Vec<u8>>> {
        self.connection.clone().get(key).await
    }

    async fn del(&self, key: String) -> redis::RedisResult<()> {
        self.connection.clone().del(key).await
    }

    async fn ttl(&self, key: String) -> redis::RedisResult<i64> {
        self.connection.clone().ttl(key).await
    }

    async fn zadd_prune_expire(
        &self,
        key: String,
        score: i64,
        member: Vec<u8>,
        prune_below_score: i64,
        ttl_seconds: u64,
    ) -> redis::RedisResult<()> {
        redis::pipe()
            .zadd(&key, member, score)
            .ignore()
            .zrembyscore(&key, "-inf", format!("({prune_below_score}"))
            .ignore()
            .expire(&key, ttl_seconds as i64)
            .ignore()
            .query_async(&mut self.connection.clone())
            .await
    }

    async fn zrevrangebyscore(
        &self,
        key: String,
        from: i64,
        to: i64,
        limit: u32,
    ) -> redis::RedisResult<Vec<(i64, Vec<u8>)>> {
        let pairs: Vec<(Vec<u8>, f64)> = self
            .connection
            .clone()
            .zrevrangebyscore_limit_withscores(key, to, from, 0, limit as isize)
            .await?;
        Ok(pairs.into_iter().map(|(m, s)| (s as i64, m)).collect())
    }
}
