use std::collections::HashMap;
use std::future::Future;
use std::iter;
use std::num::NonZeroUsize;
use std::time::Duration;

use futures::future::join_all;
use tonic::codec::CompressionEncoding;
use tonic::{Request, Response, Status, async_trait};
use tracing::warn;
use xai_safety_label_store::types::SafetyLabelMap;
use xai_safety_label_store::{
    SafetyLabelFailure, SafetyLabelType, proto_to_safety_label, proto_to_safety_label_map,
};
use xai_safety_label_store_proto as sls_pb;
use xai_safety_label_store_proto::safety_label_store_service_client::SafetyLabelStoreServiceClient;
use xai_visibility_common::client_rpc::{
    CallConfig, ChannelError, ClientRpc, VisibilityChannel, build_channel,
};
use xai_visibility_common::safety_label_wire::{
    self, DEFAULT_MAX_BATCH_SIZE, DEFAULT_PRESENCE_MAX_BATCH_SIZE, UniqueChunk, UniqueTweetIds,
};

use crate::presence::{LabelPresenceSpec, LabelSchema, Presence, PresenceBatch, RawPresenceBatch};

const CHANNEL_NAME: &str = "safety-label-store";
const DEFAULT_TIMEOUT_MS: u64 = 200;

const GET_SAFETY_LABELS_RPC: ClientRpc = ClientRpc {
    requests: "vf_client_get_safety_labels_requests",
    latency_ms: "vf_client_get_safety_labels_latency_ms",
    batch_errors: "vf_client_get_safety_labels_batch_errors",
    batch_latency_ms: Some("vf_client_get_safety_labels_batch_latency_ms"),
    failed_tweets: Some("vf_client_get_safety_labels_failed_tweets"),
};

const GET_SAFETY_LABEL_PRESENCE_RPC: ClientRpc = ClientRpc {
    requests: "vf_client_get_safety_label_presence_requests",
    latency_ms: "vf_client_get_safety_label_presence_latency_ms",
    batch_errors: "vf_client_get_safety_label_presence_batch_errors",
    batch_latency_ms: Some("vf_client_get_safety_label_presence_batch_latency_ms"),
    failed_tweets: Some("vf_client_get_safety_label_presence_failed_tweets"),
};

#[derive(Clone, Debug, Default)]
pub struct SafetyLabelsBatch {
    pub labels: HashMap<u64, SafetyLabelMap>,
    pub failures: HashMap<u64, SafetyLabelFailure>,
}

#[async_trait]
pub trait TweetSafetyLabelClient: Send + Sync {
    async fn get_safety_labels(&self, tweet_ids: Vec<u64>) -> Result<SafetyLabelsBatch, Status>;

    async fn get_safety_label_presence(
        &self,
        tweet_ids: &[u64],
        spec: LabelPresenceSpec,
    ) -> Result<RawPresenceBatch, Status> {
        if tweet_ids.is_empty() {
            return Ok(RawPresenceBatch::empty(tweet_ids.len()));
        }
        let batch = self.get_safety_labels(tweet_ids.to_vec()).await?;
        let mut masks = Vec::with_capacity(tweet_ids.len());
        let mut failures = Vec::new();
        for (idx, id) in tweet_ids.iter().enumerate() {
            if let Some(&failure) = batch.failures.get(id) {
                masks.push(0);
                failures.push((idx, failure));
                continue;
            }
            let Some(map) = batch.labels.get(id) else {
                masks.push(0);
                failures.push((idx, SafetyLabelFailure::LookupFailed));
                continue;
            };
            let mut mask = 0u64;
            let mut bit = 1u64;
            for &wire_id in spec.wire_types() {
                if map.contains_key(&SafetyLabelType::from(wire_id)) {
                    mask |= bit;
                }
                bit = bit.wrapping_shl(1);
            }
            masks.push(mask);
        }
        Ok(RawPresenceBatch::new(
            spec.wire_types().len(),
            masks,
            failures,
        ))
    }
}

fn ensure_batch_aligned(raw: &RawPresenceBatch, tweet_ids: &[u64]) -> Result<(), Status> {
    if raw.len() != tweet_ids.len() {
        return Err(Status::internal(format!(
            "get_safety_label_presence returned {} positions for {} tweet_ids",
            raw.len(),
            tweet_ids.len(),
        )));
    }
    Ok(())
}

pub trait TweetSafetyLabelClientExt: TweetSafetyLabelClient {
        fn get_label_presence<'a, S: LabelSchema>(
        &'a self,
        tweet_ids: &'a [u64],
    ) -> impl Future<Output = Result<PresenceBatch<Presence<S>>, Status>> + Send + 'a {
        async move {
            let raw = self
                .get_safety_label_presence(tweet_ids, LabelPresenceSpec::for_schema::<S>())
                .await?;
            ensure_batch_aligned(&raw, tweet_ids)?;
            Ok(PresenceBatch::from_raw(raw))
        }
    }

        fn has_safety_label<'a>(
        &'a self,
        tweet_ids: &'a [u64],
        label: SafetyLabelType,
    ) -> impl Future<Output = Result<PresenceBatch<bool>, Status>> + Send + 'a {
        async move {
            let raw = self
                .get_safety_label_presence(tweet_ids, LabelPresenceSpec::for_label(label))
                .await?;
            ensure_batch_aligned(&raw, tweet_ids)?;
            Ok(PresenceBatch::from_raw(raw))
        }
    }
}

impl<T: TweetSafetyLabelClient + ?Sized> TweetSafetyLabelClientExt for T {}

pub struct ProdTweetSafetyLabelClient {
    client: SafetyLabelStoreServiceClient<VisibilityChannel>,
    max_batch_size: NonZeroUsize,
    presence_max_batch_size: NonZeroUsize,
    config: CallConfig,
}

fn make_store_client(
    channel: VisibilityChannel,
) -> SafetyLabelStoreServiceClient<VisibilityChannel> {
    SafetyLabelStoreServiceClient::new(channel).accept_compressed(CompressionEncoding::Zstd)
}

struct ChunkedCall<'a, 'b> {
    rpc: &'static ClientRpc,
    name: &'static str,
    unique: &'a UniqueTweetIds<'b>,
    max_batch_size: NonZeroUsize,
}

struct ChunkBatch<'a, 'b, R> {
    unique: &'a UniqueTweetIds<'b>,
    max_batch_size: NonZeroUsize,
    results: Vec<Option<R>>,
}

impl<'a, 'b, R> ChunkBatch<'a, 'b, R> {
    fn pairs(self) -> impl Iterator<Item = (UniqueChunk<'a>, Option<R>)> {
        self.unique.chunks(self.max_batch_size).zip(self.results)
    }
}

enum ChunkResponses<'a, 'b, R> {
    Single(UniqueChunk<'a>, Option<R>),
    Many(ChunkBatch<'a, 'b, R>),
}

type NormalizedPresenceChunk = (Vec<u64>, Vec<usize>);
type PresenceChunkResult<'a> = (UniqueChunk<'a>, Option<NormalizedPresenceChunk>);

fn record_labels_chunk(
    chunk: UniqueChunk<'_>,
    response: Option<sls_pb::GetSafetyLabelsResponse>,
    labels: &mut HashMap<u64, SafetyLabelMap>,
    failures: &mut HashMap<u64, SafetyLabelFailure>,
) {
    match response {
        Some(response) => {
            for (id, maybe_proto) in
                chunk.normalize_response(response.results, &response.failed_ids)
            {
                match maybe_proto {
                    Some(proto) => {
                        labels.insert(id, proto_to_safety_label_map(proto));
                    }
                    None => {
                        failures.insert(id, SafetyLabelFailure::LookupFailed);
                    }
                }
            }
        }
        None => {
            failures.extend(
                chunk
                    .as_slice()
                    .iter()
                    .map(|&id| (id, SafetyLabelFailure::BatchFailed)),
            );
        }
    }
}

fn fold_deduped_presence<'a>(
    tweet_ids: &[u64],
    label_count: usize,
    responses: impl IntoIterator<Item = PresenceChunkResult<'a>>,
) -> (RawPresenceBatch, usize) {
    let mut non_zero_masks = HashMap::new();
    let mut failed_by_id = HashMap::new();
    for (chunk, response) in responses {
        match response {
            Some((masks, failed_positions)) => {
                for (&id, mask) in chunk.as_slice().iter().zip(masks) {
                    if mask != 0 {
                        non_zero_masks.insert(id, mask);
                    }
                }
                for pos in failed_positions {
                    if let Some(&id) = chunk.as_slice().get(pos) {
                        failed_by_id.insert(id, SafetyLabelFailure::LookupFailed);
                    }
                }
            }
            None => {
                failed_by_id.extend(
                    chunk
                        .as_slice()
                        .iter()
                        .map(|&id| (id, SafetyLabelFailure::BatchFailed)),
                );
            }
        }
    }
    let masks = if non_zero_masks.is_empty() {
        vec![0; tweet_ids.len()]
    } else {
        tweet_ids
            .iter()
            .map(|id| non_zero_masks.get(id).copied().unwrap_or(0))
            .collect()
    };
    let failures = if failed_by_id.is_empty() {
        Vec::new()
    } else {
        tweet_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, id)| failed_by_id.get(id).map(|&failure| (idx, failure)))
            .collect()
    };
    let failed_unique = failed_by_id.len();
    (
        RawPresenceBatch::new(label_count, masks, failures),
        failed_unique,
    )
}

fn fold_positional_presence<'a>(
    total_len: usize,
    label_count: usize,
    responses: impl IntoIterator<Item = PresenceChunkResult<'a>>,
) -> (RawPresenceBatch, usize) {
    let mut masks = Vec::with_capacity(total_len);
    let mut failures = Vec::new();
    for (chunk, response) in responses {
        let base = masks.len();
        match response {
            Some((chunk_masks, failed_positions)) => {
                masks.extend(chunk_masks);
                failures.extend(
                    failed_positions
                        .into_iter()
                        .map(|pos| (base + pos, SafetyLabelFailure::LookupFailed)),
                );
            }
            None => {
                masks.resize(base + chunk.len(), 0);
                failures.extend(
                    (base..base + chunk.len()).map(|idx| (idx, SafetyLabelFailure::BatchFailed)),
                );
            }
        }
    }
    let failed_unique = failures.len();
    (
        RawPresenceBatch::new(label_count, masks, failures),
        failed_unique,
    )
}

fn channel_error_to_status(err: ChannelError) -> Status {
    match err {
        ChannelError::Config(err) => Status::internal(format!("{err:#}")),
        ChannelError::Connect(err) => Status::unavailable(format!("failed to connect: {err:#}")),
    }
}

impl ProdTweetSafetyLabelClient {
    pub async fn new(dc: &str) -> Result<Self, Status> {
        let params = safety_label_wire::channel_params(CHANNEL_NAME, dc);
        let channel = build_channel(&params)
            .await
            .map_err(channel_error_to_status)?;
        Ok(Self {
            client: make_store_client(channel),
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            presence_max_batch_size: DEFAULT_PRESENCE_MAX_BATCH_SIZE,
            config: CallConfig::new(Duration::from_millis(DEFAULT_TIMEOUT_MS)),
        })
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.config.set_timeout_ms(timeout_ms);
        self
    }

    pub fn with_max_batch_size(mut self, size: usize) -> Self {
        self.max_batch_size = NonZeroUsize::new(size).unwrap_or(DEFAULT_MAX_BATCH_SIZE);
        self
    }

    pub fn with_presence_max_batch_size(mut self, size: usize) -> Self {
        self.presence_max_batch_size =
            NonZeroUsize::new(size).unwrap_or(DEFAULT_PRESENCE_MAX_BATCH_SIZE);
        self
    }

    #[cfg(test)]
    pub(crate) fn from_channel_for_test(channel: tonic::transport::Channel) -> Self {
        Self {
            client: make_store_client(VisibilityChannel::Direct(channel)),
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            presence_max_batch_size: DEFAULT_PRESENCE_MAX_BATCH_SIZE,
            config: CallConfig::new(Duration::from_millis(DEFAULT_TIMEOUT_MS)),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_stats(
        mut self,
        stats: std::sync::Arc<dyn xai_stats_receiver::StatsReceiverExt>,
    ) -> Self {
        self.config.set_stats(stats);
        self
    }

    async fn run_chunks<'a, 'b, Req, Resp, T, CallFut>(
        &self,
        spec: ChunkedCall<'a, 'b>,
        build_req: impl Fn(UniqueChunk<'a>) -> Req,
        send_req: impl Fn(
            SafetyLabelStoreServiceClient<VisibilityChannel>,
            UniqueChunk<'a>,
            Request<Req>,
        ) -> CallFut,
        fold: impl FnOnce(ChunkResponses<'a, 'b, Resp>) -> (T, usize),
    ) -> T
    where
        CallFut: Future<Output = Result<Response<Resp>, Status>>,
    {
        let rpc_call = self.config.start(spec.rpc);
        let send_one = |i: usize, chunk: UniqueChunk<'a>| {
            let client = self.client.clone();
            let request = Request::new(build_req(chunk));
            let rpc_call = &rpc_call;
            let send_req = &send_req;
            let name = spec.name;
            async move {
                let response = rpc_call
                    .send(request, |req| send_req(client, chunk, req))
                    .await;
                if let Err(status) = &response {
                    warn!(batch = i, %status, "{name} batch failed");
                }
                response.ok()
            }
        };

        let mut chunks = spec.unique.chunks(spec.max_batch_size);
        let responses = if chunks.len() == 1
            && let Some(chunk) = chunks.next()
        {
            ChunkResponses::Single(chunk, send_one(0, chunk).await)
        } else {
            let results = join_all(chunks.enumerate().map(|(i, chunk)| send_one(i, chunk))).await;
            ChunkResponses::Many(ChunkBatch {
                unique: spec.unique,
                max_batch_size: spec.max_batch_size,
                results,
            })
        };
        let (output, failed_unique) = fold(responses);
        rpc_call.answered(failed_unique);
        output
    }
}

#[async_trait]
impl TweetSafetyLabelClient for ProdTweetSafetyLabelClient {
    async fn get_safety_labels(&self, tweet_ids: Vec<u64>) -> Result<SafetyLabelsBatch, Status> {
        let unique = UniqueTweetIds::from_vec(tweet_ids);
        if unique.is_empty() {
            return Ok(SafetyLabelsBatch::default());
        }
        let batch = self
            .run_chunks(
                ChunkedCall {
                    rpc: &GET_SAFETY_LABELS_RPC,
                    name: "get_safety_labels",
                    unique: &unique,
                    max_batch_size: self.max_batch_size,
                },
                |chunk| sls_pb::GetSafetyLabelsRequest {
                    tweet_ids: chunk.to_vec(),
                },
                |mut client, _, req| async move { client.get_safety_labels(req).await },
                |responses| {
                    let mut labels = match &responses {
                        ChunkResponses::Single(_, None) => HashMap::new(),
                        ChunkResponses::Single(_, Some(_)) | ChunkResponses::Many(_) => {
                            HashMap::with_capacity(unique.len())
                        }
                    };
                    let mut failures = HashMap::new();
                    match responses {
                        ChunkResponses::Single(chunk, response) => {
                            record_labels_chunk(chunk, response, &mut labels, &mut failures);
                        }
                        ChunkResponses::Many(batch) => {
                            for (chunk, response) in batch.pairs() {
                                record_labels_chunk(chunk, response, &mut labels, &mut failures);
                            }
                        }
                    }
                    let failed_unique = failures.len();
                    (SafetyLabelsBatch { labels, failures }, failed_unique)
                },
            )
            .await;
        Ok(batch)
    }

    async fn get_safety_label_presence(
        &self,
        tweet_ids: &[u64],
        spec: LabelPresenceSpec,
    ) -> Result<RawPresenceBatch, Status> {
        if tweet_ids.is_empty() {
            return Ok(RawPresenceBatch::empty(0));
        }
        let wire_label_types = spec.wire_types();
        let unique = UniqueTweetIds::from_slice(tweet_ids);
        let is_distinct = unique.len() == tweet_ids.len();
        let batch = self
            .run_chunks(
                ChunkedCall {
                    rpc: &GET_SAFETY_LABEL_PRESENCE_RPC,
                    name: "get_safety_label_presence",
                    unique: &unique,
                    max_batch_size: self.presence_max_batch_size,
                },
                |chunk| sls_pb::GetSafetyLabelPresenceRequest {
                    tweet_ids: chunk.to_vec(),
                    label_types: wire_label_types.to_vec(),
                },
                |mut client, chunk, req| async move {
                    let inner = client.get_safety_label_presence(req).await?.into_inner();
                    chunk
                        .normalize_presence_response(inner.presence_masks, inner.failed_ids)
                        .map(Response::new)
                        .map_err(|err| Status::internal(err.to_string()))
                },
                |responses| match (is_distinct, responses) {
                    (true, ChunkResponses::Single(_, response)) => {
                        let batch = match response {
                            Some((masks, failed_positions)) => {
                                let failures = failed_positions
                                    .into_iter()
                                    .map(|idx| (idx, SafetyLabelFailure::LookupFailed))
                                    .collect();
                                RawPresenceBatch::new(wire_label_types.len(), masks, failures)
                            }
                            None => RawPresenceBatch::all_failed(
                                tweet_ids.len(),
                                SafetyLabelFailure::BatchFailed,
                            ),
                        };
                        let failed_unique = batch.failed_count();
                        (batch, failed_unique)
                    }
                    (true, ChunkResponses::Many(batch)) => fold_positional_presence(
                        tweet_ids.len(),
                        wire_label_types.len(),
                        batch.pairs(),
                    ),
                    (false, ChunkResponses::Single(chunk, response)) => fold_deduped_presence(
                        tweet_ids,
                        wire_label_types.len(),
                        iter::once((chunk, response)),
                    ),
                    (false, ChunkResponses::Many(batch)) => {
                        fold_deduped_presence(tweet_ids, wire_label_types.len(), batch.pairs())
                    }
                },
            )
            .await;
        Ok(batch)
    }
}

pub struct MockTweetSafetyLabelClient;

#[async_trait]
impl TweetSafetyLabelClient for MockTweetSafetyLabelClient {
    async fn get_safety_labels(&self, tweet_ids: Vec<u64>) -> Result<SafetyLabelsBatch, Status> {
        Ok(SafetyLabelsBatch {
            labels: tweet_ids
                .into_iter()
                .map(|id| (id, SafetyLabelMap::default()))
                .collect(),
            failures: HashMap::new(),
        })
    }

    async fn get_safety_label_presence(
        &self,
        tweet_ids: &[u64],
        _spec: LabelPresenceSpec,
    ) -> Result<RawPresenceBatch, Status> {
        Ok(RawPresenceBatch::empty(tweet_ids.len()))
    }
}

#[derive(Debug, Default)]
pub struct InMemoryTweetSafetyLabelClient {
    labels: HashMap<u64, Vec<SafetyLabelType>>,
    failures: HashMap<u64, SafetyLabelFailure>,
    rpc_error: Option<Status>,
    label_requests: std::sync::Mutex<Vec<Vec<u64>>>,
    presence_requests: std::sync::Mutex<Vec<(Vec<u64>, LabelPresenceSpec)>>,
}

impl InMemoryTweetSafetyLabelClient {
        pub fn new() -> Self {
        Self::default()
    }

        pub fn failing_unavailable(message: impl Into<String>) -> Self {
        Self {
            rpc_error: Some(Status::unavailable(message)),
            ..Self::default()
        }
    }

        #[must_use]
    pub fn with_tweet_labels(
        mut self,
        tweet_id: u64,
        labels: impl IntoIterator<Item = SafetyLabelType>,
    ) -> Self {
        self.labels.entry(tweet_id).or_default().extend(labels);
        self
    }

        #[must_use]
    pub fn with_failure(mut self, tweet_id: u64, failure: SafetyLabelFailure) -> Self {
        self.failures.insert(tweet_id, failure);
        self
    }

        pub fn label_requests(&self) -> Vec<Vec<u64>> {
        self.label_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

        pub fn presence_tweet_ids(&self) -> Vec<Vec<u64>> {
        self.presence_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(ids, _)| ids.clone())
            .collect()
    }

        pub fn presence_specs(&self) -> Vec<LabelPresenceSpec> {
        self.presence_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(_, spec)| *spec)
            .collect()
    }
}

#[async_trait]
impl TweetSafetyLabelClient for InMemoryTweetSafetyLabelClient {
    async fn get_safety_labels(&self, tweet_ids: Vec<u64>) -> Result<SafetyLabelsBatch, Status> {
        self.label_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(tweet_ids.clone());
        if let Some(status) = &self.rpc_error {
            return Err(status.clone());
        }
        let mut labels = HashMap::with_capacity(tweet_ids.len());
        let mut failures = HashMap::new();
        for id in tweet_ids {
            if let Some(&failure) = self.failures.get(&id) {
                failures.insert(id, failure);
                continue;
            }
            let map = self
                .labels
                .get(&id)
                .map(|entries| {
                    entries
                        .iter()
                        .map(|&label| {
                            (label, proto_to_safety_label(sls_pb::SafetyLabel::default()))
                        })
                        .collect()
                })
                .unwrap_or_default();
            labels.insert(id, map);
        }
        Ok(SafetyLabelsBatch { labels, failures })
    }

    async fn get_safety_label_presence(
        &self,
        tweet_ids: &[u64],
        spec: LabelPresenceSpec,
    ) -> Result<RawPresenceBatch, Status> {
        if tweet_ids.is_empty() {
            return Ok(RawPresenceBatch::empty(0));
        }
        self.presence_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((tweet_ids.to_vec(), spec));
        if let Some(status) = &self.rpc_error {
            return Err(status.clone());
        }
        let mut masks = Vec::with_capacity(tweet_ids.len());
        let mut failures = Vec::new();
        for (idx, id) in tweet_ids.iter().enumerate() {
            if let Some(&failure) = self.failures.get(id) {
                masks.push(0);
                failures.push((idx, failure));
                continue;
            }
            let Some(live) = self.labels.get(id) else {
                masks.push(0);
                continue;
            };
            let mut mask = 0u64;
            let mut bit = 1u64;
            for &wire_id in spec.wire_types() {
                if live.iter().any(|label| label.0 == wire_id) {
                    mask |= bit;
                }
                bit = bit.wrapping_shl(1);
            }
            masks.push(mask);
        }
        Ok(RawPresenceBatch::new(
            spec.wire_types().len(),
            masks,
            failures,
        ))
    }
}

#[cfg(test)]
pub(crate) mod test_server {
    use tonic::codec::CompressionEncoding;
    use tonic::transport::{Channel, Endpoint, Server};
    use xai_safety_label_store_proto::safety_label_store_service_server::{
        SafetyLabelStoreService, SafetyLabelStoreServiceServer,
    };

    pub(crate) async fn loopback<S>(service: S) -> (Channel, tokio::task::JoinHandle<()>)
    where
        S: SafetyLabelStoreService,
    {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            Server::builder()
                .add_service(
                    SafetyLabelStoreServiceServer::new(service)
                        .send_compressed(CompressionEncoding::Zstd),
                )
                .serve_with_incoming(futures::stream::unfold(listener, |listener| async {
                    Some((listener.accept().await.map(|(socket, _)| socket), listener))
                }))
                .await
                .unwrap();
        });
        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect()
            .await
            .unwrap();
        (channel, handle)
    }
}

#[cfg(test)]
mod tests {
    use super::test_server::loopback;
    use super::*;
    use std::collections::HashSet;
    use std::sync::Arc;
    use tokio::sync::{Mutex, Notify};
    use tonic::Code;
    use tonic::transport::Channel;
    use xai_safety_label_store::SafetyLabelType;
    use xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreService;
    use xai_stats_receiver::StatsReceiverExt;
    use xai_visibility_common::testing::Recording;

    use crate::{LabelSet, label_schema, label_set};

    label_schema!(TestSchema: SPAM, NSFW_HIGH_PRECISION, SOFT_NSFW);

    #[derive(Clone, Default)]
    struct TestSafetyLabelStoreService {
        requests: Arc<Mutex<Vec<Vec<u64>>>>,
        responses: Arc<Mutex<Vec<Result<sls_pb::GetSafetyLabelsResponse, Status>>>>,
        hang: bool,
    }

    #[tonic::async_trait]
    impl SafetyLabelStoreService for TestSafetyLabelStoreService {
        async fn get_safety_labels(
            &self,
            request: Request<sls_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
            if self.hang {
                std::future::pending::<()>().await;
            }
            let tweet_ids = request.into_inner().tweet_ids;
            self.requests.lock().await.push(tweet_ids.clone());

            let mut responses = self.responses.lock().await;
            if !responses.is_empty() {
                return responses.remove(0).map(Response::new);
            }

            let results = tweet_ids
                .into_iter()
                .map(|id| (id, sls_pb::SafetyLabelMap::default()))
                .collect();
            Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
                results,
                failed_ids: Vec::new(),
            }))
        }

        async fn get_safety_label_presence(
            &self,
            request: Request<sls_pb::GetSafetyLabelPresenceRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
            if self.hang {
                std::future::pending::<()>().await;
            }
            let req = request.into_inner();
            Ok(Response::new(sls_pb::GetSafetyLabelPresenceResponse {
                presence_masks: vec![0; req.tweet_ids.len()],
                failed_ids: Vec::new(),
            }))
        }
    }

    #[test]
    fn channel_error_maps_to_expected_grpc_status() {
        let config_status = channel_error_to_status(ChannelError::Config(anyhow::anyhow!("bad")));
        assert_eq!(config_status.code(), Code::Internal);
        assert!(config_status.message().contains("bad"));

        let connect_status =
            channel_error_to_status(ChannelError::Connect(anyhow::anyhow!("dial failed")));
        assert_eq!(connect_status.code(), Code::Unavailable);
        assert!(connect_status.message().contains("dial failed"));
    }

    #[tokio::test]
    async fn get_safety_labels_empty_batch_sends_no_rpc_and_emits_no_metrics() {
        let service = TestSafetyLabelStoreService::default();
        let requests = Arc::clone(&service.requests);
        let (channel, handle) = loopback(service).await;
        let sr = Arc::new(Recording::default());
        let client = ProdTweetSafetyLabelClient::from_channel_for_test(channel)
            .with_stats(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>);

        let result = client.get_safety_labels(vec![]).await.unwrap();
        handle.abort();

        assert!(result.labels.is_empty());
        assert!(result.failures.is_empty());
        assert!(requests.lock().await.is_empty());
        assert!(sr.snapshot().is_empty());
    }

    #[tokio::test]
    async fn get_safety_labels_batch_sizing_and_zero_fallback() {
        let service = TestSafetyLabelStoreService::default();
        let requests = Arc::clone(&service.requests);
        let (channel, handle) = loopback(service).await;

        let client = ProdTweetSafetyLabelClient::from_channel_for_test(channel.clone())
            .with_max_batch_size(3);
        let tweet_ids: Vec<u64> = (1..=10).collect();
        let result = client.get_safety_labels(tweet_ids.clone()).await.unwrap();
        let request_sets: HashSet<Vec<u64>> = requests.lock().await.drain(..).collect();
        let expected_sets: HashSet<Vec<u64>> =
            [vec![1, 2, 3], vec![4, 5, 6], vec![7, 8, 9], vec![10]]
                .into_iter()
                .collect();
        assert_eq!(request_sets, expected_sets);
        assert_eq!(result.labels.len(), tweet_ids.len());
        assert!(result.failures.is_empty());

        let fallback_client =
            ProdTweetSafetyLabelClient::from_channel_for_test(channel).with_max_batch_size(0);
        let large_ids: Vec<u64> = (1..=(DEFAULT_MAX_BATCH_SIZE.get() as u64 + 1)).collect();
        let result = fallback_client
            .get_safety_labels(large_ids.clone())
            .await
            .unwrap();
        let request_sets: HashSet<Vec<u64>> = requests.lock().await.drain(..).collect();
        let expected_sets: HashSet<Vec<u64>> = [
            (1..=DEFAULT_MAX_BATCH_SIZE.get() as u64).collect(),
            vec![DEFAULT_MAX_BATCH_SIZE.get() as u64 + 1],
        ]
        .into_iter()
        .collect();
        assert_eq!(request_sets, expected_sets);
        assert_eq!(result.labels.len(), large_ids.len());
        assert!(result.failures.is_empty());

        handle.abort();
    }

    #[tokio::test]
    async fn get_safety_labels_marks_batch_failed_on_transport_error_timeout_and_no_endpoint() {
        let service = TestSafetyLabelStoreService {
            responses: Arc::new(Mutex::new(vec![Err(Status::unavailable("sls down"))])),
            ..Default::default()
        };
        let (channel, handle) = loopback(service).await;
        let result = ProdTweetSafetyLabelClient::from_channel_for_test(channel)
            .get_safety_labels(vec![1, 2])
            .await
            .unwrap();
        handle.abort();
        assert!(result.labels.is_empty());
        assert_eq!(
            result.failures,
            HashMap::from([
                (1, SafetyLabelFailure::BatchFailed),
                (2, SafetyLabelFailure::BatchFailed),
            ])
        );

        let (channel, _endpoints) = Channel::balance_channel::<u8>(1);
        let client = ProdTweetSafetyLabelClient::from_channel_for_test(channel).with_timeout_ms(50);
        let result =
            tokio::time::timeout(Duration::from_secs(5), client.get_safety_labels(vec![1, 2]))
                .await
                .expect("the client deadline bounds a batch")
                .unwrap();
        assert!(result.labels.is_empty());
        assert_eq!(
            result.failures,
            HashMap::from([
                (1, SafetyLabelFailure::BatchFailed),
                (2, SafetyLabelFailure::BatchFailed),
            ])
        );

        let (channel, handle) = loopback(TestSafetyLabelStoreService {
            hang: true,
            ..Default::default()
        })
        .await;
        let sr = Arc::new(Recording::default());
        let client = ProdTweetSafetyLabelClient::from_channel_for_test(channel)
            .with_timeout_ms(50)
            .with_stats(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>);
        let result = client.get_safety_labels(vec![1, 2]).await.unwrap();
        handle.abort();
        assert!(result.labels.is_empty());
        assert_eq!(
            result.failures,
            HashMap::from([
                (1, SafetyLabelFailure::BatchFailed),
                (2, SafetyLabelFailure::BatchFailed),
            ])
        );
        let errors = sr.take("vf_client_get_safety_labels_batch_errors");
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].label("code"), Some("deadline_exceeded"));
    }

    #[tokio::test]
    async fn duplicate_ids_are_deduplicated_before_chunking_and_failed_ids_override_results() {
        let service = TestSafetyLabelStoreService {
            responses: Arc::new(Mutex::new(vec![Ok(sls_pb::GetSafetyLabelsResponse {
                results: HashMap::from([
                    (1, sls_pb::SafetyLabelMap::default()),
                    (2, sls_pb::SafetyLabelMap::default()),
                ]),
                failed_ids: vec![2],
            })])),
            ..Default::default()
        };
        let requests = Arc::clone(&service.requests);
        let (channel, handle) = loopback(service).await;
        let client =
            ProdTweetSafetyLabelClient::from_channel_for_test(channel).with_max_batch_size(2);

        let result = client.get_safety_labels(vec![1, 1, 2, 1]).await.unwrap();
        handle.abort();

        assert_eq!(*requests.lock().await, vec![vec![1, 2]]);
        assert_eq!(result.labels.keys().copied().collect::<Vec<_>>(), vec![1]);
        assert_eq!(
            result.failures,
            HashMap::from([(2, SafetyLabelFailure::LookupFailed)])
        );
    }

    #[tokio::test]
    async fn get_safety_labels_merges_batches_and_drops_unsolicited_ids() {
        struct OddOkEvenFailed;
        #[tonic::async_trait]
        impl SafetyLabelStoreService for OddOkEvenFailed {
            async fn get_safety_labels(
                &self,
                req: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                let mut results = HashMap::new();
                let mut failed_ids = Vec::new();
                for id in req.into_inner().tweet_ids {
                    if id % 2 == 1 {
                        results.insert(id, sls_pb::SafetyLabelMap::default());
                    } else {
                        failed_ids.push(id);
                    }
                }
                Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
                    results,
                    failed_ids,
                }))
            }
        }

        let (channel, handle) = loopback(OddOkEvenFailed).await;
        let client =
            ProdTweetSafetyLabelClient::from_channel_for_test(channel).with_max_batch_size(2);

        let result = client.get_safety_labels(vec![1, 2, 3, 4]).await.unwrap();
        handle.abort();

        assert_eq!(result.labels.len(), 2);
        assert!(result.labels.contains_key(&1));
        assert!(result.labels.contains_key(&3));
        assert_eq!(
            result.failures,
            HashMap::from([
                (2, SafetyLabelFailure::LookupFailed),
                (4, SafetyLabelFailure::LookupFailed),
            ])
        );

        struct PartialAndUnsolicitedLabels;
        #[tonic::async_trait]
        impl SafetyLabelStoreService for PartialAndUnsolicitedLabels {
            async fn get_safety_labels(
                &self,
                _: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
                    results: HashMap::from([
                        (1, sls_pb::SafetyLabelMap::default()),
                        (998, sls_pb::SafetyLabelMap::default()),
                    ]),
                    failed_ids: vec![999],
                }))
            }
        }
        let (channel, handle) = loopback(PartialAndUnsolicitedLabels).await;
        let sr = Arc::new(Recording::default());
        let client = ProdTweetSafetyLabelClient::from_channel_for_test(channel)
            .with_timeout_ms(5_000)
            .with_stats(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>);
        let batch = client.get_safety_labels(vec![1, 2, 3]).await.unwrap();
        handle.abort();

        assert_eq!(batch.labels.keys().copied().collect::<Vec<_>>(), vec![1]);
        assert_eq!(
            batch.failures,
            HashMap::from([
                (2, SafetyLabelFailure::LookupFailed),
                (3, SafetyLabelFailure::LookupFailed),
            ])
        );
        let failed: f64 = sr
            .take("vf_client_get_safety_labels_failed_tweets")
            .iter()
            .map(|sample| sample.value)
            .sum();
        assert_eq!(failed, 2.0);
        assert_eq!(
            sr.take_rendered("vf_client_get_safety_labels_requests"),
            ["vf_client_get_safety_labels_requests{outcome=degraded} 1"]
        );

        struct CrossBatchLeak;
        #[tonic::async_trait]
        impl SafetyLabelStoreService for CrossBatchLeak {
            async fn get_safety_labels(
                &self,
                req: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                if req.into_inner().tweet_ids == [3] {
                    Err(Status::unavailable("batch 2 failed"))
                } else {
                    Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
                        results: HashMap::from([
                            (1, sls_pb::SafetyLabelMap::default()),
                            (2, sls_pb::SafetyLabelMap::default()),
                            (3, sls_pb::SafetyLabelMap::default()),
                        ]),
                        failed_ids: vec![],
                    }))
                }
            }
        }
        let (channel, handle) = loopback(CrossBatchLeak).await;
        let client =
            ProdTweetSafetyLabelClient::from_channel_for_test(channel).with_max_batch_size(2);
        let batch = client.get_safety_labels(vec![1, 2, 3]).await.unwrap();
        handle.abort();
        let mut label_ids: Vec<u64> = batch.labels.keys().copied().collect();
        label_ids.sort_unstable();
        assert_eq!(label_ids, vec![1, 2]);
        assert_eq!(
            batch.failures,
            HashMap::from([(3, SafetyLabelFailure::BatchFailed)])
        );
    }

    #[tokio::test]
    async fn midflight_cancellation_records_cancelled_and_no_latency() {
        struct BarrierHangService {
            arrived: Arc<Notify>,
        }

        #[tonic::async_trait]
        impl SafetyLabelStoreService for BarrierHangService {
            async fn get_safety_labels(
                &self,
                _: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                self.arrived.notify_one();
                std::future::pending().await
            }
        }

        let arrived = Arc::new(Notify::new());
        let (channel, server) = loopback(BarrierHangService {
            arrived: Arc::clone(&arrived),
        })
        .await;
        let sr = Arc::new(Recording::default());
        let client = ProdTweetSafetyLabelClient::from_channel_for_test(channel)
            .with_timeout_ms(10_000)
            .with_stats(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>);

        let task = tokio::spawn(async move {
            client.get_safety_labels(vec![1]).await.unwrap();
        });
        arrived.notified().await;
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        server.abort();

        let recorded: Vec<String> = sr.snapshot().iter().map(ToString::to_string).collect();
        assert_eq!(
            recorded,
            ["vf_client_get_safety_labels_requests{outcome=cancelled} 1"]
        );
    }

    #[tokio::test]
    async fn extreme_timeout_ms_caps_without_panicking() {
        let (channel, handle) = loopback(TestSafetyLabelStoreService::default()).await;
        for timeout_ms in [0, 360_000_000_000_000_u64, u64::MAX] {
            let client = ProdTweetSafetyLabelClient::from_channel_for_test(channel.clone())
                .with_timeout_ms(timeout_ms);
            let result = client.get_safety_labels(vec![1]).await.unwrap();
            assert!(result.labels.contains_key(&1));
            assert!(result.failures.is_empty());
        }
        handle.abort();
    }

    #[tokio::test]
    async fn sends_uncompressed_request_and_accepts_zstd_response() {
        struct InspectHeaders {
            request_encoding: Arc<Mutex<Option<String>>>,
            accept_encoding: Arc<Mutex<Option<String>>>,
            label_map: sls_pb::SafetyLabelMap,
        }

        #[tonic::async_trait]
        impl SafetyLabelStoreService for InspectHeaders {
            async fn get_safety_labels(
                &self,
                request: Request<sls_pb::GetSafetyLabelsRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
                *self.request_encoding.lock().await = request
                    .metadata()
                    .get("grpc-encoding")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                *self.accept_encoding.lock().await = request
                    .metadata()
                    .get("grpc-accept-encoding")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
                    results: HashMap::from([(1, self.label_map.clone())]),
                    failed_ids: Vec::new(),
                }))
            }
        }

        let label_map = sls_pb::SafetyLabelMap {
            labels: HashMap::from([(
                4,
                sls_pb::SafetyLabel {
                    score: Some(0.9),
                    ..Default::default()
                },
            )]),
        };
        let request_encoding = Arc::new(Mutex::new(None));
        let accept_encoding = Arc::new(Mutex::new(None));
        let (channel, handle) = loopback(InspectHeaders {
            request_encoding: Arc::clone(&request_encoding),
            accept_encoding: Arc::clone(&accept_encoding),
            label_map: label_map.clone(),
        })
        .await;

        let result = ProdTweetSafetyLabelClient::from_channel_for_test(channel)
            .get_safety_labels(vec![1])
            .await
            .unwrap();
        handle.abort();

        assert_eq!(*request_encoding.lock().await, None);
        let accept = accept_encoding.lock().await;
        assert!(
            accept
                .as_deref()
                .is_some_and(|v| v.split(',').any(|enc| enc.trim() == "zstd")),
            "expected zstd in grpc-accept-encoding, got {accept:?}"
        );
        assert_eq!(
            result.labels.get(&1),
            Some(&proto_to_safety_label_map(label_map))
        );
        assert!(result.failures.is_empty());
    }

    #[tokio::test]
    async fn static_presence_chunks_handles_failures_records_metrics_and_preserves_object_safety() {
        struct RecordedPresenceRequest {
            label_types: Vec<i32>,
            encoding: Option<String>,
        }
        struct PresenceService {
            seen: Arc<Mutex<Vec<RecordedPresenceRequest>>>,
        }

        #[tonic::async_trait]
        impl SafetyLabelStoreService for PresenceService {
            async fn get_safety_label_presence(
                &self,
                request: Request<sls_pb::GetSafetyLabelPresenceRequest>,
            ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
                let encoding = request
                    .metadata()
                    .get("grpc-encoding")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let req = request.into_inner();
                self.seen.lock().await.push(RecordedPresenceRequest {
                    label_types: req.label_types,
                    encoding,
                });
                if req.tweet_ids.contains(&99) {
                    return Err(Status::unavailable("chunk failed"));
                }
                if req.tweet_ids.contains(&88) {
                    return Ok(Response::new(sls_pb::GetSafetyLabelPresenceResponse {
                        presence_masks: vec![0; req.tweet_ids.len() + 1],
                        failed_ids: Vec::new(),
                    }));
                }
                let mut presence_masks = Vec::with_capacity(req.tweet_ids.len());
                let mut failed_ids = Vec::new();
                for id in req.tweet_ids {
                    if id == 20 {
                        presence_masks.push(0b111);
                        failed_ids.push(id);
                    } else {
                        presence_masks.push((id & 0b111) | (1u64 << 63));
                    }
                }
                failed_ids.push(999);
                Ok(Response::new(sls_pb::GetSafetyLabelPresenceResponse {
                    presence_masks,
                    failed_ids,
                }))
            }
        }

        const L0: SafetyLabelType = SafetyLabelType::SPAM;
        const L1: SafetyLabelType = SafetyLabelType::NSFW_HIGH_PRECISION;
        const L2: SafetyLabelType = SafetyLabelType::SOFT_NSFW;

        let seen = Arc::new(Mutex::new(Vec::new()));
        let (channel, handle) = loopback(PresenceService {
            seen: Arc::clone(&seen),
        })
        .await;
        let sr = Arc::new(Recording::default());
        let client = Arc::new(
            ProdTweetSafetyLabelClient::from_channel_for_test(channel)
                .with_presence_max_batch_size(3)
                .with_stats(Arc::clone(&sr) as Arc<dyn StatsReceiverExt>),
        );
        let dyn_ref: &dyn TweetSafetyLabelClient = client.as_ref();

        let empty_ids = dyn_ref.get_label_presence::<TestSchema>(&[]).await.unwrap();
        assert!(empty_ids.is_empty());
        assert_eq!(empty_ids.failed_count(), 0);
        assert!(seen.lock().await.is_empty());
        assert!(sr.snapshot().is_empty());

        let batch = client
            .get_label_presence::<TestSchema>(&[1, 20, 3, 1, 99, 5, 6, 20, 88, 7])
            .await
            .unwrap();

        let projected: Vec<Result<Vec<TestSchema>, SafetyLabelFailure>> = batch
            .results()
            .map(|res| res.map(|p| p.iter().collect()))
            .collect();
        assert_eq!(
            projected,
            vec![
                Ok(vec![TestSchema::SPAM]),
                Err(SafetyLabelFailure::LookupFailed),
                Ok(vec![TestSchema::SPAM, TestSchema::NSFW_HIGH_PRECISION]),
                Ok(vec![TestSchema::SPAM]),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::LookupFailed),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
            ]
        );
        assert_eq!(batch.failed_count(), 7);

        let recorded = seen.lock().await;
        assert_eq!(recorded.len(), 3);
        for req in recorded.iter() {
            assert_eq!(
                req.label_types,
                vec![i32::from(L0), i32::from(L1), i32::from(L2)]
            );
            assert_eq!(req.encoding, None);
        }
        drop(recorded);

        assert_eq!(
            sr.take_rendered("vf_client_get_safety_label_presence_requests"),
            ["vf_client_get_safety_label_presence_requests{outcome=degraded} 1"]
        );
        let failed_tweets: f64 = sr
            .take("vf_client_get_safety_label_presence_failed_tweets")
            .iter()
            .map(|s| s.value)
            .sum();
        assert_eq!(failed_tweets, 6.0);
        let mut batch_errors = sr.take_rendered("vf_client_get_safety_label_presence_batch_errors");
        batch_errors.sort();
        assert_eq!(
            batch_errors,
            [
                "vf_client_get_safety_label_presence_batch_errors{code=other} 1",
                "vf_client_get_safety_label_presence_batch_errors{code=unavailable} 1",
            ]
        );
        let batch_latencies = sr.take("vf_client_get_safety_label_presence_batch_latency_ms");
        assert_eq!(
            batch_latencies
                .iter()
                .filter(|s| s.label("result") == Some("success"))
                .count(),
            1
        );
        assert_eq!(
            batch_latencies
                .iter()
                .filter(|s| s.label("result") == Some("error"))
                .count(),
            2
        );

        let spawned_client = Arc::clone(&client);
        let fast_ids = [1, 3, 5];
        let fast_by_id = tokio::spawn(async move {
            spawned_client
                .get_label_presence::<TestSchema>(&fast_ids)
                .await
        })
        .await
        .unwrap()
        .unwrap()
        .into_by_id(&fast_ids);
        assert_eq!(fast_by_id.len(), 3);
        assert_eq!(fast_by_id.failed_count(), 0);
        const NSFW: LabelSet<TestSchema> = label_set!(TestSchema: NSFW_HIGH_PRECISION, SOFT_NSFW);
        assert!(!fast_by_id.get(1).unwrap().unwrap().has_any(NSFW));
        assert!(fast_by_id.get(3).unwrap().unwrap().has_any(NSFW));
        assert!(
            fast_by_id
                .get(5)
                .unwrap()
                .unwrap()
                .has(TestSchema::SOFT_NSFW)
        );
        assert_eq!(
            sr.take_rendered("vf_client_get_safety_label_presence_requests"),
            ["vf_client_get_safety_label_presence_requests{outcome=completed} 1"]
        );
        let _ = sr.take("vf_client_get_safety_label_presence_batch_errors");

        let fast_err = client
            .get_label_presence::<TestSchema>(&[1, 99])
            .await
            .unwrap();
        assert_eq!(
            fast_err.results().collect::<Vec<_>>(),
            vec![
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
            ]
        );
        assert_eq!(
            sr.take_rendered("vf_client_get_safety_label_presence_batch_errors"),
            ["vf_client_get_safety_label_presence_batch_errors{code=unavailable} 1"]
        );

        let seen_before = seen.lock().await.len();
        let single_ids = [1, 2, 20];
        let single_batch = dyn_ref.has_safety_label(&single_ids, L2).await.unwrap();
        assert_eq!(
            single_batch.results().collect::<Vec<_>>(),
            vec![Ok(true), Ok(false), Err(SafetyLabelFailure::LookupFailed)]
        );
        let single_by_id = single_batch.into_by_id(&single_ids);
        assert_eq!(single_by_id.get(1), Some(Ok(true)));
        assert_eq!(single_by_id.get(2), Some(Ok(false)));
        assert_eq!(
            single_by_id.get(20),
            Some(Err(SafetyLabelFailure::LookupFailed))
        );
        let single_reqs: Vec<Vec<i32>> = seen.lock().await[seen_before..]
            .iter()
            .map(|r| r.label_types.clone())
            .collect();
        assert_eq!(single_reqs, vec![vec![L2.0]]);

        let _ = sr.take("vf_client_get_safety_label_presence_requests");
        let _ = sr.take("vf_client_get_safety_label_presence_failed_tweets");
        let _ = sr.take("vf_client_get_safety_label_presence_batch_errors");
        let distinct_multi_ids = [1, 20, 3, 99, 5, 6, 88, 7];
        let distinct_multi = client
            .get_label_presence::<TestSchema>(&distinct_multi_ids)
            .await
            .unwrap();
        let projected_distinct: Vec<Result<Vec<TestSchema>, SafetyLabelFailure>> = distinct_multi
            .results()
            .map(|res| res.map(|p| p.iter().collect()))
            .collect();
        assert_eq!(
            projected_distinct,
            vec![
                Ok(vec![TestSchema::SPAM]),
                Err(SafetyLabelFailure::LookupFailed),
                Ok(vec![TestSchema::SPAM, TestSchema::NSFW_HIGH_PRECISION]),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
                Err(SafetyLabelFailure::BatchFailed),
            ]
        );
        assert_eq!(distinct_multi.failed_count(), 6);
        let distinct_failed_metric: f64 = sr
            .take("vf_client_get_safety_label_presence_failed_tweets")
            .iter()
            .map(|s| s.value)
            .sum();
        assert_eq!(distinct_failed_metric, 6.0);
        assert_eq!(
            sr.take_rendered("vf_client_get_safety_label_presence_requests"),
            ["vf_client_get_safety_label_presence_requests{outcome=degraded} 1"]
        );

        handle.abort();
    }

    #[tokio::test]
    async fn default_trait_marks_omitted_ids_failed_and_in_memory_adapter_covers_both_rpcs() {
        struct LabelOnlyClient;

        #[async_trait]
        impl TweetSafetyLabelClient for LabelOnlyClient {
            async fn get_safety_labels(
                &self,
                _tweet_ids: Vec<u64>,
            ) -> Result<SafetyLabelsBatch, Status> {
                Ok(SafetyLabelsBatch {
                    labels: HashMap::from([
                        (
                            1,
                            HashMap::from([
                                (SafetyLabelType::SPAM, Default::default()),
                                (SafetyLabelType::SOFT_NSFW, Default::default()),
                            ]),
                        ),
                        (2, HashMap::new()),
                    ]),
                    failures: HashMap::from([(3, SafetyLabelFailure::LookupFailed)]),
                })
            }
        }

        let dyn_client: Arc<dyn TweetSafetyLabelClient> = Arc::new(LabelOnlyClient);
        let batch = dyn_client
            .get_label_presence::<TestSchema>(&[1, 2, 3, 4, 1])
            .await
            .unwrap();
        let results: Vec<_> = batch.results().collect();
        assert_eq!(results.len(), 5);
        assert_eq!(
            results[0].unwrap().iter().collect::<Vec<_>>(),
            vec![TestSchema::SPAM, TestSchema::SOFT_NSFW]
        );
        assert!(results[1].unwrap().is_empty());
        assert_eq!(results[2], Err(SafetyLabelFailure::LookupFailed));
        assert_eq!(results[3], Err(SafetyLabelFailure::LookupFailed));
        assert_eq!(
            results[4].unwrap().iter().collect::<Vec<_>>(),
            vec![TestSchema::SPAM, TestSchema::SOFT_NSFW]
        );

        let single = dyn_client
            .has_safety_label(&[1, 2, 3, 4], SafetyLabelType::SOFT_NSFW)
            .await
            .unwrap();
        assert_eq!(
            single.results().collect::<Vec<_>>(),
            vec![
                Ok(true),
                Ok(false),
                Err(SafetyLabelFailure::LookupFailed),
                Err(SafetyLabelFailure::LookupFailed),
            ]
        );

        let mock_batch = MockTweetSafetyLabelClient
            .get_label_presence::<TestSchema>(&[1, 2])
            .await
            .unwrap();
        assert!(mock_batch.results().all(|r| r.is_ok_and(|p| p.is_empty())));

        let in_mem = InMemoryTweetSafetyLabelClient::new()
            .with_tweet_labels(1, [SafetyLabelType::SPAM, SafetyLabelType::SOFT_NSFW])
            .with_failure(3, SafetyLabelFailure::LookupFailed);
        let mem_batch = in_mem
            .get_label_presence::<TestSchema>(&[1, 2, 3])
            .await
            .unwrap();
        assert_eq!(
            mem_batch.get(0),
            Some(Ok(Presence::from(label_set!(TestSchema: SPAM, SOFT_NSFW))))
        );
        assert_eq!(mem_batch.get(1), Some(Ok(Presence::EMPTY)));
        assert_eq!(
            mem_batch.get(2),
            Some(Err(SafetyLabelFailure::LookupFailed))
        );
        let mem_single = in_mem
            .has_safety_label(&[1, 2, 3], SafetyLabelType::SOFT_NSFW)
            .await
            .unwrap();
        assert_eq!(
            mem_single.results().collect::<Vec<_>>(),
            vec![Ok(true), Ok(false), Err(SafetyLabelFailure::LookupFailed)]
        );
        assert!(in_mem.label_requests().is_empty());
        assert_eq!(
            in_mem.presence_tweet_ids(),
            vec![vec![1, 2, 3], vec![1, 2, 3]]
        );
        assert_eq!(
            in_mem.presence_specs(),
            vec![
                LabelPresenceSpec::for_schema::<TestSchema>(),
                LabelPresenceSpec::for_label(SafetyLabelType::SOFT_NSFW),
            ]
        );
        let full = in_mem.get_safety_labels(vec![1, 2, 3]).await.unwrap();
        assert!(full.labels[&1].contains_key(&SafetyLabelType::SOFT_NSFW));
        assert!(full.labels[&2].is_empty());
        assert_eq!(
            full.failures.get(&3),
            Some(&SafetyLabelFailure::LookupFailed)
        );
        assert_eq!(in_mem.label_requests(), vec![vec![1, 2, 3]]);

        let failing = InMemoryTweetSafetyLabelClient::failing_unavailable("down");
        let empty_in_mem = in_mem.get_label_presence::<TestSchema>(&[]).await.unwrap();
        assert!(empty_in_mem.is_empty());
        assert_eq!(in_mem.presence_tweet_ids().len(), 2);
        let empty_failing = failing.get_label_presence::<TestSchema>(&[]).await.unwrap();
        assert!(empty_failing.is_empty());
        assert!(failing.presence_tweet_ids().is_empty());
        assert_eq!(
            failing
                .has_safety_label(&[1], SafetyLabelType::SOFT_NSFW)
                .await
                .unwrap_err()
                .code(),
            Code::Unavailable
        );
    }
}
