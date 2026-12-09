use crate::metrics::families::{LABEL_LOOKUP_FAILURES, LABEL_LOOKUP_TWEETS};
use crate::metrics::Metrics;
use std::sync::Arc;
use tokio::time::Instant;
use tonic::codec::{Codec, EncodeBuf, Encoder};
use tonic::{Request, Response, Status};
use tonic_prost::ProstDecoder;
use xai_safety_label_source::{dedup_tweet_ids, GetSafetyLabelsBatch, SafetyLabelSource};
use xai_visibility_filtering_proto as vf_pb;

pub struct GetSafetyLabelsEndpoint {
    safety_label_source: Arc<SafetyLabelSource>,
    metrics: Metrics,
}

impl GetSafetyLabelsEndpoint {
    pub(crate) fn new(safety_label_source: Arc<SafetyLabelSource>, metrics: Metrics) -> Self {
        Self {
            safety_label_source,
            metrics,
        }
    }

    pub async fn handle(
        &self,
        request: Request<vf_pb::GetSafetyLabelsRequest>,
    ) -> Result<Response<GetSafetyLabelsBatch>, Status> {
        crate::metrics::observe_request(
            &self.metrics,
            crate::metrics::Endpoint::GetSafetyLabels,
            crate::metrics::RequestLevel::Absent,
            request,
            |request, context, request_metrics| {
                self.handle_inner(request, context.deadline, request_metrics)
            },
        )
        .await
    }

    async fn handle_inner(
        &self,
        request: Request<vf_pb::GetSafetyLabelsRequest>,
        deadline: Option<Instant>,
        request_metrics: crate::metrics::RequestMetrics,
    ) -> Result<Response<GetSafetyLabelsBatch>, Status> {
        let mut unique_ids = request.into_inner().tweet_ids;
        dedup_tweet_ids(&mut unique_ids);
        crate::metrics::record_batch_size(&request_metrics, unique_ids.len());
        let metrics = request_metrics.plain();

        let (response, failure_counts) =
            GetSafetyLabelsBatch::fetch_unique(&self.safety_label_source, &unique_ids, deadline)
                .await
                .map_err(|err| Status::internal(err.to_string()))?;

        metrics.count(
            &LABEL_LOOKUP_TWEETS,
            ["success"],
            response.results().len() as u64,
        );
        metrics.count(
            &LABEL_LOOKUP_TWEETS,
            ["failed"],
            response.failed_ids().len() as u64,
        );
        for (kind, count) in failure_counts {
            metrics.count(&LABEL_LOOKUP_FAILURES, [kind.into()], count as u64);
        }

        Ok(Response::new(response))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GetSafetyLabelsCodec;

impl Codec for GetSafetyLabelsCodec {
    type Encode = GetSafetyLabelsBatch;
    type Decode = vf_pb::GetSafetyLabelsRequest;
    type Encoder = Self;
    type Decoder = ProstDecoder<vf_pb::GetSafetyLabelsRequest>;

    fn encoder(&mut self) -> Self {
        *self
    }

    fn decoder(&mut self) -> Self::Decoder {
        ProstDecoder::default()
    }
}

impl Encoder for GetSafetyLabelsCodec {
    type Item = GetSafetyLabelsBatch;
    type Error = Status;

    fn encode(
        &mut self,
        response: GetSafetyLabelsBatch,
        buf: &mut EncodeBuf<'_>,
    ) -> Result<(), Status> {
        response.encode(buf);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use xai_safety_label_source::testing::FakeLabels;

    async fn handle_with_100ms_timeout(
        labels: FakeLabels,
        tweet_ids: Vec<u64>,
    ) -> GetSafetyLabelsBatch {
        let endpoint =
            GetSafetyLabelsEndpoint::new(Arc::new(labels.into_source()), Metrics::none());
        let mut request = Request::new(vf_pb::GetSafetyLabelsRequest { tweet_ids });
        request
            .metadata_mut()
            .insert("grpc-timeout", "100m".parse().unwrap());
        tokio::time::timeout(Duration::from_millis(100), endpoint.handle(request))
            .await
            .expect("answered before the caller gave up")
            .unwrap()
            .into_inner()
    }

    #[tokio::test(start_paused = true)]
    async fn answers_by_the_callers_deadline_failing_only_posts_manhattan_still_owes() {
        let labels = FakeLabels::default().not_found(1).hanging(2);

        let response = handle_with_100ms_timeout(labels, vec![1, 2]).await;

        assert_eq!(
            response
                .results()
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            vec![1]
        );
        assert_eq!(response.failed_ids(), &[2]);
    }

    #[tokio::test(start_paused = true)]
    async fn answers_by_the_callers_deadline_when_twemcache_hangs() {
        let response =
            handle_with_100ms_timeout(FakeLabels::default().cache_hanging(1), vec![1]).await;

        assert!(response.results().is_empty());
        assert_eq!(response.failed_ids(), &[1]);
    }
}
