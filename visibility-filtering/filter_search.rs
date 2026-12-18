use crate::ingress;
use crate::metrics::{self, Endpoint, RequestLevel, RequestMetrics};
use crate::params::ClientSwitches;
use crate::post_evaluator::{NoTrace, PostEvaluator};
use crate::rules::{Rpc, SafetyLevel, WireLevel};
use crate::treatment;
use std::sync::Arc;
use tonic::{Request, Response, Status};
use xai_twittercontext_proto::TwitterContextViewer;
use xai_visibility_filtering_proto as vf_pb;

pub struct FilterSearchEndpoint {
    post_evaluator: Arc<PostEvaluator>,
    client_switches: ClientSwitches,
}

impl FilterSearchEndpoint {
    pub(crate) fn new(post_evaluator: Arc<PostEvaluator>, client_switches: ClientSwitches) -> Self {
        Self {
            post_evaluator,
            client_switches,
        }
    }

    pub async fn handle(
        &self,
        request: Request<vf_pb::FilterSearchRequest>,
    ) -> Result<Response<vf_pb::FilterSearchResponse>, Status> {
        let level = ingress::level(WireLevel::FilterSearch(request.get_ref().safety_level));
        metrics::observe_request(
            self.post_evaluator.metrics(),
            Endpoint::FilterSearch,
            RequestLevel::of(level.as_ref().ok().copied()),
            request,
            |request, request_metrics| async move {
                let twitter_context =
                    xai_twittercontext::extract_twitter_context(request.metadata());
                self.handle_inner(
                    request.into_inner(),
                    twitter_context,
                    &request_metrics,
                    level,
                )
                .await
                .map(Response::new)
            },
        )
        .await
    }

    async fn handle_inner(
        &self,
        req: vf_pb::FilterSearchRequest,
        twitter_context: Option<TwitterContextViewer>,
        request_metrics: &RequestMetrics,
        level: Result<SafetyLevel, Status>,
    ) -> Result<vf_pb::FilterSearchResponse, Status> {
        metrics::record_batch_size(request_metrics, req.post_ids.len());
        let level = level?;
        let batch = ingress::post_batch(
            Rpc::FilterSearch,
            self.post_evaluator.rule_engine(),
            &self.client_switches,
            level,
            ingress::filter_search(&req, twitter_context),
        );
        let (hydrated, outcomes) = self
            .post_evaluator
            .run(batch, request_metrics, &mut NoTrace)
            .await;
        self.client_switches
            .log_exposures(&hydrated.hydration().viewer().facts);
        drop(hydrated);
        metrics::record_sent(
            request_metrics,
            outcomes.iter().map(|outcome| &outcome.evaluation),
            0,
        );
        let results = outcomes
            .iter()
            .map(|outcome| treatment::search_result(&outcome.evaluation))
            .collect();
        Ok(vf_pb::FilterSearchResponse { results })
    }
}

#[cfg(test)]
mod tests;
