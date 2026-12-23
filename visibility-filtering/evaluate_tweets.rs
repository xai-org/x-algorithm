use crate::hydration::Hydration;
use crate::ingress::{self, Entry, ParsedPost};
use crate::metrics::{self as ft_metrics, Endpoint, RequestLevel, RequestMetrics};
use crate::models::{Evaluation, Placement, RequestViewer};
use crate::params::ClientSwitches;
use crate::post_evaluator::{NoTrace, PostEvaluation, PostEvaluator};
use crate::rules::{Rpc, SafetyLevel, WireLevel};
use crate::treatment;
use std::sync::Arc;
use tonic::{Request, Response, Status};
use vf_pb::tweet_evaluation::Outcome;
use xai_twittercontext_proto::TwitterContextViewer;
use xai_visibility_filtering_proto as vf_pb;

pub(crate) trait EntryComparator: Send + Sync {
    fn compare(
        &self,
        viewer: &RequestViewer,
        safety_level: SafetyLevel,
        outcomes: &[PostEvaluation],
        hydration: &Hydration,
    );
}

pub struct EvaluateTweetsEndpoint {
    post_evaluator: Arc<PostEvaluator>,
    client_switches: ClientSwitches,
    comparator: Option<Arc<dyn EntryComparator>>,
}

impl EvaluateTweetsEndpoint {
    pub(crate) fn new(
        post_evaluator: Arc<PostEvaluator>,
        client_switches: ClientSwitches,
        comparator: Option<Box<dyn EntryComparator>>,
    ) -> Self {
        Self {
            post_evaluator,
            client_switches,
            comparator: comparator.map(Arc::from),
        }
    }

    pub async fn handle(
        &self,
        request: Request<vf_pb::EvaluateTweetsRequest>,
    ) -> Result<Response<vf_pb::EvaluateTweetsResponse>, Status> {
        let safety_level =
            ingress::level(WireLevel::EvaluateTweets(request.get_ref().safety_level));
        ft_metrics::observe_request(
            self.post_evaluator.metrics(),
            Endpoint::EvaluateTweets,
            RequestLevel::of(safety_level.as_ref().ok().copied()),
            request,
            |request, metrics| async move {
                let twitter_context =
                    xai_twittercontext::extract_twitter_context(request.metadata());
                self.handle_inner(
                    request.into_inner(),
                    twitter_context,
                    &metrics,
                    safety_level,
                )
                .await
                .map(Response::new)
            },
        )
        .await
    }

    async fn handle_inner(
        &self,
        req: vf_pb::EvaluateTweetsRequest,
        twitter_context: Option<TwitterContextViewer>,
        metrics: &RequestMetrics,
        safety_level: Result<SafetyLevel, Status>,
    ) -> Result<vf_pb::EvaluateTweetsResponse, Status> {
        ft_metrics::record_batch_size(metrics, req.tweets.len());
        let safety_level = safety_level?;
        let ingress::EvaluateRequest { viewer, entries } =
            ingress::evaluate_tweets(&req, twitter_context, safety_level);
        let candidates = entries
            .iter()
            .filter_map(|entry| match entry {
                Entry::Judged(candidate) => Some(*candidate),
                Entry::NotJudged => None,
            })
            .collect();
        let request = ingress::post_batch(
            Rpc::EvaluateTweets,
            self.post_evaluator.rule_engine(),
            &self.client_switches,
            safety_level,
            ParsedPost {
                viewer,
                candidates,
                search: None,
            },
        );
        let (hydrated, outcomes) = self
            .post_evaluator
            .run(request, metrics, &mut NoTrace)
            .await;
        self.client_switches
            .log_exposures(&hydrated.hydration().viewer().facts);
        let viewer = hydrated.viewer();
        let mut evaluated = outcomes.iter().peekable();
        let answers: Vec<Answer> = entries
            .iter()
            .map(|entry| match entry {
                Entry::NotJudged => Answer::NotJudged,
                Entry::Judged(candidate) => {
                    match evaluated.next_if(|outcome| outcome.key() == candidate.key()) {
                        Some(outcome) => Answer::Evaluated(outcome),
                        None => Answer::Unpaired,
                    }
                }
            })
            .collect();
        let evaluations = || {
            answers.iter().filter_map(|answer| match answer {
                Answer::Evaluated(outcome) => Some(&outcome.evaluation),
                Answer::NotJudged | Answer::Unpaired => None,
            })
        };
        ft_metrics::record_sent(
            metrics,
            evaluations(),
            answers
                .iter()
                .filter(|answer| matches!(answer, Answer::Unpaired))
                .count(),
        );
        let served_with_policies = answers.iter().filter_map(|answer| match answer {
            Answer::Evaluated(outcome)
                if outcome.rerendered().is_none()
                    && matches!(outcome.evaluation, Evaluation::Complete { .. }) =>
            {
                Some(&outcome.evaluation)
            }
            Answer::NotJudged | Answer::Unpaired | Answer::Evaluated(_) => None,
        });
        let policies = self.client_switches.served_limited_actions_policies(
            viewer,
            served_with_policies
                .flat_map(|evaluation| evaluation.verdict().limited_engagement_reasons()),
            metrics.plain(),
        );
        let results = answers
            .iter()
            .map(|answer| {
                let outcome = match answer {
                    Answer::NotJudged => Outcome::NotEvaluated(vf_pb::NotEvaluated {}),
                    Answer::Evaluated(outcome) => match outcome.rerendered() {
                        Some(rerendered) => treatment::rerendered_outcome(rerendered),
                        None => treatment::evaluate_tweets_outcome(
                            Some(&outcome.evaluation),
                            safety_level,
                            outcome.placement,
                            &policies,
                        ),
                    },
                    Answer::Unpaired => treatment::evaluate_tweets_outcome(
                        None,
                        safety_level,
                        Placement::Standalone,
                        &policies,
                    ),
                };
                vf_pb::TweetEvaluation {
                    outcome: Some(outcome),
                }
            })
            .collect();
        if let Some(comparator) = &self.comparator {
            comparator.compare(viewer, safety_level, &outcomes, hydrated.hydration());
        }
        Ok(vf_pb::EvaluateTweetsResponse { results })
    }
}

enum Answer<'a> {
    NotJudged,
    Unpaired,
    Evaluated(&'a PostEvaluation),
}

#[cfg(test)]
mod tests;
