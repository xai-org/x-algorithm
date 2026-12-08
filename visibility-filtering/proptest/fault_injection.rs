use super::world::{
    FaultKind, FaultSpec, SwappableSources, WorldSpec, absent_fetchers, best_effort_fetchers,
    both_rpc_levels, post_levels, proto_level_for, thrift_level_for,
};
use super::{Rng, Shrink, check_async_prop, shrink_vec};
use crate::clients::socialgraph_client::Graph;
use crate::evaluate_tweets::EvaluateTweetsEndpoint;
use crate::filter_tweets::FilterTweetsEndpoint;
use crate::metrics::{Endpoint, Metrics, RequestLevel};
use crate::models::{
    Evaluation, PlacedCandidate, Placement, RawCandidate, RequestViewer, RetweetMerge, TweetId,
    Verdict,
};
use crate::params::ClientSwitches;
use crate::post_evaluator::{PostEvaluator, PostObserver};
use crate::rules::{NoTrace, RuleEngine, SafetyLevel};
use crate::scenario::tweet_data;
use crate::treatment;
use std::sync::Arc;
use tonic::Request;
use vf_pb::tweet_evaluation::Outcome;
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::tweet_service::TweetFieldsResultState;

use crate::rules::ACCEPTED_BEST_EFFORT_READS;

struct FaultHarness {
    sources: Arc<SwappableSources>,
    switches: ClientSwitches,
    evaluator: Arc<PostEvaluator>,
    evaluate_tweets: EvaluateTweetsEndpoint,
    filter_tweets: FilterTweetsEndpoint,
}

impl FaultHarness {
    fn new() -> Self {
        let sources = Arc::new(SwappableSources::new());
        let switches = ClientSwitches::for_tests();
        let evaluator = Arc::new(PostEvaluator::new(
            Arc::clone(&sources) as _,
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        ));
        let evaluate_tweets =
            EvaluateTweetsEndpoint::new(Arc::clone(&evaluator), switches.clone(), None);
        let filter_tweets = FilterTweetsEndpoint::new(Arc::clone(&evaluator), switches.clone());
        Self {
            sources,
            switches,
            evaluator,
            evaluate_tweets,
            filter_tweets,
        }
    }

    async fn evaluate_world<O: PostObserver>(
        &self,
        world: &WorldSpec,
        level: SafetyLevel,
        tweets: &[(u64, Option<u64>)],
        retweet_merge: RetweetMerge,
        observer: &mut O,
    ) -> Vec<crate::post_evaluator::PostEvaluation> {
        self.sources.set(world.build_sources());
        let viewer = match retweet_merge {
            RetweetMerge::Merged => RequestViewer::with_context(
                world.viewer.id,
                Some(
                    world
                        .viewer
                        .client
                        .context(world.viewer.id, world.viewer.country.as_deref()),
                ),
            ),
            RetweetMerge::Unmerged => {
                RequestViewer::new(world.viewer.id, world.viewer.country.clone())
            }
        };
        let candidates: Vec<PlacedCandidate> = tweets
            .iter()
            .map(|&(tid, outer)| PlacedCandidate {
                candidate: RawCandidate {
                    tweet_id: TweetId(tid),
                    request_author_id: None,
                },
                placement: match outer {
                    Some(outer) => Placement::InnerQuoted {
                        outer: TweetId(outer),
                    },
                    None => Placement::Standalone,
                },
            })
            .collect();
        let batch = match retweet_merge {
            RetweetMerge::Merged => crate::ingress::evaluate_tweets_batch(
                self.evaluator.rule_engine(),
                &self.switches,
                viewer,
                level,
                candidates,
            ),
            RetweetMerge::Unmerged => crate::ingress::filter_tweets_batch(
                self.evaluator.rule_engine(),
                &self.switches,
                viewer,
                level,
                candidates,
            ),
        };
        let endpoint = match retweet_merge {
            RetweetMerge::Merged => Endpoint::EvaluateTweets,
            RetweetMerge::Unmerged => Endpoint::FilterTweets,
        };
        let metrics = Metrics::none().request(endpoint, RequestLevel::Named(level));
        let (_, outcomes, _) = self.evaluator.run(batch, &metrics, observer).await;
        outcomes
    }
}

#[derive(Clone, Debug)]
struct FaultCase {
    world: WorldSpec,
    level: SafetyLevel,
    tweets: Vec<(u64, Option<u64>)>,
}

impl FaultCase {
    fn generate(rng: &mut Rng, levels: &[SafetyLevel], with_quotes: bool) -> Self {
        let world = WorldSpec::generate(rng, true);
        let level = *rng.choose(levels);
        let mut pool = world.tweet_ids();
        pool.push(99);
        let len = rng.range_usize(0, 6);
        let tweets = (0..len)
            .map(|_| {
                let tid = *rng.choose(&pool);
                let outer = if with_quotes && rng.weighted(1, 3) {
                    Some(*rng.choose(&pool))
                } else {
                    None
                };
                (tid, outer)
            })
            .collect();
        Self {
            world,
            level,
            tweets,
        }
    }
}

impl Shrink for FaultCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for tweets in shrink_vec(&self.tweets, 1) {
            out.push(Self {
                tweets,
                ..self.clone()
            });
        }
        for world in self.world.shrink() {
            out.push(Self {
                world,
                ..self.clone()
            });
        }
        out
    }
}

#[derive(Clone, Debug)]
struct BestEffortCase {
    healthy: WorldSpec,
    faults: FaultSpec,
    level: SafetyLevel,
    tweet_ids: Vec<u64>,
}

impl BestEffortCase {
    fn generate(rng: &mut Rng) -> Self {
        let healthy = WorldSpec::generate(rng, false);
        let level = *rng.choose(&post_levels());
        let mut faults = FaultSpec::default();
        let candidates = best_effort_fetchers();
        let n = rng.range_usize(1, 3);
        for _ in 0..n {
            let f = *rng.choose(&candidates);
            if faults.fetcher_faults.iter().any(|(held, _)| *held == f) {
                continue;
            }
            let kind = *rng.choose(&[
                FaultKind::Fails,
                FaultKind::Hangs,
                FaultKind::SlowBestEffort,
            ]);
            faults.fetcher_faults.push((f, kind));
        }
        if rng.weighted(1, 3) && !healthy.authors.is_empty() {
            faults.missing_graphs.push(Graph::Follows);
        }
        let has_best_effort_standalone_edges = match level {
            SafetyLevel::TimelineHomeHydration => true,
            SafetyLevel::FilterAll
            | SafetyLevel::TimelineHome
            | SafetyLevel::TimelineHomeRecommendations
            | SafetyLevel::TimelineHomePromotedHydration
            | SafetyLevel::ImmersiveExpandedRecommendations
            | SafetyLevel::QuotedTweetRules
            | SafetyLevel::NotificationsFollow
            | SafetyLevel::NotificationsWriterV2 => false,
        };
        if has_best_effort_standalone_edges && rng.weighted(1, 3) {
            let graph = if rng.bool() {
                Graph::Follows
            } else {
                Graph::Blocks
            };
            if !faults.failed_graphs.contains(&graph) {
                faults.failed_graphs.push(graph);
            }
        }
        let pool = healthy.tweet_ids();
        let len = rng.range_usize(1, 4);
        let tweet_ids = (0..len).map(|_| *rng.choose(&pool)).collect();
        Self {
            healthy,
            faults,
            level,
            tweet_ids,
        }
    }
}

impl Shrink for BestEffortCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for tweet_ids in shrink_vec(&self.tweet_ids, 1) {
            out.push(Self {
                tweet_ids,
                ..self.clone()
            });
        }
        for faults in self.faults.shrink() {
            if !faults.is_empty() {
                out.push(Self {
                    faults,
                    ..self.clone()
                });
            }
        }
        for healthy in self.healthy.shrink() {
            out.push(Self {
                healthy,
                ..self.clone()
            });
        }
        out
    }
}

#[derive(Clone, Debug)]
struct AbsentCase {
    healthy: WorldSpec,
    faults: FaultSpec,
    level: SafetyLevel,
    tweet_ids: Vec<u64>,
}

impl AbsentCase {
    fn generate(rng: &mut Rng) -> Self {
        let healthy = WorldSpec::generate(rng, false);
        let level = *rng.choose(&post_levels());
        let mut faults = FaultSpec::default();
        for f in absent_fetchers() {
            if rng.bool() {
                let kind = *rng.choose(&[FaultKind::Fails, FaultKind::Hangs]);
                faults.fetcher_faults.push((f, kind));
            }
        }
        if faults.is_empty() {
            faults
                .fetcher_faults
                .push((*rng.choose(&absent_fetchers()), FaultKind::Fails));
        }
        let pool = healthy.tweet_ids();
        let len = rng.range_usize(1, 4);
        let tweet_ids = (0..len).map(|_| *rng.choose(&pool)).collect();
        Self {
            healthy,
            faults,
            level,
            tweet_ids,
        }
    }
}

impl Shrink for AbsentCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for tweet_ids in shrink_vec(&self.tweet_ids, 1) {
            out.push(Self {
                tweet_ids,
                ..self.clone()
            });
        }
        for faults in self.faults.shrink() {
            if !faults.is_empty() {
                out.push(Self {
                    faults,
                    ..self.clone()
                });
            }
        }
        for healthy in self.healthy.shrink() {
            out.push(Self {
                healthy,
                ..self.clone()
            });
        }
        out
    }
}

#[tokio::test(start_paused = true)]
async fn arbitrary_fault_subsets_never_panic_and_preserve_request_order() {
    let harness = Arc::new(FaultHarness::new());
    check_async_prop(
        "arbitrary_fault_subsets_never_panic_and_preserve_request_order",
        120,
        |rng| FaultCase::generate(rng, &post_levels(), true),
        |case| {
            let harness = Arc::clone(&harness);
            async move {
                let expected_keys: Vec<_> = case
                    .tweets
                    .iter()
                    .map(|&(tid, outer)| crate::models::EvaluationKey {
                        tweet_id: TweetId(tid),
                        placement: match outer {
                            Some(o) => Placement::InnerQuoted { outer: TweetId(o) },
                            None => Placement::Standalone,
                        },
                    })
                    .collect();

                if thrift_level_for(case.level).is_some() {
                    let outcomes = harness
                        .evaluate_world(
                            &case.world,
                            case.level,
                            &case.tweets,
                            RetweetMerge::Merged,
                            &mut NoTrace,
                        )
                        .await;
                    let got_keys: Vec<_> = outcomes.iter().map(|o| o.key()).collect();
                    if got_keys != expected_keys {
                        return Err(format!(
                            "PostEvaluator(Merged) order/count mismatch:\n  got: {got_keys:?}\n  exp: {expected_keys:?}"
                        ));
                    }
                    harness.sources.set(case.world.build_sources());
                    let mut req = Request::new(vf_pb::EvaluateTweetsRequest {
                        safety_level: thrift_level_for(case.level).unwrap(),
                        viewer_id: case.world.viewer.id,
                        tweets: case
                            .tweets
                            .iter()
                            .map(|&(tid, outer)| tweet_data(tid, outer))
                            .collect(),
                    });
                    let ctx = case
                        .world
                        .viewer
                        .client
                        .context(case.world.viewer.id, case.world.viewer.country.as_deref());
                    req.metadata_mut().insert(
                        "twittercontext",
                        xai_twittercontext::hydrate_twitter_context(&ctx).unwrap(),
                    );
                    let resp = harness.evaluate_tweets.handle(req).await.unwrap().into_inner();
                    if resp.results.len() != case.tweets.len() {
                        return Err(format!(
                            "EvaluateTweets result count mismatch: {} vs {}",
                            resp.results.len(),
                            case.tweets.len()
                        ));
                    }
                    let viewer = RequestViewer::with_context(case.world.viewer.id, Some(ctx));
                    let metrics = Metrics::none();
                    for (pos, ((&(_, outer), expected), got)) in case
                        .tweets
                        .iter()
                        .zip(&outcomes)
                        .zip(&resp.results)
                        .enumerate()
                    {
                        let got_outcome = got.outcome.as_ref().ok_or_else(|| {
                            format!("EvaluateTweets omitted outcome at pos={pos}")
                        })?;
                        match (outer, case.level.spec().quote_entries()) {
                            (Some(_), crate::rules::QuoteEntries::NotJudged) => {
                                if !matches!(got_outcome, Outcome::NotEvaluated(_)) {
                                    return Err(format!(
                                        "EvaluateTweets order/quote mismatch at pos={pos}: expected NotEvaluated, got {got_outcome:?}"
                                    ));
                                }
                                continue;
                            }
                            (Some(_), crate::rules::QuoteEntries::JudgedWithQuotePass { .. }) => {
                                continue;
                            }
                            (Some(_), crate::rules::QuoteEntries::Judged) | (None, _) => {}
                        }
                        let policies = harness.switches.limited_actions_policies(
                            &viewer,
                            expected.evaluation.verdict().limited_engagement_reasons(),
                            &metrics,
                        );
                        match treatment::evaluate_tweets_state(
                            &expected.evaluation,
                            case.level,
                            &policies,
                        ) {
                            Some(state) => {
                                let expected_bytes =
                                    xai_x_thrift::serialize_compact(&state).unwrap();
                                if got_outcome
                                    != &Outcome::ResultStateThriftCompact(expected_bytes.into())
                                {
                                    return Err(format!(
                                        "EvaluateTweets order/state mismatch at pos={pos}: expected {state:?}, got {got_outcome:?}"
                                    ));
                                }
                            }
                            None => {
                                if !matches!(got_outcome, Outcome::Failed(_)) {
                                    return Err(format!(
                                        "EvaluateTweets order/failure mismatch at pos={pos}: expected Failed, got {got_outcome:?}"
                                    ));
                                }
                            }
                        }
                    }
                }

                if proto_level_for(case.level).is_some() {
                    harness.sources.set(case.world.build_sources());
                    let req = vf_pb::VisibilityFilterRequest {
                        safety_level: proto_level_for(case.level).unwrap().into(),
                        viewer_id: case.world.viewer.id,
                        country_code: case.world.viewer.country.clone(),
                        tweets: case
                            .tweets
                            .iter()
                            .map(|&(tid, _)| vf_pb::TweetInput {
                                tweet_id: tid,
                                author_id: None,
                            })
                            .collect(),
                    };
                    let resp = harness
                        .filter_tweets
                        .handle(Request::new(req))
                        .await
                        .unwrap()
                        .into_inner();
                    let got_ids: Vec<u64> = resp.results.iter().map(|r| r.tweet_id).collect();
                    let exp_ids: Vec<u64> = case.tweets.iter().map(|&(tid, _)| tid).collect();
                    if got_ids != exp_ids {
                        return Err(format!(
                            "FilterTweets order/count mismatch:\n  got: {got_ids:?}\n  exp: {exp_ids:?}"
                        ));
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn best_effort_faults_never_partial_or_unresolve_and_respect_fail_open_direction() {
    let harness = Arc::new(FaultHarness::new());
    check_async_prop(
        "best_effort_faults_never_partial_or_unresolve_and_respect_fail_open_direction",
        100,
        BestEffortCase::generate,
        |case| {
            let harness = Arc::clone(&harness);
            async move {
                let tweets: Vec<(u64, Option<u64>)> =
                    case.tweet_ids.iter().map(|&id| (id, None)).collect();
                let merge = if thrift_level_for(case.level).is_some() {
                    RetweetMerge::Merged
                } else {
                    RetweetMerge::Unmerged
                };
                let healthy_evals = harness
                    .evaluate_world(&case.healthy, case.level, &tweets, merge, &mut NoTrace)
                    .await;
                let mut faulted_world = case.healthy.clone();
                faulted_world.faults = case.faults.clone();
                let faulted_evals = harness
                    .evaluate_world(&faulted_world, case.level, &tweets, merge, &mut NoTrace)
                    .await;

                if healthy_evals.len() != tweets.len() || faulted_evals.len() != tweets.len() {
                    return Err(format!(
                        "best-effort eval count mismatch: healthy={}, faulted={}, expected={}",
                        healthy_evals.len(),
                        faulted_evals.len(),
                        tweets.len()
                    ));
                }

                for (pos, (healthy, faulted)) in
                    healthy_evals.iter().zip(&faulted_evals).enumerate()
                {
                    if healthy.key() != faulted.key() {
                        return Err(format!(
                            "best-effort eval key mismatch at pos={pos}: healthy={:?}, faulted={:?}",
                            healthy.key(),
                            faulted.key()
                        ));
                    }
                    if let Evaluation::Complete {
                        verdict: healthy_verdict,
                        ..
                    } = &healthy.evaluation
                    {
                        match &faulted.evaluation {
                            Evaluation::Complete {
                                verdict: faulted_verdict,
                                ..
                            } => {
                                let healthy_shown = matches!(
                                    healthy_verdict,
                                    Verdict::Shown { .. } | Verdict::Fosnr(_)
                                );
                                if healthy_shown
                                    && let Verdict::Withheld(decided) = faulted_verdict
                                    && !ACCEPTED_BEST_EFFORT_READS
                                        .iter()
                                        .any(|&(by, _, _)| by == decided.by)
                                {
                                    return Err(format!(
                                        "best-effort fault withheld a shown post at pos={pos} with undocumented rule `{}`\n  healthy: {healthy_verdict:?}\n  faulted: {faulted_verdict:?}",
                                        decided.by
                                    ));
                                }
                            }
                            other @ (Evaluation::Partial { .. }
                            | Evaluation::NotFound(_)
                            | Evaluation::Deleted(_)
                            | Evaluation::Failed(_)) => {
                                return Err(format!(
                                    "best-effort fault degraded Complete evaluation at pos={pos} (level={:?}) to {other:?}",
                                    case.level
                                ));
                            }
                        }
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn absent_stake_faults_never_enter_fail_open_defaults_or_turn_complete_partial() {
    let harness = Arc::new(FaultHarness::new());
    let absent_nodes =
        crate::hydration::nodes_matching_stake(|s| matches!(s, crate::hydration::Stake::Absent(_)));

    check_async_prop(
        "absent_stake_faults_never_enter_fail_open_defaults_or_turn_complete_partial",
        80,
        AbsentCase::generate,
        |case| {
            let harness = Arc::clone(&harness);
            async move {
                let tweets: Vec<(u64, Option<u64>)> =
                    case.tweet_ids.iter().map(|&id| (id, None)).collect();
                let merge = if thrift_level_for(case.level).is_some() {
                    RetweetMerge::Merged
                } else {
                    RetweetMerge::Unmerged
                };
                let healthy_evals = harness
                    .evaluate_world(&case.healthy, case.level, &tweets, merge, &mut NoTrace)
                    .await;
                let mut faulted_world = case.healthy.clone();
                faulted_world.faults = case.faults.clone();
                let faulted_evals = harness
                    .evaluate_world(&faulted_world, case.level, &tweets, merge, &mut NoTrace)
                    .await;

                if healthy_evals.len() != tweets.len() || faulted_evals.len() != tweets.len() {
                    return Err(format!(
                        "absent-stake eval count mismatch: healthy={}, faulted={}, expected={}",
                        healthy_evals.len(),
                        faulted_evals.len(),
                        tweets.len()
                    ));
                }

                for (pos, (healthy, faulted)) in
                    healthy_evals.iter().zip(&faulted_evals).enumerate()
                {
                    if healthy.key() != faulted.key() {
                        return Err(format!(
                            "absent-stake eval key mismatch at pos={pos}: healthy={:?}, faulted={:?}",
                            healthy.key(),
                            faulted.key()
                        ));
                    }
                    let leaked = faulted
                        .evaluation
                        .fail_open_defaults()
                        .intersection(absent_nodes);
                    if !leaked.is_empty() {
                        return Err(format!(
                            "Absent node leaked into fail_open_defaults at pos={pos}: {leaked:?}"
                        ));
                    }
                    if matches!(healthy.evaluation, Evaluation::Complete { .. })
                        && !matches!(faulted.evaluation, Evaluation::Complete { .. })
                    {
                        return Err(format!(
                            "Absent node fault turned Complete into {:?} at pos={pos}",
                            faulted.evaluation
                        ));
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn filter_tweets_and_evaluate_tweets_stay_consistent_modulo_wire_projection() {
    let harness = Arc::new(FaultHarness::new());
    check_async_prop(
        "filter_tweets_and_evaluate_tweets_stay_consistent_modulo_wire_projection",
        100,
        |rng| {
            let mut case = FaultCase::generate(rng, &both_rpc_levels(), false);
            for tweet in &mut case.world.tweets {
                tweet.source_tweet_id = None;
                tweet.source_user_id = None;
            }
            case.world.viewer.client = crate::models::viewer::Client::MacApp;
            case
        },
        |case| {
            let harness = Arc::clone(&harness);
            async move {
                let eval_outcomes = harness
                    .evaluate_world(
                        &case.world,
                        case.level,
                        &case.tweets,
                        RetweetMerge::Unmerged,
                        &mut NoTrace,
                    )
                    .await;

                harness.sources.set(case.world.build_sources());
                let ft_resp = harness
                    .filter_tweets
                    .handle(Request::new(vf_pb::VisibilityFilterRequest {
                        safety_level: proto_level_for(case.level).unwrap().into(),
                        viewer_id: case.world.viewer.id,
                        country_code: case.world.viewer.country.clone(),
                        tweets: case
                            .tweets
                            .iter()
                            .map(|&(tid, _)| vf_pb::TweetInput {
                                tweet_id: tid,
                                author_id: None,
                            })
                            .collect(),
                    }))
                    .await
                    .unwrap()
                    .into_inner()
                    .results;

                harness.sources.set(case.world.build_sources());
                let mut et_req = Request::new(vf_pb::EvaluateTweetsRequest {
                    safety_level: thrift_level_for(case.level).unwrap(),
                    viewer_id: case.world.viewer.id,
                    tweets: case
                        .tweets
                        .iter()
                        .map(|&(tid, _)| tweet_data(tid, None))
                        .collect(),
                });
                let ctx = case
                    .world
                    .viewer
                    .client
                    .context(case.world.viewer.id, case.world.viewer.country.as_deref());
                et_req.metadata_mut().insert(
                    "twittercontext",
                    xai_twittercontext::hydrate_twitter_context(&ctx).unwrap(),
                );
                let et_resp = harness
                    .evaluate_tweets
                    .handle(et_req)
                    .await
                    .unwrap()
                    .into_inner()
                    .results;

                for i in 0..case.tweets.len() {
                    let eval = &eval_outcomes[i].evaluation;
                    let ft_kind = ft_resp[i].action.and_then(|a| a.kind);
                    let et_out = et_resp[i].outcome.as_ref().unwrap();
                    let (expected_ft_action, _) = treatment::proto_action(eval.verdict());
                    if ft_kind != expected_ft_action.kind {
                        return Err(format!(
                            "FilterTweets wire action disagreed with Evaluation at {i}: {ft_kind:?} vs {:?}",
                            expected_ft_action.kind
                        ));
                    }
                    match eval {
                        Evaluation::Partial { .. } | Evaluation::Failed(_) => {
                            if !matches!(et_out, Outcome::Failed(_)) {
                                return Err(format!(
                                    "EvaluateTweets must send Failed for {eval:?}, got {et_out:?}"
                                ));
                            }
                        }
                        Evaluation::NotFound(_) | Evaluation::Deleted(_) => {
                            let Outcome::ResultStateThriftCompact(bytes) = et_out else {
                                return Err(format!(
                                    "EvaluateTweets must send NotFound state for {eval:?}, got {et_out:?}"
                                ));
                            };
                            let state: TweetFieldsResultState =
                                xai_x_thrift::deserialize_compact(bytes).unwrap();
                            if !matches!(state, TweetFieldsResultState::NotFound(_)) {
                                return Err(format!(
                                    "expected Thrift NotFound for {eval:?}, got {state:?}"
                                ));
                            }
                            if !matches!(ft_kind, Some(vf_pb::action::Kind::Drop(_))) {
                                return Err(format!(
                                    "FilterTweets must Drop for {eval:?}, got {ft_kind:?}"
                                ));
                            }
                        }
                        Evaluation::Complete { verdict, .. } => {
                            let Outcome::ResultStateThriftCompact(bytes) = et_out else {
                                return Err(format!(
                                    "EvaluateTweets must send ResultState for Complete, got {et_out:?}"
                                ));
                            };
                            let state: TweetFieldsResultState =
                                xai_x_thrift::deserialize_compact(bytes).unwrap();
                            match (verdict, &state, ft_kind) {
                                (
                                    Verdict::Withheld(_),
                                    TweetFieldsResultState::Filtered(_),
                                    Some(vf_pb::action::Kind::Drop(_)),
                                ) => {}
                                (
                                    Verdict::Shown { media: Some(_), .. },
                                    TweetFieldsResultState::Found(_),
                                    Some(vf_pb::action::Kind::Interstitial(_)),
                                ) => {}
                                (
                                    Verdict::Shown { media: None, .. } | Verdict::Fosnr(_),
                                    TweetFieldsResultState::Found(_),
                                    Some(vf_pb::action::Kind::Allow(_)),
                                ) => {}
                                _ => {
                                    return Err(format!(
                                        "FilterTweets vs EvaluateTweets projection mismatch at {i}:\n  verdict: {verdict:?}\n  et: {state:?}\n  ft: {ft_kind:?}"
                                    ));
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}
