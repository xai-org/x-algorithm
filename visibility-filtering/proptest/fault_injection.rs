use super::world::{
    FaultKind, FaultSpec, WorldHarness, WorldSpec, absent_fetchers, best_effort_fetchers,
    both_rpc_levels, post_levels, proto_level_for, thrift_level_for,
};
use super::{Rng, Shrink, check_async_prop, shrink_vec};
use crate::clients::socialgraph_client::Graph;
use crate::hydration::{Stake, nodes_matching_stake};
use crate::metrics::Metrics;
use crate::models::viewer::Client;
use crate::models::{
    Evaluation, EvaluationKey, Placement, RequestViewer, RetweetMerge, TweetId, Verdict,
    Withholding,
};
use crate::post_evaluator::NoTrace;
use crate::result_label::{filter_label, state_label};
use crate::rules::{ACCEPTED_BEST_EFFORT_READS, QuoteEntries, SafetyLevel};
use crate::treatment;
use std::sync::Arc;
use vf_pb::tweet_evaluation::Outcome;
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::action::Action as ThriftAction;
use xai_x_thrift::safety_result::FilteredReason as ThriftFilteredReason;
use xai_x_thrift::tweet_service::TweetFieldsResultState;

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
        let len = rng.range_usize(1, 6);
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
        for i in 0..self.tweets.len() {
            if self.tweets[i].1.is_some() {
                let mut tweets = self.tweets.clone();
                tweets[i].1 = None;
                out.push(Self {
                    tweets,
                    ..self.clone()
                });
            }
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
struct CrossRpcCase(FaultCase);

impl CrossRpcCase {
    fn generate(rng: &mut Rng) -> Self {
        let mut case = FaultCase::generate(rng, &both_rpc_levels(), false);
        for tweet in &mut case.world.tweets {
            tweet.source_tweet_id = None;
            tweet.source_user_id = None;
        }
        case.world.viewer.client = Client::MacApp;
        Self(case)
    }
}

impl Shrink for CrossRpcCase {
    fn shrink(&self) -> Vec<Self> {
        self.0
            .shrink()
            .into_iter()
            .filter(|candidate| {
                candidate.world.viewer.client == Client::MacApp
                    && candidate
                        .world
                        .tweets
                        .iter()
                        .all(|t| t.source_tweet_id.is_none())
            })
            .map(Self)
            .collect()
    }
}

#[derive(Clone, Debug)]
struct BestEffortCase {
    healthy: WorldSpec,
    faults: FaultSpec,
    level: SafetyLevel,
    tweets: Vec<(u64, Option<u64>)>,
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
        if rng.weighted(1, 2) && !healthy.authors.is_empty() {
            faults.missing_graphs.push(Graph::Follows);
        }
        let best_effort_viewer_edges = match level {
            SafetyLevel::TimelineHomeHydration
            | SafetyLevel::TimelineHomePromotedHydration
            | SafetyLevel::DesTweetDetail => true,
            SafetyLevel::FilterAll
            | SafetyLevel::TimelineHome
            | SafetyLevel::TimelineHomeRecommendations
            | SafetyLevel::ImmersiveExpandedRecommendations
            | SafetyLevel::QuotedTweetRules
            | SafetyLevel::NotificationsFollow
            | SafetyLevel::NotificationsWriterV2
            | SafetyLevel::SearchTop
            | SafetyLevel::SearchLatest
            | SafetyLevel::SearchPhoto
            | SafetyLevel::SearchVideo => false,
        };
        if best_effort_viewer_edges && rng.weighted(1, 2) {
            let graph = if rng.bool() {
                Graph::Follows
            } else {
                Graph::Blocks
            };
            if rng.bool() {
                faults.failed_graphs.push(graph);
            } else {
                faults.hung_graphs.push(graph);
            }
        }
        let pool = healthy.tweet_ids();
        let len = rng.range_usize(1, 4);
        let allow_quotes = thrift_level_for(level).is_some();
        let mut tweets = Vec::with_capacity(len + 1);
        for _ in 0..len {
            let tid = *rng.choose(&pool);
            let outer = if allow_quotes && rng.weighted(1, 3) {
                Some(*rng.choose(&pool))
            } else {
                None
            };
            if let Some(outer_id) = outer
                && !tweets.contains(&(outer_id, None))
            {
                tweets.push((outer_id, None));
            }
            tweets.push((tid, outer));
        }
        Self {
            healthy,
            faults,
            level,
            tweets,
        }
    }
}

impl Shrink for BestEffortCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for tweets in shrink_vec(&self.tweets, 1) {
            out.push(Self {
                tweets,
                ..self.clone()
            });
        }
        for i in 0..self.tweets.len() {
            if self.tweets[i].1.is_some() {
                let mut tweets = self.tweets.clone();
                tweets[i].1 = None;
                out.push(Self {
                    tweets,
                    ..self.clone()
                });
            }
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
    let harness = Arc::new(WorldHarness::new());

    let empty_world = WorldSpec::generate(&mut Rng::new(0), true);
    assert!(
        harness
            .evaluate_tweets(&empty_world, SafetyLevel::TimelineHomeHydration, &[])
            .await
            .is_empty()
    );
    assert!(
        harness
            .filter_tweets(&empty_world, SafetyLevel::TimelineHome, &[])
            .await
            .is_empty()
    );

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
                    .map(|&(tid, outer)| EvaluationKey {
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
                    let resp_outcomes = harness
                        .evaluate_tweets(&case.world, case.level, &case.tweets)
                        .await;
                    if resp_outcomes.len() != case.tweets.len() {
                        return Err(format!(
                            "EvaluateTweets result count mismatch: {} vs {}",
                            resp_outcomes.len(),
                            case.tweets.len()
                        ));
                    }
                    let ctx = case
                        .world
                        .viewer
                        .client
                        .context(case.world.viewer.id, case.world.viewer.country.as_deref());
                    let viewer = RequestViewer::with_context(case.world.viewer.id, Some(ctx));
                    let metrics = Metrics::none();
                    for (pos, ((&(_, outer), expected), got_outcome)) in case
                        .tweets
                        .iter()
                        .zip(&outcomes)
                        .zip(&resp_outcomes)
                        .enumerate()
                    {
                        if outer.is_some()
                            && matches!(case.level.spec().quote_entries(), QuoteEntries::NotJudged)
                        {
                            if !matches!(got_outcome, Outcome::NotEvaluated(_)) {
                                return Err(format!(
                                    "EvaluateTweets order/quote mismatch at pos={pos}: expected NotEvaluated, got {got_outcome:?}"
                                ));
                            }
                            continue;
                        }
                        if let Some(rerendered) = expected.rerendered() {
                            let expected_outcome = treatment::rerendered_outcome(rerendered);
                            if got_outcome != &expected_outcome {
                                return Err(format!(
                                    "EvaluateTweets rerendered quote mismatch at pos={pos}: expected {expected_outcome:?}, got {got_outcome:?}"
                                ));
                            }
                            continue;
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
                    let standalone: Vec<(u64, Option<u64>)> =
                        case.tweets.iter().map(|&(tid, _)| (tid, None)).collect();
                    let ft_outcomes = harness
                        .evaluate_world(
                            &case.world,
                            case.level,
                            &standalone,
                            RetweetMerge::Unmerged,
                            &mut NoTrace,
                        )
                        .await;
                    let resp = harness
                        .filter_tweets(&case.world, case.level, &case.tweets)
                        .await;
                    if resp.len() != ft_outcomes.len() {
                        return Err(format!(
                            "FilterTweets count mismatch: {} vs {}",
                            resp.len(),
                            ft_outcomes.len()
                        ));
                    }
                    for (pos, (expected, got)) in ft_outcomes.iter().zip(&resp).enumerate() {
                        if got.tweet_id != expected.tweet_id.0 {
                            return Err(format!(
                                "FilterTweets order mismatch at pos={pos}: got {} vs exp {}",
                                got.tweet_id, expected.tweet_id.0
                            ));
                        }
                        let (exp_action, exp_reason) =
                            treatment::proto_action(expected.evaluation.verdict());
                        if got.action.is_none() || got.action != Some(exp_action) {
                            return Err(format!(
                                "FilterTweets action mismatch at pos={pos}: got {:?} vs exp {:?}",
                                got.action,
                                Some(exp_action)
                            ));
                        }
                        if got.filtered_reason != exp_reason {
                            return Err(format!(
                                "FilterTweets filtered_reason mismatch at pos={pos}: got {:?} vs exp {exp_reason:?}",
                                got.filtered_reason
                            ));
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
async fn best_effort_faults_never_partial_or_unresolve_and_respect_fail_open_direction() {
    let harness = Arc::new(WorldHarness::new());
    check_async_prop(
        "best_effort_faults_never_partial_or_unresolve_and_respect_fail_open_direction",
        100,
        BestEffortCase::generate,
        |case| {
            let harness = Arc::clone(&harness);
            async move {
                let merge = if thrift_level_for(case.level).is_some() {
                    RetweetMerge::Merged
                } else {
                    RetweetMerge::Unmerged
                };
                let healthy_evals = harness
                    .evaluate_world(&case.healthy, case.level, &case.tweets, merge, &mut NoTrace)
                    .await;
                let mut faulted_world = case.healthy.clone();
                faulted_world.faults = case.faults.clone();
                let faulted_evals = harness
                    .evaluate_world(&faulted_world, case.level, &case.tweets, merge, &mut NoTrace)
                    .await;

                if healthy_evals.len() != case.tweets.len()
                    || faulted_evals.len() != case.tweets.len()
                {
                    return Err(format!(
                        "best-effort eval count mismatch: healthy={}, faulted={}, expected={}",
                        healthy_evals.len(),
                        faulted_evals.len(),
                        case.tweets.len()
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
                                if let (
                                    Verdict::Shown {
                                        label_interstitial: healthy_interstitial,
                                        media: healthy_media,
                                        ..
                                    },
                                    Verdict::Shown {
                                        label_interstitial: faulted_interstitial,
                                        media: faulted_media,
                                        ..
                                    },
                                ) = (healthy_verdict, faulted_verdict)
                                {
                                    for (was_empty, added) in [
                                        (
                                            healthy_interstitial.is_none(),
                                            faulted_interstitial.as_ref().map(|d| d.by),
                                        ),
                                        (
                                            healthy_media.is_none(),
                                            faulted_media.as_ref().map(|d| d.by),
                                        ),
                                    ] {
                                        if was_empty
                                            && let Some(by) = added
                                            && !ACCEPTED_BEST_EFFORT_READS
                                                .iter()
                                                .any(|&(accepted, _, _)| accepted == by)
                                        {
                                            return Err(format!(
                                                "best-effort fault added blur/interstitial on a shown post at pos={pos} with undocumented rule `{by}`\n  healthy: {healthy_verdict:?}\n  faulted: {faulted_verdict:?}"
                                            ));
                                        }
                                    }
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
    let harness = Arc::new(WorldHarness::new());
    let absent_nodes = nodes_matching_stake(|s| matches!(s, Stake::Absent(_)));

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
    let harness = Arc::new(WorldHarness::new());
    check_async_prop(
        "filter_tweets_and_evaluate_tweets_stay_consistent_modulo_wire_projection",
        100,
        CrossRpcCase::generate,
        |CrossRpcCase(case)| {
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
                let ft_resp = harness
                    .filter_tweets(&case.world, case.level, &case.tweets)
                    .await;
                let et_resp = harness
                    .evaluate_tweets(&case.world, case.level, &case.tweets)
                    .await;

                for i in 0..case.tweets.len() {
                    let eval = &eval_outcomes[i].evaluation;
                    let ft_row = &ft_resp[i];
                    let ft_kind = ft_row.action.and_then(|a| a.kind);
                    let et_out = &et_resp[i];
                    let (expected_ft_action, expected_ft_reason) =
                        treatment::proto_action(eval.verdict());
                    if ft_row.action != Some(expected_ft_action) {
                        return Err(format!(
                            "FilterTweets wire action disagreed with Evaluation at {i}: {:?} vs {:?}",
                            ft_row.action,
                            Some(expected_ft_action)
                        ));
                    }
                    if ft_row.filtered_reason != expected_ft_reason {
                        return Err(format!(
                            "FilterTweets filtered_reason disagreed with Evaluation at {i}: {:?} vs {expected_ft_reason:?}",
                            ft_row.filtered_reason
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
                            if filter_label(ft_row).1 != "unspecified_reason" {
                                return Err(format!(
                                    "FilterTweets must send unspecified_reason for {eval:?}, got {:?}",
                                    ft_row.filtered_reason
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
                                    Verdict::Withheld(decided),
                                    TweetFieldsResultState::Filtered(filtered),
                                    Some(vf_pb::action::Kind::Drop(_)),
                                ) => {
                                    let ft_reason = filter_label(ft_row).1;
                                    match &decided.value {
                                        Withholding::Tombstone(_) => {
                                            if ft_reason != "unspecified_reason" {
                                                return Err(format!(
                                                    "Tombstone must project to unspecified_reason on FilterTweets, got {ft_reason}"
                                                ));
                                            }
                                            if !matches!(
                                                &filtered.reason,
                                                ThriftFilteredReason::SafetyResult(sr)
                                                    if matches!(sr.action, ThriftAction::Tombstone(_))
                                            ) {
                                                return Err(format!(
                                                    "Tombstone must project to Thrift Tombstone on EvaluateTweets, got {:?}",
                                                    filtered.reason
                                                ));
                                            }
                                        }
                                        Withholding::Drop(_) => {
                                            #[expect(
                                                clippy::wildcard_enum_match_arm,
                                                reason = "FilteredReason is a generated Thrift union; every non-SafetyResult arm is a legacy drop"
                                            )]
                                            match &filtered.reason {
                                                ThriftFilteredReason::SafetyResult(sr) => {
                                                    if !matches!(sr.action, ThriftAction::Drop(_)) {
                                                        return Err(format!(
                                                            "Drop must project to Thrift Drop on EvaluateTweets, got {:?}",
                                                            sr.action
                                                        ));
                                                    }
                                                }
                                                _ => {
                                                    let et_reason = state_label(&state).1;
                                                    if et_reason != ft_reason {
                                                        return Err(format!(
                                                            "FilterTweets vs EvaluateTweets drop reason mismatch at {i}: ft={ft_reason} vs et={et_reason}"
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                (
                                    Verdict::Shown { media: Some(_), .. },
                                    TweetFieldsResultState::Found(found),
                                    Some(vf_pb::action::Kind::Interstitial(_)),
                                ) => {
                                    if found.suppress_reason.is_none() {
                                        return Err(format!(
                                            "EvaluateTweets omitted suppress_reason for media restriction at {i}"
                                        ));
                                    }
                                    if filter_label(ft_row).1 != "contain_nsfw_media" {
                                        return Err(format!(
                                            "FilterTweets Interstitial must send contain_nsfw_media at {i}, got {:?}",
                                            ft_row.filtered_reason
                                        ));
                                    }
                                }
                                (
                                    Verdict::Shown { media: None, .. } | Verdict::Fosnr(_),
                                    TweetFieldsResultState::Found(_),
                                    Some(vf_pb::action::Kind::Allow(_)),
                                ) => {
                                    if ft_row.filtered_reason.is_some() {
                                        return Err(format!(
                                            "FilterTweets Allow must not carry filtered_reason at {i}, got {:?}",
                                            ft_row.filtered_reason
                                        ));
                                    }
                                }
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
