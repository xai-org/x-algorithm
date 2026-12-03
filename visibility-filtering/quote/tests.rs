use super::*;
use crate::clients::socialgraph_client::{EdgeFrom, EdgeQuery, Graph};
use crate::evaluate_tweets::EntryComparator;
use crate::hydration::fallback_cache::FallbackCaches;
use crate::hydration::sources::Source;
use crate::hydration::sources::{suspended, Fault, InMemorySources};
use crate::hydration::tweet_fallback_cache;
use crate::hydration::Relation;
use crate::metrics::families::{PHASE_LATENCY_MS, VERDICTS};
use crate::metrics::{Metrics, Recording};
use crate::models::{RequestViewer, TweetId};
use crate::rules::RuleEngine;
use crate::scenario::{tweet_data, Wire};
use crate::treatment;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::time::{timeout, Instant};
use vf_pb::tweet_evaluation::Outcome;
use xai_core_entities::entities::{GizmoduckUser, GizmoduckUserResult, Safety, UserResponseState};
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::safety_level::SafetyLevel as ThriftLevel;

const QUOTE_PAIRS: (Relation, Source) = (Relation::QuoteOuter, Source::Flock);

const VIEWER: u64 = 50;
const QUOTED_AUTHOR: u64 = 20;
const QUOTING_AUTHOR: u64 = 30;
const INNER: u64 = 1;
const OUTER: u64 = 9;

struct Captured(UnboundedSender<Passes>);

impl EntryComparator for Captured {
    fn compare(
        &self,
        _: &RequestViewer,
        _: SafetyLevel,
        _: &[PostEvaluation],
        quote_passes: &Passes,
    ) {
        self.0.send(quote_passes.clone()).unwrap();
    }
}

struct Served {
    level: ThriftLevel,
    wire: Wire,
    compared: UnboundedReceiver<Passes>,
    recording: Arc<Recording>,
}

impl Served {
    fn new(world: Arc<InMemorySources>, caches: FallbackCaches, quote_pass: QuotePassMode) -> Self {
        let (captured, compared) = unbounded_channel();
        let (metrics, recording) = Metrics::recording();
        let wire = Wire::serving(
            world,
            caches,
            Some(Box::new(Captured(captured))),
            quote_pass,
            metrics,
        );
        Self {
            level: ThriftLevel::TIMELINE_HOME_HYDRATION,
            wire,
            compared,
            recording,
        }
    }

    async fn outcomes(
        &self,
        viewer_id: Option<u64>,
        tweets: Vec<vf_pb::TweetData>,
    ) -> Vec<Outcome> {
        self.wire
            .send(vf_pb::EvaluateTweetsRequest {
                safety_level: self.level.0,
                viewer_id,
                tweets,
            })
            .await
            .unwrap()
    }

    async fn compared(&mut self) -> Passes {
        timeout(Duration::from_secs(5), self.compared.recv())
            .await
            .expect("the comparator hears of every request")
            .unwrap()
    }

    async fn serve(
        &mut self,
        viewer_id: Option<u64>,
        tweets: Vec<vf_pb::TweetData>,
    ) -> (Vec<Outcome>, Vec<QuotePass>) {
        let outcomes = self.outcomes(viewer_id, tweets).await;
        (outcomes, self.compared().await.ran().to_vec())
    }
}

fn author(safety: Safety) -> GizmoduckUserResult {
    GizmoduckUserResult {
        user: Some(GizmoduckUser {
            safety,
            ..Default::default()
        }),
        response_state: Some(UserResponseState::Found),
    }
}

fn protected() -> GizmoduckUserResult {
    author(Safety {
        is_protected: true,
        ..Default::default()
    })
}

fn world() -> InMemorySources {
    outer_that_quotes_no_post().quote(OUTER, INNER, QUOTED_AUTHOR)
}

fn outer_that_quotes_no_post() -> InMemorySources {
    InMemorySources::default()
        .tweet(INNER, QUOTED_AUTHOR)
        .tweet(OUTER, QUOTING_AUTHOR)
        .authors(&[QUOTED_AUTHOR, QUOTING_AUTHOR])
}

fn deleted_inner() -> InMemorySources {
    InMemorySources::default()
        .tweet(OUTER, QUOTING_AUTHOR)
        .quote(OUTER, INNER, QUOTED_AUTHOR)
        .authors(&[QUOTED_AUTHOR, QUOTING_AUTHOR])
}

fn live_inner_of_a_not_found_author() -> InMemorySources {
    InMemorySources::default()
        .tweet(INNER, QUOTED_AUTHOR)
        .tweet(OUTER, QUOTING_AUTHOR)
        .quote(OUTER, INNER, QUOTED_AUTHOR)
        .authors(&[QUOTING_AUTHOR])
}

fn quote_with_outer() -> Vec<vf_pb::TweetData> {
    vec![tweet_data(OUTER, None), tweet_data(INNER, Some(OUTER))]
}

async fn serve(
    world: Arc<InMemorySources>,
    mode: QuotePassMode,
    viewer_id: Option<u64>,
    tweets: Vec<vf_pb::TweetData>,
) -> (Vec<Outcome>, Vec<QuotePass>) {
    Served::new(world, FallbackCaches::default(), mode)
        .serve(viewer_id, tweets)
        .await
}

fn dropped(rule: &str, reason: RerenderReason) -> PassOutcome {
    PassOutcome::Dropped(Rerendered {
        by: RuleId::of_rule_name(rule).unwrap(),
        reason,
    })
}

fn erased_drop() -> PassOutcome {
    dropped(
        "erased_author/drop/inactive",
        RerenderReason::AuthorDeactivated,
    )
}

struct PassCase {
    name: &'static str,
    viewer_id: Option<u64>,
    world: InMemorySources,
    tweets: Vec<vf_pb::TweetData>,
    outcome: PassOutcome,
}

fn case(name: &'static str, world: InMemorySources, outcome: PassOutcome) -> PassCase {
    PassCase {
        name,
        viewer_id: Some(VIEWER),
        world,
        tweets: quote_with_outer(),
        outcome,
    }
}

fn pass_cases() -> Vec<PassCase> {
    let deactivated = Safety {
        deactivated: true,
        ..Default::default()
    };
    let erased = Safety {
        erased: true,
        ..Default::default()
    };
    let offboarded = Safety {
        offboarded: true,
        ..Default::default()
    };
    vec![
        case("passed", world(), PassOutcome::Passed),
        case(
            "deactivated",
            world().user(QUOTED_AUTHOR, author(deactivated.clone())),
            dropped("deactivated_author/drop", RerenderReason::AuthorDeactivated),
        ),
        case(
            "erased",
            world().user(QUOTED_AUTHOR, author(erased)),
            dropped(
                "erased_author/drop/inactive",
                RerenderReason::AuthorDeactivated,
            ),
        ),
        case(
            "offboarded",
            world().user(QUOTED_AUTHOR, author(offboarded)),
            dropped(
                "offboarded_author/drop/inactive",
                RerenderReason::AuthorInactive,
            ),
        ),
        case(
            "suspended",
            world().user(QUOTED_AUTHOR, suspended()),
            dropped("suspended_author/drop", RerenderReason::AuthorSuspended),
        ),
        case(
            "quoted author blocks quoting author",
            world().edge(Graph::Blocks, QUOTED_AUTHOR, QUOTING_AUTHOR),
            dropped(
                "quoted_author_blocks_quoting_author/drop/author_block_viewer",
                RerenderReason::AuthorBlocksViewer,
            ),
        ),
        case(
            "viewer blocks author",
            world().edge(Graph::Blocks, VIEWER, QUOTED_AUTHOR),
            dropped("viewer_blocks_author/drop", RerenderReason::Unspecified),
        ),
        case(
            "viewer mutes author",
            world().edge(Graph::Mutes, VIEWER, QUOTED_AUTHOR),
            dropped(
                "quoted_viewer_mutes_author_not_following/drop",
                RerenderReason::Unspecified,
            ),
        ),
        case(
            "protected",
            world().user(QUOTED_AUTHOR, protected()),
            dropped(
                "protected_quoted_author/drop",
                RerenderReason::AuthorProtected,
            ),
        ),
        case(
            "retweet outer whose share names no source author",
            InMemorySources::default()
                .tweet(INNER, QUOTED_AUTHOR)
                .retweet(OUTER, QUOTING_AUTHOR, 3, None)
                .tweet(3, 40)
                .quote(3, INNER, QUOTED_AUTHOR)
                .authors(&[QUOTED_AUTHOR, QUOTING_AUTHOR, 40])
                .edge(Graph::Blocks, QUOTED_AUTHOR, QUOTING_AUTHOR),
            PassOutcome::FailedOpen,
        ),
        case(
            "retweet of a quote drops when the quoted author is suspended",
            InMemorySources::default()
                .tweet(INNER, QUOTED_AUTHOR)
                .retweet(OUTER, QUOTING_AUTHOR, 3, Some(40))
                .tweet(3, 40)
                .quote(3, INNER, QUOTED_AUTHOR)
                .authors(&[QUOTING_AUTHOR, 40])
                .user(QUOTED_AUTHOR, suspended()),
            dropped("suspended_author/drop", RerenderReason::AuthorSuspended),
        ),
        case(
            "retweet of a note tweet whose source quotes no post",
            InMemorySources::default()
                .tweet(INNER, QUOTED_AUTHOR)
                .retweet(OUTER, QUOTING_AUTHOR, 3, Some(40))
                .tweet(3, 40)
                .authors(&[QUOTING_AUTHOR, 40])
                .user(QUOTED_AUTHOR, suspended()),
            PassOutcome::Unquoted,
        ),
        case(
            "outer withheld",
            world().user(QUOTING_AUTHOR, suspended()),
            PassOutcome::OuterWithheld,
        ),
        case(
            "outer not found",
            InMemorySources::default()
                .tweet(INNER, QUOTED_AUTHOR)
                .authors(&[QUOTED_AUTHOR]),
            PassOutcome::OuterWithheld,
        ),
        case(
            "outer failed",
            world().fail_key(Source::TesPureCoreData, OUTER),
            PassOutcome::OuterWithheld,
        ),
        PassCase {
            tweets: vec![tweet_data(INNER, Some(OUTER))],
            ..case(
                "outer absent",
                world().user(QUOTED_AUTHOR, suspended()),
                PassOutcome::OuterAbsent,
            )
        },
        case(
            "outer quotes no post, as a note tweet's outer does",
            outer_that_quotes_no_post().user(QUOTED_AUTHOR, suspended()),
            PassOutcome::Unquoted,
        ),
        case(
            "outer quotes another post",
            outer_that_quotes_no_post()
                .quote(OUTER, INNER + 1, QUOTED_AUTHOR)
                .user(QUOTED_AUTHOR, suspended()),
            PassOutcome::Unquoted,
        ),
        case(
            "inner deleted",
            InMemorySources::default()
                .tweet(OUTER, QUOTING_AUTHOR)
                .tweet_features(
                    OUTER,
                    crate::models::TweetFeatures {
                        quoted_tweet_id: NonZeroU64::new(INNER),
                        ..Default::default()
                    },
                )
                .authors(&[QUOTING_AUTHOR]),
            PassOutcome::InnerUnresolved,
        ),
        case(
            "deleted inner whose author blocks the quoting author",
            deleted_inner().edge(Graph::Blocks, QUOTED_AUTHOR, QUOTING_AUTHOR),
            dropped(
                "quoted_author_blocks_quoting_author/drop/author_block_viewer",
                RerenderReason::AuthorBlocksViewer,
            ),
        ),
        case(
            "deleted inner of a deactivated author",
            deleted_inner().user(QUOTED_AUTHOR, author(deactivated)),
            dropped("deactivated_author/drop", RerenderReason::AuthorDeactivated),
        ),
        case(
            "deleted inner of a protected author",
            deleted_inner().user(QUOTED_AUTHOR, protected()),
            dropped(
                "protected_quoted_author/drop",
                RerenderReason::AuthorProtected,
            ),
        ),
        case(
            "deleted inner whose author level 65 does not drop",
            deleted_inner(),
            PassOutcome::InnerUnresolved,
        ),
        case(
            "deleted inner of a not-found author",
            InMemorySources::default()
                .tweet(OUTER, QUOTING_AUTHOR)
                .quote(OUTER, INNER, QUOTED_AUTHOR)
                .authors(&[QUOTING_AUTHOR]),
            erased_drop(),
        ),
        case(
            "live inner of a not-found author",
            live_inner_of_a_not_found_author(),
            erased_drop(),
        ),
        case(
            "live inner of a soft user",
            world().user(
                QUOTED_AUTHOR,
                GizmoduckUserResult {
                    user: None,
                    response_state: Some(UserResponseState::SoftUser),
                },
            ),
            erased_drop(),
        ),
        case(
            "deleted inner whose author lookup failed",
            deleted_inner().fail_key(Source::GizmoduckAuthor, QUOTED_AUTHOR),
            PassOutcome::FailedOpen,
        ),
        case(
            "live inner whose author lookup failed",
            world().fail_key(Source::GizmoduckAuthor, QUOTED_AUTHOR),
            PassOutcome::InnerUnresolved,
        ),
        case(
            "deleted inner whose outer's quoted tweet lookup failed",
            deleted_inner()
                .edge(Graph::Blocks, QUOTED_AUTHOR, QUOTING_AUTHOR)
                .fault(Source::TesQuotedTweet, Fault::Fails),
            PassOutcome::FailedOpen,
        ),
        case(
            "block pair edge failed",
            world()
                .user(QUOTED_AUTHOR, protected())
                .edge(Graph::Follows, QUOTING_AUTHOR, QUOTED_AUTHOR)
                .fault(QUOTE_PAIRS, Fault::Fails),
            PassOutcome::FailedOpen,
        ),
        PassCase {
            viewer_id: None,
            ..case(
                "follow pair edge failed for a protected author the quoting author follows",
                world()
                    .user(QUOTED_AUTHOR, protected())
                    .edge(Graph::Follows, QUOTING_AUTHOR, QUOTED_AUTHOR)
                    .fail_graph(Graph::Follows),
                PassOutcome::FailedOpen,
            )
        },
    ]
}

#[tokio::test]
async fn the_pass_judges_outer_then_quoted_author_by_every_wired_rule_and_serve_sends_its_drops() {
    let quote = || EvaluationKey {
        tweet_id: TweetId(INNER),
        placement: Placement::InnerQuoted {
            outer: TweetId(OUTER),
        },
    };
    let mut rerendered = vec![];
    for PassCase {
        name,
        viewer_id,
        world,
        tweets,
        outcome,
    } in pass_cases()
    {
        let world = Arc::new(world);
        let (off, no_passes) = serve(
            Arc::clone(&world),
            QuotePassMode::Off,
            viewer_id,
            tweets.clone(),
        )
        .await;
        assert!(no_passes.is_empty(), "{name}");
        assert!(world.starts(QUOTE_PAIRS).is_empty(), "{name}");
        assert!(!world.calls().contains(&Source::TesQuotedTweet), "{name}");
        let (shadow, passes) = serve(
            Arc::clone(&world),
            QuotePassMode::Shadow,
            viewer_id,
            tweets.clone(),
        )
        .await;
        assert_eq!(
            shadow, off,
            "{name}: shadow serves the inner-quoted verdict"
        );
        assert_eq!(
            passes
                .iter()
                .map(|pass| (pass.key, &pass.outcome))
                .collect::<Vec<_>>(),
            [(quote(), &outcome)],
            "{name}"
        );
        let (served, served_passes) = serve(world, QuotePassMode::Serve, viewer_id, tweets).await;
        assert_eq!(served_passes, passes, "{name}");
        let mut expected = off.clone();
        if let (PassOutcome::Dropped(dropped), Some(quote_entry)) = (&outcome, expected.last_mut())
        {
            *quote_entry = treatment::rerendered_outcome(dropped);
        }
        assert_eq!(
            served, expected,
            "{name}: serve sends a drop's re-rendered state, else the inner-quoted verdict"
        );
        if let PassOutcome::Dropped(Rerendered { by, .. }) = outcome {
            rerendered.push(by);
        }
    }
    let undecided: Vec<&str> = RuleEngine::for_tests()
        .wired_rule_names(SafetyLevel::QuotedTweetRules)
        .into_iter()
        .filter(|&rule| !rerendered.contains(&RuleId::of_rule_name(rule).unwrap()))
        .collect();
    assert!(
        undecided.is_empty(),
        "quoted_tweet_rules rules no quote entry rerenders: {undecided:?}"
    );
}

#[tokio::test]
async fn a_level_124_quote_entry_keeps_its_own_verdict_and_runs_no_pass() {
    let world = Arc::new(world().user(QUOTED_AUTHOR, protected()));
    let mut served_by_mode = vec![];
    for mode in [
        QuotePassMode::Off,
        QuotePassMode::Shadow,
        QuotePassMode::Serve,
    ] {
        let mut served = Served::new(Arc::clone(&world), FallbackCaches::default(), mode);
        served.level = ThriftLevel::TIMELINE_HOME_PROMOTED_HYDRATION;
        let outcomes = served.outcomes(Some(VIEWER), quote_with_outer()).await;
        assert!(
            outcomes
                .iter()
                .all(|outcome| matches!(outcome, Outcome::ResultStateThriftCompact(_))),
            "{mode:?}: {outcomes:?}"
        );
        assert_eq!(served.compared().await, Passes::Skipped, "{mode:?}");
        served_by_mode.push(outcomes);
    }
    assert!(world.starts(QUOTE_PAIRS).is_empty());
    assert!(
        served_by_mode.windows(2).all(|pair| pair[0] == pair[1]),
        "{served_by_mode:?}"
    );
}

#[test]
fn a_level_65_drop_rerenders_by_its_rule_identity_whatever_its_name() {
    use crate::models::{DropReason, Withholding};
    use xai_visibility_filtering::models::FilteredReason;
    let author = AuthorJudgement::Judged(Evaluation::complete(Verdict::Withheld(Decided {
        value: Withholding::Drop(DropReason::Legacy(FilteredReason::AuthorIsSuspended)),
        id: RuleId::SuspendedAuthor,
        by: "renamed",
    })));
    assert!(matches!(
        judge(SafetyLevel::TimelineHomeHydration, Some(&author)),
        PassOutcome::Dropped(Rerendered {
            by: RuleId::SuspendedAuthor,
            ..
        })
    ));
}

#[tokio::test]
async fn a_not_found_quoted_author_sends_not_found_for_the_served_inner() {
    use xai_x_thrift::tweet_service::{TweetFieldsResultNotFound, TweetFieldsResultState};
    let (served, _) = serve(
        Arc::new(live_inner_of_a_not_found_author()),
        QuotePassMode::Off,
        Some(VIEWER),
        quote_with_outer(),
    )
    .await;
    assert!(
        matches!(served[0], Outcome::ResultStateThriftCompact(_)),
        "{served:?}"
    );
    let not_found =
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(false, false, None));
    assert_eq!(
        served[1],
        Outcome::ResultStateThriftCompact(
            xai_x_thrift::serialize_compact(&not_found).unwrap().into()
        )
    );
}

#[tokio::test(start_paused = true)]
async fn a_deleted_inner_drops_for_a_protected_author_a_live_quote_already_hydrated() {
    const LIVE_INNER: u64 = 2;
    const LIVE_OUTER: u64 = 8;
    const LIVE_QUOTING_AUTHOR: u64 = 31;
    let world = deleted_inner()
        .tweet(LIVE_INNER, QUOTED_AUTHOR)
        .tweet(LIVE_OUTER, LIVE_QUOTING_AUTHOR)
        .quote(LIVE_OUTER, LIVE_INNER, QUOTED_AUTHOR)
        .authors(&[LIVE_QUOTING_AUTHOR])
        .user(QUOTED_AUTHOR, protected())
        .latency(Source::TesQuotedTweet, Duration::from_millis(10));
    let mut tweets = quote_with_outer();
    tweets.extend([
        tweet_data(LIVE_OUTER, None),
        tweet_data(LIVE_INNER, Some(LIVE_OUTER)),
    ]);
    let (_, passes) = serve(Arc::new(world), QuotePassMode::Shadow, Some(VIEWER), tweets).await;
    let protected_drop = dropped(
        "protected_quoted_author/drop",
        RerenderReason::AuthorProtected,
    );
    assert_eq!(
        passes
            .iter()
            .map(|pass| (pass.key.tweet_id.0, &pass.outcome))
            .collect::<Vec<_>>(),
        [(INNER, &protected_drop), (LIVE_INNER, &protected_drop)]
    );
}

#[tokio::test]
async fn a_deleted_inner_resolves_by_any_outer_that_names_its_author() {
    const NAMING_OUTER: u64 = 12;
    let world = InMemorySources::default()
        .tweet(OUTER, QUOTING_AUTHOR)
        .tweet_features(
            OUTER,
            crate::models::TweetFeatures {
                quoted_tweet_id: NonZeroU64::new(INNER),
                ..Default::default()
            },
        )
        .tweet(NAMING_OUTER, QUOTING_AUTHOR)
        .quote(NAMING_OUTER, INNER, QUOTED_AUTHOR)
        .authors(&[QUOTING_AUTHOR])
        .user(QUOTED_AUTHOR, protected());
    let mut tweets = quote_with_outer();
    tweets.extend([
        tweet_data(NAMING_OUTER, None),
        tweet_data(INNER, Some(NAMING_OUTER)),
    ]);
    let (_, passes) = serve(Arc::new(world), QuotePassMode::Shadow, Some(VIEWER), tweets).await;
    let protected_drop = dropped(
        "protected_quoted_author/drop",
        RerenderReason::AuthorProtected,
    );
    assert_eq!(
        passes
            .iter()
            .map(|pass| (pass.key.placement, &pass.outcome))
            .collect::<Vec<_>>(),
        [OUTER, NAMING_OUTER].map(|outer| (
            Placement::InnerQuoted {
                outer: TweetId(outer)
            },
            &protected_drop
        ))
    );
}

#[tokio::test]
async fn a_post_quoted_by_two_outers_is_unquoted_only_under_the_outer_that_quotes_no_post() {
    const NOTE_OUTER: u64 = OUTER + 1;
    let world = world()
        .tweet(NOTE_OUTER, QUOTING_AUTHOR)
        .user(QUOTED_AUTHOR, suspended());
    let mut tweets = quote_with_outer();
    tweets.extend([
        tweet_data(NOTE_OUTER, None),
        tweet_data(INNER, Some(NOTE_OUTER)),
    ]);
    let (_, passes) = serve(Arc::new(world), QuotePassMode::Serve, Some(VIEWER), tweets).await;
    let under = |outer| Placement::InnerQuoted {
        outer: TweetId(outer),
    };
    assert_eq!(
        passes
            .iter()
            .map(|pass| (pass.key.placement, &pass.outcome))
            .collect::<Vec<_>>(),
        [
            (
                under(OUTER),
                &dropped("suspended_author/drop", RerenderReason::AuthorSuspended)
            ),
            (under(NOTE_OUTER), &PassOutcome::Unquoted),
        ]
    );
}

#[tokio::test]
async fn an_unquoted_entry_records_unquoted_and_skips_level_65_verdicts() {
    for mode in [QuotePassMode::Shadow, QuotePassMode::Serve] {
        let world = Arc::new(outer_that_quotes_no_post().user(QUOTED_AUTHOR, suspended()));
        let mut served = Served::new(Arc::clone(&world), FallbackCaches::default(), mode);
        let (_, passes) = served.serve(Some(VIEWER), quote_with_outer()).await;
        assert_eq!(
            passes.iter().map(|pass| &pass.outcome).collect::<Vec<_>>(),
            [&PassOutcome::Unquoted],
            "{mode:?}"
        );
        let expected_mode: &'static str = mode.into();
        let quote_pass = served.recording.take(&QUOTE_PASS_ENTRIES.family);
        assert!(
            quote_pass.iter().any(|sample| {
                sample.label("outcome") == Some("unquoted")
                    && sample.label("mode") == Some(expected_mode)
                    && sample.value == 1.0
            }),
            "{mode:?}: {quote_pass:?}"
        );
        let level_65_verdicts = served
            .recording
            .take(&VERDICTS.family)
            .into_iter()
            .filter(|sample| sample.label("safety_level") == Some("quoted_tweet_rules"))
            .count();
        assert_eq!(level_65_verdicts, 0, "{mode:?}");
    }
}

#[tokio::test]
async fn a_viewer_who_quotes_a_protected_author_asks_the_follow_as_viewer_and_as_quoting_author() {
    let world = Arc::new(world().user(QUOTED_AUTHOR, protected()).edge(
        Graph::Follows,
        QUOTING_AUTHOR,
        QUOTED_AUTHOR,
    ));
    let (_, passes) = serve(
        Arc::clone(&world),
        QuotePassMode::Shadow,
        Some(QUOTING_AUTHOR),
        quote_with_outer(),
    )
    .await;
    assert_eq!(
        passes.iter().map(|pass| &pass.outcome).collect::<Vec<_>>(),
        [&PassOutcome::Passed]
    );
    let queries: Vec<EdgeQuery> = world.selects().into_iter().flatten().collect();
    assert!(
        queries.iter().any(|query| {
            query.from == EdgeFrom::Viewer
                && query.graph == Graph::Follows
                && query.destination_ids.contains(&QUOTED_AUTHOR)
        }),
        "shared Follows query reuses the viewer's follow lookup for the quoted author: {queries:?}"
    );
    assert!(
        queries.contains(&EdgeQuery {
            from: EdgeFrom::User(QUOTING_AUTHOR),
            ..EdgeQuery::forward(Graph::Follows, vec![QUOTED_AUTHOR])
        }),
        "{queries:?}"
    );
}

#[tokio::test]
async fn a_standalone_batch_emits_no_quote_only_backend_calls() {
    for mode in [QuotePassMode::Shadow, QuotePassMode::Serve] {
        let world = Arc::new(world());
        let mut served = Served::new(Arc::clone(&world), FallbackCaches::default(), mode);
        let outcomes = served
            .outcomes(Some(VIEWER), vec![tweet_data(OUTER, None)])
            .await;
        assert_eq!(outcomes.len(), 1, "{mode:?}");
        assert_eq!(served.compared().await, Passes::Skipped, "{mode:?}");
        assert!(world.starts(QUOTE_PAIRS).is_empty(), "{mode:?}");
        assert!(!world.calls().contains(&Source::TesQuotedTweet), "{mode:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_hung_quote_only_source_caps_at_best_effort_and_fails_open_without_failing_level_82() {
    let world = Arc::new(world().fault(QUOTE_PAIRS, Fault::Hangs));
    let (off, _) = serve(
        Arc::clone(&world),
        QuotePassMode::Off,
        Some(VIEWER),
        quote_with_outer(),
    )
    .await;
    for mode in [QuotePassMode::Shadow, QuotePassMode::Serve] {
        let mut served = Served::new(Arc::clone(&world), FallbackCaches::default(), mode);
        let started = Instant::now();
        let (outcomes, passes) = timeout(
            Duration::from_secs(5),
            served.serve(Some(VIEWER), quote_with_outer()),
        )
        .await
        .expect("best-effort timeout ends the hang");
        assert_eq!(
            started.elapsed(),
            crate::hydration::BEST_EFFORT_HYDRATION_TIMEOUT,
            "{mode:?}: quote-only calls cap at the best-effort timeout"
        );
        assert_eq!(
            outcomes, off,
            "{mode:?}: quote-only failure leaves level 82 complete and serves the inner-quoted verdict"
        );
        assert_eq!(
            passes.iter().map(|pass| &pass.outcome).collect::<Vec<_>>(),
            [&PassOutcome::FailedOpen],
            "{mode:?}"
        );
        let expected_mode: &'static str = mode.into();
        let quote_pass = served.recording.take(&QUOTE_PASS_ENTRIES.family);
        assert!(
            quote_pass.iter().all(|sample| {
                sample.label("rpc") == Some("evaluate_tweets")
                    && sample.label("safety_level") == Some("quoted_tweet_rules")
                    && sample.label("outcome") == Some("failed_open")
                    && sample.label("mode") == Some(expected_mode)
            }),
            "{mode:?}: {quote_pass:?}"
        );
    }
}

#[tokio::test]
async fn a_deleted_inner_under_a_note_tweet_outer_is_unquoted() {
    let world = Arc::new(
        InMemorySources::default()
            .tweet(OUTER, QUOTING_AUTHOR)
            .authors(&[QUOTING_AUTHOR])
            .user(QUOTED_AUTHOR, suspended()),
    );
    let mut served = Served::new(
        Arc::clone(&world),
        FallbackCaches::default(),
        QuotePassMode::Serve,
    );
    let (_, passes) = served.serve(Some(VIEWER), quote_with_outer()).await;
    assert_eq!(
        passes.iter().map(|pass| &pass.outcome).collect::<Vec<_>>(),
        [&PassOutcome::Unquoted]
    );
}

#[tokio::test]
async fn a_fallback_cache_hit_preserves_quoted_tweet_id_for_the_quote_pass() {
    let world = Arc::new(world().user(QUOTED_AUTHOR, suspended()));
    let caches = FallbackCaches {
        tweets: Some(tweet_fallback_cache(8)),
        authors: None,
    };
    let mut served = Served::new(Arc::clone(&world), caches, QuotePassMode::Serve);
    let (_, first) = served.serve(Some(VIEWER), quote_with_outer()).await;
    assert_eq!(
        first.iter().map(|pass| &pass.outcome).collect::<Vec<_>>(),
        [&dropped(
            "suspended_author/drop",
            RerenderReason::AuthorSuspended
        )]
    );
    world.break_source(Source::TesTweetForVisibility, Fault::Fails);
    let (_, cached) = served.serve(Some(VIEWER), quote_with_outer()).await;
    assert_eq!(
        cached.iter().map(|pass| &pass.outcome).collect::<Vec<_>>(),
        [&dropped(
            "suspended_author/drop",
            RerenderReason::AuthorSuspended
        )]
    );
}

#[tokio::test]
async fn a_shadow_request_records_one_hydration_phase_sample() {
    let mut served = Served::new(
        Arc::new(world()),
        FallbackCaches::default(),
        QuotePassMode::Shadow,
    );
    let (_, passes) = served.serve(Some(VIEWER), quote_with_outer()).await;
    let hydrations: Vec<Option<String>> = served
        .recording
        .take(&PHASE_LATENCY_MS.family)
        .iter()
        .filter(|sample| sample.label("stage") == Some("hydration"))
        .map(|sample| sample.label("rpc").map(str::to_owned))
        .collect();
    assert_eq!(passes.len(), 1, "the pass ran");
    assert_eq!(hydrations, [Some("evaluate_tweets".to_owned())]);
}
