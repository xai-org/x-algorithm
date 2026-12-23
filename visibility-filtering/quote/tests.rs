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

struct Captured(UnboundedSender<Vec<PostEvaluation>>);

impl EntryComparator for Captured {
    fn compare(
        &self,
        _: &RequestViewer,
        _: SafetyLevel,
        outcomes: &[PostEvaluation],
        _: &Hydration,
    ) {
        self.0.send(outcomes.to_vec()).unwrap();
    }
}

fn quote_passes(evals: &[PostEvaluation]) -> Vec<(EvaluationKey, QuotePass)> {
    evals
        .iter()
        .filter_map(|eval| Some((eval.key(), eval.quote_pass?)))
        .collect()
}

struct Served {
    level: ThriftLevel,
    wire: Wire,
    compared: UnboundedReceiver<Vec<PostEvaluation>>,
    recording: Arc<Recording>,
}

impl Served {
    fn new(world: Arc<InMemorySources>, caches: FallbackCaches) -> Self {
        let (captured, compared) = unbounded_channel();
        let (metrics, recording) = Metrics::recording();
        let wire = Wire::serving(world, caches, Some(Box::new(Captured(captured))), metrics);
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

    async fn compared(&mut self) -> Vec<PostEvaluation> {
        timeout(Duration::from_secs(5), self.compared.recv())
            .await
            .expect("the comparator hears of every request")
            .unwrap()
    }

    async fn serve(
        &mut self,
        viewer_id: Option<u64>,
        tweets: Vec<vf_pb::TweetData>,
    ) -> (Vec<Outcome>, Vec<(EvaluationKey, QuotePass)>) {
        let outcomes = self.outcomes(viewer_id, tweets).await;
        (outcomes, quote_passes(&self.compared().await))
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
    viewer_id: Option<u64>,
    tweets: Vec<vf_pb::TweetData>,
) -> (Vec<Outcome>, Vec<(EvaluationKey, QuotePass)>) {
    Served::new(world, FallbackCaches::default())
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
            "deleted inner under a note tweet outer",
            InMemorySources::default()
                .tweet(OUTER, QUOTING_AUTHOR)
                .authors(&[QUOTING_AUTHOR])
                .user(QUOTED_AUTHOR, suspended()),
            PassOutcome::Unquoted,
        ),
        case(
            "deleted inner quoted by a retweet of a quote",
            InMemorySources::default()
                .retweet(OUTER, QUOTING_AUTHOR, 3, Some(40))
                .tweet(3, 40)
                .quote(3, INNER, QUOTED_AUTHOR)
                .authors(&[QUOTING_AUTHOR, 40])
                .user(QUOTED_AUTHOR, suspended()),
            dropped("suspended_author/drop", RerenderReason::AuthorSuspended),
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
async fn the_pass_judges_outer_then_quoted_author_by_every_wired_rule_and_sends_its_drops() {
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
        let mut served = Served::new(Arc::new(world), FallbackCaches::default());
        let outcomes = served.outcomes(viewer_id, tweets).await;
        let evals = served.compared().await;
        assert_eq!(
            quote_passes(&evals)
                .iter()
                .map(|(key, pass)| (*key, &pass.outcome))
                .collect::<Vec<_>>(),
            [(quote(), &outcome)],
            "{name}"
        );
        let policies = crate::params::LimitedActionsPolicies::default();
        let mut expected: Vec<Outcome> = evals
            .iter()
            .map(|eval| {
                treatment::evaluate_tweets_outcome(
                    Some(&eval.evaluation),
                    SafetyLevel::TimelineHomeHydration,
                    eval.placement,
                    &policies,
                )
            })
            .collect();
        if let (PassOutcome::Dropped(dropped), Some(quote_entry)) = (&outcome, expected.last_mut())
        {
            *quote_entry = treatment::rerendered_outcome(dropped);
        }
        assert_eq!(
            outcomes, expected,
            "{name}: sends a drop's re-rendered state, else the inner-quoted verdict"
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
    let mut served = Served::new(Arc::clone(&world), FallbackCaches::default());
    served.level = ThriftLevel::TIMELINE_HOME_PROMOTED_HYDRATION;
    let outcomes = served.outcomes(Some(VIEWER), quote_with_outer()).await;
    assert!(
        outcomes
            .iter()
            .all(|outcome| matches!(outcome, Outcome::ResultStateThriftCompact(_))),
        "{outcomes:?}"
    );
    assert!(quote_passes(&served.compared().await).is_empty());
    assert!(world.starts(QUOTE_PAIRS).is_empty());
}

#[tokio::test]
async fn a_not_found_quoted_author_remains_not_found_at_level_82() {
    let mut served = Served::new(
        Arc::new(live_inner_of_a_not_found_author()),
        FallbackCaches::default(),
    );
    served.outcomes(Some(VIEWER), quote_with_outer()).await;
    let evals = served.compared().await;
    assert_eq!(
        evals[1].evaluation,
        Evaluation::NotFound(crate::hydration::Lookup::Author)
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
    let (_, passes) = serve(Arc::new(world), Some(VIEWER), tweets).await;
    let protected_drop = dropped(
        "protected_quoted_author/drop",
        RerenderReason::AuthorProtected,
    );
    assert_eq!(
        passes
            .iter()
            .map(|(key, pass)| (key.tweet_id.0, &pass.outcome))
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
    let (_, passes) = serve(Arc::new(world), Some(VIEWER), tweets).await;
    let protected_drop = dropped(
        "protected_quoted_author/drop",
        RerenderReason::AuthorProtected,
    );
    assert_eq!(
        passes
            .iter()
            .map(|(key, pass)| (key.placement, &pass.outcome))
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
    let (_, passes) = serve(Arc::new(world), Some(VIEWER), tweets).await;
    let under = |outer| Placement::InnerQuoted {
        outer: TweetId(outer),
    };
    assert_eq!(
        passes
            .iter()
            .map(|(key, pass)| (key.placement, &pass.outcome))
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
    let world = Arc::new(outer_that_quotes_no_post().user(QUOTED_AUTHOR, suspended()));
    let mut served = Served::new(Arc::clone(&world), FallbackCaches::default());
    let (_, passes) = served.serve(Some(VIEWER), quote_with_outer()).await;
    assert_eq!(
        passes
            .iter()
            .map(|(_, pass)| &pass.outcome)
            .collect::<Vec<_>>(),
        [&PassOutcome::Unquoted]
    );
    let quote_pass = served.recording.take(&QUOTE_PASS_ENTRIES.family);
    assert!(
        quote_pass
            .iter()
            .any(|sample| sample.label("outcome") == Some("unquoted") && sample.value == 1.0),
        "{quote_pass:?}"
    );
    let level_65_verdicts = served
        .recording
        .take(&VERDICTS.family)
        .into_iter()
        .filter(|sample| sample.label("safety_level") == Some("quoted_tweet_rules"))
        .count();
    assert_eq!(level_65_verdicts, 0);
}

#[tokio::test]
async fn a_viewer_who_quotes_a_protected_author_asks_the_follow_as_viewer_and_as_quoting_author() {
    let world = Arc::new(world().user(QUOTED_AUTHOR, protected()).edge(
        Graph::Follows,
        QUOTING_AUTHOR,
        QUOTED_AUTHOR,
    ));
    let (_, passes) = serve(Arc::clone(&world), Some(QUOTING_AUTHOR), quote_with_outer()).await;
    assert_eq!(
        passes
            .iter()
            .map(|(_, pass)| &pass.outcome)
            .collect::<Vec<_>>(),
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
    let world = Arc::new(world());
    let mut served = Served::new(Arc::clone(&world), FallbackCaches::default());
    let outcomes = served
        .outcomes(Some(VIEWER), vec![tweet_data(OUTER, None)])
        .await;
    assert_eq!(outcomes.len(), 1);
    assert!(quote_passes(&served.compared().await).is_empty());
    assert!(world.starts(QUOTE_PAIRS).is_empty());
    assert!(!world.calls().contains(&Source::TesQuotedTweet));
}

#[tokio::test(start_paused = true)]
async fn a_hung_quote_only_source_caps_at_best_effort_and_fails_open_without_failing_level_82() {
    let (healthy, _) = serve(Arc::new(world()), Some(VIEWER), quote_with_outer()).await;
    let world = Arc::new(world().fault(QUOTE_PAIRS, Fault::Hangs));
    let mut served = Served::new(Arc::clone(&world), FallbackCaches::default());
    let started = Instant::now();
    let outcomes = timeout(
        Duration::from_secs(5),
        served.outcomes(Some(VIEWER), quote_with_outer()),
    )
    .await
    .expect("best-effort timeout ends the hang");
    let evals = served.compared().await;
    assert_eq!(
        started.elapsed(),
        crate::hydration::BEST_EFFORT_HYDRATION_TIMEOUT,
        "quote-only calls cap at the best-effort timeout"
    );
    assert!(
        evals
            .iter()
            .all(|eval| matches!(eval.evaluation, Evaluation::Complete { .. })),
        "quote-only failure leaves level 82 complete"
    );
    assert_eq!(
        outcomes, healthy,
        "quote-only failure serves the inner-quoted verdict"
    );
    assert_eq!(
        quote_passes(&evals)
            .iter()
            .map(|(_, pass)| &pass.outcome)
            .collect::<Vec<_>>(),
        [&PassOutcome::FailedOpen]
    );
    let quote_pass = served.recording.take(&QUOTE_PASS_ENTRIES.family);
    assert_eq!(quote_pass.len(), 1, "{quote_pass:?}");
    assert_eq!(quote_pass[0].label("rpc"), Some("evaluate_tweets"));
    assert_eq!(
        quote_pass[0].label("safety_level"),
        Some("quoted_tweet_rules")
    );
    assert_eq!(quote_pass[0].label("outcome"), Some("failed_open"));
}

#[tokio::test]
async fn a_fallback_cache_hit_preserves_quoted_tweet_id_for_the_quote_pass() {
    let world = Arc::new(world().user(QUOTED_AUTHOR, suspended()));
    let caches = FallbackCaches {
        tweets: Some(tweet_fallback_cache(8)),
        authors: None,
        ..FallbackCaches::default()
    };
    let mut served = Served::new(Arc::clone(&world), caches);
    let (_, first) = served.serve(Some(VIEWER), quote_with_outer()).await;
    assert_eq!(
        first
            .iter()
            .map(|(_, pass)| &pass.outcome)
            .collect::<Vec<_>>(),
        [&dropped(
            "suspended_author/drop",
            RerenderReason::AuthorSuspended
        )]
    );
    world.break_source(Source::TesTweetForVisibility, Fault::Fails);
    let (_, cached) = served.serve(Some(VIEWER), quote_with_outer()).await;
    assert_eq!(
        cached
            .iter()
            .map(|(_, pass)| &pass.outcome)
            .collect::<Vec<_>>(),
        [&dropped(
            "suspended_author/drop",
            RerenderReason::AuthorSuspended
        )]
    );
}

#[tokio::test]
async fn a_quote_pass_request_records_one_hydration_phase_sample() {
    let mut served = Served::new(Arc::new(world()), FallbackCaches::default());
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

#[tokio::test]
async fn the_quote_pass_fetches_a_missing_outer_and_reads_its_pair_edges_logged_out() {
    let sourced = |graph, source_id, destination_ids| EdgeQuery {
        from: EdgeFrom::User(source_id),
        ..EdgeQuery::forward(graph, destination_ids)
    };
    let expected_selects = [
        vec![
            sourced(Graph::Blocks, 20, vec![QUOTING_AUTHOR]),
            sourced(Graph::Blocks, 21, vec![QUOTING_AUTHOR]),
            sourced(Graph::Blocks, 22, vec![QUOTING_AUTHOR]),
        ],
        vec![sourced(Graph::Follows, QUOTING_AUTHOR, vec![21, 22])],
    ];
    let pair_selects = |sources: &InMemorySources| {
        let mut selects = sources.selects();
        selects.sort_by_key(|queries| queries.first().map(|query| <&str>::from(query.graph)));
        selects
    };

    let present_world = Arc::new(
        InMemorySources::default()
            .tweet(1, 20)
            .tweet(2, 21)
            .tweet(3, 22)
            .tweet(4, QUOTING_AUTHOR)
            .tweet(9, QUOTING_AUTHOR)
            .quote(9, 1, 20)
            .tweet(10, QUOTING_AUTHOR)
            .quote(10, 2, 21)
            .tweet(11, QUOTING_AUTHOR)
            .quote(11, 3, 22)
            .tweet(12, QUOTING_AUTHOR)
            .quote(12, 4, QUOTING_AUTHOR)
            .authors(&[20, QUOTING_AUTHOR])
            .user(21, protected())
            .user(22, protected())
            .edge(Graph::Blocks, 20, QUOTING_AUTHOR)
            .edge(Graph::Follows, QUOTING_AUTHOR, 22),
    );
    let (_, passes) = serve(
        Arc::clone(&present_world),
        None,
        vec![
            tweet_data(9, None),
            tweet_data(1, Some(9)),
            tweet_data(10, None),
            tweet_data(2, Some(10)),
            tweet_data(11, None),
            tweet_data(3, Some(11)),
            tweet_data(12, None),
            tweet_data(4, Some(12)),
        ],
    )
    .await;
    assert_eq!(
        passes
            .iter()
            .map(|(key, pass)| (key.tweet_id.0, pass.outcome))
            .collect::<Vec<_>>(),
        [
            (
                1,
                dropped(
                    "quoted_author_blocks_quoting_author/drop/author_block_viewer",
                    RerenderReason::AuthorBlocksViewer,
                ),
            ),
            (
                2,
                dropped(
                    "protected_quoted_author/drop",
                    RerenderReason::AuthorProtected,
                ),
            ),
            (3, PassOutcome::Passed),
            (4, PassOutcome::Passed),
        ]
    );
    assert_eq!(pair_selects(&present_world), expected_selects);

    let missing_outer_world = Arc::new(
        InMemorySources::default()
            .tweet(1, 20)
            .tweet(2, 21)
            .tweet(3, 22)
            .tweet(4, QUOTING_AUTHOR)
            .tweet(9, QUOTING_AUTHOR)
            .authors(&[20])
            .user(21, protected())
            .user(22, protected())
            .user(QUOTING_AUTHOR, protected())
            .edge(Graph::Blocks, 20, QUOTING_AUTHOR)
            .edge(Graph::Follows, QUOTING_AUTHOR, 22),
    );
    let (_, missing_passes) = serve(
        Arc::clone(&missing_outer_world),
        None,
        [1, 2, 3, 4].map(|id| tweet_data(id, Some(9))).into(),
    )
    .await;
    assert_eq!(
        missing_passes
            .iter()
            .map(|(key, pass)| (key.tweet_id.0, pass.outcome))
            .collect::<Vec<_>>(),
        [1, 2, 3, 4].map(|id| (id, PassOutcome::OuterAbsent))
    );
    assert_eq!(
        missing_outer_world.keys(Source::TesPureCoreData),
        [vec![1, 2, 3, 4], vec![9]]
    );
    assert_eq!(pair_selects(&missing_outer_world), expected_selects);
}

#[tokio::test]
async fn a_failed_outer_fails_only_its_quotes_pair_nodes() {
    let sources = Arc::new(
        InMemorySources::default()
            .tweet(1, 20)
            .tweet(2, 20)
            .tweet(3, 21)
            .tweet(4, 21)
            .tweet(8, 30)
            .quote(8, 1, 20)
            .tweet(9, 30)
            .tweet(10, 30)
            .quote(10, 3, 21)
            .retweet(11, 30, 12, None)
            .tweet(12, 40)
            .quote(12, 4, 21)
            .authors(&[20, 30, 40])
            .user(21, protected())
            .edge(Graph::Blocks, 20, 30)
            .edge(Graph::Follows, 30, 21)
            .edge(Graph::Follows, VIEWER, 21)
            .fail_key(Source::TesPureCoreData, 9),
    );
    let mut served = Served::new(Arc::clone(&sources), FallbackCaches::default());
    let outcomes = served
        .outcomes(
            Some(VIEWER),
            vec![
                tweet_data(8, None),
                tweet_data(1, Some(8)),
                tweet_data(9, None),
                tweet_data(2, Some(9)),
                tweet_data(10, None),
                tweet_data(3, Some(10)),
                tweet_data(11, None),
                tweet_data(4, Some(11)),
            ],
        )
        .await;
    let evals = served.compared().await;
    let blocks_drop = dropped(
        "quoted_author_blocks_quoting_author/drop/author_block_viewer",
        RerenderReason::AuthorBlocksViewer,
    );
    assert_eq!(
        quote_passes(&evals)
            .iter()
            .map(|(key, pass)| (key.tweet_id.0, pass.outcome))
            .collect::<Vec<_>>(),
        [
            (1, blocks_drop),
            (2, PassOutcome::OuterWithheld),
            (3, PassOutcome::Passed),
            (4, PassOutcome::FailedOpen),
        ]
    );
    for inner_idx in [1, 3, 5, 7] {
        assert!(
            matches!(evals[inner_idx].evaluation, Evaluation::Complete { .. }),
            "inner quote at index {inner_idx} stays complete at level 82"
        );
    }
    assert_eq!(outcomes[2], Outcome::Failed(vf_pb::Failed {}));
    let PassOutcome::Dropped(rerendered) = blocks_drop else {
        unreachable!();
    };
    assert_eq!(outcomes[1], treatment::rerendered_outcome(&rerendered));
    for shown_idx in [0, 3, 4, 5, 6, 7] {
        assert!(
            matches!(outcomes[shown_idx], Outcome::ResultStateThriftCompact(_)),
            "index {shown_idx}: {:?}",
            outcomes[shown_idx]
        );
    }
}

#[tokio::test]
async fn conversation_focal_tweet_quote_pass_rerenders_tombstones_and_defers_viewer_edges() {
    use crate::models::TombstoneReason;
    use xai_x_thrift::action::{
        Action, Interstitial, InterstitialReason, Tombstone,
        TombstoneReason as ThriftTombstoneReason,
    };
    use xai_x_thrift::safety_result::{FilteredReason as ThriftFilteredReason, SafetyResult};
    use xai_x_thrift::tweet_service::{
        TweetFieldsResultFiltered, TweetFieldsResultFound, TweetFieldsResultState,
    };

    let decode = |outcome: &Outcome| {
        let Outcome::ResultStateThriftCompact(bytes) = outcome else {
            panic!("expected compact thrift state, got {outcome:?}");
        };
        xai_x_thrift::deserialize_compact::<TweetFieldsResultState>(bytes).unwrap()
    };
    let tombstone = |reason| {
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Tombstone(Tombstone::new(Some(reason), None)),
            )),
        ))
    };
    let viewer_interstitial = |reason, message: &str| {
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Interstitial(Interstitial::new(
                    reason,
                    Some(xai_x_thrift::action::LocalizedMessage::new(
                        message.to_string(),
                        "en".to_string(),
                        Some(vec![]),
                    )),
                )),
            )),
        ))
    };
    let sources = Arc::new(
        InMemorySources::default()
            .tweet(101, QUOTING_AUTHOR)
            .tweet(102, QUOTING_AUTHOR)
            .tweet(103, QUOTING_AUTHOR)
            .tweet(104, QUOTING_AUTHOR)
            .tweet(105, QUOTING_AUTHOR)
            .tweet(106, QUOTING_AUTHOR)
            .tweet(107, QUOTING_AUTHOR)
            .tweet(108, QUOTING_AUTHOR)
            .tweet(1, 21)
            .tweet(2, 22)
            .tweet(3, 23)
            .tweet(4, 24)
            .tweet(5, 25)
            .tweet(6, 26)
            .tweet(7, 27)
            .tweet(8, 28)
            .quote(101, 1, 21)
            .quote(102, 2, 22)
            .quote(103, 3, 23)
            .quote(104, 4, 24)
            .quote(105, 5, 25)
            .quote(106, 6, 26)
            .quote(107, 7, 27)
            .quote(108, 8, 28)
            .authors(&[QUOTING_AUTHOR, 26, 27, 28])
            .user(21, suspended())
            .user(
                22,
                author(Safety {
                    deactivated: true,
                    ..Default::default()
                }),
            )
            .user(
                23,
                author(Safety {
                    erased: true,
                    ..Default::default()
                }),
            )
            .user(
                24,
                author(Safety {
                    offboarded: true,
                    ..Default::default()
                }),
            )
            .user(25, protected())
            .edge(Graph::Blocks, 26, QUOTING_AUTHOR)
            .edge(Graph::Blocks, VIEWER, 27)
            .edge(Graph::Mutes, VIEWER, 28),
    );
    let mut served = Served::new(sources, FallbackCaches::default());
    served.level = ThriftLevel::CONVERSATION_FOCAL_TWEET;
    let tweets: Vec<_> = (1..=8u64)
        .flat_map(|id| [tweet_data(100 + id, None), tweet_data(id, Some(100 + id))])
        .collect();
    let (outcomes, passes) = served.serve(Some(VIEWER), tweets).await;

    assert_eq!(
        passes
            .iter()
            .map(|(key, pass)| (key.tweet_id.0, pass.outcome))
            .collect::<Vec<_>>(),
        vec![
            (
                1,
                dropped(
                    "suspended_author/drop",
                    RerenderReason::Tombstone(TombstoneReason::SuspendedAuthor),
                ),
            ),
            (
                2,
                dropped(
                    "deactivated_author/drop",
                    RerenderReason::Tombstone(TombstoneReason::DeactivatedAuthor),
                ),
            ),
            (
                3,
                dropped(
                    "erased_author/drop/inactive",
                    RerenderReason::Tombstone(TombstoneReason::DeactivatedAuthor),
                ),
            ),
            (
                4,
                dropped(
                    "offboarded_author/drop/inactive",
                    RerenderReason::Tombstone(TombstoneReason::Unspecified),
                ),
            ),
            (
                5,
                dropped(
                    "protected_quoted_author/drop",
                    RerenderReason::Tombstone(TombstoneReason::ProtectedAuthor),
                ),
            ),
            (
                6,
                dropped(
                    "quoted_author_blocks_quoting_author/drop/author_block_viewer",
                    RerenderReason::AuthorBlocksViewer,
                ),
            ),
            (7, PassOutcome::NotRerendered),
            (8, PassOutcome::NotRerendered),
        ]
    );
    assert_eq!(
        decode(&outcomes[1]),
        tombstone(ThriftTombstoneReason::SUSPENDED_AUTHOR)
    );
    assert_eq!(
        decode(&outcomes[3]),
        tombstone(ThriftTombstoneReason::DEACTIVATED_AUTHOR)
    );
    assert_eq!(
        decode(&outcomes[5]),
        tombstone(ThriftTombstoneReason::DEACTIVATED_AUTHOR)
    );
    assert_eq!(
        decode(&outcomes[7]),
        tombstone(ThriftTombstoneReason::UNSPECIFIED)
    );
    assert_eq!(
        decode(&outcomes[9]),
        tombstone(ThriftTombstoneReason::PROTECTED_AUTHOR)
    );
    assert_eq!(
        decode(&outcomes[11]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
            ThriftFilteredReason::AuthorBlockViewer(true),
        ))
    );
    assert_eq!(
        decode(&outcomes[13]),
        viewer_interstitial(
            InterstitialReason::ViewerBlocksAuthor(true),
            "This Post is from an account you blocked.",
        )
    );
    assert_eq!(
        decode(&outcomes[15]),
        viewer_interstitial(
            InterstitialReason::ViewerMutesAuthor(true),
            "This Post is from an account you muted.",
        )
    );
}
