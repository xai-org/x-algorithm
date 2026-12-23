use super::*;
use crate::clients::socialgraph_client::Graph;
use crate::evaluate_tweets::EvaluateTweetsEndpoint;
use crate::filter_search::FilterSearchEndpoint;
use crate::filter_tweets::FilterTweetsEndpoint;
use crate::hydration::sources::{suspended, InMemorySources, Source};
use crate::post_evaluator::NoTrace;
use crate::proptest::world::{
    post_levels, proto_level_for, thrift_level_for, SwappableSources, WorldSpec,
};
use crate::proptest::{check_async_prop, Rng, Shrink};
use crate::scenario::tweet_data;
use tonic::Request;
use vf_pb::tweet_evaluation::Outcome;
use xai_core_entities::entities::GizmoduckUser;
use xai_visibility_filtering_proto as vf_pb;

const VIEWER: u64 = 50;

async fn judge(sources: Arc<InMemorySources>, viewer: u64, levels: &[&str]) -> Vec<LevelWhy> {
    judge_ask(
        sources,
        Ask {
            viewer: Some(viewer),
            post: 4,
            country: "us".to_owned(),
            client: Client::Web,
            levels: levels
                .iter()
                .map(|name| Route::parse(name).unwrap())
                .collect(),
            quoted_by: None,
        },
    )
    .await
}

async fn judge_ask(sources: Arc<InMemorySources>, ask: Ask) -> Vec<LevelWhy> {
    let why = Why::new(
        sources,
        RuleEngine::for_tests(),
        FallbackCaches::default(),
        ClientSwitches::for_tests(),
        Metrics::none(),
    );
    Box::pin(why.judge(&ask)).await
}

#[tokio::test]
async fn a_retweet_of_a_suspended_author_is_answered_at_every_post_level() {
    let sources = Arc::new(
        InMemorySources::default()
            .retweet(4, 40, 6, Some(60))
            .tweet(6, 60)
            .authors(&[40])
            .user(60, suspended())
            .viewer(VIEWER, GizmoduckUser::default())
            .edge(Graph::Follows, VIEWER, 40),
    );
    let why = judge(sources, VIEWER, &[]).await;
    assert_eq!(why.len(), post_levels().len());

    let hydration = why
        .iter()
        .find(|level| level.route.level == SafetyLevel::TimelineHomeHydration)
        .unwrap();
    assert_eq!(
        hydration.to_string(),
        "\
timeline_home_hydration (evaluate_tweets): drop/author_is_suspended
  rule: suspended_author/drop
  viewer: found
  failed lookups: none
  fail-open defaults: none
  retweet of 6: source_withheld, source rule: suspended_author/drop
"
    );
}

#[tokio::test]
async fn a_failed_lookup_is_printed_with_the_default_it_put_in() {
    let sources = Arc::new(
        InMemorySources::default()
            .tweet(4, 40)
            .authors(&[40])
            .viewer(VIEWER, GizmoduckUser::default())
            .fail_graph(Graph::Blocks),
    );
    let why = judge(sources, VIEWER, &["timeline_home"]).await;

    let report: String = why.iter().map(ToString::to_string).collect();
    assert_eq!(
        report,
        "\
timeline_home (filter_tweets): allow/none
  rule: none
  viewer: found
  failed lookups: blocks, mutes
  fail-open defaults: blocks, mutes
"
    );
}

#[tokio::test]
async fn a_failed_author_lookup_is_printed_for_an_id_judged_logged_out() {
    let sources = Arc::new(
        InMemorySources::default()
            .tweet(4, 40)
            .fail_key(Source::GizmoduckAuthor, 40),
    );
    let why = judge(sources, u64::MAX, &["timeline_home"]).await;

    let report: String = why.iter().map(ToString::to_string).collect();
    assert_eq!(
        report,
        "\
timeline_home (filter_tweets): drop/unspecified_reason
  rule: lookup_failed
  viewer: logged_out
  failed lookups: author
  fail-open defaults: none
"
    );
}

#[tokio::test]
async fn quoted_by_traces_the_quote_pass_rule_and_skips_unquoted_outers() {
    let sources = Arc::new(
        InMemorySources::default()
            .tweet(4, 40)
            .tweet(9, 90)
            .quote(9, 4, 40)
            .tweet(10, 90)
            .tweet(11, 91)
            .quote(11, 4, 40)
            .authors(&[40, 90])
            .user(91, suspended())
            .viewer(VIEWER, GizmoduckUser::default())
            .edge(Graph::Blocks, 40, 90)
            .edge(Graph::Blocks, 40, 91),
    );
    let ask = |outer| Ask {
        viewer: Some(VIEWER),
        post: 4,
        country: "us".to_owned(),
        client: Client::Web,
        levels: vec![Route::parse("timeline_home_hydration").unwrap()],
        quoted_by: Some(outer),
    };
    let dropped: String = judge_ask(Arc::clone(&sources), ask(9))
        .await
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        dropped,
        "\
timeline_home_hydration (evaluate_tweets): drop/author_block_viewer
  rule: none
  viewer: found
  failed lookups: none
  fail-open defaults: none
  quoted by 9: dropped, quote rule: quoted_author_blocks_quoting_author/drop/author_block_viewer
"
    );
    let unquoted: String = judge_ask(Arc::clone(&sources), ask(10))
        .await
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        unquoted,
        "\
timeline_home_hydration (evaluate_tweets): allow/none
  rule: none
  viewer: found
  failed lookups: none
  fail-open defaults: none
  quoted by 10: unquoted, quote rule: none
"
    );
    let outer_withheld: String = judge_ask(sources, ask(11))
        .await
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        outer_withheld,
        "\
timeline_home_hydration (evaluate_tweets): allow/none
  rule: none
  viewer: found
  failed lookups: none
  fail-open defaults: none
  quoted by 11: outer_withheld, quote rule: none
"
    );
}

#[derive(Clone, Debug)]
struct WhyCase {
    world: WorldSpec,
    post: u64,
    quoted_by: Option<u64>,
    levels: Vec<SafetyLevel>,
}

impl WhyCase {
    fn generate(rng: &mut Rng) -> Self {
        let mut world = WorldSpec::generate(rng, true);
        let mut pool = world.tweet_ids();
        pool.push(99);
        let post = *rng.choose(&pool);
        let quoted_by = match rng.next_usize(4) {
            0 => None,
            1 => Some(post),
            _ => Some(*rng.choose(&pool)),
        };
        match rng.next_usize(10) {
            0 => world.viewer.id = Some(u64::MAX),
            1 => world.viewer.country = Some(String::new()),
            2 => world.viewer.country = Some("GB".to_owned()),
            _ => {}
        }
        let all_post_levels = post_levels();
        let levels = if rng.weighted(1, 4) {
            all_post_levels
        } else {
            let n = rng.range_usize(1, 3);
            let mut chosen = Vec::with_capacity(n);
            for _ in 0..n {
                let l = *rng.choose(&all_post_levels);
                if !chosen.contains(&l) {
                    chosen.push(l);
                }
            }
            chosen
        };
        Self {
            world,
            post,
            quoted_by,
            levels,
        }
    }
}

impl Shrink for WhyCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.levels.len() > 1 {
            for &level in &self.levels {
                out.push(Self {
                    levels: vec![level],
                    ..self.clone()
                });
            }
        }
        if self.quoted_by.is_some() {
            out.push(Self {
                quoted_by: None,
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

#[tokio::test(start_paused = true)]
async fn vf_why_agrees_with_serving_evaluator_and_wire_endpoints() {
    let sources = Arc::new(SwappableSources::new());
    let switches = ClientSwitches::for_tests();
    let why = Arc::new(Why::new(
        Arc::clone(&sources),
        RuleEngine::for_tests(),
        FallbackCaches::default(),
        switches.clone(),
        Metrics::none(),
    ));
    let evaluator = Arc::new(PostEvaluator::new(
        Arc::clone(&sources) as _,
        RuleEngine::for_tests(),
        Arc::default(),
        Metrics::none(),
    ));
    let filter_tweets = Arc::new(FilterTweetsEndpoint::new(
        Arc::clone(&evaluator),
        switches.clone(),
    ));
    let filter_search = Arc::new(FilterSearchEndpoint::new(
        Arc::clone(&evaluator),
        switches.clone(),
    ));
    let evaluate_tweets = Arc::new(EvaluateTweetsEndpoint::new(
        Arc::clone(&evaluator),
        switches.clone(),
        None,
    ));

    check_async_prop(
        "vf_why_agrees_with_serving_evaluator_and_wire_endpoints",
        80,
        WhyCase::generate,
        |case| {
            let sources = Arc::clone(&sources);
            let switches = switches.clone();
            let why = Arc::clone(&why);
            let evaluator = Arc::clone(&evaluator);
            let filter_tweets = Arc::clone(&filter_tweets);
            let filter_search = Arc::clone(&filter_search);
            let evaluate_tweets = Arc::clone(&evaluate_tweets);
            async move {
                let country = case
                    .world
                    .viewer
                    .country
                    .clone()
                    .unwrap_or_else(|| "us".to_owned());
                sources.set(case.world.build_sources());
                let ask = Ask {
                    post: case.post,
                    viewer: case.world.viewer.id,
                    country: country.clone(),
                    client: case.world.viewer.client,
                    levels: case.levels.iter().copied().filter_map(Route::of).collect(),
                    quoted_by: case.quoted_by,
                };
                let answers = why.judge(&ask).await;
                if answers.len() != case.levels.len() {
                    return Err(format!(
                        "Why::judge returned {} answers for {} levels",
                        answers.len(),
                        case.levels.len()
                    ));
                }

                for answer in &answers {
                    let level = answer.route.level;
                    let rpc = answer.route.rpc;
                    let _rendered = answer.to_string();

                    match rpc {
                        Rpc::FilterTweets => {
                            sources.set(case.world.build_sources());
                            let raw = RawCandidate {
                                tweet_id: TweetId(case.post),
                                request_author_id: None,
                            };
                            let post = PlacedCandidate::standalone(raw);
                            let mut batch = ingress::post_batch(
                                Rpc::FilterTweets,
                                evaluator.rule_engine(),
                                &switches,
                                level,
                                ingress::ParsedPost {
                                    viewer: RequestViewer::new(
                                        case.world.viewer.id,
                                        Some(country.clone()),
                                    ),
                                    candidates: vec![post],
                                    search: None,
                                },
                            );
                            batch.facts =
                                batch.facts.with_experiments(RequestExperiments::default());
                            let metrics = Metrics::none()
                                .request(Endpoint::FilterTweets, RequestLevel::Named(level));
                            let (_, outcomes) =
                                evaluator.run(batch, &metrics, &mut NoTrace).await;
                            let serving_eval = &outcomes[0].evaluation;
                            if &answer.evaluation != serving_eval {
                                return Err(format!(
                                    "vf-why vs PostEvaluator mismatch on {level:?} (FilterTweets):\n  why:     {:?}\n  serving: {:?}",
                                    answer.evaluation, serving_eval
                                ));
                            }

                            sources.set(case.world.build_sources());
                            let resp = filter_tweets
                                .handle(Request::new(vf_pb::VisibilityFilterRequest {
                                    safety_level: proto_level_for(level).unwrap().into(),
                                    tweets: vec![vf_pb::TweetInput {
                                        tweet_id: case.post,
                                        author_id: None,
                                    }],
                                    viewer_id: case.world.viewer.id,
                                    country_code: Some(country.clone()),
                                }))
                                .await
                                .unwrap()
                                .into_inner();
                            let wire_label = filter_label(&resp.results[0]);
                            if answer.served != wire_label {
                                return Err(format!(
                                    "vf-why served label vs FilterTweets wire mismatch on {level:?}:\n  why:  {:?}\n  wire: {:?}",
                                    answer.served, wire_label
                                ));
                            }
                        }
                        Rpc::EvaluateTweets => {
                            sources.set(case.world.build_sources());
                            let raw = |tid| RawCandidate {
                                tweet_id: TweetId(tid),
                                request_author_id: None,
                            };
                            let (requested, candidates, wire_tweets) = match case.quoted_by {
                                Some(outer) => {
                                    let inner = PlacedCandidate {
                                        candidate: raw(case.post),
                                        placement: Placement::InnerQuoted {
                                            outer: TweetId(outer),
                                        },
                                    };
                                    (
                                        inner,
                                        vec![PlacedCandidate::standalone(raw(outer)), inner],
                                        vec![
                                            tweet_data(outer, None),
                                            tweet_data(case.post, Some(outer)),
                                        ],
                                    )
                                }
                                None => {
                                    let post = PlacedCandidate::standalone(raw(case.post));
                                    (post, vec![post], vec![tweet_data(case.post, None)])
                                }
                            };
                            let ctx = case
                                .world
                                .viewer
                                .client
                                .context(case.world.viewer.id, Some(country.as_str()));
                            let mut batch = ingress::post_batch(
                                Rpc::EvaluateTweets,
                                evaluator.rule_engine(),
                                &switches,
                                level,
                                ingress::ParsedPost {
                                    viewer: RequestViewer::with_context(
                                        case.world.viewer.id,
                                        Some(ctx.clone()),
                                    ),
                                    candidates,
                                    search: None,
                                },
                            );
                            batch.facts =
                                batch.facts.with_experiments(RequestExperiments::default());
                            let metrics = Metrics::none()
                                .request(Endpoint::EvaluateTweets, RequestLevel::Named(level));
                            let (_, outcomes) =
                                evaluator.run(batch, &metrics, &mut NoTrace).await;
                            let serving_outcome = outcomes
                                .iter()
                                .find(|o| o.key() == requested.key())
                                .unwrap();
                            if answer.evaluation != serving_outcome.evaluation {
                                return Err(format!(
                                    "vf-why vs PostEvaluator mismatch on {level:?} (EvaluateTweets):\n  why:     {:?}\n  serving: {:?}",
                                    answer.evaluation, serving_outcome.evaluation
                                ));
                            }
                            let serving_quote_outcome = case.quoted_by.and_then(|_| {
                                serving_outcome
                                    .quote_pass
                                    .map(|p| <&'static str>::from(&p.outcome))
                            });
                            let why_quote_outcome = answer.quote.as_ref().map(|q| q.outcome);
                            if why_quote_outcome != serving_quote_outcome {
                                return Err(format!(
                                    "quote pass outcome mismatch on {level:?}: why={why_quote_outcome:?} serving={serving_quote_outcome:?}"
                                ));
                            }

                            sources.set(case.world.build_sources());
                            let mut req = Request::new(vf_pb::EvaluateTweetsRequest {
                                safety_level: thrift_level_for(level).unwrap(),
                                viewer_id: case.world.viewer.id,
                                tweets: wire_tweets,
                            });
                            req.metadata_mut().insert(
                                "twittercontext",
                                xai_twittercontext::hydrate_twitter_context(&ctx).unwrap(),
                            );
                            let resp = evaluate_tweets.handle(req).await.unwrap().into_inner();
                            let target_outcome =
                                resp.results.last().unwrap().outcome.as_ref().unwrap();
                            let wire_label = match target_outcome {
                                Outcome::ResultStateThriftCompact(bytes) => {
                                    let state = xai_x_thrift::deserialize_compact(bytes).unwrap();
                                    state_label(&state)
                                }
                                Outcome::Failed(_) => label(Class::Failed, NONE),
                                Outcome::NotEvaluated(_) => label(Class::Missing, NONE),
                            };
                            if answer.served != wire_label {
                                return Err(format!(
                                    "vf-why served label vs EvaluateTweets wire mismatch on {level:?} (quoted_by={:?}):\n  why:  {:?}\n  wire: {:?}",
                                    case.quoted_by, answer.served, wire_label
                                ));
                            }
                        }
                        Rpc::FilterSearch => {
                            sources.set(case.world.build_sources());
                            let ctx = case
                                .world
                                .viewer
                                .client
                                .context(case.world.viewer.id, Some(country.as_str()));
                            let post = PlacedCandidate::standalone(RawCandidate {
                                tweet_id: TweetId(case.post),
                                request_author_id: None,
                            });
                            let mut batch = ingress::post_batch(
                                Rpc::FilterSearch,
                                evaluator.rule_engine(),
                                &switches,
                                level,
                                ingress::ParsedPost {
                                    viewer: RequestViewer::with_context(
                                        case.world.viewer.id,
                                        Some(ctx.clone()),
                                    ),
                                    candidates: vec![post],
                                    search: None,
                                },
                            );
                            batch.facts =
                                batch.facts.with_experiments(RequestExperiments::default());
                            let metrics = Metrics::none()
                                .request(Endpoint::FilterSearch, RequestLevel::Named(level));
                            let (_, outcomes) =
                                evaluator.run(batch, &metrics, &mut NoTrace).await;
                            let serving_eval = &outcomes[0].evaluation;
                            if &answer.evaluation != serving_eval {
                                return Err(format!(
                                    "vf-why vs PostEvaluator mismatch on {level:?} (FilterSearch):\n  why:     {:?}\n  serving: {:?}",
                                    answer.evaluation, serving_eval
                                ));
                            }

                            sources.set(case.world.build_sources());
                            let mut req = Request::new(vf_pb::FilterSearchRequest {
                                safety_level: level.spec().filter_search_thrift().unwrap().0,
                                viewer_id: case.world.viewer.id,
                                post_ids: vec![case.post],
                                search_context: None,
                            });
                            req.metadata_mut().insert(
                                "twittercontext",
                                xai_twittercontext::hydrate_twitter_context(&ctx).unwrap(),
                            );
                            let resp = filter_search.handle(req).await.unwrap().into_inner();
                            let wire_label = search_label(&resp.results[0]);
                            if answer.served != wire_label {
                                return Err(format!(
                                    "vf-why served label vs FilterSearch wire mismatch on {level:?}:\n  why:  {:?}\n  wire: {:?}",
                                    answer.served, wire_label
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
