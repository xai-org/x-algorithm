use super::world::{post_levels, proto_level_for, thrift_level_for, SwappableSources, WorldSpec};
use super::{check_async_prop, check_prop, Rng, Shrink};
use crate::evaluate_tweets::EvaluateTweetsEndpoint;
use crate::filter_tweets::FilterTweetsEndpoint;
use crate::hydration::fallback_cache::FallbackCaches;
use crate::hydration::{Hydrator, Hydrators};
use crate::metrics::{Endpoint, Metrics, RequestLevel};
use crate::models::viewer::ClientSwitchSet;
use crate::models::{
    ArticleLifecycle, AuthorFeatures, AuthorLabel, AuthorLabelSet, ClientCapability, ClientSwitch,
    CommunityModeration, ConversationControlFeatures, EdgeSet, MediaFeature, NsfwFeature,
    PlacedCandidate, Placement, PostCandidate, PostEntity, PostText, RawCandidate, RequestFacts,
    RequestViewer, RuleSwitch, RuleSwitchSet, SafetyLabelMap, SafetyLabelType, TweetFeatures,
    TweetId, UserCandidate, UserEntity, Verdict, VerifyBlurSupport, Viewer, ViewerAge,
    ViewerFeatures, ViewerProfile,
};
use crate::params::{ClientSwitches, CountryLists};
use crate::post_evaluator::PostEvaluator;
use crate::result_label::{filter_label, label, state_label, Class, NONE};
use crate::rules::{
    Experiment, ExperimentSet, NoTrace, RequestExperiments, Rpc, RuleEngine, RuleId, SafetyLevel,
};
use crate::scenario::tweet_data;
use crate::treatment;
use crate::why::{Ask, Why};
use std::num::NonZeroU64;
use std::sync::Arc;
use strum::VariantArray;
use tonic::Request;
use vf_pb::tweet_evaluation::Outcome;
use xai_core_entities::entities::{ConversationControl, ConversationControlArm, TakedownReason};
use xai_visibility_filtering_proto as vf_pb;

#[derive(Clone, Debug)]
struct WhyCase {
    world: WorldSpec,
    post: u64,
    quoted_by: Option<u64>,
    levels: Vec<SafetyLevel>,
}

impl WhyCase {
    fn generate(rng: &mut Rng) -> Self {
        let world = WorldSpec::generate(rng, true);
        let mut pool = world.tweet_ids();
        pool.push(99);
        let post = *rng.choose(&pool);
        let quoted_by = match rng.next_usize(4) {
            0 => None,
            1 => Some(post),
            _ => Some(*rng.choose(&pool)),
        };
        let mut world = world;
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

fn verdict_deciding_ids(verdict: &Verdict) -> Vec<RuleId> {
    match verdict {
        Verdict::Withheld(d) => vec![d.id],
        Verdict::Fosnr(d) => vec![d.id],
        Verdict::Shown {
            label_interstitial,
            media,
            engagement,
        } => label_interstitial
            .as_ref()
            .map(|d| d.id)
            .into_iter()
            .chain(media.as_ref().map(|d| d.id))
            .chain(engagement.as_ref().map(|d| d.id))
            .collect(),
    }
}

#[tokio::test(start_paused = true)]
async fn vf_why_agrees_with_serving_evaluator_and_wire_endpoints() {
    let sources = Arc::new(SwappableSources::new());
    let switches = ClientSwitches::for_tests();
    let why = Arc::new(Why::for_tests(
        Arc::clone(&sources),
        FallbackCaches::default(),
        Arc::new(CountryLists::starting_at_default()),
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
            let evaluate_tweets = Arc::clone(&evaluate_tweets);
            async move {
                let country = case
                    .world
                    .viewer
                    .country
                    .clone()
                    .unwrap_or_else(|| "us".to_owned());
                sources.set(case.world.build_sources());
                let ask = Ask::for_tests(
                    case.post,
                    case.world.viewer.id,
                    country.clone(),
                    case.world.viewer.client,
                    &case.levels,
                    case.quoted_by,
                );
                let answers = why.judge(&ask).await;
                if answers.len() != case.levels.len() {
                    return Err(format!(
                        "Why::judge returned {} answers for {} levels",
                        answers.len(),
                        case.levels.len()
                    ));
                }

                for answer in &answers {
                    let level = answer.level();
                    let rpc = answer.rpc();
                    let _rendered = answer.to_string();

                    match rpc {
                        Rpc::FilterTweets => {
                            sources.set(case.world.build_sources());
                            let raw = RawCandidate {
                                tweet_id: TweetId(case.post),
                                request_author_id: None,
                            };
                            let post = PlacedCandidate::standalone(raw);
                            let mut batch = crate::ingress::filter_tweets_batch(
                                evaluator.rule_engine(),
                                &switches,
                                RequestViewer::new(case.world.viewer.id, Some(country.clone())),
                                level,
                                vec![post],
                            );
                            batch.facts =
                                batch.facts.with_experiments(RequestExperiments::default());
                            let metrics = Metrics::none()
                                .request(Endpoint::FilterTweets, RequestLevel::Named(level));
                            let (_, outcomes, _) =
                                evaluator.run(batch, &metrics, &mut NoTrace).await;
                            let serving_eval = &outcomes[0].evaluation;
                            if answer.evaluation() != serving_eval {
                                return Err(format!(
                                    "vf-why vs PostEvaluator mismatch on {level:?} (FilterTweets):\n  why:     {:?}\n  serving: {:?}",
                                    answer.evaluation(),
                                    serving_eval
                                ));
                            }
                            if verdict_deciding_ids(answer.evaluation().verdict())
                                != verdict_deciding_ids(serving_eval.verdict())
                            {
                                return Err(format!("deciding RuleId mismatch on {level:?}"));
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
                            if answer.served() != &wire_label {
                                return Err(format!(
                                    "vf-why served label vs FilterTweets wire mismatch on {level:?}:\n  why:  {:?}\n  wire: {:?}",
                                    answer.served(),
                                    wire_label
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
                            let batch = crate::ingress::evaluate_tweets_batch(
                                evaluator.rule_engine(),
                                &switches,
                                RequestViewer::with_context(
                                    case.world.viewer.id,
                                    Some(ctx.clone()),
                                ),
                                level,
                                candidates,
                            );
                            let metrics = Metrics::none()
                                .request(Endpoint::EvaluateTweets, RequestLevel::Named(level));
                            let (_, outcomes, quote_passes) =
                                evaluator.run(batch, &metrics, &mut NoTrace).await;
                            let serving_outcome = outcomes
                                .iter()
                                .find(|o| o.key() == requested.key())
                                .unwrap();
                            if answer.evaluation() != &serving_outcome.evaluation {
                                return Err(format!(
                                    "vf-why vs PostEvaluator mismatch on {level:?} (EvaluateTweets):\n  why:     {:?}\n  serving: {:?}",
                                    answer.evaluation(),
                                    serving_outcome.evaluation
                                ));
                            }
                            if verdict_deciding_ids(answer.evaluation().verdict())
                                != verdict_deciding_ids(serving_outcome.evaluation.verdict())
                            {
                                return Err(format!("deciding RuleId mismatch on {level:?}"));
                            }
                            if treatment::decided_by(answer.evaluation().verdict())
                                != treatment::decided_by(serving_outcome.evaluation.verdict())
                            {
                                return Err(format!("decided_by mismatch on {level:?}"));
                            }
                            let serving_quote_outcome = case.quoted_by.and_then(|_| {
                                quote_passes
                                    .ran()
                                    .iter()
                                    .find(|p| p.key == requested.key())
                                    .map(|p| <&'static str>::from(&p.outcome))
                            });
                            if answer.quote_outcome() != serving_quote_outcome {
                                return Err(format!(
                                    "quote pass outcome mismatch on {level:?}: why={:?} serving={:?}",
                                    answer.quote_outcome(),
                                    serving_quote_outcome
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
                            if answer.served() != &wire_label {
                                return Err(format!(
                                    "vf-why served label vs EvaluateTweets wire mismatch on {level:?} (quoted_by={:?}):\n  why:  {:?}\n  wire: {:?}",
                                    case.quoted_by,
                                    answer.served(),
                                    wire_label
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

#[derive(Clone, Debug)]
struct PolicyFoldCase {
    level: SafetyLevel,
    viewer: ViewerFeatures,
    candidate: PostCandidate,
    placement: Placement,
}

impl PolicyFoldCase {
    fn generate(rng: &mut Rng) -> Self {
        let level = *rng.choose(SafetyLevel::VARIANTS);
        let viewer_id = rng.weighted(3, 4).then(|| *rng.choose(&[10u64, 100]));
        let mut switches_on = ClientSwitchSet::NONE;
        for &sw in ClientSwitch::VARIANTS {
            if rng.bool() {
                switches_on = switches_on.with(sw);
            }
        }
        let verify_blur_support = rng
            .weighted(3, 4)
            .then(|| *rng.choose(VerifyBlurSupport::VARIANTS));
        let mut rule_switches = RuleSwitchSet::NONE;
        for &sw in RuleSwitch::VARIANTS {
            if rng.bool() {
                rule_switches = rule_switches.with(sw);
            }
        }
        let mut exp_set = ExperimentSet::NONE;
        for &exp in Experiment::VARIANTS {
            if rng.bool() {
                exp_set = exp_set.with(exp);
            }
        }
        let country = rng
            .weighted(3, 4)
            .then(|| (*rng.choose(&["us", "gb", "de", "in", "ci"])).to_owned());
        let facts = RequestFacts::new(
            RequestViewer::new(viewer_id, country),
            ClientCapability {
                verify_blur_support,
                switches_on,
            },
        )
        .with_rule_switches(rule_switches)
        .with_experiments(RequestExperiments::resolved(exp_set));
        let viewer = match viewer_id {
            None => Viewer::LoggedOut,
            Some(id) => Viewer::LoggedIn {
                id,
                profile: ViewerProfile {
                    allows_sensitive_media: rng.bool(),
                    viewer_age: *rng.choose(&[
                        ViewerAge::Unknown,
                        ViewerAge::NotStated,
                        ViewerAge::Known(15),
                        ViewerAge::Known(25),
                    ]),
                    has_verified_badge: rng.bool(),
                    has_idv_premium: rng.bool(),
                    is_read_only: rng.bool(),
                    account_country_code: rng
                        .bool()
                        .then(|| (*rng.choose(&["us", "gb"])).to_owned()),
                    is_suspended: rng.weighted(1, 5),
                    is_deactivated: rng.weighted(1, 5),
                    has_uqf_enabled: rng.bool(),
                    mention_filter_is_following: rng.bool(),
                    has_blink_label: rng.bool(),
                    ..Default::default()
                },
                has_age_verified_18_label: rng.bool(),
            },
        };
        let viewer_features = ViewerFeatures { viewer, facts };

        let mut author_labels = AuthorLabelSet::default();
        for &al in AuthorLabel::VARIANTS {
            if rng.weighted(1, 8) {
                author_labels.insert(al);
            }
        }
        let author = UserEntity {
            id: *rng.choose(&[10u64, 20]),
            features: AuthorFeatures {
                is_suspended: rng.weighted(1, 6),
                is_deactivated: rng.weighted(1, 6),
                is_protected: rng.weighted(1, 5),
                is_nsfw_user: rng.weighted(1, 5),
                is_nsfw_admin: rng.weighted(1, 5),
                is_erased: rng.weighted(1, 8),
                is_offboarded: rng.weighted(1, 8),
            },
            labels: author_labels,
            ..Default::default()
        };
        let mut edges = EdgeSet::default();
        let mut failed = Hydrators::empty();
        for &h in Hydrator::VARIANTS {
            if rng.weighted(1, 6) {
                failed = failed.with(h);
            }
            if h.is_viewer_edge() && rng.weighted(1, 4) {
                edges = edges.with(h);
            }
        }
        let mut labels = SafetyLabelMap::default();
        for &lt in &[
            SafetyLabelType::BOUNCE,
            SafetyLabelType::NSFW_HIGH_PRECISION,
            SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION,
            SafetyLabelType::SPAM_HIGH_RECALL,
            SafetyLabelType::DO_NOT_AMPLIFY,
            SafetyLabelType::FOSNR_ABUSE_INSULTS,
            SafetyLabelType::FOSNR_VIOLENT_SPEECH,
            SafetyLabelType::MISINFO_CIVIC,
            SafetyLabelType::FOR_EMERGENCY_USE_ONLY,
            SafetyLabelType::REGULATED_GOODS_GAMBLING,
        ] {
            if rng.weighted(1, 5) {
                labels = labels.with_source(lt, "Episodic");
                if rng.bool() {
                    labels = labels.assigned_by_agent(lt);
                }
            }
        }
        let candidate = PostCandidate {
            author,
            edges,
            post: PostEntity {
                tweet_id: 1,
                source_tweet_id: rng.weighted(1, 4).then_some(5),
                tweet_features: TweetFeatures {
                    text: PostText::from("hello world"),
                    media: MediaFeature {
                        has_media: rng.bool(),
                        has_uploaded_media: rng.bool(),
                        has_dmca_media: rng.weighted(1, 6),
                        geo_allow_list: Vec::new(),
                        geo_deny_list: if rng.weighted(1, 6) {
                            vec!["us".to_owned()]
                        } else {
                            Vec::new()
                        },
                    },
                    takedown_reasons: if rng.weighted(1, 6) {
                        vec![TakedownReason::Dmca]
                    } else {
                        Vec::new()
                    },
                    nsfw: NsfwFeature {
                        user: rng.weighted(1, 5),
                        admin: rng.weighted(1, 5),
                    },
                    is_nullcast: rng.weighted(1, 6),
                    community_id: rng.weighted(1, 5).then(|| NonZeroU64::new(700).unwrap()),
                    trusted_friends_list_id: rng.weighted(1, 6).then_some(800),
                    latest_edit_tweet_id: rng.weighted(1, 5).then_some(2),
                    exclusive_conversation_author_id: rng.weighted(1, 6).then_some(20),
                    article_id: rng.weighted(1, 6).then(|| NonZeroU64::new(900).unwrap()),
                    narrowcast_place_id: rng.weighted(1, 6).then_some(5001),
                    reaction_context: None,
                    quoted_tweet_id: None,
                },
                safety_labels: labels,
                conversation_control: rng.weighted(1, 4).then(|| ConversationControlFeatures {
                    viewer_country: Some("us".into()),
                    control: ConversationControl {
                        arm: *rng.choose(&[
                            ConversationControlArm::ByInvitation,
                            ConversationControlArm::Community,
                            ConversationControlArm::Followers,
                            ConversationControlArm::MyNetwork,
                            ConversationControlArm::Subscribers,
                            ConversationControlArm::Co,
                        ]),
                        conversation_tweet_author_id: 20,
                        invited_user_ids: Vec::new(),
                        invite_via_mention: None,
                        allowed_country_codes: vec!["us".to_owned()],
                    },
                }),
                community_moderation: CommunityModeration {
                    is_hidden: rng.weighted(1, 6),
                    is_author_removed: rng.weighted(1, 6),
                },
                viewer_is_community_moderator: *rng.choose(&[None, Some(false), Some(true)]),
                viewer_is_removed_from_community: rng.weighted(1, 6),
                article_lifecycle: *rng.choose(&[
                    None,
                    Some(ArticleLifecycle::Published),
                    Some(ArticleLifecycle::Draft),
                    Some(ArticleLifecycle::SoftDeleted),
                ]),
                article_has_media: rng.bool(),
                reacted_to_post_safety_labels: SafetyLabelMap::default(),
                reacted_to_author_is_protected: rng.weighted(1, 6),
                conversation_root_author_blocks_viewer: rng.weighted(1, 6),
            },
            failed,
        };
        let placement = match rng.next_usize(3) {
            0 => Placement::Standalone,
            1 => Placement::InnerQuoted { outer: TweetId(9) },
            _ => Placement::RetweetSource,
        };
        Self {
            level,
            viewer: viewer_features,
            candidate,
            placement,
        }
    }
}

impl Shrink for PolicyFoldCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for h in self.candidate.failed.iter() {
            let mut candidate = self.candidate.clone();
            candidate.failed = candidate.failed.without(h);
            out.push(Self {
                candidate,
                ..self.clone()
            });
        }
        out
    }
}

#[test]
fn total_observer_agrees_with_no_trace_across_multi_hydrator_failures_and_switches() {
    let engine = RuleEngine::for_tests();
    check_prop(
        "total_observer_agrees_with_no_trace_across_multi_hydrator_failures_and_switches",
        400,
        PolicyFoldCase::generate,
        |case| {
            let served = engine.evaluate(case.level, &case.viewer, &case.candidate, case.placement);
            let traced =
                engine.evaluate_total(case.level, &case.viewer, &case.candidate, case.placement);
            if served != traced.evaluation {
                return Err(format!(
                    "Post Policy NoTrace vs Total mismatch on {:?}:\n  served: {served:?}\n  traced: {:?}",
                    case.level, traced.evaluation
                ));
            }
            let user = UserCandidate::author_of(&case.candidate);
            let user_served = engine.evaluate_user(case.level, &case.viewer, &user, case.placement);
            let user_traced =
                engine.evaluate_user_total(case.level, &case.viewer, &user, case.placement);
            if user_served != user_traced.evaluation {
                return Err(format!(
                    "User Policy NoTrace vs Total mismatch on {:?}:\n  served: {user_served:?}\n  traced: {:?}",
                    case.level, user_traced.evaluation
                ));
            }
            Ok(())
        },
    );
}
