use super::*;
use crate::clients::socialgraph_client::Graph;
use crate::hydration::decode::tweet::TweetState;
use crate::hydration::sources::{suspended, Fault, InMemorySources, Source};
use crate::metrics::Metrics;
use crate::models::{
    ClientSwitch, Evaluation, PlacedCandidate, RawCandidate, RetweetMerge, SafetyLabelType,
    TweetFeatures, TweetId,
};
use crate::post_evaluator::{NoTrace, PostBatch};
use crate::rules::fixtures::CLIENT_CLASSES;
use crate::rules::RuleEngine;
use crate::scenario::{label_map, protected_user, reaction_to, tweet_data, Wire};
use std::collections::HashMap;
use std::num::NonZeroU64;
use xai_core_entities::entities::{
    ExtendedProfile, GizmoduckUser, GizmoduckUserResult, Label, Labels, PureCoreData, Safety,
    UserResponseState,
};
use xai_safety_label_store_proto as sls_pb;
use xai_x_thrift::action::{
    self, Action, AnyInterstitial, AppealablePolicy, AppealableReason, Avoid, BrandSafetyRiskLevel,
    ConversationSectionAbusiveQuality, DropReason, Interstitial, InterstitialReason,
    SoftIntervention, SoftInterventionDisplayType, SoftInterventionReason, Tombstone,
    TombstoneReason, TweetInterstitial,
};
use xai_x_thrift::safety_level::SafetyLevel as ThriftLevel;
use xai_x_thrift::safety_result::{
    FilteredReason as ThriftFilteredReason, SafetyResult, SafetyResultReason,
};
use xai_x_thrift::tweet_service::{
    TweetFieldsResultFiltered, TweetFieldsResultFound, TweetFieldsResultNotFound,
    TweetFieldsResultState,
};
use xai_x_thrift::user_labels::LabelValue;

fn encoded(state: &TweetFieldsResultState) -> Outcome {
    Outcome::ResultStateThriftCompact(xai_x_thrift::serialize_compact(state).unwrap().into())
}

fn filtered(reason: ThriftFilteredReason) -> Outcome {
    encoded(&TweetFieldsResultState::Filtered(
        TweetFieldsResultFiltered::new(reason),
    ))
}

#[tokio::test]
async fn evaluate_tweets_gates_levels_maps_outcomes_and_merges_retweet_sources() {
    let core = |author_id, source_tweet_id| PureCoreData {
        author_id,
        source_tweet_id,
        ..Default::default()
    };
    let sources = Arc::new(
        InMemorySources::default()
            .tweet_features(1, TweetFeatures::default())
            .fail_key(Source::TesPureCoreData, 1)
            .pure_core(3, core(30, None))
            .pure_core(4, core(40, Some(6)))
            .pure_core(5, core(50, Some(6)))
            .pure_core(6, core(60, None))
            .pure_core(7, core(70, Some(8)))
            .authors(&[30, 40, 50, 70])
            .user(
                60,
                GizmoduckUserResult {
                    user: Some(GizmoduckUser {
                        safety: Safety {
                            suspended: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    }),
                    response_state: Some(UserResponseState::Found),
                },
            ),
    );
    let wire = Wire::new(Arc::<InMemorySources>::clone(&sources));
    for (level, code) in [
        (0, tonic::Code::Unimplemented),
        (4, tonic::Code::Unimplemented),
        (
            ThriftLevel::QUOTED_TWEET_RULES.0,
            tonic::Code::Unimplemented,
        ),
        (
            ThriftLevel::IMMERSIVE_EXPANDED_RECOMMENDATIONS.0,
            tonic::Code::Unimplemented,
        ),
        (9999, tonic::Code::InvalidArgument),
    ] {
        let error = wire
            .send(vf_pb::EvaluateTweetsRequest {
                safety_level: level,
                ..Default::default()
            })
            .await
            .unwrap_err();
        assert_eq!(error.code(), code);
    }
    let tweets = vec![
        tweet_data(1, None),
        tweet_data(1, Some(2)),
        tweet_data(3, None),
        tweet_data(3, None),
    ];
    for (level, quoted, evaluated) in [
        (
            ThriftLevel::FILTER_ALL.0,
            Outcome::NotEvaluated(vf_pb::NotEvaluated {}),
            filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Drop(action::Drop::new(Some(DropReason::Unspecified(true)), None)),
            ))),
        ),
        (
            ThriftLevel::TIMELINE_HOME_HYDRATION.0,
            Outcome::Failed(vf_pb::Failed {}),
            encoded(&TweetFieldsResultState::Found(TweetFieldsResultFound::new(
                None,
            ))),
        ),
    ] {
        let sent = wire
            .send(vf_pb::EvaluateTweetsRequest {
                safety_level: level,
                tweets: tweets.clone(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            sent,
            vec![
                Outcome::Failed(vf_pb::Failed {}),
                quoted,
                evaluated.clone(),
                evaluated,
            ]
        );
    }
    let suspended = filtered(ThriftFilteredReason::AuthorIsSuspended(true));
    for (tweet_ids, core_data_calls, outcomes) in [
        (vec![4, 6], 1, vec![suspended.clone(), suspended.clone()]),
        (vec![5, 7], 2, vec![suspended, not_found()]),
    ] {
        let calls_before = sources.keys(Source::TesPureCoreData).len();
        let sent = wire
            .send(vf_pb::EvaluateTweetsRequest {
                safety_level: 8,
                tweets: tweet_ids
                    .into_iter()
                    .map(|id| tweet_data(id, None))
                    .collect(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(
            sources.keys(Source::TesPureCoreData).len() - calls_before,
            core_data_calls
        );
        assert_eq!(sent, outcomes);
    }
}

#[tokio::test]
async fn an_author_removed_community_post_and_its_retweet_drop_or_fail_with_the_lookup() {
    use crate::models::CommunityModeration;
    use std::num::NonZeroU64;
    let dropped = filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
        None,
        Action::Drop(action::Drop::new(None, None)),
    )));
    for (fault, outcome) in [(None, dropped), (Some(Fault::Fails), failed())] {
        let mut world = InMemorySources::default()
            .pure_core(
                4,
                PureCoreData {
                    author_id: 40,
                    source_tweet_id: Some(6),
                    ..Default::default()
                },
            )
            .tweet(6, 60)
            .tweet_features(
                6,
                TweetFeatures {
                    community_id: NonZeroU64::new(500),
                    ..Default::default()
                },
            )
            .community_moderation(
                6,
                CommunityModeration {
                    is_hidden: false,
                    is_author_removed: true,
                },
            )
            .authors(&[40, 60]);
        if let Some(fault) = fault {
            world = world.fault(Source::CommunityModeration, fault);
        }
        let sent = Wire::new(Arc::new(world))
            .send(vf_pb::EvaluateTweetsRequest {
                safety_level: ThriftLevel::TIMELINE_HOME_HYDRATION.0,
                viewer_id: Some(50),
                tweets: vec![tweet_data(4, None), tweet_data(6, None)],
            })
            .await
            .unwrap();
        assert_eq!(sent, [outcome.clone(), outcome], "{fault:?}");
    }
}

#[tokio::test]
async fn a_tweet_shown_standalone_and_quoted_gets_one_outcome_per_entry_in_request_order() {
    use crate::models::SafetyLabelType;
    let bounced = xai_safety_label_store_proto::SafetyLabelMap {
        labels: HashMap::from([(
            SafetyLabelType::BOUNCE.0,
            xai_safety_label_store_proto::SafetyLabel::default(),
        )]),
    };
    let wire = Wire::new(Arc::new(
        InMemorySources::default()
            .tweet(1, 10)
            .labels(1, bounced)
            .authors(&[10]),
    ));
    let dropped = filtered(ThriftFilteredReason::TweetIsBounced(true));
    let tombstoned = filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
        None,
        Action::Tombstone(action::Tombstone::new(
            Some(action::TombstoneReason::BOUNCED),
            None,
        )),
    )));
    for (level, viewer_id, outcomes) in [
        (
            ThriftLevel::TIMELINE_HOME_HYDRATION,
            Some(10),
            vec![shown(), tombstoned, shown()],
        ),
        (
            ThriftLevel::TIMELINE_HOME_HYDRATION,
            Some(VIEWER),
            vec![dropped.clone(); 3],
        ),
        (ThriftLevel::TIMELINE_HOME_HYDRATION, None, vec![dropped; 3]),
        (
            ThriftLevel::TIMELINE_HOME,
            Some(10),
            vec![
                shown(),
                Outcome::NotEvaluated(vf_pb::NotEvaluated {}),
                shown(),
            ],
        ),
    ] {
        let sent = wire
            .send(vf_pb::EvaluateTweetsRequest {
                safety_level: level.0,
                viewer_id,
                tweets: vec![
                    tweet_data(1, None),
                    tweet_data(1, Some(2)),
                    tweet_data(1, None),
                ],
            })
            .await
            .unwrap();
        assert_eq!(sent, outcomes, "{level:?} {viewer_id:?}");
    }
}

const VIEWER: u64 = 50;

async fn evaluate_tweets(
    world: InMemorySources,
    level: ThriftLevel,
    tweet_ids: &[u64],
) -> Vec<Outcome> {
    Wire::new(Arc::new(world))
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: level.0,
            viewer_id: Some(VIEWER),
            tweets: tweet_ids
                .iter()
                .map(|&tweet_id| tweet_data(tweet_id, None))
                .collect(),
        })
        .await
        .unwrap()
}

fn shown() -> Outcome {
    encoded(&TweetFieldsResultState::Found(TweetFieldsResultFound::new(
        None,
    )))
}

fn failed() -> Outcome {
    Outcome::Failed(vf_pb::Failed {})
}

fn not_found() -> Outcome {
    encoded(&TweetFieldsResultState::NotFound(
        TweetFieldsResultNotFound::new(false, false, None),
    ))
}

#[tokio::test(start_paused = true)]
async fn a_requested_post_tes_reports_missing_sends_its_deletion_state_when_tweet_state_answers() {
    use crate::hydration::decode::tweet::TweetState;
    use crate::hydration::fallback_cache::FallbackCaches;
    use crate::hydration::BEST_EFFORT_HYDRATION_TIMEOUT;
    use crate::metrics::families::TWEET_STATE_KEYS;
    use crate::scenario::{raw, Scenario};
    let world = || {
        InMemorySources::default()
            .tweet(1, 10)
            .retweet(8, 10, 9, Some(10))
            .tweet(11, 99)
            .authors(&[10])
            .tweet_state(2, TweetState::BounceDeleted)
            .tweet_state(3, TweetState::Deleted)
            .tweet_state(4, TweetState::NotFound)
            .tweet_state(5, TweetState::Found)
            .tweet_state(6, TweetState::BounceDeleted)
            .fail_key(Source::TesTweetState, 6)
            .tweet_state(9, TweetState::Deleted)
    };
    let deleted = |bounce_deleted| {
        encoded(&TweetFieldsResultState::NotFound(
            TweetFieldsResultNotFound::new(true, bounce_deleted, None),
        ))
    };
    let sources = Arc::new(world());
    let (metrics, recording) = Metrics::recording();
    let wire = Wire::serving(
        Arc::<InMemorySources>::clone(&sources),
        FallbackCaches::default(),
        None,
        metrics,
    );
    let sent = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: ThriftLevel::TIMELINE_HOME_HYDRATION.0,
            viewer_id: Some(VIEWER),
            tweets: [1, 2, 3, 4, 5, 6, 7, 8, 11]
                .map(|tweet_id| tweet_data(tweet_id, None))
                .to_vec(),
        })
        .await
        .unwrap();
    assert_eq!(
        sent,
        [
            shown(),
            deleted(true),
            deleted(false),
            not_found(),
            not_found(),
            not_found(),
            not_found(),
            not_found(),
            not_found(),
        ]
    );
    assert_eq!(
        sources.keys(Source::TesTweetState),
        [vec![2, 3, 4, 5, 6, 7]]
    );
    let mut states: Vec<(String, f64)> = recording
        .take(&TWEET_STATE_KEYS.family)
        .into_iter()
        .map(|sample| (sample.label("state").unwrap().to_owned(), sample.value))
        .collect();
    states.sort_by(|a, b| a.0.cmp(&b.0));
    let expected = [
        ("bounce_deleted", 1.0),
        ("deleted", 1.0),
        ("failed", 1.0),
        ("found", 1.0),
        ("not_found", 2.0),
    ];
    assert_eq!(
        states,
        expected.map(|(state, keys)| (state.to_owned(), keys))
    );

    let filter_tweets = Scenario::new(world(), SafetyLevel::TimelineHomeHydration);
    let filtered = filter_tweets.sources();
    filter_tweets.hydrate(&[raw(2, None)]).await;
    assert!(filtered.keys(Source::TesTweetState).is_empty());

    let hung = world().fault(Source::TesTweetState, Fault::Hangs);
    let started = tokio::time::Instant::now();
    assert_eq!(
        evaluate_tweets(hung, ThriftLevel::TIMELINE_HOME_HYDRATION, &[1, 2]).await,
        [shown(), not_found()]
    );
    assert_eq!(started.elapsed(), BEST_EFFORT_HYDRATION_TIMEOUT);

    let budget = BEST_EFFORT_HYDRATION_TIMEOUT / 2;
    let hung = Scenario::new(
        world().fault(Source::TesTweetState, Fault::Hangs),
        SafetyLevel::TimelineHomeHydration,
    )
    .retweet_merge(RetweetMerge::Merged);
    let started = tokio::time::Instant::now();
    xai_x_rpc::CallContext {
        deadline: Some(started + budget),
    }
    .scope(hung.hydrate(&[raw(2, None)]))
    .await;
    assert_eq!(started.elapsed(), budget);
}

#[tokio::test(start_paused = true)]
async fn a_hung_flock_call_fails_a_post_only_through_a_must_have_node_it_carries() {
    use crate::hydration::{
        Hydrator, BEST_EFFORT_HYDRATION_TIMEOUT, HYDRATION_TIMEOUT, INBOUND_ALLOWANCE,
    };
    use crate::models::{RequestFacts, SafetyLabelType};
    use crate::rules::fixtures::{allow, dropped};
    use xai_visibility_filtering::models::FilteredReason;
    let protected = GizmoduckUserResult {
        user: Some(GizmoduckUser {
            safety: Safety {
                is_protected: true,
                ..Default::default()
            },
            ..Default::default()
        }),
        response_state: Some(UserResponseState::Found),
    };
    let spam = xai_safety_label_store_proto::SafetyLabelMap {
        labels: HashMap::from([(
            SafetyLabelType::SPAM.0,
            xai_safety_label_store_proto::SafetyLabel::default(),
        )]),
    };
    let world = || {
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 30)
            .labels(3, spam.clone())
            .authors(&[10, 30])
            .user(20, protected.clone())
            .fault(Source::Flock, Fault::Hangs)
    };
    let verdicts = [
        allow(),
        dropped(FilteredReason::AuthorIsProtected, "protected_author/drop"),
        dropped(FilteredReason::PossiblyUndesirable, "spam/drop/undesirable"),
    ];
    let served = vec![
        shown(),
        filtered(ThriftFilteredReason::AuthorIsProtected(true)),
        filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
            None,
            Action::Drop(action::Drop::new(None, None)),
        ))),
    ];
    for (level, thrift, is_partial, outcomes, answered_at) in [
        (
            SafetyLevel::TimelineHomeHydration,
            ThriftLevel::TIMELINE_HOME_HYDRATION,
            false,
            served,
            BEST_EFFORT_HYDRATION_TIMEOUT,
        ),
        (
            SafetyLevel::TimelineHomeRecommendations,
            ThriftLevel::TIMELINE_HOME_RECOMMENDATIONS,
            true,
            vec![failed(); 3],
            HYDRATION_TIMEOUT - INBOUND_ALLOWANCE,
        ),
        (
            SafetyLevel::TimelineHome,
            ThriftLevel::TIMELINE_HOME,
            true,
            vec![failed(); 3],
            HYDRATION_TIMEOUT - INBOUND_ALLOWANCE,
        ),
    ] {
        let post_evaluator = PostEvaluator::new(
            Arc::new(world()),
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        );
        let request = |retweet_merge| PostBatch {
            facts: RequestFacts::logged_in(VIEWER),
            safety_level: level,
            candidates: [1, 2, 3]
                .map(|tweet_id| {
                    PlacedCandidate::standalone(RawCandidate {
                        tweet_id: TweetId(tweet_id),
                        request_author_id: None,
                    })
                })
                .to_vec(),
            retweet_merge,
        };
        for (retweet_merge, endpoint) in [
            (RetweetMerge::Unmerged, Endpoint::FilterTweets),
            (RetweetMerge::Merged, Endpoint::EvaluateTweets),
        ] {
            let metrics = Metrics::none().request(endpoint, RequestLevel::Named(level));
            let (_, outcomes) = post_evaluator
                .run(request(retweet_merge), &metrics, &mut NoTrace)
                .await;
            assert!(
                outcomes[1]
                    .evaluation
                    .fail_open_defaults()
                    .contains(Hydrator::Follows),
                "{level:?}"
            );
            for (outcome, verdict) in outcomes.into_iter().zip(&verdicts) {
                assert_eq!(
                    matches!(outcome.evaluation, Evaluation::Partial { .. }),
                    is_partial,
                    "{level:?} {:?}",
                    outcome.evaluation
                );
                assert_eq!(&outcome.evaluation.into_verdict(), verdict, "{level:?}");
            }
        }
        let started = tokio::time::Instant::now();
        assert_eq!(
            evaluate_tweets(world(), thrift, &[1, 2, 3]).await,
            outcomes,
            "{level:?}"
        );
        assert_eq!(started.elapsed(), answered_at, "{level:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_failed_must_have_lookup_fails_exactly_the_posts_it_failed_for() {
    let world = || {
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 30)
            .authors(&[10, 20, 30])
    };
    for (world, outcomes) in [
        (
            world().fail_key(Source::SafetyLabels, 2),
            vec![shown(), failed(), shown()],
        ),
        (
            world().fault(Source::GizmoduckViewer, Fault::Fails),
            vec![failed(); 3],
        ),
    ] {
        assert_eq!(
            evaluate_tweets(world, ThriftLevel::TIMELINE_HOME_HYDRATION, &[1, 2, 3]).await,
            outcomes
        );
    }
}

#[tokio::test]
async fn a_conversation_control_limit_carries_its_prompt_in_the_request_language() {
    use crate::hydration::sources::control;
    use crate::models::SafetyLabelType;
    use crate::scenario::label_map;
    use xai_core_entities::entities::ConversationControlArm;
    use xai_x_thrift::action::{
        AnyInterstitial, CtaLimitedActionPrompt, Interstitial, InterstitialReason, LimitedAction,
        LimitedActionCtaType, LimitedActionPrompt, LimitedActionsPolicy, LimitedEngagements,
        TweetInterstitial,
    };
    let wire = Wire::new(Arc::new(
        InMemorySources::default()
            .tweet(1, 10)
            .control(1, control(ConversationControlArm::ByInvitation, 10, &[]))
            .tweet(2, 10)
            .control(2, control(ConversationControlArm::ByInvitation, 10, &[]))
            .labels(2, label_map(SafetyLabelType::NSFW_HIGH_PRECISION))
            .authors(&[10]),
    ));
    let decode = |outcome: &Outcome| match outcome {
        Outcome::ResultStateThriftCompact(bytes) => {
            xai_x_thrift::deserialize_compact::<TweetFieldsResultState>(bytes).unwrap()
        }
        other @ (Outcome::NotEvaluated(_) | Outcome::Failed(_)) => {
            panic!("expected compact thrift state, got {other:?}")
        }
    };
    for (language, subtext) in [
        ("", "Only some accounts can reply."),
        ("ja", "一部のアカウントのみが返信できます。"),
        ("JA", "一部のアカウントのみが返信できます。"),
    ] {
        let context = TwitterContextViewer {
            request_language_code: language.to_string(),
            ..TwitterContextViewer::default()
        };
        let sent = wire
            .send_with_context(
                &context,
                vf_pb::EvaluateTweetsRequest {
                    safety_level: ThriftLevel::TIMELINE_HOME_HYDRATION.0,
                    viewer_id: Some(VIEWER),
                    tweets: vec![tweet_data(1, None), tweet_data(2, None)],
                },
            )
            .await
            .unwrap();
        let thrift_limit = LimitedEngagements::new(
            action::LimitedEngagementReason::ConversationControl(action::ConversationControl::new()),
            LimitedActionsPolicy::new(vec![LimitedAction::new(
                action::LimitedActionType::REPLY,
                LimitedActionPrompt::CtaLimitedActionPrompt(CtaLimitedActionPrompt::new(
                    "Who can reply?".to_string(),
                    subtext.to_string(),
                    LimitedActionCtaType::SEE_CONVERSATION,
                )),
            )]),
            "limited_replies".to_string(),
        );
        let found = |action| {
            TweetFieldsResultState::Found(TweetFieldsResultFound::new(
                ThriftFilteredReason::SafetyResult(SafetyResult::new(None, action)),
            ))
        };
        assert_eq!(
            decode(&sent[0]),
            found(Action::LimitedEngagements(thrift_limit.clone())),
            "{language:?} limited"
        );
        assert_eq!(
            decode(&sent[1]),
            found(Action::TweetInterstitial(TweetInterstitial {
                interstitial: Some(AnyInterstitial::Interstitial(Interstitial::new(
                    InterstitialReason::ContainsNsfwMedia(true),
                    None,
                ))),
                limited_engagements: Some(thrift_limit),
                ..TweetInterstitial::default()
            })),
            "{language:?} composite"
        );
    }
}

#[tokio::test]
async fn the_forwarded_client_reaches_the_fetched_source_and_no_header_gets_the_defaults() {
    use crate::rules::fixtures::CLIENT_CLASSES;
    let world = Arc::new(
        InMemorySources::default()
            .pure_core(
                4,
                PureCoreData {
                    author_id: 40,
                    source_tweet_id: Some(6),
                    ..Default::default()
                },
            )
            .tweet(6, 60)
            .community_post(6, 500),
    );
    let wire = Wire::new(Arc::<InMemorySources>::clone(&world));
    let class = CLIENT_CLASSES
        .iter()
        .find(|class| {
            class
                .capability
                .has(ClientSwitch::CommunityViewerRemovedLimits)
        })
        .unwrap();
    let context = TwitterContextViewer {
        client_application_id: class.app_id,
        user_agent: class.user_agent.into(),
        ..TwitterContextViewer::default()
    };
    let request = || vf_pb::EvaluateTweetsRequest {
        safety_level: ThriftLevel::TIMELINE_HOME_HYDRATION.0,
        viewer_id: Some(1),
        tweets: vec![tweet_data(4, None)],
    };
    wire.send_with_context(&context, request()).await.unwrap();
    assert_eq!(world.keys(Source::CommunityViewerRemoved), [vec![500]]);
    wire.send(request()).await.unwrap();
    assert_eq!(world.keys(Source::CommunityViewerRemoved), [vec![500]]);
}

#[tokio::test]
async fn evaluate_tweets_serves_tweet_detail_fosnr_logged_out_tombstone_and_author_warning() {
    const AUTHOR: u64 = 10;
    const FOLLOWER: u64 = 50;
    const NON_FOLLOWER: u64 = 51;

    let mut nsfw_media = TweetFeatures::default();
    nsfw_media.media.has_media = true;

    let wire = Wire::new(Arc::new(
        InMemorySources::default()
            .tweet(1, AUTHOR)
            .labels(1, label_map(SafetyLabelType::FOSNR_HATEFUL_CONDUCT))
            .tweet(2, AUTHOR)
            .tweet_features(2, nsfw_media)
            .labels(2, label_map(SafetyLabelType::NSFW_HIGH_PRECISION))
            .authors(&[AUTHOR])
            .viewer(FOLLOWER, GizmoduckUser::default())
            .viewer(NON_FOLLOWER, GizmoduckUser::default())
            .viewer(AUTHOR, GizmoduckUser::default())
            .edge(Graph::Follows, FOLLOWER, AUTHOR),
    ));
    let decode = |outcome: &Outcome| match outcome {
        Outcome::ResultStateThriftCompact(bytes) => {
            xai_x_thrift::deserialize_compact::<TweetFieldsResultState>(bytes).unwrap()
        }
        other @ (Outcome::NotEvaluated(_) | Outcome::Failed(_)) => {
            panic!("expected compact thrift state, got {other:?}")
        }
    };
    let web = CLIENT_CLASSES
        .iter()
        .find(|class| class.name == "web")
        .unwrap();
    let web_ctx = TwitterContextViewer {
        client_application_id: web.app_id,
        user_agent: web.user_agent.into(),
        request_country_code: "us".into(),
        ..TwitterContextViewer::default()
    };

    let non_follower = wire
        .send_with_context(
            &web_ctx,
            vf_pb::EvaluateTweetsRequest {
                safety_level: ThriftLevel::TWEET_DETAIL.0,
                viewer_id: Some(NON_FOLLOWER),
                tweets: vec![tweet_data(1, None)],
            },
        )
        .await
        .unwrap();
    assert_eq!(
        decode(&non_follower[0]),
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                SafetyResultReason::FOSNR_HATEFUL_CONDUCT,
                Action::TweetInterstitial(TweetInterstitial {
                    interstitial: Some(AnyInterstitial::Interstitial(Interstitial::new(
                        InterstitialReason::FosnrReason(Box::new(AppealableReason::new(
                            3,
                            Box::new(AppealablePolicy::HATEFUL_CONDUCT),
                            true,
                            false,
                        ))),
                        None,
                    ))),
                    avoid: Some(Avoid::new(None, Some(BrandSafetyRiskLevel::NORMAL), None)),
                    ..TweetInterstitial::default()
                }),
            ))
        ))
    );

    let follower = wire
        .send_with_context(
            &web_ctx,
            vf_pb::EvaluateTweetsRequest {
                safety_level: ThriftLevel::TWEET_DETAIL.0,
                viewer_id: Some(FOLLOWER),
                tweets: vec![tweet_data(1, None)],
            },
        )
        .await
        .unwrap();
    assert_eq!(
        decode(&follower[0]),
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::TweetInterstitial(TweetInterstitial {
                    soft_intervention: Some(SoftIntervention {
                        soft_intervention_reason: Some(SoftInterventionReason::Fosnr(Box::new(
                            AppealableReason::new(
                                3,
                                Box::new(AppealablePolicy::HATEFUL_CONDUCT),
                                true,
                                false,
                            ),
                        ))),
                        engagement_nudge: Some(false),
                        suppress_autoplay: Some(true),
                        warning: None,
                        details_url: None,
                        display_type: Some(SoftInterventionDisplayType::FOSNR),
                    }),
                    avoid: Some(Avoid::new(None, Some(BrandSafetyRiskLevel::NORMAL), None)),
                    ..TweetInterstitial::default()
                }),
            ))
        ))
    );

    let logged_out = wire
        .send_with_context(
            &web_ctx,
            vf_pb::EvaluateTweetsRequest {
                safety_level: ThriftLevel::TWEET_DETAIL.0,
                viewer_id: None,
                tweets: vec![tweet_data(2, None)],
            },
        )
        .await
        .unwrap();
    assert_eq!(
        decode(&logged_out[0]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Tombstone(Tombstone::new(Some(TombstoneReason::NSFW_LOGGED_OUT), None)),
            ))
        ))
    );

    let author = wire
        .send_with_context(
            &web_ctx,
            vf_pb::EvaluateTweetsRequest {
                safety_level: ThriftLevel::TWEET_DETAIL.0,
                viewer_id: Some(AUTHOR),
                tweets: vec![tweet_data(2, None)],
            },
        )
        .await
        .unwrap();
    assert_eq!(
        decode(&author[0]),
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::TweetInterstitial(TweetInterstitial {
                    interstitial: Some(AnyInterstitial::Interstitial(Interstitial::new(
                        InterstitialReason::Nudity(true),
                        None,
                    ))),
                    all_media_visibility_results: Some(action::ComposedMediaVisibilityActions {
                        media_interstitial: Some(Box::new(
                            action::MediaInterstitial::BlurredImageInterstitial(
                                action::BlurredImageInterstitial {
                                    reason: Some(InterstitialReason::Sensitive(true)),
                                    opacity: Some(0.8.into()),
                                    interstitial_action: None,
                                    available_verification_options: None,
                                },
                            ),
                        )),
                    }),
                    ..TweetInterstitial::default()
                }),
            ))
        ))
    );
}

#[tokio::test]
async fn search_hydration_evaluates_fosnr_nsfa_quote_pass_and_reaction_at_level_85() {
    let underage_viewer = GizmoduckUser {
        user_id: VIEWER,
        extended_profile: Some(ExtendedProfile {
            age_in_years: Some(17),
            ..Default::default()
        }),
        ..Default::default()
    };
    let wire = Wire::new(Arc::new(
        InMemorySources::default()
            .tweet(1, 10)
            .tweet_features(
                1,
                TweetFeatures {
                    quoted_tweet_id: NonZeroU64::new(4),
                    ..Default::default()
                },
            )
            .tweet(2, 10)
            .labels(2, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS))
            .tweet(3, 10)
            .labels(3, label_map(SafetyLabelType::GROK_NSFA))
            .tweet(4, 20)
            .tweet(5, 10)
            .tweet_features(5, reaction_to(90, 30))
            .authors(&[10, 20])
            .user(30, protected_user(30))
            .viewer(VIEWER, underage_viewer)
            .edge(Graph::Follows, VIEWER, 10)
            .edge(Graph::Blocks, 20, 10),
    ));
    let outcomes = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: ThriftLevel::SEARCH_HYDRATION.0,
            viewer_id: Some(VIEWER),
            tweets: vec![
                tweet_data(1, None),
                tweet_data(2, None),
                tweet_data(3, None),
                tweet_data(4, Some(1)),
                tweet_data(5, None),
            ],
        })
        .await
        .unwrap();
    assert_eq!(
        outcomes,
        [
            shown(),
            filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Drop(action::Drop::new(None, None)),
            ))),
            filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Drop(action::Drop::new(
                    Some(DropReason::NsfwViewerIsUnderage(true)),
                    None,
                )),
            ))),
            filtered(ThriftFilteredReason::AuthorBlockViewer(true)),
            filtered(ThriftFilteredReason::AuthorIsProtected(true)),
        ]
    );
}

#[tokio::test]
async fn conversation_focal_tweet_end_to_end_verdicts() {
    use crate::clients::socialgraph_client::Graph;
    use crate::hydration::decode::tweet::TweetState;
    use crate::hydration::sources::control;
    use crate::models::{ArticleLifecycle, CommunityModeration, SafetyLabelType};
    use crate::rules::fixtures::CLIENT_CLASSES;
    use crate::scenario::label_map;
    use std::num::NonZeroU64;
    use xai_core_entities::entities::{ConversationControlArm, ExtendedProfile, TakedownReason};
    use xai_x_thrift::action::{
        AnyInterstitial, Interstitial, InterstitialReason, Tombstone,
        TombstoneReason as ThriftTombstoneReason,
    };
    use xai_x_thrift::safety_result::SafetyResultReason;

    let decode = |outcome: &Outcome| {
        let Outcome::ResultStateThriftCompact(bytes) = outcome else {
            panic!("expected compact thrift state, got {outcome:?}");
        };
        xai_x_thrift::deserialize_compact::<TweetFieldsResultState>(bytes).unwrap()
    };
    let expect_tweet_interstitial =
        |outcome: &Outcome, expected_reason: Option<SafetyResultReason>| {
            let state = decode(outcome);
            let TweetFieldsResultState::Found(TweetFieldsResultFound {
                suppress_reason:
                    Some(ThriftFilteredReason::SafetyResult(SafetyResult {
                        reason,
                        action: Action::TweetInterstitial(ti),
                    })),
            }) = state
            else {
                panic!("expected TweetInterstitial({expected_reason:?}), got {state:?}");
            };
            assert_eq!(reason, expected_reason);
            ti
        };
    let tombstone = |reason| {
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Tombstone(Tombstone::new(Some(reason), None)),
            )),
        ))
    };
    let author_safety = |safety: Safety| GizmoduckUserResult {
        user: Some(GizmoduckUser {
            safety,
            ..Default::default()
        }),
        response_state: Some(UserResponseState::Found),
    };
    let viewer_with_age = |id, age| GizmoduckUser {
        user_id: id,
        extended_profile: Some(ExtendedProfile {
            age_in_years: Some(age),
            ..Default::default()
        }),
        ..Default::default()
    };

    let focal = ThriftLevel::CONVERSATION_FOCAL_TWEET.0;
    let outer = 900u64;
    let root_id = 800u64;
    let fosnr_l3_precedence = 1_200_000_000_000_000_000u64;
    let fosnr_l1_precedence = 1_200_000_000_000_000_001u64;
    let multi_labels = |labels: &[SafetyLabelType]| sls_pb::SafetyLabelMap {
        labels: labels
            .iter()
            .map(|label| (label.0, sls_pb::SafetyLabel::default()))
            .collect(),
    };
    let has_media = TweetFeatures {
        media: crate::models::MediaFeature {
            has_media: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let world = Arc::new(
        InMemorySources::default()
            .tweet(1, 101)
            .tweet(2, 102)
            .tweet(3, 103)
            .tweet(4, 104)
            .tweet(5, 105)
            .user(
                101,
                author_safety(Safety {
                    erased: true,
                    ..Default::default()
                }),
            )
            .user(
                102,
                author_safety(Safety {
                    deactivated: true,
                    ..Default::default()
                }),
            )
            .user(
                103,
                author_safety(Safety {
                    suspended: true,
                    ..Default::default()
                }),
            )
            .user(
                104,
                author_safety(Safety {
                    offboarded: true,
                    ..Default::default()
                }),
            )
            .user(
                105,
                author_safety(Safety {
                    is_protected: true,
                    ..Default::default()
                }),
            )
            .tweet(6, 106)
            .labels(6, label_map(SafetyLabelType::FOSNR_HATEFUL_CONDUCT))
            .tweet(7, 107)
            .labels(7, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS))
            .tweet(fosnr_l3_precedence, 106)
            .tweet_features(fosnr_l3_precedence, has_media.clone())
            .labels(
                fosnr_l3_precedence,
                multi_labels(&[
                    SafetyLabelType::FOSNR_HATEFUL_CONDUCT,
                    SafetyLabelType::NSFW_HIGH_PRECISION,
                    SafetyLabelType::MISINFO_CIVIC,
                ]),
            )
            .tweet(fosnr_l1_precedence, 107)
            .tweet_features(fosnr_l1_precedence, has_media)
            .labels(
                fosnr_l1_precedence,
                multi_labels(&[
                    SafetyLabelType::FOSNR_ABUSE_INSULTS,
                    SafetyLabelType::NSFW_HIGH_PRECISION,
                    SafetyLabelType::MISINFO_CIVIC,
                ]),
            )
            .tweet(outer, 190)
            .tweet(8, 108)
            .tweet(9, 109)
            .tweet(10, 108)
            .control(10, control(ConversationControlArm::ByInvitation, 108, &[]))
            .tweet_state(11, TweetState::Deleted)
            .tweet_state(12, TweetState::BounceDeleted)
            .tweet(13, 113)
            .labels(13, label_map(SafetyLabelType::DYNAMIC_PRODUCT_AD))
            .pure_core(
                root_id,
                PureCoreData {
                    author_id: 180,
                    ..Default::default()
                },
            )
            .pure_core(
                14,
                PureCoreData {
                    author_id: 114,
                    conversation_id: Some(root_id),
                    in_reply_to_tweet_id: Some(root_id),
                    in_reply_to_user_id: Some(180),
                    ..Default::default()
                },
            )
            .tweet_features(
                14,
                TweetFeatures {
                    exclusive_conversation_author_id: Some(114),
                    ..Default::default()
                },
            )
            .tweet(15, 115)
            .tweet_features(
                15,
                TweetFeatures {
                    media: crate::models::MediaFeature {
                        has_media: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .labels(15, label_map(SafetyLabelType::NSFW_HIGH_RECALL))
            .tweet(16, 116)
            .tweet_features(
                16,
                TweetFeatures {
                    media: crate::models::MediaFeature {
                        has_media: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .labels(
                16,
                label_map(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
            )
            .tweet(17, 117)
            .community_post(17, 500)
            .community_moderation(
                17,
                CommunityModeration {
                    is_hidden: true,
                    is_author_removed: false,
                },
            )
            .tweet(18, 118)
            .tweet_features(
                18,
                TweetFeatures {
                    takedown_reasons: vec![TakedownReason::LegalRequest {
                        country_code: "us".to_string(),
                    }],
                    ..Default::default()
                },
            )
            .tweet(19, 119)
            .labels(19, label_map(SafetyLabelType::SPAM))
            .tweet(20, 120)
            .labels(20, label_map(SafetyLabelType::PDNA))
            .tweet(21, 121)
            .labels(21, label_map(SafetyLabelType::BOUNCE))
            .tweet(22, 122)
            .tweet_features(
                22,
                TweetFeatures {
                    trusted_friends_list_id: Some(7),
                    ..Default::default()
                },
            )
            .tweet(23, 123)
            .tweet_features(
                23,
                TweetFeatures {
                    article_id: NonZeroU64::new(77),
                    ..Default::default()
                },
            )
            .lifecycle(77, ArticleLifecycle::Draft)
            .authors(&[
                106, 107, 108, 109, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 180, 190,
            ])
            .viewer(51, viewer_with_age(51, 15))
            .viewer(52, viewer_with_age(52, 25))
            .edge(Graph::Blocks, VIEWER, 108)
            .edge(Graph::Mutes, VIEWER, 109)
            .edge(Graph::SuperFollows, VIEWER, 114)
            .edge(Graph::Blocks, 180, VIEWER)
            .edge(Graph::Follows, 52, 106)
            .edge(Graph::Blocks, 106, 53)
            .edge(Graph::Blocks, 107, 53),
    );
    let wire = Wire::new(world);

    let us_context = TwitterContextViewer {
        request_country_code: "us".to_string(),
        ..TwitterContextViewer::default()
    };
    let batch = wire
        .send_with_context(
            &us_context,
            vf_pb::EvaluateTweetsRequest {
                safety_level: focal,
                viewer_id: Some(VIEWER),
                tweets: vec![
                    tweet_data(1, None),
                    tweet_data(2, None),
                    tweet_data(3, None),
                    tweet_data(4, None),
                    tweet_data(5, None),
                    tweet_data(6, None),
                    tweet_data(8, Some(outer)),
                    tweet_data(9, Some(outer)),
                    tweet_data(10, Some(outer)),
                    tweet_data(11, None),
                    tweet_data(11, Some(outer)),
                    tweet_data(12, None),
                    tweet_data(13, None),
                    tweet_data(14, None),
                    tweet_data(17, None),
                    tweet_data(18, None),
                    tweet_data(19, None),
                    tweet_data(20, None),
                    tweet_data(21, None),
                    tweet_data(22, None),
                    tweet_data(23, None),
                ],
            },
        )
        .await
        .unwrap();

    assert_eq!(
        decode(&batch[0]),
        tombstone(ThriftTombstoneReason::DEACTIVATED_AUTHOR)
    );
    assert_eq!(
        decode(&batch[1]),
        tombstone(ThriftTombstoneReason::DEACTIVATED_AUTHOR)
    );
    assert_eq!(
        decode(&batch[2]),
        tombstone(ThriftTombstoneReason::SUSPENDED_AUTHOR)
    );
    assert_eq!(
        decode(&batch[3]),
        tombstone(ThriftTombstoneReason::UNSPECIFIED)
    );
    assert_eq!(
        decode(&batch[4]),
        tombstone(ThriftTombstoneReason::PROTECTED_AUTHOR)
    );

    let ti = expect_tweet_interstitial(&batch[5], Some(SafetyResultReason::FOSNR_HATEFUL_CONDUCT));
    assert!(ti.interstitial.is_some());
    assert!(ti.limited_engagements.is_none());
    assert!(ti.avoid.is_some());
    let viewer_interstitial = |reason, message: &str| {
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Interstitial(Interstitial::new(
                    reason,
                    Some(action::LocalizedMessage::new(
                        message.to_string(),
                        "en".to_string(),
                        Some(vec![]),
                    )),
                )),
            )),
        ))
    };
    assert_eq!(
        decode(&batch[6]),
        viewer_interstitial(
            InterstitialReason::ViewerBlocksAuthor(true),
            "This Post is from an account you blocked.",
        )
    );
    assert_eq!(
        decode(&batch[7]),
        viewer_interstitial(
            InterstitialReason::ViewerMutesAuthor(true),
            "This Post is from an account you muted.",
        )
    );
    let ti = expect_tweet_interstitial(&batch[8], None);
    assert!(matches!(
        ti.interstitial,
        Some(AnyInterstitial::Interstitial(Interstitial {
            reason: Some(InterstitialReason::ViewerBlocksAuthor(true)),
            ..
        }))
    ));
    assert!(ti.limited_engagements.is_some());
    assert_eq!(
        decode(&batch[9]),
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(true, false, None))
    );
    assert_eq!(
        decode(&batch[10]),
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(
            true,
            false,
            Some(ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Tombstone(Tombstone::new(Some(ThriftTombstoneReason::DELETED), None,)),
            ))),
        ))
    );
    assert_eq!(
        decode(&batch[11]),
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(
            true,
            true,
            Some(ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Tombstone(Tombstone::new(
                    Some(ThriftTombstoneReason::BOUNCE_DELETED),
                    None,
                )),
            ))),
        ))
    );
    let unspecified_drop = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
        ThriftFilteredReason::SafetyResult(SafetyResult::new(
            None,
            Action::Drop(action::Drop::new(None, None)),
        )),
    ));
    assert_eq!(decode(&batch[12]), unspecified_drop);
    assert_eq!(decode(&batch[13]), unspecified_drop);
    assert_eq!(
        decode(&batch[14]),
        tombstone(ThriftTombstoneReason::COMMUNITY_TWEET_HIDDEN)
    );
    assert_eq!(
        decode(&batch[15]),
        tombstone(ThriftTombstoneReason::LEGAL_DEMANDS_WITHHELD_MEDIA)
    );
    assert_eq!(
        decode(&batch[16]),
        tombstone(ThriftTombstoneReason::UNSPECIFIED)
    );
    assert_eq!(
        decode(&batch[17]),
        tombstone(ThriftTombstoneReason::UNSPECIFIED)
    );
    assert_eq!(
        decode(&batch[18]),
        tombstone(ThriftTombstoneReason::BOUNCED)
    );
    assert_eq!(
        decode(&batch[19]),
        tombstone(ThriftTombstoneReason::UNSPECIFIED)
    );
    assert_eq!(
        decode(&batch[20]),
        tombstone(ThriftTombstoneReason::UNSPECIFIED)
    );

    let underage_batch = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: focal,
            viewer_id: Some(51),
            tweets: vec![tweet_data(15, None), tweet_data(16, None)],
        })
        .await
        .unwrap();
    assert_eq!(
        decode(&underage_batch[0]),
        tombstone(ThriftTombstoneReason::NSFW_VIEWER_IS_UNDERAGE)
    );
    assert_eq!(
        decode(&underage_batch[1]),
        tombstone(ThriftTombstoneReason::GRAPHIC_VIEWER_IS_UNDERAGE)
    );

    let follower_batch = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: focal,
            viewer_id: Some(52),
            tweets: vec![
                tweet_data(6, None),
                tweet_data(fosnr_l3_precedence, None),
                tweet_data(fosnr_l1_precedence, None),
            ],
        })
        .await
        .unwrap();
    for entry in &follower_batch[..2] {
        let ti = expect_tweet_interstitial(entry, None);
        assert!(ti.soft_intervention.is_some());
        assert!(ti.interstitial.is_none());
        assert!(ti.media_action.is_none());
        assert!(ti.all_media_visibility_results.is_none());
        assert!(ti.limited_engagements.is_none());
        assert!(ti.avoid.is_some());
    }
    let ti = expect_tweet_interstitial(&follower_batch[2], Some(SafetyResultReason::MISINFO_CIVIC));
    assert!(ti.interstitial.is_some());
    assert!(ti.media_action.is_some());
    assert!(ti.soft_intervention.is_none());

    let blocked_batch = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: focal,
            viewer_id: Some(53),
            tweets: vec![tweet_data(6, None), tweet_data(7, None)],
        })
        .await
        .unwrap();
    let ti = expect_tweet_interstitial(
        &blocked_batch[0],
        Some(SafetyResultReason::FOSNR_HATEFUL_CONDUCT),
    );
    assert!(ti.interstitial.is_some());
    assert!(ti.limited_engagements.is_none());
    assert!(ti.avoid.is_some());

    let ti = expect_tweet_interstitial(&blocked_batch[1], None);
    assert!(ti.soft_intervention.is_some());
    assert!(ti.limited_engagements.is_none());
    assert!(ti.avoid.is_some());

    let author_batch = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: focal,
            viewer_id: Some(106),
            tweets: vec![tweet_data(6, None)],
        })
        .await
        .unwrap();
    let ti = expect_tweet_interstitial(
        &author_batch[0],
        Some(SafetyResultReason::FOSNR_HATEFUL_CONDUCT),
    );
    assert!(ti.appealable.is_some());
    assert!(ti.avoid.is_some());

    let fallback_client = CLIENT_CLASSES
        .iter()
        .find(|class| {
            !class.capability.has(ClientSwitch::FosnrRules)
                && class.capability.has(ClientSwitch::FosnrFallbackDrops)
        })
        .unwrap();
    let fallback_context = TwitterContextViewer {
        client_application_id: fallback_client.app_id,
        user_agent: fallback_client.user_agent.into(),
        ..TwitterContextViewer::default()
    };
    let fallback_batch = wire
        .send_with_context(
            &fallback_context,
            vf_pb::EvaluateTweetsRequest {
                safety_level: focal,
                viewer_id: Some(VIEWER),
                tweets: vec![tweet_data(6, None)],
            },
        )
        .await
        .unwrap();
    assert_eq!(decode(&fallback_batch[0]), unspecified_drop);
}

#[tokio::test]
async fn evaluate_tweets_serves_conversation_reply_drops_tombstones_interstitials_and_quotes() {
    const VIEWER: u64 = 999;
    let sources = Arc::new(
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 10)
            .labels(2, label_map(SafetyLabelType::DYNAMIC_PRODUCT_AD))
            .tweet(3, 10)
            .labels(3, label_map(SafetyLabelType::SPAM))
            .tweet(4, 40)
            .user(40, suspended())
            .tweet(5, 50)
            .edge(Graph::Blocks, VIEWER, 50)
            .tweet(6, 60)
            .edge(Graph::Mutes, VIEWER, 60)
            .edge(Graph::Blocks, 60, VIEWER)
            .tweet(7, 10)
            .quote(7, 4, 40)
            .tweet(8, 10)
            .quote(8, 5, 50)
            .tweet_state(9, TweetState::Deleted)
            .tweet_state(10, TweetState::BounceDeleted)
            .tweet(11, 50)
            .labels(11, label_map(SafetyLabelType::SPAM))
            .tweet(12, 10)
            .quote(12, 11, 50)
            .authors(&[10, 50, 60, VIEWER]),
    );
    let wire = Wire::new(sources);
    let sent = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: ThriftLevel::CONVERSATION_REPLY.0,
            viewer_id: Some(VIEWER),
            tweets: vec![
                tweet_data(1, None),
                tweet_data(2, None),
                tweet_data(3, None),
                tweet_data(4, None),
                tweet_data(5, None),
                tweet_data(6, None),
                tweet_data(7, None),
                tweet_data(4, Some(7)),
                tweet_data(8, None),
                tweet_data(5, Some(8)),
                tweet_data(9, None),
                tweet_data(10, None),
                tweet_data(12, None),
                tweet_data(11, Some(12)),
            ],
        })
        .await
        .unwrap();

    let decode = |outcome: &Outcome| match outcome {
        Outcome::ResultStateThriftCompact(bytes) => {
            xai_x_thrift::deserialize_compact::<TweetFieldsResultState>(bytes).unwrap()
        }
        other @ (Outcome::NotEvaluated(_) | Outcome::Failed(_)) => {
            panic!("expected compact thrift state, got {other:?}")
        }
    };
    let tombstone = |reason: TombstoneReason| {
        ThriftFilteredReason::SafetyResult(SafetyResult::new(
            None,
            Action::Tombstone(Tombstone::new(Some(reason), None)),
        ))
    };

    assert_eq!(
        decode(&sent[0]),
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(None)),
        "clean reply is allowed"
    );
    assert_eq!(
        decode(&sent[1]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Drop(action::Drop::new(None, None)),
            ))
        )),
        "dynamic product ad drops"
    );
    assert_eq!(
        decode(&sent[2]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(tombstone(
            TombstoneReason::UNSPECIFIED
        ))),
        "spam tombstones"
    );
    assert_eq!(
        decode(&sent[3]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(tombstone(
            TombstoneReason::SUSPENDED_AUTHOR
        ))),
        "suspended author tombstones"
    );
    assert_eq!(
        decode(&sent[4]),
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(Some(
            ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Interstitial(Interstitial::new(
                    InterstitialReason::ViewerBlocksAuthor(true),
                    Some(action::LocalizedMessage::new(
                        "This Post is from an account you blocked.".to_string(),
                        "en".to_string(),
                        Some(vec![]),
                    )),
                )),
            ))
        ))),
        "viewer blocks author emits standalone interstitial"
    );
    match decode(&sent[5]) {
        TweetFieldsResultState::Found(TweetFieldsResultFound {
            suppress_reason:
                Some(ThriftFilteredReason::SafetyResult(SafetyResult {
                    action:
                        Action::TweetInterstitial(TweetInterstitial {
                            interstitial:
                                Some(AnyInterstitial::Interstitial(Interstitial {
                                    reason: Some(InterstitialReason::ViewerMutesAuthor(true)),
                                    ..
                                })),
                            limited_engagements: Some(_),
                            ..
                        }),
                    ..
                })),
            ..
        }) => {}
        other @ (TweetFieldsResultState::Found(_)
        | TweetFieldsResultState::NotFound(_)
        | TweetFieldsResultState::Failed(_)
        | TweetFieldsResultState::Filtered(_)) => {
            panic!("expected composed muted interstitial + limited engagements, got {other:?}")
        }
    }
    assert_eq!(
        decode(&sent[7]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(tombstone(
            TombstoneReason::SUSPENDED_AUTHOR
        ))),
        "quoted suspended author rerenders as tombstone"
    );
    assert_eq!(
        decode(&sent[9]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(tombstone(
            TombstoneReason::UNSPECIFIED
        ))),
        "quoted viewer-blocks-author rerenders as unspecified tombstone"
    );
    assert_eq!(
        decode(&sent[10]),
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(
            true,
            false,
            Some(tombstone(TombstoneReason::DELETED)),
        )),
        "deleted tweet carries DELETED tombstone filteredReason"
    );
    assert_eq!(
        decode(&sent[11]),
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(
            true,
            true,
            Some(tombstone(TombstoneReason::BOUNCE_DELETED)),
        )),
        "bounce-deleted tweet carries BOUNCE_DELETED tombstone filteredReason"
    );
    assert_eq!(
        decode(&sent[13]),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(tombstone(
            TombstoneReason::UNSPECIFIED
        ))),
        "withheld quoted post by blocked author stays filtered"
    );
}

#[tokio::test]
async fn evaluate_tweets_conversation_reply_fosnr_treatments() {
    let viewer_id = 100u64;
    let followed_author = 200u64;
    let other_author = 300u64;

    let sources = Arc::new(
        InMemorySources::default()
            .authors(&[viewer_id, followed_author, other_author])
            .edge(Graph::Follows, viewer_id, followed_author)
            .edge(Graph::Mutes, viewer_id, followed_author)
            .edge(Graph::Blocks, followed_author, viewer_id)
            .edge(Graph::Blocks, other_author, viewer_id)
            .tweet(1, viewer_id)
            .tweet(2, followed_author)
            .tweet(3, other_author)
            .tweet(4, viewer_id)
            .tweet(5, followed_author)
            .tweet(6, other_author)
            .labels(1, label_map(SafetyLabelType::FOSNR_HATEFUL_CONDUCT))
            .labels(2, label_map(SafetyLabelType::FOSNR_HATEFUL_CONDUCT))
            .labels(3, label_map(SafetyLabelType::FOSNR_HATEFUL_CONDUCT))
            .labels(4, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS))
            .labels(5, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS))
            .labels(6, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS)),
    );

    let sent = Wire::new(sources)
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: ThriftLevel::CONVERSATION_REPLY.0,
            viewer_id: Some(viewer_id),
            tweets: [1, 2, 3, 4, 5, 6].map(|id| tweet_data(id, None)).to_vec(),
        })
        .await
        .unwrap();

    let decode_safety = |idx: usize| -> SafetyResult {
        let state: TweetFieldsResultState = match &sent[idx] {
            Outcome::ResultStateThriftCompact(bytes) => {
                xai_x_thrift::deserialize_compact(bytes).unwrap()
            }
            other @ (Outcome::NotEvaluated(_) | Outcome::Failed(_)) => {
                panic!("expected thrift state for index {idx}, got {other:?}")
            }
        };
        let TweetFieldsResultState::Found(TweetFieldsResultFound {
            suppress_reason: Some(ThriftFilteredReason::SafetyResult(sr)),
        }) = state
        else {
            panic!("expected Found(SafetyResult) for index {idx}, got {state:?}");
        };
        sr
    };

    let r1 = decode_safety(0);
    assert_eq!(r1.reason, Some(SafetyResultReason::FOSNR_HATEFUL_CONDUCT));
    assert!(matches!(
        r1.action,
        Action::TweetInterstitial(TweetInterstitial {
            appealable: Some(ref a),
            interstitial: None,
            soft_intervention: None,
            limited_engagements: None,
            avoid: Some(_),
            ..
        }) if a.reason.as_ref().is_some_and(|r| r.violation_of_level == Some(3)
            && r.policy.as_deref() == Some(&AppealablePolicy::HATEFUL_CONDUCT))
    ));

    let r2 = decode_safety(1);
    assert!(matches!(
        r2.action,
        Action::TweetInterstitial(TweetInterstitial {
            soft_intervention: Some(ref si),
            interstitial: None,
            abusive_quality: None,
            limited_engagements: None,
            avoid: Some(_),
            ..
        }) if matches!(
            si.soft_intervention_reason,
            Some(SoftInterventionReason::Fosnr(ref r))
                if r.violation_of_level == Some(3)
                    && r.policy.as_deref() == Some(&AppealablePolicy::HATEFUL_CONDUCT)
        )
    ));

    let r3 = decode_safety(2);
    assert_eq!(r3.reason, Some(SafetyResultReason::FOSNR_HATEFUL_CONDUCT));
    assert!(matches!(
        r3.action,
        Action::TweetInterstitial(TweetInterstitial {
            interstitial: Some(AnyInterstitial::Interstitial(Interstitial {
                reason: Some(InterstitialReason::FosnrReason(ref r)),
                ..
            })),
            soft_intervention: None,
            abusive_quality: None,
            limited_engagements: None,
            avoid: Some(_),
            ..
        }) if r.violation_of_level == Some(3)
            && r.policy.as_deref() == Some(&AppealablePolicy::HATEFUL_CONDUCT)
    ));

    let r4 = decode_safety(3);
    assert_eq!(r4.reason, Some(SafetyResultReason::FOSNR_ABUSE));
    assert!(matches!(
        r4.action,
        Action::TweetInterstitial(TweetInterstitial {
            appealable: Some(ref a),
            limited_engagements: None,
            avoid: Some(_),
            ..
        }) if a.reason.as_ref().is_some_and(|r| r.violation_of_level == Some(1)
            && r.policy.as_deref() == Some(&AppealablePolicy::ABUSE))
    ));

    let r5 = decode_safety(4);
    assert!(matches!(
        r5.action,
        Action::TweetInterstitial(TweetInterstitial {
            interstitial: Some(AnyInterstitial::Interstitial(Interstitial {
                reason: Some(InterstitialReason::ViewerMutesAuthor(true)),
                ..
            })),
            limited_engagements: Some(_),
            ..
        })
    ));

    let r6 = decode_safety(5);
    assert_eq!(r6.reason, Some(SafetyResultReason::FOSNR_ABUSE));
    assert!(matches!(
        r6.action,
        Action::TweetInterstitial(TweetInterstitial {
            soft_intervention: Some(ref si),
            interstitial: None,
            abusive_quality: Some(ConversationSectionAbusiveQuality {}),
            limited_engagements: None,
            avoid: Some(_),
            ..
        }) if matches!(
            si.soft_intervention_reason,
            Some(SoftInterventionReason::Fosnr(ref r))
                if r.violation_of_level == Some(1)
                    && r.policy.as_deref() == Some(&AppealablePolicy::ABUSE)
        )
    ));
}

#[tokio::test]
async fn explore_nsfw_recommendations_allows_omitted_labels_at_level_236() {
    let labeled_author = |user_id, label: LabelValue| GizmoduckUserResult {
        user: Some(GizmoduckUser {
            user_id,
            labels: Labels {
                labels: vec![Label {
                    label_value: label.0,
                    created_at_msec: 0,
                }],
            },
            ..Default::default()
        }),
        response_state: Some(UserResponseState::Found),
    };
    let wire = Wire::new(Arc::new(
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 30)
            .tweet(4, 40)
            .tweet(5, 51)
            .tweet(6, 60)
            .tweet(7, 70)
            .tweet(8, 80)
            .authors(&[60, 70])
            .user(
                10,
                labeled_author(10, LabelValue::RECOMMENDATIONS_BLACKLIST),
            )
            .user(20, labeled_author(20, LabelValue::BLINK_BAD))
            .user(30, labeled_author(30, LabelValue::BLINK_WORST))
            .user(40, labeled_author(40, LabelValue::ENGAGEMENT_SPAMMER))
            .user(51, labeled_author(51, LabelValue::EGREGIOUS_NSFW))
            .labels(6, label_map(SafetyLabelType::EGREGIOUS_NSFW))
            .labels(7, label_map(SafetyLabelType::SEARCH_BLACKLIST))
            .user(80, labeled_author(80, LabelValue::NOT_GRADUATED))
            .viewer(
                VIEWER,
                GizmoduckUser {
                    user_id: VIEWER,
                    ..Default::default()
                },
            ),
    ));
    let outcomes = wire
        .send(vf_pb::EvaluateTweetsRequest {
            safety_level: ThriftLevel::EXPLORE_NSFW_RECOMMENDATIONS.0,
            viewer_id: Some(VIEWER),
            tweets: vec![
                tweet_data(1, None),
                tweet_data(2, None),
                tweet_data(3, None),
                tweet_data(4, None),
                tweet_data(5, None),
                tweet_data(6, None),
                tweet_data(7, None),
                tweet_data(8, None),
            ],
        })
        .await
        .unwrap();
    assert_eq!(
        outcomes,
        [
            shown(),
            shown(),
            shown(),
            shown(),
            shown(),
            shown(),
            shown(),
            filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
                None,
                Action::Drop(action::Drop::new(None, None)),
            ))),
        ]
    );
}

#[tokio::test]
async fn evaluate_tweets_resolves_gated_experiment_arms_and_logs_counterfactual_exposure() {
    use crate::params::Experiments;
    use xai_feature_switches::SpyingBucketImpressor;

    const DDG: &str = "test_ddg_evaluate_tweets";
    const RULES_YAML: &str = "rust_vf:\n  parameters:\n    rust_vf_test_launch_rule_enabled: {type: boolean, default: false}\n  rules:\n  - query: \"[test_ddg_evaluate_tweets bucket_membership control]\"\n    values: {rust_vf_test_launch_rule_enabled: false}\n  - query: \"[test_ddg_evaluate_tweets bucket_membership treatment]\"\n    values: {rust_vf_test_launch_rule_enabled: true}\n";
    const SPAM_POST: u64 = 1;
    const CLEAN_POST: u64 = 2;

    let sources = Arc::new(
        InMemorySources::default()
            .tweet(SPAM_POST, 10)
            .labels(SPAM_POST, label_map(SafetyLabelType::SPAM))
            .tweet(CLEAN_POST, 10)
            .authors(&[10]),
    );
    let dropped = filtered(ThriftFilteredReason::SafetyResult(SafetyResult::new(
        None,
        Action::Drop(action::Drop::new(None, None)),
    )));

    let run = |arm: &'static str, viewer_id: Option<u64>, tweet_id: u64| {
        let sources = Arc::clone(&sources);
        async move {
            let impressor = Arc::new(SpyingBucketImpressor::new());
            let switches =
                ClientSwitches::in_ddg_arm(DDG, arm, &[("rust_vf.yml", RULES_YAML)], |store| {
                    Experiments::with_impressor(store, Arc::clone(&impressor) as _)
                });
            let engine =
                RuleEngine::with_test_launch_spam_for_tests(SafetyLevel::TimelineHomeHydration);
            let endpoint = EvaluateTweetsEndpoint::new(
                Arc::new(PostEvaluator::new(
                    sources,
                    engine,
                    Arc::default(),
                    Metrics::none(),
                )),
                switches,
                None,
            );
            let outcomes: Vec<Outcome> = endpoint
                .handle(Request::new(vf_pb::EvaluateTweetsRequest {
                    safety_level: ThriftLevel::TIMELINE_HOME_HYDRATION.0,
                    viewer_id,
                    tweets: vec![tweet_data(tweet_id, None)],
                }))
                .await
                .unwrap()
                .into_inner()
                .results
                .into_iter()
                .map(|result| result.outcome.unwrap())
                .collect();
            (outcomes, impressor.impression_count(DDG))
        }
    };

    assert_eq!(
        run("treatment", Some(VIEWER), SPAM_POST).await,
        (vec![dropped], 1)
    );
    assert_eq!(
        run("control", Some(VIEWER), SPAM_POST).await,
        (vec![shown()], 1)
    );
    assert_eq!(
        run("treatment", Some(VIEWER), CLEAN_POST).await,
        (vec![shown()], 0)
    );
    assert_eq!(
        run("control", Some(VIEWER), CLEAN_POST).await,
        (vec![shown()], 0)
    );
    assert_eq!(run("treatment", None, SPAM_POST).await, (vec![shown()], 0));
}
