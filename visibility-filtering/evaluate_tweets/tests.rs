use super::*;
use crate::hydration::sources::Source;
use crate::hydration::sources::{Fault, InMemorySources};
use crate::metrics::Metrics;
use crate::models::{
    ClientSwitch, Evaluation, PlacedCandidate, RawCandidate, RetweetMerge, TweetFeatures, TweetId,
};
use crate::post_evaluator::{NoTrace, PostBatch};
use crate::rules::RuleEngine;
use crate::scenario::{tweet_data, Wire};
use std::collections::HashMap;
use xai_core_entities::entities::{
    GizmoduckUser, GizmoduckUserResult, PureCoreData, Safety, UserResponseState,
};
use xai_x_thrift::action::{self, Action, DropReason};
use xai_x_thrift::safety_level::SafetyLevel as ThriftLevel;
use xai_x_thrift::safety_result::{FilteredReason as ThriftFilteredReason, SafetyResult};
use xai_x_thrift::tweet_service::{
    TweetFieldsResultFiltered, TweetFieldsResultFound, TweetFieldsResultNotFound,
    TweetFieldsResultState,
};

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
