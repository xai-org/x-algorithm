use super::*;
use crate::clients::socialgraph_client::Graph;
use crate::hydration::sources::{suspended, InMemorySources, Source};
use crate::metrics::Metrics;
use crate::models::SafetyLabelType;
use crate::params::ClientSwitches;
use crate::rules::RuleEngine;
use crate::scenario::label_map;
use vf_pb::search_visibility_result::Outcome;
use vf_pb::SearchDropReason as DropReason;
use xai_core_entities::entities::GizmoduckUser;

const VIEWER: u64 = 50;
const SEARCH_TOP: i32 = 6;
const SEARCH_LATEST: i32 = 7;

#[derive(Debug, PartialEq, Eq)]
enum Seen {
    Allowed,
    Dropped(DropReason),
    NotFound,
    Failed,
}

fn seen(results: Vec<vf_pb::SearchVisibilityResult>) -> Vec<Seen> {
    results
        .into_iter()
        .map(|result| match result.outcome.unwrap() {
            Outcome::Allowed(_) => Seen::Allowed,
            Outcome::Dropped(dropped) => Seen::Dropped(
                dropped
                    .reason
                    .map(|r| DropReason::try_from(r).unwrap())
                    .unwrap(),
            ),
            Outcome::NotFound(_) => Seen::NotFound,
            Outcome::Failed(_) => Seen::Failed,
        })
        .collect()
}

fn endpoint(sources: InMemorySources) -> FilterSearchEndpoint {
    let evaluator = Arc::new(PostEvaluator::new(
        Arc::new(sources),
        RuleEngine::for_tests(),
        Arc::default(),
        Metrics::none(),
    ));
    FilterSearchEndpoint::new(evaluator, ClientSwitches::for_tests())
}

#[tokio::test]
async fn level_validation_and_empty_batch() {
    let ep = endpoint(InMemorySources::default());

    let unknown = ep
        .handle(Request::new(vf_pb::FilterSearchRequest {
            safety_level: 99_999,
            viewer_id: Some(VIEWER),
            post_ids: vec![1],
            search_context: None,
        }))
        .await
        .unwrap_err();
    assert_eq!(unknown.code(), tonic::Code::InvalidArgument);

    for unserved in [0, 8] {
        let err = ep
            .handle(Request::new(vf_pb::FilterSearchRequest {
                safety_level: unserved,
                viewer_id: Some(VIEWER),
                post_ids: vec![1],
                search_context: None,
            }))
            .await
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::Unimplemented, "level {unserved}");
    }

    let empty = ep
        .handle(Request::new(vf_pb::FilterSearchRequest {
            safety_level: SEARCH_TOP,
            viewer_id: Some(VIEWER),
            post_ids: vec![],
            search_context: None,
        }))
        .await
        .unwrap()
        .into_inner();
    assert!(empty.results.is_empty());
}

#[tokio::test]
async fn preserves_order_duplicates_outcomes_and_treats_zero_viewer_as_logged_out() {
    let sources = InMemorySources::default()
        .tweet(1, 10)
        .tweet(2, 20)
        .tweet(3, 30)
        .tweet(4, 10)
        .tweet(5, 10)
        .authors(&[10])
        .user(20, suspended())
        .labels(4, label_map(SafetyLabelType::NSFW_HIGH_PRECISION))
        .fail_key(Source::TesPureCoreData, 5);
    let ep = endpoint(sources);

    let resp = ep
        .handle(Request::new(vf_pb::FilterSearchRequest {
            safety_level: SEARCH_TOP,
            viewer_id: Some(0),
            post_ids: vec![1, 2, 99, 3, 5, 4, 1],
            search_context: Some(vf_pb::SearchContext {
                preferences: Some(vf_pb::SearchPreferences {
                    safe_search: Some(false),
                    hide_blocked_and_muted: Some(false),
                }),
                query_scope: vf_pb::SearchQueryScope::Unspecified.into(),
            }),
        }))
        .await
        .unwrap()
        .into_inner();

    assert_eq!(
        seen(resp.results),
        vec![
            Seen::Allowed,
            Seen::Dropped(DropReason::AuthorInactive),
            Seen::NotFound,
            Seen::Dropped(DropReason::AuthorInactive),
            Seen::Failed,
            Seen::Dropped(DropReason::SafeSearch),
            Seen::Allowed,
        ]
    );
}

#[tokio::test]
async fn search_context_retweet_merge_country_and_follows_demand() {
    let sources = Arc::new(
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 10)
            .retweet(4, 10, 5, Some(10))
            .tweet(5, 10)
            .authors(&[10, 20])
            .viewer(VIEWER, GizmoduckUser::default())
            .edge(Graph::Blocks, VIEWER, 20)
            .labels(1, label_map(SafetyLabelType::NSFW_HIGH_PRECISION))
            .labels(3, label_map(SafetyLabelType::COPYPASTA_SPAM))
            .labels(5, label_map(SafetyLabelType::SPAM)),
    );
    let ep = FilterSearchEndpoint::new(
        Arc::new(PostEvaluator::new(
            Arc::clone(&sources) as _,
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        )),
        ClientSwitches::for_tests(),
    );

    let default_resp = ep
        .handle(Request::new(vf_pb::FilterSearchRequest {
            safety_level: SEARCH_LATEST,
            viewer_id: Some(VIEWER),
            post_ids: vec![1, 2, 3, 4],
            search_context: None,
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        seen(default_resp.results),
        vec![
            Seen::Dropped(DropReason::SafeSearch),
            Seen::Dropped(DropReason::ViewerBlocksAuthor),
            Seen::Dropped(DropReason::Spam),
            Seen::Dropped(DropReason::Spam),
        ]
    );
    let asked_follows = |src: &InMemorySources| {
        src.selects()
            .into_iter()
            .flatten()
            .any(|query| query.graph == Graph::Follows)
    };
    assert!(
        asked_follows(&sources),
        "copypasta_spam_non_follower needs Follows when not FromAuthor"
    );

    let relaxed = Arc::new(
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 10)
            .authors(&[10, 20])
            .viewer(VIEWER, GizmoduckUser::default())
            .edge(Graph::Blocks, VIEWER, 20)
            .labels(1, label_map(SafetyLabelType::NSFW_HIGH_PRECISION))
            .labels(3, label_map(SafetyLabelType::COPYPASTA_SPAM)),
    );
    let relaxed_ep = FilterSearchEndpoint::new(
        Arc::new(PostEvaluator::new(
            Arc::clone(&relaxed) as _,
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        )),
        ClientSwitches::for_tests(),
    );
    let from_author_resp = relaxed_ep
        .handle(Request::new(vf_pb::FilterSearchRequest {
            safety_level: SEARCH_LATEST,
            viewer_id: Some(VIEWER),
            post_ids: vec![1, 2, 3],
            search_context: Some(vf_pb::SearchContext {
                preferences: Some(vf_pb::SearchPreferences {
                    safe_search: Some(true),
                    hide_blocked_and_muted: Some(false),
                }),
                query_scope: vf_pb::SearchQueryScope::FromAuthor.into(),
            }),
        }))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        seen(from_author_resp.results),
        vec![
            Seen::Dropped(DropReason::SafeSearch),
            Seen::Allowed,
            Seen::Allowed
        ]
    );
    assert!(
        !asked_follows(&relaxed),
        "FromAuthor relaxes Follows-reading rules so Follows is pruned"
    );
}

#[tokio::test]
async fn hrcj_and_fosnr_abuse_insults_and_proactive_tos_drop_on_search() {
    use xai_core_entities::entities::{GizmoduckAccount, Label, Labels};
    use xai_x_thrift::user_labels::LabelValue;

    let sources = InMemorySources::default()
        .tweet(1, 10)
        .tweet(2, 20)
        .tweet(3, 10)
        .tweet(4, 10)
        .authors(&[10])
        .user(
            20,
            xai_core_entities::entities::GizmoduckUserResult {
                user: Some(GizmoduckUser {
                    user_id: 20,
                    labels: Labels {
                        labels: vec![Label {
                            label_value: LabelValue::NSFW_HIGH_RECALL.0,
                            created_at_msec: 0,
                        }],
                    },
                    ..Default::default()
                }),
                response_state: Some(xai_core_entities::entities::UserResponseState::Found),
            },
        )
        .viewer(
            VIEWER,
            GizmoduckUser {
                user_id: VIEWER,
                account: GizmoduckAccount {
                    country_code: Some("SA".to_owned()),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .labels(1, label_map(SafetyLabelType::NSFW_HIGH_PRECISION))
        .labels(3, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS))
        .labels(4, label_map(SafetyLabelType::HIGH_PROACTIVE_TOS_SCORE));
    let ep = endpoint(sources);

    let mut req = Request::new(vf_pb::FilterSearchRequest {
        safety_level: SEARCH_TOP,
        viewer_id: Some(VIEWER),
        post_ids: vec![1, 2, 3, 4],
        search_context: Some(vf_pb::SearchContext {
            preferences: Some(vf_pb::SearchPreferences {
                safe_search: Some(false),
                hide_blocked_and_muted: Some(true),
            }),
            query_scope: vf_pb::SearchQueryScope::Unspecified.into(),
        }),
    });
    req.metadata_mut().insert(
        "twittercontext",
        xai_twittercontext::hydrate_twitter_context(&TwitterContextViewer {
            request_country_code: "sa".to_owned(),
            ..Default::default()
        })
        .unwrap(),
    );
    let resp = ep.handle(req).await.unwrap().into_inner();
    assert_eq!(
        seen(resp.results),
        vec![
            Seen::Dropped(DropReason::Unspecified),
            Seen::Dropped(DropReason::Unspecified),
            Seen::Dropped(DropReason::Unspecified),
            Seen::Dropped(DropReason::Unspecified),
        ]
    );
}
