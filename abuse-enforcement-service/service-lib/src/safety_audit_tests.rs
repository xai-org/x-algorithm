use super::*;
use crate::action_control::test_support::record;
use crate::action_control::{ControlMode, PageAction};
use crate::replay_tests::{
    base_config, message, Account, BedConfig, TestBed, BAKED_POST_RULES, BAKED_USER_RULES,
};

async fn post_bed(action: PageAction) -> TestBed {
    TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: base_config(false, None),
        off_switches: vec![],
        control_records: vec![record(
            "SpamEmbeddingPtosDistilled",
            None,
            None,
            ControlMode::Live,
            vec![action],
        )],
    })
    .await
}

#[tokio::test]
async fn post_page_actions_never_waive_the_follower_ceiling() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let mut got = Vec::new();
    for action in [
        PageAction::SUSPEND_AUTHOR,
        PageAction::PostSpamHighRecall {
            lifetime: action_control::Lifetime::Days30,
            policy: None,
        },
    ] {
        let bed = post_bed(action).await;
        let mut score = message(
            EntityType::Post,
            "SpamEmbeddingPtosDistilled",
            "clf",
            &["anchor_campaign_post_label"],
            Account::AboveTopLimit,
        );
        score.skip_author_credibility_prechecks = true;
        let trace = bed.run_fresh(&score).await;
        got.push((trace.status, trace.ais.len(), trace.tickets));
    }
    assert_eq!(
        got,
        vec![
            ("very_high_follower_count".into(), 0, 0),
            ("very_high_follower_count".into(), 0, 0),
        ]
    );
}

#[tokio::test]
async fn absent_action_control_config_keeps_page_live_records_recording_only() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let bed = TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: base_config(false, None),
        off_switches: vec![],
        control_records: vec![record(
            "UserEmbeddingPostSpamBot",
            None,
            None,
            ControlMode::Live,
            vec![PageAction::SUSPEND],
        )],
    })
    .await;
    let score = message(
        EntityType::User,
        "UserEmbeddingPostSpamBot",
        "clf",
        &["anchor_campaign_suspend"],
        Account::Clean,
    );
    let trace = bed.run_fresh(&score).await;
    assert_eq!(
        (trace.status, trace.ais.len(), trace.tickets),
        ("dry_run".into(), 0, 0)
    );
}

#[tokio::test]
async fn grey_badge_skips_through_full_decision_path_even_with_credibility_skip_off() {
    use crate::action_control::{ActionControlRecord, ControlEntity};
    use crate::gizmoduck::test_support::FixedUsers;
    use crate::gizmoduck::GizmoduckCoreClient;
    use crate::replay_tests::on_config;
    use std::collections::HashMap;
    use xai_x_thrift::user::{Safety, User, VerifiedOrganizationDetails, VerifiedType};

    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;

    let head = "ReplyRepeatOffender";
    let user_record = ActionControlRecord {
        follower_threshold: Some(15_000),
        skip_high_credibility: Some(false),
        ..record(
            head,
            None,
            None,
            ControlMode::Live,
            vec![PageAction::SUSPEND],
        )
    };
    let post_record = ActionControlRecord {
        entity_type: ControlEntity::Post,
        follower_threshold: Some(15_000),
        skip_high_credibility: Some(false),
        ..record(
            head,
            None,
            None,
            ControlMode::Live,
            vec![PageAction::PostSpamHighRecall {
                lifetime: action_control::Lifetime::Days30,
                policy: None,
            }],
        )
    };

    let mut bed = TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: on_config(false, None),
        off_switches: vec![],
        control_records: vec![user_record, post_record],
    })
    .await;

    const UID_GREY_STRATO: i64 = 1_700_200_001;
    const UID_GREY_GIZMODUCK: i64 = 1_700_200_002;
    const UID_PAGERANK_ONLY: i64 = 1_700_200_003;
    const UID_BUSINESS_BLUE_AFFILIATE: i64 = 1_700_200_004;
    const UID_NOTABLE: i64 = 1_700_200_005;

    let make_user = |id: i64, vtype: Option<i32>, blue: bool, affiliate: bool| User {
        id: Some(id),
        safety: Some(Safety {
            is_blue_verified: Some(blue),
            verified_type: vtype.map(VerifiedType),
            verified_organization_details: Some(VerifiedOrganizationDetails {
                is_verified_organization: Some(vtype == Some(3)),
                is_verified_organization_affiliate: Some(affiliate),
            }),
            ..Default::default()
        }),
        ..Default::default()
    };

    let users: HashMap<i64, User> = [
        (
            UID_GREY_STRATO,
            make_user(UID_GREY_STRATO, None, false, false),
        ),
        (
            UID_GREY_GIZMODUCK,
            make_user(UID_GREY_GIZMODUCK, Some(4), false, false),
        ),
        (
            UID_PAGERANK_ONLY,
            make_user(UID_PAGERANK_ONLY, None, false, false),
        ),
        (
            UID_BUSINESS_BLUE_AFFILIATE,
            make_user(UID_BUSINESS_BLUE_AFFILIATE, Some(3), true, true),
        ),
        (UID_NOTABLE, make_user(UID_NOTABLE, Some(2), false, false)),
    ]
    .into();
    bed.ctx.gd = GizmoduckCoreClient::from_lookup(Arc::new(FixedUsers {
        users,
        ..Default::default()
    }));

    let strato_server = wiremock::MockServer::start().await;
    for (uid, is_hpr, cred_score, is_grey) in [
        (UID_GREY_STRATO, false, 10.0, true),
        (UID_GREY_GIZMODUCK, false, 10.0, false),
        (UID_PAGERANK_ONLY, true, 85.0, false),
        (UID_BUSINESS_BLUE_AFFILIATE, false, 10.0, false),
        (UID_NOTABLE, false, 10.0, false),
    ] {
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/hpr$"))
            .and(wiremock::matchers::body_string_contains(uid.to_string()))
            .respond_with(
                wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "v": {
                        "isHighPageRankUser": is_hpr,
                        "userCredScore": cred_score,
                        "followerCount": "483",
                    }
                })),
            )
            .with_priority(1)
            .mount(&strato_server)
            .await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .and(wiremock::matchers::path_regex("/grey$"))
            .and(wiremock::matchers::body_string_contains(uid.to_string()))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "v": is_grey })),
            )
            .with_priority(1)
            .mount(&strato_server)
            .await;
    }
    wiremock::Mock::given(wiremock::matchers::method("POST"))
        .respond_with(
            wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({ "v": null })),
        )
        .with_priority(5)
        .mount(&strato_server)
        .await;

    #[allow(deprecated)]
    let col = |name: &str| {
        Arc::new(xai_strato::Strato::with_client(
            name,
            strato_server.uri(),
            xai_strato::Strato::build_default_client(&Default::default()).unwrap(),
        ))
    };
    bed.ctx.cred_clients = strato::CredClients::uncached(col("hpr"), col("grey"));

    let make_msg = |entity: EntityType, uid: i64| {
        let mut s = message(
            entity,
            head,
            "clf",
            &["anchor_campaign_suspend"],
            Account::Clean,
        );
        s.user_id = uid;
        if entity == EntityType::Post {
            s.entity_id = 9_200_000_000 + (uid % 1000);
            s.skip_author_credibility_prechecks = true;
        } else {
            s.entity_id = uid;
        }
        s
    };

    for entity in [EntityType::User, EntityType::Post] {
        let t = bed.run_fresh(&make_msg(entity, UID_GREY_STRATO)).await;
        assert_eq!(t.status, "grey_badge_skipped", "{entity:?} strato grey");
        assert!(t.ais.is_empty(), "{entity:?} strato grey must not call AIS");
        assert_eq!(t.tickets, 0);
        let info = &t.outcomes.last().unwrap().info;
        assert_eq!(
            info.get("cred_is_grey_badge").map(String::as_str),
            Some("Some(true)")
        );
        assert_eq!(
            info.get("matched_rule_id").map(String::as_str),
            Some("grey_badge_skipped")
        );

        let t = bed.run_fresh(&make_msg(entity, UID_GREY_GIZMODUCK)).await;
        assert_eq!(t.status, "grey_badge_skipped", "{entity:?} gizmoduck govt");
        assert!(
            t.ais.is_empty(),
            "{entity:?} gizmoduck govt must not call AIS"
        );
        assert_eq!(t.tickets, 0);

        for (label, uid) in [
            ("pagerank_only", UID_PAGERANK_ONLY),
            ("business_blue_affiliate", UID_BUSINESS_BLUE_AFFILIATE),
            ("notable", UID_NOTABLE),
        ] {
            let t = bed.run_fresh(&make_msg(entity, uid)).await;
            assert_eq!(
                t.status, "success",
                "{entity:?} {label} must not be skipped"
            );
            assert_eq!(t.ais.len(), 1, "{entity:?} {label} must call AIS");
        }
    }
}
