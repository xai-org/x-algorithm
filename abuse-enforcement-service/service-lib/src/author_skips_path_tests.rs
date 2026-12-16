use std::collections::BTreeMap;
use std::sync::Arc;

use xai_abuse_enforcement_types::action_control::{VerifiedOrgKind, VerifiedOrgKinds};
use xai_abuse_proto::enforcement::{self as proto, ScoreResult};
use xai_x_thrift::user::{Safety, VerifiedOrganizationDetails, VerifiedType};

use super::*;
use crate::action_control::test_support::record;
use crate::action_control::{
    ActionControlRecord, ControlEntity, ControlMode, LevelRow, Lifetime, PageAction,
};
use crate::gizmoduck::test_support::{AccountShape, FixedUsers};
use crate::gizmoduck::GizmoduckCoreClient;
use crate::replay_tests::{
    message, on_config, switched_off, Account, BedConfig, TestBed, Trace, BAKED_POST_RULES,
    BAKED_USER_RULES, HEADS,
};

const BB1: (&str, &str) = HEADS[0];
const POST_LABEL: &str = "cse_reports_embedding_v2";
const USER_LABEL: &str = "anchor_campaign_suspend";
const HIDE: PageAction = PageAction::HideReply {
    lifetime: Lifetime::Permanent,
};
const SUSPEND: PageAction = PageAction::SUSPEND;
const RAISED: u32 = 999_999;

fn orgs() -> VerifiedOrgKinds {
    VerifiedOrgKinds::of([
        VerifiedOrgKind::Business,
        VerifiedOrgKind::Government,
        VerifiedOrgKind::Organization,
    ])
}

fn entity_record(
    entity: ControlEntity,
    row: Option<LevelRow>,
    mode: ControlMode,
    actions: Vec<PageAction>,
) -> ActionControlRecord {
    let mut r = ActionControlRecord {
        entity_type: entity,
        confidence: row,
        ..record(BB1.0, None, None, mode, actions)
    };
    r.v = r.schema_version();
    r
}

fn row_records(
    entity: ControlEntity,
    high_orgs: Option<VerifiedOrgKinds>,
) -> Vec<ActionControlRecord> {
    let action = match entity {
        ControlEntity::Post => HIDE,
        ControlEntity::User => SUSPEND,
    };
    let mut head = entity_record(entity, None, ControlMode::Rows, vec![]);
    head.follower_threshold =
        Some(xai_abuse_enforcement_types::action_control::stored_off_follower_threshold());
    head.skip_high_credibility = Some(false);
    head.v = head.schema_version();
    let mut high = entity_record(
        entity,
        Some(LevelRow::High),
        ControlMode::Live,
        vec![action],
    );
    high.follower_threshold = Some(RAISED);
    high.verified_organization_skips = high_orgs;
    high.v = high.schema_version();
    let mid = entity_record(entity, Some(LevelRow::Mid), ControlMode::Live, vec![action]);
    vec![head, high, mid]
}

fn head_records(
    entity: ControlEntity,
    skips: Option<VerifiedOrgKinds>,
) -> Vec<ActionControlRecord> {
    let action = match entity {
        ControlEntity::Post => HIDE,
        ControlEntity::User => SUSPEND,
    };
    let mut head = entity_record(entity, None, ControlMode::Live, vec![action]);
    head.verified_organization_skips = skips;
    head.v = head.schema_version();
    vec![head]
}

fn shown_as(user_id: i64, kind: Option<VerifiedOrgKind>) -> xai_x_thrift::user::User {
    let mut user = AccountShape::default().user(user_id);
    let (checkmark, org, affiliate) = match kind {
        Some(VerifiedOrgKind::Business) => (Some(3), None, None),
        Some(VerifiedOrgKind::Government) => (Some(4), None, None),
        Some(VerifiedOrgKind::Organization) => (None, Some(true), None),
        Some(VerifiedOrgKind::Affiliate) => (None, None, Some(true)),
        None => (None, None, None),
    };
    user.safety = Some(Safety {
        verified_type: checkmark.map(VerifiedType),
        verified_organization_details: (org.is_some() || affiliate.is_some()).then_some(
            VerifiedOrganizationDetails {
                is_verified_organization: org,
                is_verified_organization_affiliate: affiliate,
            },
        ),
        ..Default::default()
    });
    user
}

async fn bed_with(
    records: Vec<ActionControlRecord>,
    kind: Option<VerifiedOrgKind>,
    fail: bool,
) -> TestBed {
    let mut b = TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: on_config(false, None),
        off_switches: vec![switched_off()],
        control_records: records,
    })
    .await;
    let users = Account::ALL
        .into_iter()
        .chain(Account::EXTRA)
        .filter(|a| !matches!(a, Account::NotFound))
        .map(|a| (a.user_id(), shown_as(a.user_id(), kind)))
        .collect();
    b.ctx.gd = GizmoduckCoreClient::from_lookup(Arc::new(FixedUsers {
        users,
        fail,
        ..Default::default()
    }));
    b
}

async fn bed(records: Vec<ActionControlRecord>, kind: Option<VerifiedOrgKind>) -> TestBed {
    bed_with(records, kind, false).await
}

fn score_msg(entity: EntityType, account: Account, level: proto::Confidence) -> ScoreResult {
    let label = match entity {
        EntityType::Post => POST_LABEL,
        EntityType::User => USER_LABEL,
    };
    let mut s = message(entity, BB1.0, BB1.1, &[label], account);
    s.confidence = level as i32;
    s
}

fn info(t: &Trace) -> &BTreeMap<String, String> {
    &t.outcomes.last().expect("one outcome").info
}

fn acted(t: &Trace) -> bool {
    t.status == "success" && !t.ais.is_empty()
}

fn skipped(t: &Trace, reason: &str) -> bool {
    t.status == reason && t.ais.is_empty() && t.tickets == 0
}

#[tokio::test]
async fn the_high_row_reaches_past_the_ceiling_and_skips_only_its_organizations() {
    use VerifiedOrgKind::*;
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let above = Account::AboveTopLimit;

    for (control_entity, entity) in [
        (ControlEntity::Post, EntityType::Post),
        (ControlEntity::User, EntityType::User),
    ] {
        let plain = bed(row_records(control_entity, Some(orgs())), None).await;
        let t = plain
            .run_fresh(&score_msg(entity, above, proto::Confidence::High))
            .await;
        assert!(acted(&t), "{entity:?}: {} {:?}", t.status, info(&t));
        assert_eq!(
            info(&t)["action_control_follower_threshold"],
            RAISED.to_string()
        );
        assert_eq!(
            info(&t)["action_control_verified_organization_skips"],
            "business,government,organization"
        );
        let t = plain
            .run_fresh(&score_msg(entity, above, proto::Confidence::Mid))
            .await;
        assert!(
            skipped(&t, "very_high_follower_count"),
            "{entity:?}: {}",
            t.status
        );
        assert!(!info(&t).contains_key("action_control_verified_organization_skips"));

        for kind in [Business, Organization] {
            let b = bed(row_records(control_entity, Some(orgs())), Some(kind)).await;
            let before = metrics::VERIFIED_ORGANIZATION_SKIPS_TOTAL
                .with_label_values(&[kind.as_str()])
                .get();
            for account in [Account::Clean, above] {
                let t = b
                    .run_fresh(&score_msg(entity, account, proto::Confidence::High))
                    .await;
                assert!(
                    skipped(&t, "verified_organization_skipped"),
                    "{entity:?} {kind:?} {account:?}: {}",
                    t.status
                );
                assert_eq!(info(&t)["matched_rule_id"], "verified_organization");
                assert_eq!(info(&t)["verified_organization_kind"], kind.as_str());
                if kind == Organization {
                    assert_eq!(
                        info(&t)
                            .get("gizmoduck_is_verified_organization")
                            .map(String::as_str),
                        Some("true")
                    );
                }
            }
            let after = metrics::VERIFIED_ORGANIZATION_SKIPS_TOTAL
                .with_label_values(&[kind.as_str()])
                .get();
            assert_eq!(
                after - before,
                2,
                "{entity:?} {kind:?} Prometheus skip counter"
            );
            let t = b
                .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::Mid))
                .await;
            assert!(
                acted(&t),
                "{entity:?} {kind:?} on the mid row: {}",
                t.status
            );
            assert!(!info(&t).contains_key("verified_organization_kind"));
        }

        let govt = bed(row_records(control_entity, Some(orgs())), Some(Government)).await;
        let t = govt
            .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::High))
            .await;
        assert!(
            skipped(&t, "grey_badge_skipped"),
            "{entity:?} government keeps grey_badge_skipped: {}",
            t.status
        );

        let affiliates = bed(row_records(control_entity, Some(orgs())), Some(Affiliate)).await;
        for (account, level) in [
            (Account::Clean, proto::Confidence::High),
            (above, proto::Confidence::High),
            (Account::Clean, proto::Confidence::Mid),
        ] {
            let t = affiliates
                .run_fresh(&score_msg(entity, account, level))
                .await;
            assert!(
                acted(&t),
                "{entity:?} affiliate {account:?} {level:?}: {}",
                t.status
            );
        }
    }
}

#[tokio::test]
async fn head_level_skips_organization_business_and_affiliate_on_post_and_user_heads() {
    use VerifiedOrgKind::*;
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;

    for (control_entity, entity) in [
        (ControlEntity::Post, EntityType::Post),
        (ControlEntity::User, EntityType::User),
    ] {
        for kind in [Organization, Business, Affiliate] {
            let skip_set = VerifiedOrgKinds::of([kind]);
            let b = bed(head_records(control_entity, Some(skip_set)), Some(kind)).await;
            let before = metrics::VERIFIED_ORGANIZATION_SKIPS_TOTAL
                .with_label_values(&[kind.as_str()])
                .get();
            let t = b
                .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::High))
                .await;
            assert!(
                skipped(&t, "verified_organization_skipped"),
                "{entity:?} {kind:?}: {}",
                t.status
            );
            assert_eq!(info(&t)["matched_rule_id"], "verified_organization");
            assert_eq!(info(&t)["verified_organization_kind"], kind.as_str());
            assert_eq!(
                info(&t)["action_control_verified_organization_skips"],
                kind.as_str()
            );
            let after = metrics::VERIFIED_ORGANIZATION_SKIPS_TOTAL
                .with_label_values(&[kind.as_str()])
                .get();
            assert_eq!(after - before, 1, "{entity:?} {kind:?} metric");

            let plain = bed(head_records(control_entity, Some(skip_set)), None).await;
            let t = plain
                .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::High))
                .await;
            assert!(acted(&t), "{entity:?} plain account: {}", t.status);
        }
    }
}

#[tokio::test]
async fn gizmoduck_error_fails_closed_when_verified_org_skips_enabled() {
    use VerifiedOrgKind::*;
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;

    for (control_entity, entity) in [
        (ControlEntity::Post, EntityType::Post),
        (ControlEntity::User, EntityType::User),
    ] {
        let b = bed_with(
            head_records(
                control_entity,
                Some(VerifiedOrgKinds::of([Organization, Business, Affiliate])),
            ),
            Some(Organization),
            true,
        )
        .await;
        let t = b
            .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::High))
            .await;
        assert!(
            t.status.starts_with("error:"),
            "{entity:?} gizmoduck failure must fail closed: {}",
            t.status
        );
        assert!(
            t.ais.is_empty(),
            "{entity:?} must not call AIS on gizmoduck error"
        );
        assert_eq!(t.tickets, 0, "{entity:?} must not take rate-cap tickets");
    }
}

#[tokio::test]
async fn without_a_list_no_organization_is_skipped() {
    use VerifiedOrgKind::*;
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    for kind in [Business, Organization, Affiliate] {
        for (control_entity, entity) in [
            (ControlEntity::Post, EntityType::Post),
            (ControlEntity::User, EntityType::User),
        ] {
            let b = bed(row_records(control_entity, None), Some(kind)).await;
            for level in [proto::Confidence::High, proto::Confidence::Mid] {
                let t = b.run_fresh(&score_msg(entity, Account::Clean, level)).await;
                assert!(acted(&t), "{entity:?} {kind:?} {level:?}: {}", t.status);
                assert!(!info(&t).contains_key("verified_organization_kind"));
            }
            let rules = bed(vec![], Some(kind)).await;
            let t = rules
                .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::High))
                .await;
            assert!(
                acted(&t),
                "{entity:?} {kind:?} on the rules path: {}",
                t.status
            );
        }
    }
    for (control_entity, entity) in [
        (ControlEntity::Post, EntityType::Post),
        (ControlEntity::User, EntityType::User),
    ] {
        let b = bed(row_records(control_entity, None), Some(Government)).await;
        let t = b
            .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::High))
            .await;
        assert!(
            skipped(&t, "grey_badge_skipped"),
            "{entity:?} government page path: {}",
            t.status
        );
        let rules = bed(vec![], Some(Government)).await;
        let t = rules
            .run_fresh(&score_msg(entity, Account::Clean, proto::Confidence::High))
            .await;
        assert!(
            skipped(&t, "grey_badge_skipped"),
            "{entity:?} government rules path: {}",
            t.status
        );
    }
}
