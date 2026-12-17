use std::collections::BTreeMap;

use prometheus::core::Collector;
use prometheus::IntCounterVec;
use xai_abuse_proto::enforcement::ScoreResult;

use super::*;
use crate::action_control::test_support::record;
use crate::action_control::{ControlMode, Lifetime, PageAction};
use crate::replay_tests::{
    message, on_config, switched_off, Account, BedConfig, TestBed, BAKED_POST_RULES,
    BAKED_USER_RULES, HEADS,
};

const SUSPEND: PageAction = PageAction::SUSPEND;
const LIVENESS: PageAction = PageAction::LivenessCheck {};
const SHR7: PageAction = PageAction::SpamHighRecall {
    lifetime: Lifetime::Days7,
    policy: None,
};
const TOPIC: &str = "abuse.embeddings.user_decisions";
const COMPOSITE: &str = "addLabelsV2+spamLivenessCheck";

type Rows = BTreeMap<Vec<String>, u64>;

fn rows(counter: &IntCounterVec) -> Rows {
    counter
        .collect()
        .iter()
        .flat_map(|mf| &mf.metric)
        .map(|m| {
            let mut labels: Vec<(&str, &str)> =
                m.label.iter().map(|l| (l.name(), l.value())).collect();
            labels.sort();
            let key = labels.into_iter().map(|(_, v)| v.to_owned()).collect();
            let value = m.counter.as_ref().and_then(|c| c.value).unwrap_or(0.0);
            (key, value as u64)
        })
        .collect()
}

fn moved(before: &Rows, after: &Rows) -> Rows {
    after
        .iter()
        .filter_map(|(k, v)| {
            let d = v - before.get(k).copied().unwrap_or(0);
            (d > 0).then(|| (k.clone(), d))
        })
        .collect()
}

fn decision(status: &str, dry_run: bool) -> Vec<String> {
    [
        "false",
        if dry_run { "true" } else { "false" },
        "user",
        "prod",
        status,
        TOPIC,
    ]
    .map(str::to_owned)
    .to_vec()
}

fn dispatch(kind: &str, outcome: &str, dry_run: bool) -> Vec<String> {
    [if dry_run { "true" } else { "false" }, kind, outcome]
        .map(str::to_owned)
        .to_vec()
}

async fn bed(mode: ControlMode, actions: Vec<PageAction>) -> TestBed {
    TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: on_config(false, None),
        off_switches: vec![switched_off()],
        control_records: vec![record(HEADS[0].0, None, None, mode, actions)],
    })
    .await
}

fn score(account: Account) -> ScoreResult {
    message(
        EntityType::User,
        HEADS[0].0,
        HEADS[0].1,
        &["anchor_campaign_suspend"],
        account,
    )
}

async fn counted(b: &TestBed, account: Account) -> (String, Rows, Rows) {
    let decisions = rows(&metrics::DECISIONS_TOTAL);
    let dispatches = rows(&metrics::ACTION_DISPATCH_TOTAL);
    let t = b.run_fresh(&score(account)).await;
    assert_eq!(t.outcomes.len(), 1, "one outcome record: {t:?}");
    (
        t.status,
        moved(&decisions, &rows(&metrics::DECISIONS_TOTAL)),
        moved(&dispatches, &rows(&metrics::ACTION_DISPATCH_TOTAL)),
    )
}

#[tokio::test]
async fn an_applied_single_action_is_one_success_row_and_no_dispatch_row() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed(ControlMode::Live, vec![SUSPEND]).await;
    let (status, decisions, dispatches) = counted(&b, Account::Clean).await;
    assert_eq!(status, "success");
    assert_eq!(decisions, Rows::from([(decision("success", false), 1)]));
    assert_eq!(dispatches, Rows::new());
}

#[tokio::test]
async fn an_applied_composite_is_one_success_row_and_one_applied_dispatch_row() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed(ControlMode::Live, vec![SHR7, LIVENESS]).await;
    let (status, decisions, dispatches) = counted(&b, Account::Clean).await;
    assert_eq!(status, "success");
    assert_eq!(decisions, Rows::from([(decision("success", false), 1)]));
    assert_eq!(
        dispatches,
        Rows::from([(dispatch(COMPOSITE, "all_ok", false), 1)])
    );
}

#[tokio::test]
async fn a_recording_only_single_action_is_one_dry_run_row_and_no_dispatch_row() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed(ControlMode::Recording, vec![SUSPEND]).await;
    let (status, decisions, dispatches) = counted(&b, Account::Clean).await;
    assert_eq!(status, "dry_run");
    assert_eq!(decisions, Rows::from([(decision("dry_run", true), 1)]));
    assert_eq!(dispatches, Rows::new());
}

#[tokio::test]
async fn a_recording_only_composite_is_one_dry_run_row_and_one_recording_dispatch_row() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed(ControlMode::Recording, vec![SHR7, LIVENESS]).await;
    let (status, decisions, dispatches) = counted(&b, Account::Clean).await;
    assert_eq!(status, "dry_run");
    assert_eq!(decisions, Rows::from([(decision("dry_run", true), 1)]));
    assert_eq!(
        dispatches,
        Rows::from([(dispatch(COMPOSITE, "all_ok", true), 1)])
    );
}

#[tokio::test]
async fn a_skip_is_one_row_under_its_reason() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed(ControlMode::Live, vec![SHR7, LIVENESS]).await;
    let (status, decisions, dispatches) = counted(&b, Account::HighCred).await;
    assert_eq!(status, "pagerank_skipped");
    assert_eq!(
        decisions,
        Rows::from([(decision("pagerank_skipped", false), 1)])
    );
    assert_eq!(dispatches, Rows::new());
}
