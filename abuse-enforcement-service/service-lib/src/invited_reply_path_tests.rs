use std::collections::BTreeMap;

use xai_abuse_proto::enforcement::ScoreResult;

use super::*;
use crate::action_control::test_support::record;
use crate::action_control::{ActionControlRecord, ControlEntity, ControlMode, PageAction};
use crate::replay_tests::{
    message, on_config, switched_off, Account, BedConfig, TestBed, Trace, BAKED_POST_RULES,
    BAKED_USER_RULES, HEADS,
};

const BB1: (&str, &str) = HEADS[0];
const USER_SUSPEND_LABEL: &str = "anchor_campaign_suspend";
const POST_SUSPEND_AUTHOR_LABEL: &str = "cse_reports_embedding_v2";

const PARENT: i64 = 9_300_000_001;
const POSTER: i64 = 1_800_000_001;
const OTHER: i64 = 1_800_000_002;

async fn bed(records: Vec<ActionControlRecord>) -> TestBed {
    TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: on_config(false, None),
        off_switches: vec![switched_off()],
        control_records: records,
    })
    .await
}

fn page_records() -> Vec<ActionControlRecord> {
    vec![ActionControlRecord {
        entity_type: ControlEntity::Post,
        ..record(
            BB1.0,
            None,
            None,
            ControlMode::Live,
            vec![PageAction::SUSPEND_AUTHOR],
        )
    }]
}

fn reply(account: Account) -> ScoreResult {
    ScoreResult {
        in_reply_to_post_id: PARENT,
        in_reply_to_user_id: POSTER,
        ..message(
            EntityType::Post,
            BB1.0,
            BB1.1,
            &[POST_SUSPEND_AUTHOR_LABEL],
            account,
        )
    }
}

fn parent(prefix: &[i64], typed: &[i64], reply_to: Option<i64>) -> serde_json::Value {
    let mut mentions = Vec::new();
    let mut at = 0;
    for u in prefix {
        mentions
            .push(serde_json::json!({"fromIndex": at, "toIndex": at + 10, "user": u.to_string()}));
        at += 11;
    }
    let visible = at;
    for u in typed {
        at += 4;
        mentions
            .push(serde_json::json!({"fromIndex": at, "toIndex": at + 10, "user": u.to_string()}));
        at += 11;
    }
    let mut core = serde_json::json!({"user": POSTER.to_string(), "text": "thanks"});
    if let Some(r) = reply_to {
        core["reply"] = serde_json::json!({"inReplyToStatus": "1", "inReplyToUser": r.to_string()});
    }
    serde_json::json!({
        "id": PARENT.to_string(),
        "coreData": core,
        "mentions": mentions,
        "visibleTextRange": {"fromIndex": visible, "toIndex": at + 30},
    })
}

fn by(author: i64, mut record: serde_json::Value) -> serde_json::Value {
    record["coreData"]["user"] = author.to_string().into();
    record
}

fn info(t: &Trace) -> &BTreeMap<String, String> {
    &t.outcomes.last().expect("one outcome").info
}

fn assert_skipped(t: &Trace, reason: &str, rule: &str, answer: &str, what: &str) {
    assert_eq!(t.status, reason, "{what}");
    assert!(t.ais.is_empty(), "{what}: {:?}", t.ais);
    assert_eq!(t.tickets, 0, "{what}");
    assert_eq!(info(t)["matched_rule_id"], rule, "{what}");
    assert_eq!(info(t)["invited_reply"], answer, "{what}");
}

fn assert_acted(t: &Trace, what: &str) {
    assert_eq!(t.status, "success", "{what}");
    assert!(!t.ais.is_empty(), "{what}");
    assert!(!info(t).contains_key("invited_reply"), "{what}");
}

fn invited_parents() -> Vec<(&'static str, serde_json::Value, &'static str)> {
    let r = Account::Clean.user_id();
    vec![
        (
            "typed in a top-level post",
            parent(&[], &[r], None),
            "mentioned",
        ),
        (
            "typed after a prefix naming someone else",
            parent(&[OTHER], &[OTHER, r], Some(OTHER)),
            "mentioned",
        ),
        (
            "named in the prefix and typed again",
            parent(&[r], &[r], Some(r)),
            "mentioned",
        ),
        (
            "someone else's reply to the replier",
            parent(&[r], &[], Some(r)),
            "replied_to",
        ),
        (
            "someone else's reply to the replier, mentioning another account",
            parent(&[], &[OTHER], Some(r)),
            "replied_to",
        ),
        (
            "parent quote-tweets the replier",
            serde_json::json!({
                "id": PARENT.to_string(),
                "coreData": {"user": POSTER.to_string(), "text": "look at this"},
                "mentions": [],
                "quotedTweet": {"tweet": "555", "user": r.to_string()},
            }),
            "quoted",
        ),
        (
            "conversationControl marks the replier as root thread author",
            serde_json::json!({
                "id": PARENT.to_string(),
                "coreData": {"user": POSTER.to_string(), "text": "sub-reply"},
                "mentions": [],
                "conversationControl": {
                    "community": {"invitedUserIds": [], "conversationTweetAuthorId": r.to_string()}
                },
            }),
            "thread_owner",
        ),
    ]
}

fn not_invited_parents() -> Vec<(&'static str, serde_json::Value)> {
    let r = Account::Clean.user_id();
    vec![
        (
            "named only in the automatic prefix",
            parent(&[OTHER, r], &[], Some(OTHER)),
        ),
        (
            "named only in the prefix, others typed",
            parent(&[r, OTHER], &[OTHER], Some(OTHER)),
        ),
        ("mentions someone else", parent(&[], &[OTHER], None)),
        ("no mentions", parent(&[], &[], None)),
        (
            "a reply to someone else",
            parent(&[POSTER], &[], Some(POSTER)),
        ),
        (
            "the replier's own reply to themselves",
            by(r, parent(&[], &[], Some(r))),
        ),
        (
            "the replier's own reply to themselves, mentioning another account",
            by(r, parent(&[r], &[OTHER], Some(r))),
        ),
        (
            "the replier's own post mentioning themselves (self-mention never invites)",
            by(r, parent(&[], &[r], None)),
        ),
        (
            "the replier's own quote-tweet of themselves",
            serde_json::json!({
                "id": PARENT.to_string(),
                "coreData": {"user": r.to_string(), "text": "self quote"},
                "mentions": [],
                "quotedTweet": {"tweet": "555", "user": r.to_string()},
            }),
        ),
        (
            "mentioned user left the conversation (isUnmentioned=true)",
            serde_json::json!({
                "id": PARENT.to_string(),
                "coreData": {"user": POSTER.to_string(), "text": "hi"},
                "mentions": [{"fromIndex": 3, "toIndex": 13, "user": r.to_string(), "isUnmentioned": true}],
                "visibleTextRange": {"fromIndex": 0, "toIndex": 30},
            }),
        ),
    ]
}

#[tokio::test]
async fn both_paths_skip_every_invited_reply() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    for records in [Vec::new(), page_records()] {
        for (what, record, answer) in invited_parents() {
            let b = bed(records.clone()).await;
            b.answer_reply_parent(PARENT, 200, record).await;
            let t = b.run_fresh(&reply(Account::Clean)).await;
            assert_skipped(&t, "invited_reply_skipped", "invited_reply", answer, what);
        }
    }
}

#[tokio::test]
async fn both_paths_still_act_on_a_reply_its_parent_did_not_invite() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    for records in [Vec::new(), page_records()] {
        for (what, record) in not_invited_parents() {
            let b = bed(records.clone()).await;
            b.answer_reply_parent(PARENT, 200, record).await;
            assert_acted(&b.run_fresh(&reply(Account::Clean)).await, what);
        }
    }
}

#[tokio::test]
async fn an_unreadable_parent_skips_the_reply() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    for records in [Vec::new(), page_records()] {
        for (what, status, record) in [
            ("missing", 200, serde_json::Value::Null),
            ("no core data", 200, serde_json::json!({"mentions": []})),
            ("column error", 500, serde_json::Value::Null),
        ] {
            let b = bed(records.clone()).await;
            b.answer_reply_parent(PARENT, status, record).await;
            let t = b.run_fresh(&reply(Account::Clean)).await;
            assert_skipped(
                &t,
                "invited_reply_unknown_skipped",
                "invited_reply_unknown",
                "unknown",
                what,
            );
        }
        let b = bed(records.clone()).await;
        let t = b.run_fresh(&reply(Account::Clean)).await;
        assert_eq!(
            t.status, "invited_reply_unknown_skipped",
            "no answer at all"
        );
    }
}

#[tokio::test]
async fn only_post_decisions_on_replies_read_the_parent() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed(Vec::new()).await;
    let post = message(
        EntityType::Post,
        BB1.0,
        BB1.1,
        &[POST_SUSPEND_AUTHOR_LABEL],
        Account::Clean,
    );
    assert_acted(&b.run_fresh(&post).await, "not a reply");
    let user = ScoreResult {
        in_reply_to_post_id: PARENT,
        ..message(
            EntityType::User,
            BB1.0,
            BB1.1,
            &[USER_SUSPEND_LABEL],
            Account::Clean,
        )
    };
    assert_acted(&b.run_fresh(&user).await, "an account decision");
    assert_eq!(b.reply_parent_reads().await, 0);
}

#[tokio::test]
async fn a_parent_is_read_once_for_many_replies() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let b = bed(page_records()).await;
    b.answer_reply_parent(PARENT, 200, parent(&[], &[OTHER], None))
        .await;
    for _ in 0..3 {
        assert_acted(&b.run_fresh(&reply(Account::Clean)).await, "not invited");
    }
    assert_eq!(b.reply_parent_reads().await, 1);
}

#[tokio::test]
async fn earlier_checks_keep_their_reason_on_an_invited_reply() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    for records in [Vec::new(), page_records()] {
        let b = bed(records).await;
        let typed = parent(
            &[],
            &[
                Account::AboveTopLimit.user_id(),
                Account::BetweenLimits.user_id(),
            ],
            None,
        );
        b.answer_reply_parent(PARENT, 200, typed).await;
        assert_eq!(
            b.run_fresh(&reply(Account::AboveTopLimit)).await.status,
            "very_high_follower_count"
        );
        assert_eq!(
            b.run_fresh(&reply(Account::BetweenLimits)).await.status,
            "high_follower_count"
        );
    }
}

#[tokio::test]
async fn expandable_note_tweet_parent_invites_and_fails_closed_on_entity_error() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let r = Account::Clean.user_id();
    const NOTE_ID: i64 = 9_400_000_001;

    let expandable_parent = serde_json::json!({
        "id": PARENT.to_string(),
        "coreData": {"user": POSTER.to_string(), "text": "preview without late mention"},
        "mentions": null,
        "visibleTextRange": {"fromIndex": 0, "toIndex": 273},
        "noteTweet": {"note_tweet": NOTE_ID.to_string(), "is_expandable": true},
    });

    for records in [Vec::new(), page_records()] {
        let b = bed(records.clone()).await;
        b.answer_reply_parent(PARENT, 200, expandable_parent.clone())
            .await;
        b.answer_note_tweet_entities(
            NOTE_ID,
            200,
            serde_json::json!({
                "user_mentions": [{"id_str": r.to_string(), "user": r.to_string()}]
            }),
        )
        .await;
        let t = b.run_fresh(&reply(Account::Clean)).await;
        assert_skipped(
            &t,
            "invited_reply_skipped",
            "invited_reply",
            "mentioned",
            "expandable note tweet late mention",
        );

        let b = bed(records.clone()).await;
        b.answer_reply_parent(PARENT, 200, expandable_parent.clone())
            .await;
        b.answer_note_tweet_entities(NOTE_ID, 500, serde_json::Value::Null)
            .await;
        let t = b.run_fresh(&reply(Account::Clean)).await;
        assert_skipped(
            &t,
            "invited_reply_unknown_skipped",
            "invited_reply_unknown",
            "unknown",
            "expandable note tweet entitySet error",
        );

        let b = bed(records.clone()).await;
        b.answer_reply_parent(PARENT, 200, expandable_parent.clone())
            .await;
        b.answer_note_tweet_entities(NOTE_ID, 200, serde_json::Value::Null)
            .await;
        let t = b.run_fresh(&reply(Account::Clean)).await;
        assert_skipped(
            &t,
            "invited_reply_unknown_skipped",
            "invited_reply_unknown",
            "unknown",
            "expandable note tweet entitySet null",
        );
    }
}

#[tokio::test]
async fn post_fallback_resolves_parent_when_in_reply_to_post_id_is_zero() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let r = Account::Clean.user_id();
    let base_missing_parent = || ScoreResult {
        in_reply_to_post_id: 0,
        in_reply_to_user_id: POSTER,
        ..message(
            EntityType::Post,
            BB1.0,
            BB1.1,
            &[POST_SUSPEND_AUTHOR_LABEL],
            Account::Clean,
        )
    };

    let b = bed(page_records()).await;
    let msg = base_missing_parent();
    b.answer_reply_parent(
        msg.entity_id,
        200,
        serde_json::json!({
            "coreData": {
                "user": r.to_string(),
                "reply": {"inReplyToStatus": PARENT.to_string(), "inReplyToUser": POSTER.to_string()}
            }
        }),
    )
    .await;
    b.answer_reply_parent(PARENT, 200, parent(&[], &[r], None))
        .await;
    let t = b.run_fresh(&msg).await;
    assert_skipped(
        &t,
        "invited_reply_skipped",
        "invited_reply",
        "mentioned",
        "fallback resolved invited parent",
    );

    let b = bed(page_records()).await;
    let msg = base_missing_parent();
    b.answer_reply_parent(
        msg.entity_id,
        200,
        serde_json::json!({
            "coreData": {
                "user": r.to_string(),
                "reply": {"inReplyToStatus": PARENT.to_string(), "inReplyToUser": POSTER.to_string()}
            }
        }),
    )
    .await;
    b.answer_reply_parent(PARENT, 200, parent(&[], &[OTHER], None))
        .await;
    assert_acted(
        &b.run_fresh(&msg).await,
        "fallback resolved uninvited parent",
    );

    let b = bed(page_records()).await;
    let msg = base_missing_parent();
    b.answer_reply_parent(msg.entity_id, 200, serde_json::Value::Null)
        .await;
    let t = b.run_fresh(&msg).await;
    assert_skipped(
        &t,
        "invited_reply_unknown_skipped",
        "invited_reply_unknown",
        "unknown",
        "fallback unreadable post",
    );
}

fn user_page_records() -> Vec<ActionControlRecord> {
    vec![ActionControlRecord {
        entity_type: ControlEntity::User,
        ..record(
            BB1.0,
            None,
            None,
            ControlMode::Live,
            vec![PageAction::SUSPEND],
        )
    }]
}

fn user_with_evidence(
    evidence_posts: Vec<xai_abuse_proto::enforcement::EvidencePost>,
    min_verified_evidence_posts: u32,
) -> ScoreResult {
    ScoreResult {
        evidence_posts,
        min_verified_evidence_posts,
        ..message(
            EntityType::User,
            BB1.0,
            BB1.1,
            &[USER_SUSPEND_LABEL],
            Account::Clean,
        )
    }
}

#[tokio::test]
async fn user_evidence_posts_enforce_hard_veto_trigger_fail_closed_and_quorum() {
    use xai_abuse_proto::enforcement::EvidencePost;
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let r = Account::Clean.user_id();

    for records in [Vec::new(), user_page_records()] {
        let b = bed(records.clone()).await;
        let mut evs = Vec::new();
        for i in 0..7_i64 {
            let pid = 9_500_000_000 + i;
            b.answer_reply_parent(pid, 200, parent(&[], &[OTHER], None))
                .await;
            evs.push(EvidencePost {
                post_id: 8_500_000_000 + i,
                in_reply_to_post_id: pid,
                is_trigger: i == 0,
            });
        }
        let invited_parent = 9_500_000_099;
        b.answer_reply_parent(
            invited_parent,
            200,
            serde_json::json!({
                "coreData": {"user": POSTER.to_string()},
                "quotedTweet": {"tweet": "500", "user": r.to_string()},
            }),
        )
        .await;
        evs.push(EvidencePost {
            post_id: 8_500_000_099,
            in_reply_to_post_id: invited_parent,
            is_trigger: false,
        });
        let t = b.run_fresh(&user_with_evidence(evs, 6)).await;
        assert_skipped(
            &t,
            "invited_reply_skipped",
            "invited_reply",
            "quoted",
            "any-invited hard veto",
        );
        assert_eq!(info(&t)["user_invited_matched_post_id"], "8500000099");
        assert_eq!(info(&t)["user_invited_matched_parent_id"], "9500000099");

        let b = bed(records.clone()).await;
        let mut evs = vec![EvidencePost {
            post_id: 8_600_000_000,
            in_reply_to_post_id: 9_600_000_000,
            is_trigger: true,
        }];
        b.answer_reply_parent(9_600_000_000, 200, serde_json::Value::Null)
            .await;
        for i in 1..=6_i64 {
            let pid = 9_600_000_000 + i;
            b.answer_reply_parent(pid, 200, parent(&[], &[OTHER], None))
                .await;
            evs.push(EvidencePost {
                post_id: 8_600_000_000 + i,
                in_reply_to_post_id: pid,
                is_trigger: false,
            });
        }
        let t = b.run_fresh(&user_with_evidence(evs, 6)).await;
        assert_skipped(
            &t,
            "invited_reply_unknown_skipped",
            "invited_reply_unknown",
            "unknown",
            "trigger unknown fails closed",
        );

        let b = bed(records.clone()).await;
        let mut evs = Vec::new();
        for i in 0..6_i64 {
            let pid = 9_700_000_000 + i;
            b.answer_reply_parent(pid, 200, parent(&[], &[OTHER], None))
                .await;
            evs.push(EvidencePost {
                post_id: 8_700_000_000 + i,
                in_reply_to_post_id: pid,
                is_trigger: i == 0,
            });
        }
        for i in 6..8_i64 {
            let pid = 9_700_000_000 + i;
            b.answer_reply_parent(pid, 200, serde_json::Value::Null)
                .await;
            evs.push(EvidencePost {
                post_id: 8_700_000_000 + i,
                in_reply_to_post_id: pid,
                is_trigger: false,
            });
        }
        let t = b.run_fresh(&user_with_evidence(evs, 6)).await;
        assert_acted(&t, "verified quorum 6 of 8 passes");
        assert_eq!(info(&t)["user_invited_reply"], "not_invited");
        assert_eq!(info(&t)["user_invited_verified_parents"], "6");
        assert_eq!(info(&t)["user_invited_unknown"], "2");

        let b = bed(records.clone()).await;
        let mut evs = Vec::new();
        for i in 0..5_i64 {
            let pid = 9_800_000_000 + i;
            b.answer_reply_parent(pid, 200, parent(&[], &[OTHER], None))
                .await;
            evs.push(EvidencePost {
                post_id: 8_800_000_000 + i,
                in_reply_to_post_id: pid,
                is_trigger: i == 0,
            });
        }
        evs.push(EvidencePost {
            post_id: 8_800_000_099,
            in_reply_to_post_id: 9_800_000_000,
            is_trigger: false,
        });
        let t = b.run_fresh(&user_with_evidence(evs, 6)).await;
        assert_skipped(
            &t,
            "invited_reply_unknown_skipped",
            "invited_reply_unknown",
            "unknown",
            "distinct parent quorum fail-closed",
        );
    }
}

#[tokio::test]
async fn require_evidence_posts_heads_fails_closed_on_empty_evidence() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let mut cfg = on_config(false, None);
    cfg["action_control"]["require_evidence_posts_heads"] = serde_json::json!([BB1.0]);
    let b = TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: cfg,
        off_switches: vec![switched_off()],
        control_records: user_page_records(),
    })
    .await;

    let listed = message(
        EntityType::User,
        BB1.0,
        BB1.1,
        &[USER_SUSPEND_LABEL],
        Account::Clean,
    );
    let t = b.run_fresh(&listed).await;
    assert_skipped(
        &t,
        "invited_reply_unknown_skipped",
        "invited_reply_unknown",
        "missing_evidence",
        "required head with empty evidence fails closed",
    );
    assert_eq!(b.reply_parent_reads().await, 0);

    let unlisted = message(
        EntityType::User,
        HEADS[1].0,
        HEADS[1].1,
        &[USER_SUSPEND_LABEL],
        Account::Clean,
    );
    assert_acted(
        &b.run_fresh(&unlisted).await,
        "unlisted head with empty evidence acts",
    );
    assert_eq!(b.reply_parent_reads().await, 0);

    let mut bad_cfg = on_config(false, None);
    bad_cfg["action_control"]["require_evidence_posts_heads"] = serde_json::json!("not_an_array");
    let bad_bed = TestBed::new(BedConfig {
        user_rules: BAKED_USER_RULES,
        post_rules: BAKED_POST_RULES,
        config: bad_cfg,
        off_switches: vec![switched_off()],
        control_records: user_page_records(),
    })
    .await;
    assert!(!bad_bed.ctx.dynamic_config.action_control_config().enabled);
    let t = bad_bed.run_fresh(&listed).await;
    assert_skipped(
        &t,
        "invited_reply_unknown_skipped",
        "invited_reply_unknown",
        "missing_evidence",
        "malformed require_evidence_posts_heads fails closed",
    );
}

#[test]
fn invited_reply_skips_never_hold_full_dedup() {
    assert!(!outcome_holds_full_dedup("invited_reply_skipped"));
    assert!(!outcome_holds_full_dedup("invited_reply_unknown_skipped"));
}

#[tokio::test]
async fn ancestor_walk_post_hide_handles_multi_hop_root_jump_self_reply_and_errors() {
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let r = Account::Clean.user_id();
    const ROOT_ID: i64 = 9_310_000_001;
    const MID_ID: i64 = 9_310_000_002;
    const HOP1_ID: i64 = 9_310_000_003;

    let reply_to_hop1 = || ScoreResult {
        in_reply_to_post_id: HOP1_ID,
        in_reply_to_user_id: POSTER,
        ..message(
            EntityType::Post,
            BB1.0,
            BB1.1,
            &[POST_SUSPEND_AUTHOR_LABEL],
            Account::Clean,
        )
    };

    for records in [Vec::new(), page_records()] {
        let b = bed(records.clone()).await;
        b.answer_reply_parent(
            HOP1_ID,
            200,
            serde_json::json!({
                "id": HOP1_ID.to_string(),
                "coreData": {
                    "user": POSTER.to_string(),
                    "conversation": ROOT_ID.to_string(),
                    "reply": {"inReplyToStatus": ROOT_ID.to_string(), "inReplyToUser": POSTER.to_string()}
                },
                "mentions": [{"fromIndex": 0, "toIndex": 10, "user": r.to_string()}],
                "visibleTextRange": {"fromIndex": 12, "toIndex": 40},
            }),
        )
        .await;
        b.answer_reply_parent(
            ROOT_ID,
            200,
            serde_json::json!({
                "id": ROOT_ID.to_string(),
                "coreData": {"user": POSTER.to_string(), "conversation": ROOT_ID.to_string()},
                "mentions": [{"fromIndex": 4, "toIndex": 14, "user": r.to_string()}],
                "visibleTextRange": {"fromIndex": 0, "toIndex": 40},
            }),
        )
        .await;
        let t = b.run_fresh(&reply_to_hop1()).await;
        assert_skipped(
            &t,
            "invited_reply_skipped",
            "invited_reply",
            "mentioned",
            "hop-2 root typed mention rescues prefix-only self-reply",
        );

        let b = bed(records.clone()).await;
        b.answer_reply_parent(
            HOP1_ID,
            200,
            serde_json::json!({
                "id": HOP1_ID.to_string(),
                "coreData": {
                    "user": OTHER.to_string(),
                    "conversation": ROOT_ID.to_string(),
                    "reply": {"inReplyToStatus": MID_ID.to_string(), "inReplyToUser": POSTER.to_string()}
                },
                "mentions": [],
            }),
        )
        .await;
        b.answer_reply_parent(MID_ID, 200, serde_json::Value::Null)
            .await;
        b.answer_reply_parent(
            ROOT_ID,
            200,
            serde_json::json!({
                "id": ROOT_ID.to_string(),
                "coreData": {"user": r.to_string(), "conversation": ROOT_ID.to_string()},
                "mentions": [],
            }),
        )
        .await;
        let t = b.run_fresh(&reply_to_hop1()).await;
        assert_skipped(
            &t,
            "invited_reply_skipped",
            "invited_reply",
            "thread_owner",
            "deleted mid-chain rescued by root jump thread_owner",
        );

        let b = bed(records.clone()).await;
        b.answer_reply_parent(
            HOP1_ID,
            200,
            serde_json::json!({
                "id": HOP1_ID.to_string(),
                "coreData": {
                    "user": OTHER.to_string(),
                    "conversation": ROOT_ID.to_string(),
                    "reply": {"inReplyToStatus": MID_ID.to_string(), "inReplyToUser": POSTER.to_string()}
                },
                "mentions": [],
            }),
        )
        .await;
        b.answer_reply_parent(MID_ID, 200, serde_json::Value::Null)
            .await;
        b.answer_reply_parent(ROOT_ID, 200, serde_json::Value::Null)
            .await;
        assert_acted(
            &b.run_fresh(&reply_to_hop1()).await,
            "deleted mid-chain + deleted root fails open",
        );

        let b = bed(records.clone()).await;
        b.answer_reply_parent(
            HOP1_ID,
            200,
            serde_json::json!({
                "id": HOP1_ID.to_string(),
                "coreData": {
                    "user": OTHER.to_string(),
                    "reply": {"inReplyToStatus": MID_ID.to_string(), "inReplyToUser": POSTER.to_string()}
                },
                "mentions": [],
            }),
        )
        .await;
        b.answer_reply_parent(MID_ID, 500, serde_json::Value::Null)
            .await;
        let t = b.run_fresh(&reply_to_hop1()).await;
        assert_skipped(
            &t,
            "invited_reply_unknown_skipped",
            "invited_reply_unknown",
            "unknown",
            "transient hop-2 error fails closed",
        );

        let b = bed(records.clone()).await;
        b.answer_reply_parent(
            HOP1_ID,
            200,
            serde_json::json!({
                "id": HOP1_ID.to_string(),
                "coreData": {
                    "user": r.to_string(),
                    "conversation": ROOT_ID.to_string(),
                    "reply": {"inReplyToStatus": ROOT_ID.to_string(), "inReplyToUser": POSTER.to_string()}
                },
                "mentions": [],
            }),
        )
        .await;
        b.answer_reply_parent(
            ROOT_ID,
            200,
            serde_json::json!({
                "id": ROOT_ID.to_string(),
                "coreData": {"user": POSTER.to_string(), "conversation": ROOT_ID.to_string()},
                "mentions": [{"fromIndex": 0, "toIndex": 10, "user": r.to_string()}],
                "visibleTextRange": {"fromIndex": 0, "toIndex": 40},
            }),
        )
        .await;
        assert_acted(
            &b.run_fresh(&reply_to_hop1()).await,
            "hop-1 self-reply does not walk ancestors",
        );
    }
}

#[tokio::test]
async fn user_evidence_multi_hop_ancestor_triggers_hard_veto() {
    use xai_abuse_proto::enforcement::EvidencePost;
    let _serial = overturn_hold::tests::METRICS_LOCK.lock().await;
    let r = Account::Clean.user_id();

    for records in [Vec::new(), user_page_records()] {
        let b = bed(records.clone()).await;
        let mut evs = Vec::new();
        for i in 0..6_i64 {
            let pid = 9_910_000_000 + i;
            b.answer_reply_parent(pid, 200, parent(&[], &[OTHER], None))
                .await;
            evs.push(EvidencePost {
                post_id: 8_910_000_000 + i,
                in_reply_to_post_id: pid,
                is_trigger: i == 0,
            });
        }
        const EV_HOP1: i64 = 9_910_000_101;
        const EV_ROOT: i64 = 9_910_000_100;
        b.answer_reply_parent(
            EV_HOP1,
            200,
            serde_json::json!({
                "id": EV_HOP1.to_string(),
                "coreData": {
                    "user": POSTER.to_string(),
                    "conversation": EV_ROOT.to_string(),
                    "reply": {"inReplyToStatus": EV_ROOT.to_string(), "inReplyToUser": POSTER.to_string()}
                },
                "mentions": [{"fromIndex": 0, "toIndex": 10, "user": r.to_string()}],
                "visibleTextRange": {"fromIndex": 12, "toIndex": 40},
            }),
        )
        .await;
        b.answer_reply_parent(
            EV_ROOT,
            200,
            serde_json::json!({
                "id": EV_ROOT.to_string(),
                "coreData": {"user": POSTER.to_string(), "conversation": EV_ROOT.to_string()},
                "mentions": [{"fromIndex": 4, "toIndex": 14, "user": r.to_string()}],
                "visibleTextRange": {"fromIndex": 0, "toIndex": 40},
            }),
        )
        .await;
        evs.push(EvidencePost {
            post_id: 8_910_000_101,
            in_reply_to_post_id: EV_HOP1,
            is_trigger: false,
        });

        let t = b.run_fresh(&user_with_evidence(evs, 6)).await;
        assert_skipped(
            &t,
            "invited_reply_skipped",
            "invited_reply",
            "mentioned",
            "repeat-offender user evidence hard veto via hop-2 ancestor",
        );
        assert_eq!(info(&t)["user_invited_matched_post_id"], "8910000101");
        assert_eq!(info(&t)["user_invited_matched_parent_id"], "9910000101");
    }
}
