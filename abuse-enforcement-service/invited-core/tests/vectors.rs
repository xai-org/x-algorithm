#![cfg(feature = "json")]

use serde_json::Value;
use xai_abuse_invited_core::tweet_v3_json::ExpandableNoteTweet;
use xai_abuse_invited_core::tweet_v3_json::{
    parse_note_tweet_entity_set_json, parse_tweet_v3_json,
};
use xai_abuse_invited_core::{
    ChainPost, InvitedMatch, InvitedReason, InvitedVerdict, ParentPostFacts, ReplyTarget,
    UnknownReason,
};

use xai_abuse_invited_core::{
    evaluate_invited_chain, evaluate_invited_reply, merge_typed_mentions,
};

const VECTORS_JSON: &str = include_str!("invited_reply_vectors.json");
const CHAIN_VECTORS_JSON: &str = include_str!("invited_reply_chain_vectors.json");

fn parse_unknown_reason(s: &str) -> UnknownReason {
    match s {
        "missing_parent_id" => UnknownReason::MissingParentId,
        "parent_unavailable" => UnknownReason::ParentUnavailable,
        "note_tweet_entities_unavailable" => UnknownReason::NoteTweetEntitiesUnavailable,
        "lookup_error" => UnknownReason::LookupError,
        other => panic!("unknown ancestor_lookup_error in vector: {other}"),
    }
}

fn parse_expected(s: &str) -> InvitedVerdict {
    match s {
        "not_a_reply" => InvitedVerdict::NotAReply,
        "invited_no" => InvitedVerdict::NotInvited,
        "invited:typed_mention" => InvitedVerdict::Invited(InvitedReason::TypedMention),
        "invited:replied_to" => InvitedVerdict::Invited(InvitedReason::RepliedTo),
        "invited:quoted" => InvitedVerdict::Invited(InvitedReason::Quoted),
        "invited:thread_owner" => InvitedVerdict::Invited(InvitedReason::ThreadOwner),
        "unknown:missing_parent_id" => InvitedVerdict::Unknown(UnknownReason::MissingParentId),
        "unknown:parent_unavailable" => InvitedVerdict::Unknown(UnknownReason::ParentUnavailable),
        "unknown:note_tweet_entities_unavailable" => {
            InvitedVerdict::Unknown(UnknownReason::NoteTweetEntitiesUnavailable)
        }
        "unknown:lookup_error" => InvitedVerdict::Unknown(UnknownReason::LookupError),
        other => panic!("unknown expected verdict in vector: {other}"),
    }
}

#[test]
fn invited_reply_vectors_pass() {
    let cases: Vec<Value> = serde_json::from_str(VECTORS_JSON).expect("valid vectors JSON");
    assert!(cases.len() >= 17, "expected comprehensive vector suite");

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let target_obj = &case["target"];
        let target = match target_obj["kind"].as_str().expect("target.kind") {
            "not_a_reply" => ReplyTarget::NotAReply,
            "reply" => ReplyTarget::Reply {
                parent_post_id: target_obj["parent_post_id"].as_u64(),
            },
            other => panic!("{name}: unknown target.kind {other}"),
        };
        let replier_id = case["replier_id"].as_u64().expect("replier_id");
        let expected = parse_expected(case["expected"].as_str().expect("expected"));

        let got = match case["parent_state"].as_str().expect("parent_state") {
            "absent" | "unavailable" => evaluate_invited_reply(target, Ok(None), replier_id),
            "lookup_error" => {
                evaluate_invited_reply(target, Err(UnknownReason::LookupError), replier_id)
            }
            "tweet_v3" => {
                let mut parsed =
                    parse_tweet_v3_json(&case["tweet_v3"]).expect("valid tweet_v3 fixture");
                let parent_res = match parsed.expandable_note_tweet {
                    ExpandableNoteTweet::None => Ok(Some(&parsed.facts)),
                    ExpandableNoteTweet::MissingId => {
                        Err(UnknownReason::NoteTweetEntitiesUnavailable)
                    }
                    ExpandableNoteTweet::Fetch(_) => {
                        if case["note_tweet_entity_set_error"]
                            .as_bool()
                            .unwrap_or(false)
                        {
                            Err(UnknownReason::NoteTweetEntitiesUnavailable)
                        } else {
                            match parse_note_tweet_entity_set_json(&case["note_tweet_entity_set"]) {
                                Some(extra) => {
                                    merge_typed_mentions(&mut parsed.facts, extra);
                                    Ok(Some(&parsed.facts))
                                }
                                None => Err(UnknownReason::NoteTweetEntitiesUnavailable),
                            }
                        }
                    }
                };
                evaluate_invited_reply(target, parent_res, replier_id)
            }
            other => panic!("{name}: unknown parent_state {other}"),
        };

        assert_eq!(got, expected, "vector `{name}` failed");
    }
}

fn parse_tweet_with_note_mentions(
    tweet_v3: &Value,
    note_entity_set: Option<&Value>,
    note_entity_set_error: bool,
) -> Result<ParentPostFacts, UnknownReason> {
    let mut parsed = parse_tweet_v3_json(tweet_v3).expect("valid tweet_v3 fixture");
    match parsed.expandable_note_tweet {
        ExpandableNoteTweet::None => Ok(parsed.facts),
        ExpandableNoteTweet::MissingId => Err(UnknownReason::NoteTweetEntitiesUnavailable),
        ExpandableNoteTweet::Fetch(_) => {
            if note_entity_set_error {
                return Err(UnknownReason::NoteTweetEntitiesUnavailable);
            }
            let body = note_entity_set.unwrap_or(&Value::Null);
            match parse_note_tweet_entity_set_json(body) {
                Some(extra) => {
                    merge_typed_mentions(&mut parsed.facts, extra);
                    Ok(parsed.facts)
                }
                None => Err(UnknownReason::NoteTweetEntitiesUnavailable),
            }
        }
    }
}

#[test]
fn invited_reply_chain_vectors_pass() {
    let cases: Vec<Value> =
        serde_json::from_str(CHAIN_VECTORS_JSON).expect("valid chain vectors JSON");
    assert!(
        cases.len() >= 18,
        "expected comprehensive chain vector suite (>= 18 cases, got {})",
        cases.len()
    );

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let target_obj = &case["target"];
        let (target, immediate_parent_id) = match target_obj["kind"].as_str().expect("target.kind")
        {
            "not_a_reply" => (ReplyTarget::NotAReply, None),
            "reply" => {
                let pid = target_obj["parent_post_id"].as_u64();
                (
                    ReplyTarget::Reply {
                        parent_post_id: pid,
                    },
                    pid,
                )
            }
            other => panic!("{name}: unknown target.kind {other}"),
        };
        let replier_id = case["replier_id"].as_u64().expect("replier_id");

        let hop1_owned: Result<Option<ParentPostFacts>, UnknownReason> =
            match case["parent_state"].as_str().expect("parent_state") {
                "absent" | "unavailable" => Ok(None),
                "lookup_error" => Err(UnknownReason::LookupError),
                "tweet_v3" => parse_tweet_with_note_mentions(
                    &case["tweet_v3"],
                    case.get("note_tweet_entity_set"),
                    case["note_tweet_entity_set_error"]
                        .as_bool()
                        .unwrap_or(false),
                )
                .map(Some),
                other => panic!("{name}: unknown parent_state {other}"),
            };
        let hop1_ref = match &hop1_owned {
            Ok(Some(facts)) => Ok(Some(facts)),
            Ok(None) => Ok(None),
            Err(r) => Err(*r),
        };

        let mut anc_owned: Vec<(u64, ParentPostFacts, bool)> = Vec::new();
        for anc in case["ancestors"].as_array().expect("ancestors array") {
            let post_id = anc["post_id"].as_u64().expect("ancestor post_id");
            let is_root = anc["is_root"].as_bool().expect("ancestor is_root");
            let facts = parse_tweet_with_note_mentions(
                &anc["tweet_v3"],
                anc.get("note_tweet_entity_set"),
                anc["note_tweet_entity_set_error"]
                    .as_bool()
                    .unwrap_or(false),
            )
            .expect("valid ancestor facts");
            anc_owned.push((post_id, facts, is_root));
        }
        let anc_refs: Vec<ChainPost<'_>> = anc_owned
            .iter()
            .map(|(post_id, facts, is_root)| ChainPost {
                post_id: *post_id,
                facts,
                is_root: *is_root,
            })
            .collect();

        let ancestor_lookup_error = case["ancestor_lookup_error"]
            .as_str()
            .map(parse_unknown_reason);

        let expected = InvitedMatch {
            verdict: parse_expected(case["expected"].as_str().expect("expected")),
            hop: case["expected_hop"].as_u64().expect("expected_hop") as u8,
            inviting_post_id: case["expected_inviting_post_id"].as_u64(),
            inviting_author_id: case["expected_inviting_author_id"].as_u64(),
        };

        let got = evaluate_invited_chain(
            target,
            hop1_ref,
            immediate_parent_id,
            &anc_refs,
            ancestor_lookup_error,
            replier_id,
        );
        assert_eq!(got, expected, "chain vector `{name}` failed");
    }
}
