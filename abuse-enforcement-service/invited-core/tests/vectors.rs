#![cfg(feature = "json")]

use serde_json::Value;
use xai_abuse_invited_core::tweet_v3_json::{
    parse_note_tweet_entity_set_json, parse_tweet_v3_json, ExpandableNoteTweet,
};
use xai_abuse_invited_core::{
    evaluate_invited_reply, merge_typed_mentions, InvitedReason, InvitedVerdict, ReplyTarget,
    UnknownReason,
};

const VECTORS_JSON: &str = include_str!("invited_reply_vectors.json");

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
