use serde_json::Value;

use crate::filter_visible_mentions;
use crate::{ParentPostFacts, RawMention};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpandableNoteTweet {
    None,
    Fetch(u64),
    MissingId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTweetV3 {
    pub facts: ParentPostFacts,
    pub in_reply_to_post_id: Option<u64>,
    pub conversation_id: Option<u64>,
    pub expandable_note_tweet: ExpandableNoteTweet,
}

pub fn parse_tweet_v3_json(v: &Value) -> Option<ParsedTweetV3> {
    let core = v.get("coreData")?.as_object()?;
    let visible_from =
        parse_i64(v.get("visibleTextRange").and_then(|r| r.get("fromIndex"))).unwrap_or(0);

    let raw_mentions: Vec<RawMention> = v
        .get("mentions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let user_id = parse_mention_user_id(m)?;
            let from_index = Some(parse_i64(m.get("fromIndex")).unwrap_or(0));
            let is_unmentioned = parse_is_unmentioned(m);
            Some(RawMention {
                user_id,
                from_index,
                is_unmentioned,
            })
        })
        .collect();
    let typed_mentions = filter_visible_mentions(&raw_mentions, visible_from);

    let author_id = parse_u64_pos(core.get("user"));
    let reply = core.get("reply");
    let in_reply_to_user_id = parse_u64_pos(reply.and_then(|r| r.get("inReplyToUser")));
    let in_reply_to_post_id = parse_u64_pos(reply.and_then(|r| r.get("inReplyToStatus")));
    let conversation_id = parse_u64_pos(
        core.get("conversation")
            .or_else(|| core.get("conversationId"))
            .or_else(|| core.get("conversation_id")),
    );

    let quoted_user_id = v.get("quotedTweet").and_then(|qt| {
        parse_u64_pos(
            qt.get("user")
                .or_else(|| qt.get("userId"))
                .or_else(|| qt.get("user_id")),
        )
    });

    let root_author_id = v
        .get("conversationControl")
        .and_then(Value::as_object)
        .and_then(parse_conversation_control_root_author);

    let expandable_note_tweet = parse_expandable_note_tweet(v.get("noteTweet"));

    Some(ParsedTweetV3 {
        facts: ParentPostFacts {
            author_id,
            in_reply_to_user_id,
            quoted_user_id,
            root_author_id,
            typed_mentions,
        },
        in_reply_to_post_id,
        conversation_id,
        expandable_note_tweet,
    })
}

pub fn parse_note_tweet_entity_set_json(v: &Value) -> Option<Vec<u64>> {
    let obj = v.as_object()?;
    let list = match obj.get("user_mentions").or_else(|| obj.get("userMentions")) {
        None | Some(Value::Null) => return Some(Vec::new()),
        Some(Value::Array(arr)) => arr,
        Some(_) => return None,
    };
    let raw: Vec<RawMention> = list
        .iter()
        .filter_map(|m| {
            let user_id = parse_mention_user_id(m)?;
            let is_unmentioned = parse_is_unmentioned(m);
            Some(RawMention {
                user_id,
                from_index: None,
                is_unmentioned,
            })
        })
        .collect();
    Some(filter_visible_mentions(&raw, 0))
}

fn parse_expandable_note_tweet(v: Option<&Value>) -> ExpandableNoteTweet {
    let Some(nt) = v.and_then(Value::as_object) else {
        return ExpandableNoteTweet::None;
    };
    let is_expandable = nt
        .get("is_expandable")
        .or_else(|| nt.get("isExpandable"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !is_expandable {
        return ExpandableNoteTweet::None;
    }
    let note_id = parse_u64_pos(
        nt.get("note_tweet")
            .or_else(|| nt.get("noteTweetId"))
            .or_else(|| nt.get("note_tweet_id"))
            .or_else(|| nt.get("id")),
    );
    match note_id {
        Some(id) => ExpandableNoteTweet::Fetch(id),
        None => ExpandableNoteTweet::MissingId,
    }
}

fn parse_conversation_control_root_author(cc: &serde_json::Map<String, Value>) -> Option<u64> {
    if let Some(id) = parse_u64_pos(
        cc.get("conversationTweetAuthorId")
            .or_else(|| cc.get("conversation_tweet_author_id")),
    ) {
        return Some(id);
    }
    for variant in cc.values() {
        if let Some(obj) = variant.as_object() {
            if let Some(id) = parse_u64_pos(
                obj.get("conversationTweetAuthorId")
                    .or_else(|| obj.get("conversation_tweet_author_id")),
            ) {
                return Some(id);
            }
        }
    }
    None
}

fn parse_mention_user_id(m: &Value) -> Option<u64> {
    parse_u64_pos(
        m.get("user")
            .or_else(|| m.get("userId"))
            .or_else(|| m.get("user_id"))
            .or_else(|| m.get("id_str"))
            .or_else(|| m.get("id")),
    )
}

fn parse_is_unmentioned(m: &Value) -> bool {
    m.get("isUnmentioned")
        .or_else(|| m.get("is_unmentioned"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn parse_i64(v: Option<&Value>) -> Option<i64> {
    match v? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn parse_u64_pos(v: Option<&Value>) -> Option<u64> {
    match v? {
        Value::Number(n) => n.as_i64().filter(|&x| x > 0).map(|x| x as u64),
        Value::String(s) => s
            .trim()
            .parse::<i64>()
            .ok()
            .filter(|&x| x > 0)
            .map(|x| x as u64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_snake_case_and_camel_case_note_tweet_pointer() {
        let snake = json!({
            "coreData": { "user": "1002" },
            "noteTweet": { "note_tweet": "8001", "is_expandable": true }
        });
        let p = parse_tweet_v3_json(&snake).unwrap();
        assert_eq!(p.expandable_note_tweet, ExpandableNoteTweet::Fetch(8001));

        let camel = json!({
            "coreData": { "user": 1002 },
            "noteTweet": { "id": 8002, "isExpandable": true }
        });
        let p = parse_tweet_v3_json(&camel).unwrap();
        assert_eq!(p.expandable_note_tweet, ExpandableNoteTweet::Fetch(8002));

        let non_expandable = json!({
            "coreData": { "user": "1002" },
            "noteTweet": { "note_tweet": "8003", "is_expandable": false }
        });
        let p = parse_tweet_v3_json(&non_expandable).unwrap();
        assert_eq!(p.expandable_note_tweet, ExpandableNoteTweet::None);

        let missing_id = json!({
            "coreData": { "user": "1002" },
            "noteTweet": { "is_expandable": true }
        });
        let p = parse_tweet_v3_json(&missing_id).unwrap();
        assert_eq!(p.expandable_note_tweet, ExpandableNoteTweet::MissingId);
    }

    #[test]
    fn parses_quoted_and_conversation_control_variants() {
        for variant in ["community", "byInvitation", "followers", "premium"] {
            let v = json!({
                "coreData": { "user": "1002" },
                "quotedTweet": { "tweet": "7001", "user": "1001" },
                "conversationControl": {
                    variant: { "invitedUserIds": [], "conversationTweetAuthorId": "1009" }
                }
            });
            let p = parse_tweet_v3_json(&v).unwrap();
            assert_eq!(p.facts.quoted_user_id, Some(1001));
            assert_eq!(p.facts.root_author_id, Some(1009), "variant={variant}");
        }
    }

    #[test]
    fn parses_conversation_id_from_canonical_and_fallback_keys() {
        let canonical = json!({
            "coreData": { "user": "1002", "conversation": "9001" }
        });
        assert_eq!(
            parse_tweet_v3_json(&canonical).unwrap().conversation_id,
            Some(9001)
        );

        let camel = json!({
            "coreData": { "user": "1002", "conversationId": 9002 }
        });
        assert_eq!(
            parse_tweet_v3_json(&camel).unwrap().conversation_id,
            Some(9002)
        );

        let snake = json!({
            "coreData": { "user": "1002", "conversation_id": "9003" }
        });
        assert_eq!(
            parse_tweet_v3_json(&snake).unwrap().conversation_id,
            Some(9003)
        );

        let invalid = json!({
            "coreData": { "user": "1002", "conversation": "0" }
        });
        assert_eq!(parse_tweet_v3_json(&invalid).unwrap().conversation_id, None);

        let missing = json!({
            "coreData": { "user": "1002" }
        });
        assert_eq!(parse_tweet_v3_json(&missing).unwrap().conversation_id, None);
    }

    #[test]
    fn note_tweet_entity_set_filters_unmentioned_and_rejects_null_body() {
        assert_eq!(parse_note_tweet_entity_set_json(&Value::Null), None);
        assert_eq!(
            parse_note_tweet_entity_set_json(&json!({ "user_mentions": "bad" })),
            None
        );
        assert_eq!(
            parse_note_tweet_entity_set_json(&json!({ "hashtags": [] })),
            Some(vec![])
        );
        let body = json!({
            "user_mentions": [
                { "id_str": "1001", "user": "1001" },
                { "id_str": "1002", "user": "1002", "isUnmentioned": true },
                { "userId": 1003 },
                { "id_str": "1001" }
            ]
        });
        assert_eq!(
            parse_note_tweet_entity_set_json(&body),
            Some(vec![1001, 1003])
        );
    }
}
