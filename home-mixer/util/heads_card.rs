use std::time::Duration;

use futures::future::join_all;
use tokio::time::Instant;
use xai_candidate_pipeline::component_library::clients::JetfuelClient;
use xai_home_mixer_proto as pb;
use xai_stats_receiver::global_stats_receiver;

use crate::models::query::{RequestType, ScoredPostsQuery};
use crate::params::{
    EnableExactPostHeads, EnablePostHeadsCard, EnablePostHeadsSupplementaryFrame, EnableRanking,
    EnableUnderTheHood, EnableUnderTheHoodFrame, EnableUnderTheHoodSetting,
};
use crate::sources::jetfuel_direct_frame_source;

pub const HEADS_CARD_ROUTE: &str = "/cards/under_the_hood/heads";
const POSTS_METRIC: &str = "PostHeadsCard.posts";
const LATENCY_METRIC: &str = "PostHeadsCard.latency_seconds";
const BUDGET: Duration = Duration::from_millis(300);

pub fn eligible(query: &ScoredPostsQuery) -> bool {
    query.request_type == RequestType::ForYou
        && !query.is_under_the_hood_request
        && query.user_id != 0
        && query.params.get(EnableUnderTheHood)
        && query.params.get(EnableUnderTheHoodFrame)
        && query.params.get(EnablePostHeadsCard)
        && query.params.get(EnableRanking)
}

pub fn shows(query: &ScoredPostsQuery) -> bool {
    eligible(query)
        && (!query.params.get(EnableUnderTheHoodSetting) || query.under_the_hood_setting_enabled)
}

pub fn shows_exact(query: &ScoredPostsQuery) -> bool {
    shows(query) && query.params.get(EnableExactPostHeads)
}

pub async fn add_cards(
    jetfuel_client: &dyn JetfuelClient,
    query: &ScoredPostsQuery,
    items: &mut Vec<pb::FeedItem>,
) {
    let exact = query.params.get(EnableExactPostHeads);
    let supplementary = query.params.get(EnablePostHeadsSupplementaryFrame);
    let placement = if supplementary { "post" } else { "row" };
    let (mut bodies, mut no_heads) = (Vec::new(), 0);
    for (i, item) in items.iter().enumerate() {
        if let Some(pb::feed_item::Item::Post(post)) = &item.item {
            match body(post, exact, placement) {
                Some(body) => bodies.push((i, body)),
                None => no_heads += 1,
            }
        }
    }
    record("no_heads", no_heads);
    if bodies.is_empty() {
        return;
    }

    let view = jetfuel_direct_frame_source::view(query);
    let start = Instant::now();
    let results = join_all(bodies.iter().map(|(_, body)| {
        tokio::time::timeout_at(
            start + BUDGET,
            jetfuel_client.post_frame(HEADS_CARD_ROUTE, body, &view),
        )
    }))
    .await;
    let mut cards = Vec::with_capacity(bodies.len());
    let (mut empty, mut errors, mut timeouts, mut first_error) = (0, 0, 0, None);
    for ((i, _), result) in bodies.into_iter().zip(results) {
        match result {
            Ok(Ok(Some(payload))) => cards.push((i, payload)),
            Ok(Ok(None)) => empty += 1,
            Ok(Err(e)) => {
                errors += 1;
                first_error.get_or_insert(e);
            }
            Err(_) => timeouts += 1,
        }
    }
    record("rendered", cards.len());
    record("empty", empty);
    record("error", errors);
    record("timeout", timeouts);
    if let Some(receiver) = global_stats_receiver() {
        receiver.observe_expo(LATENCY_METRIC, &[], start.elapsed().as_secs_f64());
    }
    if let Some(e) = first_error {
        tracing::warn!(
            request_id = query.request_id,
            error_count = errors,
            error = %e,
            "under-the-hood heads card fetch failed"
        );
    }

    if supplementary {
        for (i, payload) in cards {
            if let Some(pb::feed_item::Item::Post(post)) = &mut items[i].item {
                post.supplementary_frame = Some(card_frame(payload, 0));
            }
        }
        return;
    }

    let mut rows = Vec::with_capacity(items.len() + cards.len());
    let mut cards = cards.into_iter().peekable();
    let mut occurrence = 0;
    for (i, item) in std::mem::take(items).into_iter().enumerate() {
        let position = item.position;
        rows.push(item);
        if let Some((_, payload)) = cards.next_if(|&(j, _)| j == i) {
            rows.push(pb::FeedItem {
                position,
                item: Some(pb::feed_item::Item::Frame(card_frame(payload, occurrence))),
            });
            occurrence += 1;
        }
    }
    *items = rows;
}

fn card_frame(payload: String, occurrence: u32) -> pb::Frame {
    pb::Frame {
        payload,
        height: 0,
        is_dismissible: false,
        placement_id: 0,
        route: HEADS_CARD_ROUTE.to_string(),
        occurrence,
        fetch_route: HEADS_CARD_ROUTE.to_string(),
    }
}

fn body(post: &pb::ScoredPost, exact: bool, placement: &str) -> Option<String> {
    let scores = post
        .under_the_hood
        .as_ref()
        .filter(|s| !s.top_heads.is_empty())?;
    let tweet_id = match post.retweeted_tweet_id {
        0 => post.tweet_id,
        retweeted => retweeted,
    };
    let heads: Vec<_> = scores
        .top_heads
        .iter()
        .map(|h| {
            let mut head = serde_json::json!({ "head": h.head });
            if exact && h.contribution.is_finite() {
                head["contribution"] = h.contribution.into();
            }
            if h.contribution < 0.0 {
                head["negative"] = true.into();
            }
            head
        })
        .collect();
    let mut body = serde_json::json!({
        "tweet_id": tweet_id.to_string(),
        "heads": heads,
        "placement": placement,
    });
    if post.served_type() != pb::ServedType::Undefined {
        body["source"] = post.served_type().as_str_name().into();
    }
    if exact {
        if post.score.is_finite() {
            body["score"] = f64::from(post.score).into();
        }
        if let Some(weighted) = scores.weighted_score.filter(|w| w.is_finite()) {
            body["weighted_score"] = weighted.into();
        }
        body["value_model"] = scores.value_model.clone().into();
    }
    Some(body.to_string())
}

fn record(result: &'static str, count: usize) {
    if count > 0
        && let Some(receiver) = global_stats_receiver()
    {
        receiver.incr(POSTS_METRIC, &[("result", result)], count as u64);
    }
}
