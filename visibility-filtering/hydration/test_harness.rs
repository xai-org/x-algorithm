use crate::clients::socialgraph_client::{EdgeDirection, EdgeFrom, Graph};
use crate::hydration::sources::{InMemorySources, Source};
use crate::hydration::{Cause, Lookup, Unresolved};
use crate::models::{ClientCapability, ClientSwitch, CommunityModeration, TweetFeatures, TweetId};
use crate::rules::SafetyLevel;
use crate::scenario::Scenario;
use std::collections::HashSet;
use std::num::NonZeroU64;

pub(in crate::hydration) const VIEWER: u64 = 50;

pub(in crate::hydration) const HIDDEN: CommunityModeration = CommunityModeration {
    is_hidden: true,
    is_author_removed: false,
};

pub(in crate::hydration) fn executor(
    sources: InMemorySources,
    level: SafetyLevel,
    viewer_id: Option<u64>,
) -> Scenario<InMemorySources> {
    let client = ClientCapability::DEFAULT.with(ClientSwitch::CommunityViewerRemovedLimits);
    Scenario::new(sources, level)
        .viewer(viewer_id)
        .country("US")
        .client(client)
}

pub(in crate::hydration) fn tweet_failed() -> Unresolved {
    Unresolved {
        lookup: Lookup::Tweet,
        cause: Cause::Failed,
    }
}

pub(in crate::hydration) fn ids(ids: &[u64]) -> HashSet<TweetId> {
    ids.iter().copied().map(TweetId).collect()
}

pub(in crate::hydration) fn exclusive_tweet() -> TweetFeatures {
    TweetFeatures {
        exclusive_conversation_author_id: Some(30),
        ..Default::default()
    }
}

pub(in crate::hydration) fn article_tweet(article_id: u64) -> TweetFeatures {
    TweetFeatures {
        article_id: NonZeroU64::new(article_id),
        ..Default::default()
    }
}

pub(in crate::hydration) fn flock_label(graphs: impl Iterator<Item = Graph>) -> String {
    let mut graphs: Vec<&str> = graphs.map(<&str>::from).collect();
    graphs.dedup();
    format!("Flock {}", graphs.join(","))
}

pub(in crate::hydration) fn call_labels(sources: &InMemorySources) -> Vec<String> {
    let mut labels: Vec<String> = sources
        .fetcher_calls()
        .into_iter()
        .filter(|fetcher| fetcher.source != Source::Flock)
        .map(|fetcher| format!("{fetcher:?}"))
        .chain(sources.selects().into_iter().map(|queries| {
            if queries.len() == 1
                && queries[0].graph == Graph::Blocks
                && queries[0].direction == EdgeDirection::Reverse
                && queries[0].destination_ids == [41]
            {
                return "Flock blocks(root)".to_owned();
            }
            if queries.len() == 1
                && queries[0].graph == Graph::Follows
                && matches!(queries[0].from, EdgeFrom::User(_))
            {
                return "Flock pair:follows".to_owned();
            }
            flock_label(queries.iter().map(|q| q.graph))
        }))
        .collect();
    labels.sort();
    labels
}
