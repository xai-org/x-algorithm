use crate::models::query::ScoredPostsQuery;
use crate::params::EnableOrganicSameAuthorAdFilter;
use std::collections::HashSet;
use xai_candidate_pipeline::filter::{Filter, FilterResult};
use xai_home_mixer_proto::{feed_item, FeedItem};

pub struct OrganicSameAuthorAdFilter;

impl Filter<ScoredPostsQuery, FeedItem> for OrganicSameAuthorAdFilter {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(EnableOrganicSameAuthorAdFilter)
    }

    fn filter(
        &self,
        _query: &ScoredPostsQuery,
        candidates: Vec<FeedItem>,
    ) -> FilterResult<FeedItem> {
        let organic_authors: HashSet<u64> = candidates
            .iter()
            .filter_map(|item| match &item.item {
                Some(feed_item::Item::Post(post)) => Some(post),
                _ => None,
            })
            .flat_map(|post| {
                [post.author_id, post.retweeted_user_id]
                    .into_iter()
                    .chain(post.ancestor_users.iter().copied())
            })
            .filter(|&author| author > 0)
            .collect();
        FilterResult::partition(candidates, |item| match &item.item {
            Some(feed_item::Item::Ad(ad)) => u64::try_from(ad.author_id)
                .ok()
                .is_none_or(|author| !organic_authors.contains(&author)),
            _ => true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_home_mixer_proto::ScoredPost;
    use xai_recsys_proto::AdIndexInfo;

    fn post(
        tweet_id: u64,
        author_id: u64,
        retweeted_user_id: u64,
        ancestor_users: Vec<u64>,
    ) -> FeedItem {
        FeedItem {
            position: 0,
            item: Some(feed_item::Item::Post(ScoredPost {
                tweet_id,
                author_id,
                retweeted_user_id,
                ancestor_users,
                ..Default::default()
            })),
        }
    }

    fn ad(post_id: i64, author_id: i64) -> FeedItem {
        FeedItem {
            position: 0,
            item: Some(feed_item::Item::Ad(AdIndexInfo {
                post_id,
                author_id,
                ..Default::default()
            })),
        }
    }

    fn ids(items: &[FeedItem]) -> Vec<i64> {
        items
            .iter()
            .filter_map(|item| match &item.item {
                Some(feed_item::Item::Post(post)) => Some(post.tweet_id as i64),
                Some(feed_item::Item::Ad(ad)) => Some(ad.post_id),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn removes_ads_whose_author_has_an_organic_post_repost_or_ancestor() {
        let candidates = vec![
            post(1, 7, 0, vec![]),
            post(2, 8, 9, vec![]),
            post(3, 4, 0, vec![6]),
            ad(100, 7),
            ad(101, 9),
            ad(102, 6),
            ad(103, 5),
        ];
        let result = OrganicSameAuthorAdFilter.filter(&ScoredPostsQuery::default(), candidates);
        assert_eq!(ids(&result.kept), vec![1, 2, 3, 103]);
        assert_eq!(ids(&result.removed), vec![100, 101, 102]);
    }

    #[test]
    fn ad_without_author_is_kept() {
        let candidates = vec![post(1, 7, 0, vec![]), ad(100, 0)];
        let result = OrganicSameAuthorAdFilter.filter(&ScoredPostsQuery::default(), candidates);
        assert_eq!(ids(&result.kept), vec![1, 100]);
        assert!(result.removed.is_empty());
    }
}
