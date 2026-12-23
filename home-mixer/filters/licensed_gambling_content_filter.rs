use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use crate::params::{LicensedGamblingForYouFilterEnabled, LicensedGamblingUserIds};
use rustc_hash::FxHashSet;
use xai_candidate_pipeline::filter::{Filter, FilterResult};

pub(crate) fn licensed_gambling_blocked_user_ids(
    query: &ScoredPostsQuery,
) -> Option<FxHashSet<u64>> {
    if !query.params.get(LicensedGamblingForYouFilterEnabled)
        || !query.is_licensed_gambling_disallowed()
    {
        return None;
    }
    let blocked: FxHashSet<u64> = query
        .params
        .get(LicensedGamblingUserIds)
        .into_iter()
        .collect();
    if blocked.is_empty() {
        None
    } else {
        Some(blocked)
    }
}

pub struct LicensedGamblingContentFilter;

impl Filter<ScoredPostsQuery, PostCandidate> for LicensedGamblingContentFilter {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(LicensedGamblingForYouFilterEnabled)
            && query.is_licensed_gambling_disallowed()
    }

    fn filter(
        &self,
        query: &ScoredPostsQuery,
        candidates: Vec<PostCandidate>,
    ) -> FilterResult<PostCandidate> {
        let Some(blocked) = licensed_gambling_blocked_user_ids(query) else {
            return FilterResult {
                kept: candidates,
                removed: vec![],
            };
        };

        let followed: FxHashSet<u64> = query
            .user_features
            .followed_user_ids
            .iter()
            .filter_map(|&id| u64::try_from(id).ok())
            .collect();

        FilterResult::partition(candidates, |c| {
            let related_authors = [Some(c.author_id), c.retweeted_user_id, c.quoted_user_id]
                .into_iter()
                .flatten()
                .chain(c.ancestor_users.iter().copied());
            !related_authors
                .into_iter()
                .any(|uid| blocked.contains(&uid) && !followed.contains(&uid))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::user_features::UserFeatures;
    use xai_core_entities::entities::RestrictedContentCategory;

    fn query_with(
        filter_enabled: bool,
        gambling_ids: &[u64],
        disallowed: bool,
        followed_user_ids: Vec<i64>,
    ) -> ScoredPostsQuery {
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "licensed_gambling_for_you_filter_enabled".to_string(),
            if filter_enabled { "true" } else { "false" },
        );
        let ids_json = format!(
            "[{}]",
            gambling_ids
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
        results.override_fs("licensed_gambling_user_ids".to_string(), &ids_json);

        ScoredPostsQuery {
            params: results.into(),
            user_features: UserFeatures {
                followed_user_ids,
                ..Default::default()
            },
            disallowed_restricted_content_categories: if disallowed {
                vec![RestrictedContentCategory::LicensedGambling]
            } else {
                vec![]
            },
            ..Default::default()
        }
    }

    fn candidate(
        tweet_id: u64,
        author_id: u64,
        retweeted_user_id: Option<u64>,
        quoted_user_id: Option<u64>,
    ) -> PostCandidate {
        PostCandidate {
            tweet_id,
            author_id,
            retweeted_user_id,
            quoted_user_id,
            ..Default::default()
        }
    }

    #[test]
    fn drops_unfollowed_gambling_posts_reposts_and_quotes_but_keeps_followed() {
        let query = query_with(true, &[500, 600], true, vec![100, 600]);
        let filter = LicensedGamblingContentFilter;
        assert!(filter.enable(&query));

        let candidates = vec![
            candidate(1, 500, None, None),
            candidate(2, 600, None, None),
            candidate(3, 100, Some(500), None),
            candidate(4, 100, None, Some(500)),
            candidate(5, 100, Some(600), None),
            candidate(6, 100, None, Some(600)),
            candidate(7, 999, None, None),
        ];

        let res = filter.filter(&query, candidates);
        let kept: Vec<u64> = res.kept.iter().map(|c| c.tweet_id).collect();
        let removed: Vec<u64> = res.removed.iter().map(|c| c.tweet_id).collect();
        assert_eq!(kept, vec![2, 5, 6, 7]);
        assert_eq!(removed, vec![1, 3, 4]);
    }

    #[test]
    fn keeps_all_when_viewer_not_opted_out_or_switch_disabled() {
        let filter = LicensedGamblingContentFilter;

        let not_opted_out = query_with(true, &[500], false, vec![]);
        assert!(!filter.enable(&not_opted_out));
        let res1 = filter.filter(&not_opted_out, vec![candidate(1, 500, None, None)]);
        assert_eq!(res1.kept.len(), 1);
        assert!(res1.removed.is_empty());

        let switch_off = query_with(false, &[500], true, vec![]);
        assert!(!filter.enable(&switch_off));
        let res2 = filter.filter(&switch_off, vec![candidate(1, 500, None, None)]);
        assert_eq!(res2.kept.len(), 1);
        assert!(res2.removed.is_empty());
    }

    #[test]
    fn drops_reply_with_unfollowed_gambling_ancestor_and_keeps_followed_ancestor() {
        let query = query_with(true, &[500, 600], true, vec![100, 600]);
        let filter = LicensedGamblingContentFilter;

        let mut reply_to_unfollowed = candidate(10, 100, None, None);
        reply_to_unfollowed.ancestor_users = vec![500];

        let mut reply_to_followed = candidate(11, 100, None, None);
        reply_to_followed.ancestor_users = vec![600];

        let res = filter.filter(&query, vec![reply_to_unfollowed, reply_to_followed]);
        let kept: Vec<u64> = res.kept.iter().map(|c| c.tweet_id).collect();
        let removed: Vec<u64> = res.removed.iter().map(|c| c.tweet_id).collect();
        assert_eq!(kept, vec![11]);
        assert_eq!(removed, vec![10]);
    }

    #[test]
    fn keeps_all_when_user_id_list_empty() {
        let query = query_with(true, &[], true, vec![]);
        let filter = LicensedGamblingContentFilter;
        assert!(filter.enable(&query));
        let res = filter.filter(&query, vec![candidate(1, 500, None, None)]);
        assert_eq!(res.kept.len(), 1);
        assert!(res.removed.is_empty());
    }
}
