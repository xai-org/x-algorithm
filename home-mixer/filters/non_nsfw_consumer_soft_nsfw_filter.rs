use crate::models::candidate::PostCandidate;
use crate::models::query::{RequestType, ScoredPostsQuery};
use crate::params::EnableNonNsfwConsumerSoftNsfwFilter;
use xai_candidate_pipeline::filter::{Filter, FilterResult};
use xai_x_thrift::content_understanding::NsfwConsumptionLevel;

pub struct NonNsfwConsumerSoftNsfwFilter;

pub(crate) fn non_nsfw_consumer_soft_nsfw_filter_requested(query: &ScoredPostsQuery) -> bool {
    query.params.get(EnableNonNsfwConsumerSoftNsfwFilter)
        && query.request_type == RequestType::ForYou
        && !query.is_topic_request()
}

pub(crate) fn non_nsfw_consumer_soft_nsfw_filter_enabled(query: &ScoredPostsQuery) -> bool {
    non_nsfw_consumer_soft_nsfw_filter_requested(query)
        && !matches!(
            query.viewer_nsfw_consumption,
            Some(NsfwConsumptionLevel::SOME_CONSUMER | NsfwConsumptionLevel::HEAVY_CONSUMER)
        )
}

impl Filter<ScoredPostsQuery, PostCandidate> for NonNsfwConsumerSoftNsfwFilter {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        non_nsfw_consumer_soft_nsfw_filter_enabled(query)
    }

    fn filter(
        &self,
        _query: &ScoredPostsQuery,
        candidates: Vec<PostCandidate>,
    ) -> FilterResult<PostCandidate> {
        FilterResult::partition(candidates, |c| {
            !(c.in_network == Some(false) && c.soft_nsfw == Some(true))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(enabled: bool, level: Option<NsfwConsumptionLevel>) -> ScoredPostsQuery {
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "rust_home_mixer_enable_non_nsfw_consumer_soft_nsfw_filter".to_string(),
            if enabled { "true" } else { "false" },
        );
        ScoredPostsQuery {
            request_type: RequestType::ForYou,
            params: results.into(),
            viewer_nsfw_consumption: level,
            ..Default::default()
        }
    }

    #[test]
    fn runs_for_viewers_not_labelled_some_or_heavy_consumers() {
        for level in [None, Some(NsfwConsumptionLevel::NON_CONSUMER)] {
            assert!(NonNsfwConsumerSoftNsfwFilter.enable(&query(true, level)));
            assert!(!NonNsfwConsumerSoftNsfwFilter.enable(&query(false, level)));
        }
        for level in [
            NsfwConsumptionLevel::SOME_CONSUMER,
            NsfwConsumptionLevel::HEAVY_CONSUMER,
        ] {
            assert!(!NonNsfwConsumerSoftNsfwFilter.enable(&query(true, Some(level))));
        }
    }

    #[test]
    fn removes_only_out_of_network_soft_nsfw_posts() {
        let post = |tweet_id, in_network, soft_nsfw| PostCandidate {
            tweet_id,
            in_network: Some(in_network),
            soft_nsfw,
            ..Default::default()
        };
        let result = NonNsfwConsumerSoftNsfwFilter.filter(
            &query(true, None),
            vec![
                post(1, false, Some(true)),
                post(2, true, Some(true)),
                post(3, false, Some(false)),
                post(4, false, None),
            ],
        );
        let ids = |posts: &[PostCandidate]| posts.iter().map(|c| c.tweet_id).collect::<Vec<_>>();
        assert_eq!(ids(&result.removed), [1]);
        assert_eq!(ids(&result.kept), [2, 3, 4]);
    }
}
