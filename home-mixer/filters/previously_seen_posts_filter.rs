use crate::models::candidate::PostCandidate;
use crate::models::query::{ImpressionBloomFilterEntry, ScoredPostsQuery};
use crate::params::CrossAccountSeenInNetworkExemption;
use crate::util::candidates_util::related_post_ids_iter;
use std::collections::HashSet;
use xai_candidate_pipeline::component_library::utils::BloomFilter;
use xai_candidate_pipeline::filter::{Filter, FilterResult};

pub struct PreviouslySeenPostsFilter;

fn bloom_filters(entries: &[ImpressionBloomFilterEntry]) -> Vec<BloomFilter<'_>> {
    entries
        .iter()
        .map(|e| BloomFilter::from_parts(e.size_cap, e.false_positive_rate, &e.bloom_filter))
        .collect()
}

fn exempt_from_cross_account(candidate: &PostCandidate, exemption: &str) -> bool {
    candidate.in_network == Some(true)
        && match exemption {
            "all" => true,
            "original_posts" => candidate.retweeted_tweet_id.is_none(),
            _ => false,
        }
}

impl Filter<ScoredPostsQuery, PostCandidate> for PreviouslySeenPostsFilter {
    fn filter(
        &self,
        query: &ScoredPostsQuery,
        candidates: Vec<PostCandidate>,
    ) -> FilterResult<PostCandidate> {
        let own_filters = bloom_filters(&query.bloom_filter_entries);
        let cross_account_filters = bloom_filters(&query.cross_account_bloom_filter_entries);
        let exemption = query.params.get(CrossAccountSeenInNetworkExemption);

        let seen_ids: HashSet<u64> = query.seen_ids.iter().copied().collect();

        FilterResult::partition(candidates, |c| {
            let check_cross_account = !exempt_from_cross_account(c, &exemption);
            !related_post_ids_iter(c).any(|post_id| {
                seen_ids.contains(&post_id)
                    || own_filters.iter().any(|filter| filter.may_contain(post_id))
                    || (check_cross_account
                        && cross_account_filters
                            .iter()
                            .any(|filter| filter.may_contain(post_id)))
            })
        })
    }
}
