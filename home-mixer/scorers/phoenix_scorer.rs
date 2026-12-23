use crate::clients::vm_ranker_client::VMRankerCluster;
use crate::models::candidate::CandidateHelpers;
use crate::models::candidate::{PostCandidate, RankerVmRank};
use crate::models::query::ScoredPostsQuery;
use crate::params::{
    CachedCriticTopK, EnableCachedCritic, EnableHomeExcursionScores, EnablePageDecodeRerank,
    EnableRankerVmRank, PageDecodeEta, PageDecodePriorTau, PhoenixInferenceClusterId,
    PhoenixRankerFollowedUsersSize, PhoenixRankerNewUserHistoryThreshold,
    PhoenixRankerNewUserInferenceClusterId, RerankerHeadTag, VMRankerClusterId,
    VMRankerContinuousIndices,
};
use crate::scorers::page_decode_rerank_scorer::{
    page_decode_params, record_decode_picks_returned, record_decode_request_sent,
};
use crate::side_effects::served_post_head_outputs_cache_side_effect::{
    head_outputs, scoring_layout,
};
use crate::util::egress::PredictionDispatch;
use crate::util::phoenix_request::{author_counts_for, build_prediction_request};
use crate::util::post_engagers::record_sent_post_engagers;
use prost::Message;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::phoenix_prediction_client::{
    PhoenixCluster, PredictNextActions,
};
use xai_recsys_proto::VmRankSpec;
use xai_stats_receiver::global_stats_receiver;
use xai_vm_ranker_proto::RankResponse;

use xai_candidate_pipeline::component_library::models::PhoenixScores;
use xai_candidate_pipeline::component_library::utils::current_timestamp_millis;
use xai_candidate_pipeline::scorer::Scorer;
use xai_recsys_proto::{ActionName, ContinuousActionName, ProductSurface};

pub const PHOENIX_RANKER_KILL_SWITCH_DECIDER: &str = "disable_home_mixer_phoenix_ranker";

const VIDEO_COMPLETED_COLUMN: usize = 58;

const HOME_FUTURE_TIME_5M_INDEX: usize = 4;
const HOME_FUTURE_TIME_5M_SCALE_SECS: f64 = 300.0;

pub struct PhoenixScorer {
    pub dispatch: PredictionDispatch,
}

impl PhoenixScorer {
    pub(crate) fn resolve_cluster(query: &ScoredPostsQuery) -> PhoenixCluster {
        let configured_cluster =
            PhoenixCluster::parse(&query.params.get(PhoenixInferenceClusterId));

        let threshold: u64 = query.params.get(PhoenixRankerNewUserHistoryThreshold);
        if threshold > 0 {
            let action_count = query
                .scoring_sequence
                .as_ref()
                .and_then(|s| s.metadata.as_ref())
                .map(|m| m.length)
                .unwrap_or(0);

            if action_count < threshold {
                return PhoenixCluster::parse(
                    &query.params.get(PhoenixRankerNewUserInferenceClusterId),
                );
            }
        }

        if let Some(decider) = &query.decider {
            let is_prod = is_prod_cluster(&configured_cluster);
            if is_prod {
                if decider.enabled("override_qf_use_experiment2_fou") {
                    return PhoenixCluster::Experiment2Fou;
                }
                if decider.enabled("override_qf_use_experiment1_fou") {
                    return PhoenixCluster::Experiment1Fou;
                }
            }
        }

        configured_cluster
    }
}

pub(crate) fn is_prod_cluster(cluster: &PhoenixCluster) -> bool {
    matches!(
        cluster,
        PhoenixCluster::Experiment1Fou | PhoenixCluster::Experiment2Fou
    )
}

#[async_trait]
impl Scorer<ScoredPostsQuery, PostCandidate> for PhoenixScorer {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        if query.reuses_cached_scores() {
            return false;
        }
        let killed = query
            .decider
            .as_ref()
            .is_some_and(|d| d.enabled(PHOENIX_RANKER_KILL_SWITCH_DECIDER));
        !killed
    }

    async fn score(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
    ) -> Vec<Result<PostCandidate, String>> {
        let last_scored_at_ms = current_timestamp_millis();
        let product_surface = if query.in_network_only {
            ProductSurface::HomeTimelineRankedFollowing
        } else {
            ProductSurface::HomeTimelineRanking
        };

        if query.scoring_sequence.is_none() {
            return vec![Ok(PostCandidate::default()); candidates.len()];
        };

        let cluster = Self::resolve_cluster(query);
        let serve_time_ms = last_scored_at_ms.map_or(query.request_time_ms, |ms| ms as i64);
        let mut request = build_prediction_request(
            query,
            candidates,
            product_surface,
            serve_time_ms,
            author_counts_for(query, cluster),
        );
        record_sent_post_engagers(candidates, &request.candidate_sets[0].candidates);
        if query.params.get(PhoenixRankerFollowedUsersSize) > 0 {
            let followed_users = request
                .user_context
                .as_ref()
                .and_then(|context| context.followed_users.as_ref());
            record_ranker_followed_users(match followed_users {
                Some(followed_users) if followed_users.user_ids.is_empty() => "empty",
                Some(_) => "sent",
                None => "unknown",
            });
        }
        if query.params.get(EnablePageDecodeRerank) {
            request.page_decode = Some(page_decode_params(query));
            record_decode_request_sent();
        }
        if query.params.get(EnableRankerVmRank) {
            request.vm_rank = Some(ranker_vm_rank_spec(query));
            record_ranker_vm_rank("sent");
        }

        let predictions = self
            .dispatch
            .predict(query, cluster, request)
            .await
            .map_err(|e| format!("Phoenix prediction failed: {}", e));

        let predictions = match predictions {
            Ok(predictions) => predictions,
            Err(err) => return vec![Err(err); candidates.len()],
        };

        let page_decode_picks = predictions.page_decode_picks();
        if query.params.get(EnablePageDecodeRerank) {
            record_decode_picks_returned(page_decode_picks.len());
        }
        let decode_slots: HashMap<u64, (u32, f64)> = page_decode_picks
            .iter()
            .enumerate()
            .map(|(slot, pick)| (pick.tweet_id, (slot as u32, pick.prob)))
            .collect();

        let ranker_vm_rank = query
            .params
            .get(EnableRankerVmRank)
            .then(|| ranked_by_ranker(&predictions))
            .flatten();

        let home_excursion_scores = query.params.get(EnableHomeExcursionScores);
        let continuous_indices = query.params.get(VMRankerContinuousIndices);
        let layout = scoring_layout(query, predictions.answering_cluster().unwrap_or(cluster));
        candidates
            .iter()
            .map(|c| {
                let decode_slot = decode_slots.get(&c.get_original_tweet_id());
                let scores = if home_excursion_scores {
                    with_home_excursion_heads(&predictions, c.get_original_tweet_id())
                } else {
                    predictions.candidate_scores(&c.get_original_tweet_id())
                };
                let scores =
                    with_dormant_in_network_heads(&predictions, c.get_original_tweet_id(), scores);
                PostCandidate {
                    phoenix_scores: PhoenixScores {
                        completion_score: predictions.candidate_action_prob(
                            &c.get_original_tweet_id(),
                            VIDEO_COMPLETED_COLUMN,
                        ),
                        continuous_values: continuous_values(
                            &predictions,
                            c.get_original_tweet_id(),
                            &continuous_indices,
                        ),
                        home_future_time_5m_secs: home_future_time_5m_secs(
                            &predictions,
                            c.get_original_tweet_id(),
                        ),
                        ..scores
                    },
                    backbone_scores: predictions
                        .candidate_backbone_scores(&c.get_original_tweet_id())
                        .map(Box::new),
                    head_outputs: layout.as_ref().map(|layout| {
                        head_outputs(layout, &predictions, c.get_original_tweet_id())
                    }),
                    served_slate_context: predictions
                        .candidate_slate_context(&c.get_original_tweet_id())
                        .map(|context| Box::new(context.into())),
                    prediction_request_id: Some(query.prediction_id),
                    last_scored_at_ms,
                    reranker_head_tag: Some(query.params.get(RerankerHeadTag) as u32),
                    page_decode_slot: decode_slot.map(|&(slot, _)| slot),
                    page_decode_prob: decode_slot.map(|&(_, prob)| prob),
                    ranker_vm_rank: ranker_vm_rank.clone(),
                    ..Default::default()
                }
            })
            .map(Ok)
            .collect()
    }

    fn update(&self, candidate: &mut PostCandidate, scored: PostCandidate) {
        candidate.phoenix_scores = scored.phoenix_scores;
        candidate.backbone_scores = scored.backbone_scores;
        candidate.head_outputs = scored.head_outputs;
        candidate.served_slate_context = scored.served_slate_context;
        candidate.prediction_request_id = scored.prediction_request_id;
        candidate.last_scored_at_ms = scored.last_scored_at_ms;
        candidate.reranker_head_tag = scored.reranker_head_tag;
        candidate.page_decode_slot = scored.page_decode_slot;
        candidate.page_decode_prob = scored.page_decode_prob;
        candidate.ranker_vm_rank = scored.ranker_vm_rank;
    }
}

pub(crate) fn ranker_vm_rank_spec(query: &ScoredPostsQuery) -> VmRankSpec {
    let cache_top_k = if query.params.get(EnableCachedCritic) {
        query.params.get(CachedCriticTopK) as u32
    } else {
        0
    };
    VmRankSpec {
        vm_ranker_host: VMRankerCluster::parse(&query.params.get(VMRankerClusterId))
            .host()
            .to_string(),
        eta: query.params.get(PageDecodeEta) as f32,
        prior_tau: query.params.get(PageDecodePriorTau) as f32,
        cache_top_k,
        ..Default::default()
    }
}

fn ranked_by_ranker(predictions: &PredictNextActions) -> Option<Arc<RankerVmRank>> {
    let Some(result) = predictions.vm_rank_result() else {
        record_ranker_vm_rank("missing");
        return None;
    };
    if !result.error.is_empty() || result.rank_response.is_empty() {
        record_ranker_vm_rank("error");
        return None;
    }
    match RankResponse::decode(result.rank_response.as_ref()) {
        Ok(response) => {
            record_ranker_vm_rank("received");
            Some(Arc::new(RankerVmRank {
                response,
                critic_cache_blob: result.critic_cache_blob.clone(),
            }))
        }
        Err(_) => {
            record_ranker_vm_rank("decode_error");
            None
        }
    }
}

fn record_ranker_followed_users(outcome: &str) {
    if let Some(receiver) = global_stats_receiver() {
        receiver.incr(
            "PhoenixScorer.ranker_followed_users",
            &[("outcome", outcome)],
            1,
        );
    }
}

pub(crate) fn record_ranker_vm_rank(outcome: &str) {
    if let Some(receiver) = global_stats_receiver() {
        receiver.incr("VMRanker.ranker_vm_rank", &[("outcome", outcome)], 1);
    }
}

fn with_home_excursion_heads(predictions: &PredictNextActions, tweet_id: u64) -> PhoenixScores {
    PhoenixScores {
        home_video_continuation_secs: predictions.candidate_continuous_value(
            &tweet_id,
            ContinuousActionName::HomeVideoContinuationSecs as usize,
        ),
        home_profile_visit_secs: predictions.candidate_continuous_value(
            &tweet_id,
            ContinuousActionName::HomeProfileVisitSecs as usize,
        ),
        ..predictions.candidate_scores(&tweet_id)
    }
}

fn with_dormant_in_network_heads(
    predictions: &PredictNextActions,
    tweet_id: u64,
    scores: PhoenixScores,
) -> PhoenixScores {
    let prob = |action: ActionName| predictions.candidate_action_prob(&tweet_id, action as usize);
    PhoenixScores {
        dormant_in_network_favorite_score: prob(ActionName::ClientNotificationOpen),
        dormant_in_network_dwell_score: prob(ActionName::ClientNotificationClick),
        dormant_in_network_large_dwell_score: prob(ActionName::ClientNotificationDismiss),
        dormant_in_network_large_favorite_score: prob(ActionName::ClientNotificationImpression),
        dormant_in_network_retweet_score: prob(ActionName::ClientAppEnter),
        dormant_in_network_favorite_or_retweet_score: prob(ActionName::ClientProfileClick),
        ..scores
    }
}

fn continuous_values(
    predictions: &PredictNextActions,
    tweet_id: u64,
    indices: &[u64],
) -> BTreeMap<i32, f32> {
    indices
        .iter()
        .filter_map(|&index| {
            let key = i32::try_from(index).ok()?;
            let value = predictions.candidate_continuous_value(&tweet_id, key as usize)?;
            Some((key, value as f32))
        })
        .collect()
}

fn home_future_time_5m_secs(predictions: &PredictNextActions, tweet_id: u64) -> Option<f64> {
    predictions
        .candidate_continuous_value(&tweet_id, HOME_FUTURE_TIME_5M_INDEX)
        .map(|value| value * HOME_FUTURE_TIME_5M_SCALE_SECS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_recsys_proto::{
        CandidateDistributionSet, NextActionDistribution, PredictNextActionsResponse, TweetInfo,
    };

    #[test]
    fn dormant_in_network_heads_are_read_from_their_output_columns() {
        let columns: [(u32, f32); 6] = [
            (50, 0.11),
            (51, 0.12),
            (53, 0.13),
            (56, 0.14),
            (54, 0.15),
            (57, 0.16),
        ];
        let predictions = PredictNextActions::new(PredictNextActionsResponse {
            distribution_sets: vec![CandidateDistributionSet {
                candidate_distributions: vec![NextActionDistribution {
                    candidate: Some(TweetInfo {
                        tweet_id: 1,
                        ..Default::default()
                    }),
                    index_to_logits: columns
                        .iter()
                        .map(|&(column, prob)| (column, prob.ln()))
                        .collect(),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        });

        let scores = with_dormant_in_network_heads(
            &predictions,
            1,
            PhoenixScores {
                favorite_score: Some(0.5),
                ..Default::default()
            },
        );
        let got = [
            scores.dormant_in_network_favorite_score,
            scores.dormant_in_network_dwell_score,
            scores.dormant_in_network_large_dwell_score,
            scores.dormant_in_network_large_favorite_score,
            scores.dormant_in_network_retweet_score,
            scores.dormant_in_network_favorite_or_retweet_score,
        ];
        for ((column, want), got) in columns.into_iter().zip(got) {
            let got = got.unwrap();
            assert!(
                (got - f64::from(want)).abs() < 1e-6,
                "column {column}: got {got} want {want}"
            );
        }
        assert_eq!(scores.favorite_score, Some(0.5));

        let shared = predictions.candidate_scores(&1);
        assert_eq!(shared.dormant_in_network_favorite_score, None);
        assert_eq!(shared.dormant_in_network_favorite_or_retweet_score, None);
        let unscored = with_dormant_in_network_heads(&predictions, 2, PhoenixScores::default());
        assert_eq!(unscored.dormant_in_network_favorite_score, None);
    }
}
