use crate::models::candidate::{CandidateHelpers, PostCandidate};
use crate::models::query::ScoredPostsQuery;
use crate::params::{
    PhoenixInferenceClusterId, ServedPostHeadOutputsMaxPages, ServedPostHeadOutputsSlots,
    ServedPostHeadOutputsWindowSeconds,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::phoenix_prediction_client::{
    PhoenixCluster, PredictNextActions,
};
use xai_candidate_pipeline::component_library::clients::redis_client::RedisClient;
use xai_candidate_pipeline::component_library::utils::{current_timestamp_millis, is_prod};
use xai_candidate_pipeline::side_effect::{SideEffect, SideEffectInput};
use xai_recsys_proto::served_post_head_outputs::{self, ServedPostHeadOutputsPage};
use xai_stats_receiver::global_stats_receiver;

const WRITE_TIMEOUT: Duration = Duration::from_millis(500);

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeadLayout {
    pub cluster: PhoenixCluster,
    pub slots: Vec<(u32, f32)>,
    pub hash: u32,
}

impl HeadLayout {
    fn new(cluster: PhoenixCluster, slots: Vec<(u32, f32)>) -> Self {
        let (ids, scales): (Vec<u32>, Vec<f32>) = slots.iter().copied().unzip();
        let hash = served_post_head_outputs::layout_hash(cluster.into(), &ids, &scales);
        Self {
            cluster,
            slots,
            hash,
        }
    }
}

pub(crate) fn head_layout(query: &ScoredPostsQuery) -> Option<HeadLayout> {
    let slots: Vec<(u32, f32)> = query
        .params
        .get(ServedPostHeadOutputsSlots)
        .iter()
        .filter_map(|entry| {
            let (slot, scale) = entry.split_once(':')?;
            Some((slot.trim().parse().ok()?, scale.trim().parse().ok()?))
        })
        .collect();
    let cluster = PhoenixCluster::parse(&query.params.get(PhoenixInferenceClusterId));
    (!slots.is_empty()).then(|| HeadLayout::new(cluster, slots))
}

pub(crate) fn scoring_layout(
    query: &ScoredPostsQuery,
    cluster: PhoenixCluster,
) -> Option<HeadLayout> {
    head_layout(query).filter(|layout| layout.cluster == cluster)
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HeadOutputs {
    pub layout: u32,
    pub values: Vec<Option<f32>>,
}

pub(crate) fn head_outputs(
    layout: &HeadLayout,
    predictions: &PredictNextActions,
    post_id: u64,
) -> HeadOutputs {
    HeadOutputs {
        layout: layout.hash,
        values: layout
            .slots
            .iter()
            .map(|&(slot, _)| {
                let value = predictions.candidate_continuous_value(&post_id, slot as usize);
                value.filter(|v| v.is_finite()).map(|v| v as f32)
            })
            .collect(),
    }
}

fn pages(
    query: &ScoredPostsQuery,
    served: &[PostCandidate],
) -> (Vec<ServedPostHeadOutputsPage>, usize) {
    let Some(layout) = head_layout(query) else {
        return (Vec::new(), 0);
    };
    let mut pages: Vec<ServedPostHeadOutputsPage> = Vec::new();
    let mut mismatched = 0;
    let kept = served.iter().filter_map(|c| {
        let prediction_id = c.prediction_request_id.filter(|&id| id != 0)?;
        Some((prediction_id, c, c.head_outputs.as_ref()?))
    });
    for (prediction_id, post, outputs) in kept {
        if outputs.layout != layout.hash {
            mismatched += 1;
            continue;
        }
        let index = match pages.iter().position(|p| p.prediction_id == prediction_id) {
            Some(index) => index,
            None => {
                pages.push(ServedPostHeadOutputsPage {
                    prediction_id,
                    served_ms: query.request_time_ms,
                    cluster: <&str>::from(layout.cluster).to_string(),
                    slots: layout.slots.iter().map(|&(slot, _)| slot).collect(),
                    seconds_per_unit: layout.slots.iter().map(|&(_, scale)| scale).collect(),
                    ..Default::default()
                });
                pages.len() - 1
            }
        };
        pages[index].post_ids.push(post.get_original_tweet_id());
        let values = outputs.values.iter().map(|v| v.unwrap_or(f32::NAN));
        pages[index].values.extend(values);
    }
    (pages, mismatched)
}

fn enabled_for(query: &ScoredPostsQuery) -> bool {
    query.user_id != 0
        && !query.is_debug_request
        && !query.in_network_only
        && !query.params.get(ServedPostHeadOutputsSlots).is_empty()
}

pub struct ServedPostHeadOutputsCacheSideEffect {
    redis_client: Arc<dyn RedisClient>,
}

impl ServedPostHeadOutputsCacheSideEffect {
    pub fn new(redis_client: Arc<dyn RedisClient>) -> Self {
        Self { redis_client }
    }

    async fn write(
        &self,
        query: &ScoredPostsQuery,
        pages: Vec<ServedPostHeadOutputsPage>,
    ) -> Result<(), String> {
        let window_secs = query.params.get(ServedPostHeadOutputsWindowSeconds);
        let sent_ms = current_timestamp_millis().map_or(query.request_time_ms, |ms| ms as i64);
        let members = pages
            .into_iter()
            .map(|mut page| {
                page.written_ms = sent_ms + WRITE_TIMEOUT.as_millis() as i64;
                (page.served_ms, served_post_head_outputs::encode(&page))
            })
            .collect();
        self.redis_client
            .zadd_prune_trim_expire(
                served_post_head_outputs::key(query.user_id),
                members,
                query.request_time_ms - window_secs as i64 * 1000,
                query.params.get(ServedPostHeadOutputsMaxPages) as usize,
                window_secs,
            )
            .await
            .map_err(|err| err.to_string())
    }
}

#[async_trait]
impl SideEffect<ScoredPostsQuery, PostCandidate> for ServedPostHeadOutputsCacheSideEffect {
    fn enable(&self, query: Arc<ScoredPostsQuery>) -> bool {
        is_prod() && enabled_for(&query)
    }

    async fn side_effect(
        &self,
        input: Arc<SideEffectInput<ScoredPostsQuery, PostCandidate>>,
    ) -> Result<(), String> {
        let query = &input.query;
        let (pages, mismatched) = pages(query, &input.selected_candidates);
        if let Some(receiver) = global_stats_receiver().filter(|_| mismatched > 0) {
            receiver.incr(
                "ServedPostHeadOutputsCacheSideEffect.layout_mismatches",
                &[],
                mismatched as u64,
            );
        }
        if pages.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let (outcome, result) =
            match tokio::time::timeout(WRITE_TIMEOUT, self.write(query, pages)).await {
                Ok(Ok(())) => ("written", Ok(())),
                Ok(Err(err)) => ("error", Err(err)),
                Err(_) => (
                    "timeout",
                    Err("served post head outputs write timed out".to_string()),
                ),
            };
        if let Some(receiver) = global_stats_receiver() {
            let scopes = [("outcome", outcome)];
            let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            receiver.incr("ServedPostHeadOutputsCacheSideEffect.writes", &scopes, 1);
            receiver.observe_expo(
                "ServedPostHeadOutputsCacheSideEffect.write_latency_ms",
                &scopes,
                latency_ms,
            );
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{
        PhoenixRankerNewUserHistoryThreshold, PhoenixRankerNewUserInferenceClusterId,
    };
    use crate::scorers::phoenix_scorer::PhoenixScorer;
    use crate::util::egress::PredictionDispatch;
    use xai_candidate_pipeline::component_library::clients::phoenix_prediction_client::PhoenixPredictionClient;
    use xai_candidate_pipeline::component_library::clients::redis_client::MockRedisClient;
    use xai_candidate_pipeline::scorer::Scorer;
    use xai_feature_switches::{FeatureSwitches, Param, RecipientBuilder, Value};
    use xai_recsys_proto::served_post_head_outputs::ServedPostHeadOutputs;
    use xai_recsys_proto::{
        CandidateDistributionSet, NextActionDistribution, PredictNextActionsRequest,
        PredictNextActionsResponse, TweetInfo, UserActionSequence, UserActionSequenceMeta,
    };

    const NOW_MS: i64 = 1_800_000_000_000;
    const DAY_MS: i64 = 86_400_000;
    const SLOTS: [&str; 3] = ["4:300", "6:600", "7:1800"];

    fn query(slots: &[&str], history_length: u64) -> ScoredPostsQuery {
        let fs = FeatureSwitches::new(vec![]).unwrap();
        let mut results = fs.match_recipient(&RecipientBuilder::new().build());
        let slots = slots.iter().map(|&s| Value::from(s)).collect();
        results.override_value(
            ServedPostHeadOutputsSlots.key().to_string(),
            Value::Array(slots),
        );
        results.override_value(ServedPostHeadOutputsMaxPages.key().to_string(), 2.into());
        results.override_value(
            PhoenixInferenceClusterId.key().to_string(),
            "Experiment23Fou".into(),
        );
        results.override_value(
            PhoenixRankerNewUserInferenceClusterId.key().to_string(),
            "Experiment1Fou".into(),
        );
        results.override_value(
            PhoenixRankerNewUserHistoryThreshold.key().to_string(),
            10.into(),
        );
        ScoredPostsQuery {
            user_id: 42,
            prediction_id: 7,
            request_time_ms: NOW_MS,
            params: results.into(),
            scoring_sequence: Some(UserActionSequence {
                metadata: Some(UserActionSequenceMeta {
                    length: history_length,
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn layout(slots: &[&str]) -> HeadLayout {
        head_layout(&query(slots, 100)).unwrap()
    }

    fn served(post_id: u64, retweet_of: Option<u64>, layout: u32) -> PostCandidate {
        PostCandidate {
            tweet_id: post_id,
            retweeted_tweet_id: retweet_of,
            prediction_request_id: Some(7),
            head_outputs: Some(HeadOutputs {
                layout,
                values: vec![Some(0.1), Some(-0.3), None],
            }),
            ..Default::default()
        }
    }

    fn predictions(post_id: u64) -> PredictNextActions {
        PredictNextActions::new(PredictNextActionsResponse {
            distribution_sets: vec![CandidateDistributionSet {
                candidate_distributions: vec![NextActionDistribution {
                    candidate: Some(TweetInfo {
                        tweet_id: post_id,
                        ..Default::default()
                    }),
                    continuous_actions_values: vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, f32::NAN],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        })
    }

    struct AnsweredBy(PhoenixCluster);

    #[async_trait]
    impl PhoenixPredictionClient for AnsweredBy {
        async fn predict(
            &self,
            _cluster: PhoenixCluster,
            _request: PredictNextActionsRequest,
            _max_retries: u32,
        ) -> Result<PredictNextActions, tonic::Status> {
            Ok(predictions(11).with_answering_cluster(self.0))
        }
    }

    #[test]
    fn only_the_main_ranker_with_slots_set_keeps_head_outputs() {
        let slots = ["4:300", "bad", "6 : 600"];
        let main = query(&slots, 100);
        let cluster = PhoenixScorer::resolve_cluster(&main);
        assert_eq!(cluster, PhoenixCluster::Experiment23Fou);
        let layout = scoring_layout(&main, cluster).unwrap();
        assert_eq!(layout.cluster, PhoenixCluster::Experiment23Fou);
        assert_eq!(layout.slots, vec![(4, 300.0), (6, 600.0)]);

        let new_user = query(&slots, 5);
        let cluster = PhoenixScorer::resolve_cluster(&new_user);
        assert_eq!(cluster, PhoenixCluster::Experiment1Fou);
        assert_eq!(scoring_layout(&new_user, cluster), None);

        let off = query(&[], 100);
        assert_eq!(
            scoring_layout(&off, PhoenixScorer::resolve_cluster(&off)),
            None
        );
    }

    #[tokio::test]
    async fn only_outputs_the_main_ranker_answered_with_are_kept() {
        let scored = |answered_by| async move {
            let scorer = PhoenixScorer {
                dispatch: PredictionDispatch {
                    client: Arc::new(AnsweredBy(answered_by)),
                    max_retries_key: "test_max_retries",
                    uncompressed_clusters_key: "test_uncompressed_clusters",
                },
            };
            let post = PostCandidate {
                tweet_id: 11,
                ..Default::default()
            };
            let scored = scorer.score(&query(&["4:300"], 100), &[post]).await;
            scored[0].as_ref().unwrap().head_outputs.clone()
        };
        let outputs = scored(PhoenixCluster::Experiment23Fou).await.unwrap();
        assert_eq!(outputs.layout, layout(&["4:300"]).hash);
        assert_eq!(outputs.values, vec![Some(0.4)]);
        assert_eq!(scored(PhoenixCluster::Experiment2Fou).await, None);
    }

    #[test]
    fn head_outputs_follow_the_layout_slots() {
        let outputs = head_outputs(&layout(&["4:300", "6:600", "9:1"]), &predictions(11), 11);
        assert_eq!(outputs.values, vec![Some(0.4), None, None]);
    }

    #[test]
    fn only_for_you_pages_of_signed_in_viewers_with_slots_set_are_written() {
        assert!(enabled_for(&query(&SLOTS, 100)));
        let mut following = query(&SLOTS, 100);
        following.in_network_only = true;
        assert!(!enabled_for(&following));
        let mut guest = query(&SLOTS, 100);
        guest.user_id = 0;
        assert!(!enabled_for(&guest));
        let mut debug = query(&SLOTS, 100);
        debug.is_debug_request = true;
        assert!(!enabled_for(&debug));
        assert!(!enabled_for(&query(&[], 100)));
    }

    #[test]
    fn a_page_takes_the_served_posts_kept_with_its_layout() {
        let current = layout(&SLOTS);
        let rescaled = HeadLayout::new(current.cluster, vec![(4, 300.0), (6, 600.0), (7, 900.0)]);
        let other_ranker = HeadLayout::new(PhoenixCluster::Experiment2Fou, current.slots.clone());
        let mut cached_page = query(&SLOTS, 100);
        cached_page.prediction_id = 8;
        let served = vec![
            served(1, None, current.hash),
            served(2, Some(3), current.hash),
            PostCandidate {
                tweet_id: 4,
                ..Default::default()
            },
            served(5, None, rescaled.hash),
            served(6, None, other_ranker.hash),
            PostCandidate {
                prediction_request_id: None,
                ..served(8, None, current.hash)
            },
            PostCandidate {
                prediction_request_id: Some(0),
                ..served(9, None, current.hash)
            },
        ];
        let (pages, mismatched) = pages(&cached_page, &served);
        assert_eq!(mismatched, 2);
        assert_eq!(pages.len(), 1);
        let page = &pages[0];
        assert_eq!(page.prediction_id, 7);
        assert_eq!(page.cluster, "Experiment23Fou");
        assert_eq!(page.slots, vec![4, 6, 7]);
        assert_eq!(page.seconds_per_unit, vec![300.0, 600.0, 1800.0]);
        assert_eq!(page.post_ids, vec![1, 3]);
        assert_eq!(&page.values[..2], &[0.1, -0.3]);
        assert!(page.values[2].is_nan());

        let (pages, mismatched) = super::pages(&query(&["4:300"], 100), &served);
        assert_eq!((pages, mismatched), (vec![], 4));
    }

    #[test]
    fn cached_posts_stay_a_json_array_and_keep_their_outputs() {
        let hash = layout(&SLOTS).hash;
        let off = PostCandidate {
            tweet_id: 2,
            ..Default::default()
        };
        let json = serde_json::to_string(&[served(1, None, hash), off]).unwrap();
        assert!(json.starts_with('['));
        let kept = format!(r#""head_outputs":{{"layout":{hash},"values":[0.1,-0.3,null]}}"#);
        assert!(json.contains(&kept));
        assert_eq!(json.matches("head_outputs").count(), 1);
        let restored: Vec<PostCandidate> = serde_json::from_str(&json).unwrap();
        let (pages, _) = pages(&query(&SLOTS, 100), &restored);
        assert_eq!(pages[0].post_ids, vec![1]);
        let without_the_field = json.replace("head_outputs", "unknown_field");
        assert!(serde_json::from_str::<Vec<PostCandidate>>(&without_the_field).is_ok());
    }

    #[tokio::test]
    async fn a_served_page_writes_one_member_per_scoring_request() {
        let written = |selected: Vec<PostCandidate>| async move {
            let cache = Arc::new(MockRedisClient::default());
            let side_effect = ServedPostHeadOutputsCacheSideEffect::new(cache.clone());
            side_effect
                .side_effect(Arc::new(SideEffectInput {
                    query: Arc::new(query(&SLOTS, 100)),
                    selected_candidates: selected,
                    non_selected_candidates: vec![],
                }))
                .await
                .unwrap();
            let key = served_post_head_outputs::key(42);
            let members = cache.zrevrangebyscore(key, 0, i64::MAX, 10).await.unwrap();
            members
                .into_iter()
                .map(|(_, member)| served_post_head_outputs::decode(&member).unwrap())
                .collect::<Vec<_>>()
        };
        let hash = layout(&SLOTS).hash;
        let scored_by = |post_id, prediction_id| PostCandidate {
            prediction_request_id: Some(prediction_id),
            ..served(post_id, None, hash)
        };

        let mut pages = written(vec![scored_by(1, 7), scored_by(2, 9), scored_by(3, 7)]).await;
        assert_eq!(pages.len(), 2);
        pages.iter_mut().for_each(|page| page.written_ms = NOW_MS);
        let outputs = ServedPostHeadOutputs::before_request(pages, NOW_MS + 60_000, DAY_MS);
        for (prediction_id, post_id) in [(7, 1), (9, 2), (7, 3)] {
            let post = outputs.lookup(prediction_id, post_id).unwrap();
            assert_eq!(post.value(6), Some(-0.3));
        }
        assert!(outputs.lookup(7, 2).is_none());
        assert!(outputs.lookup(9, 1).is_none());

        let one_request = written(vec![scored_by(4, 11), scored_by(5, 11)]).await;
        assert_eq!(one_request.len(), 1);
        assert_eq!(one_request[0].post_ids, vec![4, 5]);
    }

    #[tokio::test]
    async fn pages_land_in_the_viewers_set_pruned_to_the_window_capped_and_join() {
        let cache = Arc::new(MockRedisClient::default());
        let side_effect = ServedPostHeadOutputsCacheSideEffect::new(cache.clone());
        let hash = layout(&SLOTS).hash;
        let write = |post_id: u64, request_time_ms: i64| {
            let mut query = query(&SLOTS, 100);
            query.request_time_ms = request_time_ms;
            side_effect.side_effect(Arc::new(SideEffectInput {
                query: Arc::new(query),
                selected_candidates: vec![served(post_id, None, hash)],
                non_selected_candidates: vec![served(99, None, hash)],
            }))
        };
        let key = served_post_head_outputs::key(42);
        let stored = || async {
            let members = cache.zrevrangebyscore(key.clone(), 0, i64::MAX, 10).await;
            let members = members.unwrap().into_iter();
            members
                .map(|(_, member)| served_post_head_outputs::decode(&member).unwrap())
                .collect::<Vec<_>>()
        };
        write(1, NOW_MS - DAY_MS - 1).await.unwrap();
        let sent_from = current_timestamp_millis().unwrap() as i64;
        write(2, NOW_MS).await.unwrap();
        let sent_to = current_timestamp_millis().unwrap() as i64;
        let pages = stored().await;
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].post_ids, vec![2]);
        assert!((sent_from + 500..=sent_to + 500).contains(&pages[0].written_ms));
        assert_eq!(cache.zset_ttl(&key), Some(86_400));

        write(3, NOW_MS + 1_000).await.unwrap();
        write(4, NOW_MS + 2_000).await.unwrap();
        let post_ids: Vec<u64> = stored().await.iter().map(|p| p.post_ids[0]).collect();
        assert_eq!(post_ids, vec![4, 3]);

        let mut page = stored().await.remove(1);
        page.written_ms = NOW_MS;
        let outputs =
            ServedPostHeadOutputs::before_request([page.clone()], NOW_MS + 60_000, DAY_MS);
        assert_eq!(outputs.lookup(7, 3).unwrap().value(6), Some(-0.3));
        let too_soon = ServedPostHeadOutputs::before_request([page], NOW_MS + 500, DAY_MS);
        assert!(too_soon.lookup(7, 3).is_none());
    }
}
