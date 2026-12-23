use crate::clients::vm_ranker_client::{VMRankerClient, VMRankerCluster};
use crate::models::candidate::{PostCandidate, SlateContext};
use crate::models::query::ScoredPostsQuery;
use crate::params::*;
use crate::scorers::author_cold_start::{AuthorColdStart, ColdStartOutcome};
use crate::scorers::page_decode_rerank_scorer::page_decode_params;
use crate::scorers::phoenix_scorer::{PhoenixScorer, record_ranker_vm_rank};
use crate::scorers::value_model;
use crate::scorers::vm_ranker_engagement_labels::{PostLabels, fetch_post_labels};
use crate::scorers::vm_ranker_request::RequestShape;
use crate::side_effects::redis_post_candidate_cache_side_effect::REDIS_TTL_SECONDS;
use crate::util::egress::PredictionDispatch;
use crate::util::phoenix_request::parse_experiment_overrides;
use crate::util::post_annotations::fetch_post_topics;
use prost::Message;
use prost::bytes::Bytes;
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;
use std::time::Duration;
use tonic::async_trait;
use xai_candidate_pipeline::component_library::clients::StratoClient;
use xai_candidate_pipeline::scorer::Scorer;
use xai_recsys_proto::{ClientContext, PredictNextActionsRequest, VmRankSpec};
use xai_safety_label_store_client::TweetSafetyLabelClient;
use xai_stats_receiver::global_stats_receiver;
use xai_vm_ranker_proto::experiment::PostTopics;
use xai_vm_ranker_proto::{RankRequest, RankResponse, RankedCandidate};

const METRIC_PREFIX: &str = "VMRanker";

pub struct VMRanker {
        pub client: Arc<dyn VMRankerClient>,
                    pub xds_client: Option<Arc<dyn VMRankerClient>>,
    pub phoenix_dispatch: Option<PredictionDispatch>,
    pub author_cold_start: AuthorColdStart,
    pub strato_client: Arc<dyn StratoClient + Send + Sync>,
    pub safety_label_client: Arc<dyn TweetSafetyLabelClient>,
}

struct LocalScores {
    weighted: Vec<f64>,
    cold_start: ColdStartOutcome,
}

impl VMRanker {
    async fn rank(
        &self,
        query: &ScoredPostsQuery,
        cluster: VMRankerCluster,
        request: RankRequest,
    ) -> Result<RankResponse, String> {
        let use_xds = self.xds_client.is_some()
            && crate::util::xds::use_xds_for_vm_ranker_cluster(query, &cluster.gate_name());

        if use_xds {
            let xds = self.xds_client.as_ref().expect("checked is_some above");
            match xds.rank(cluster, request.clone()).await {
                Ok(resp) => return Ok(resp),
                Err(e) => {
                    if !query.params.get(VMRankerEnableFallback) {
                        return Err(format!(
                            "VMRanker xDS gRPC call failed (fallback disabled): {e}"
                        ));
                    }
                    tracing::warn!(cluster = ?cluster, error = %e, "VMRanker xDS rank failed; falling back to DNS");
                }
            }
        }

        self.client
            .rank(cluster, request)
            .await
            .map_err(|e| format!("VMRanker gRPC call failed: {e}"))
    }

    async fn rank_with_cached_critic(
        &self,
        dispatch: &PredictionDispatch,
        query: &ScoredPostsQuery,
        cluster: VMRankerCluster,
        request: &RankRequest,
        blob: &Bytes,
    ) -> Option<RankResponse> {
        let overrides = parse_experiment_overrides(&query.params.get(PhoenixExperimentOverrides));
        let columnar_sequences = if overrides.contains_key("critic.debias") {
            query.columnar_scoring_sequence.iter().cloned().collect()
        } else {
            Vec::new()
        };
        let pred_req = PredictNextActionsRequest {
            metadata: query.request_id.to_string(),
            columnar_sequences,
            client_context: Some(ClientContext {
                app_id: query.client_app_id as i64,
                ..Default::default()
            }),
            page_decode: Some(page_decode_params(query)),
            vm_rank: Some(VmRankSpec {
                vm_ranker_host: cluster.host().to_string(),
                eta: query.params.get(PageDecodeEta) as f32,
                prior_tau: query.params.get(PageDecodePriorTau) as f32,
                cached_critic_blob: blob.clone(),
                cached_rank_request: request.encode_to_vec().into(),
                ..Default::default()
            }),
            experiment_overrides: overrides,
            ..Default::default()
        };
        record_ranker_vm_rank("cached_sent");
        let phoenix_cluster = PhoenixScorer::resolve_cluster(query);
        let predictions = match dispatch.predict(query, phoenix_cluster, pred_req).await {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(error = %err, "VMRanker cached critic RPC failed; falling back to vm-ranker");
                record_ranker_vm_rank("cached_rpc_error");
                return None;
            }
        };
        let Some(result) = predictions.vm_rank_result() else {
            record_ranker_vm_rank("cached_missing");
            return None;
        };
        if !result.error.is_empty() || result.rank_response.is_empty() {
            tracing::warn!(error = %result.error, "VMRanker cached critic error; falling back to vm-ranker");
            record_ranker_vm_rank("cached_error");
            return None;
        }
        match RankResponse::decode(result.rank_response.as_ref()) {
            Ok(response) => {
                record_ranker_vm_rank("cached_used");
                Some(response)
            }
            Err(_) => {
                record_ranker_vm_rank("cached_decode_error");
                None
            }
        }
    }

    fn local_scores(&self, query: &ScoredPostsQuery, candidates: &[PostCandidate]) -> LocalScores {
        let weights = value_model::weights_for(query);
        let weighted: Vec<f64> = candidates
            .iter()
            .map(|c| match c.weighted_score {
                Some(cached) if !weights.multiplicative => cached,
                _ => value_model::weighted_score(query, &weights, c),
            })
            .collect();
        let cold_start = self
            .author_cold_start
            .apply_with_decisions(query, candidates, &weighted);
        LocalScores {
            weighted,
            cold_start,
        }
    }

    async fn candidate_topics(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        weighted: &[f64],
    ) -> Vec<Option<PostTopics>> {
        let order = top_by_weighted(weighted, query.params.get(PostTopicsMaxCandidates));
        let ids: Vec<u64> = order.iter().map(|&i| source_id(&candidates[i])).collect();
        let Some(by_id) = fetch_post_topics(
            self.strato_client.as_ref(),
            &ids,
            Duration::from_millis(query.params.get(PostTopicsTimeoutMs)),
        )
        .await
        else {
            record_post_topics("timeout");
            return Vec::new();
        };
        record_post_topics("hydrated");
        let mut topics = vec![None; candidates.len()];
        for i in order {
            topics[i] = by_id.get(&source_id(&candidates[i])).cloned();
        }
        topics
    }

    async fn post_labels(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        weighted: &[f64],
    ) -> Vec<PostLabels> {
        let limit = query.params.get(EngagementLabelsMaxCandidates);
        let propagate_quoted_shares = query.params.get(VMRankerPropagateQuotedPromotesShares);
        let order = top_by_weighted(weighted, candidates.len());
        let mut seen =
            FxHashSet::with_capacity_and_hasher(limit.min(candidates.len()), Default::default());
        let mut ids: Vec<u64> = order
            .iter()
            .flat_map(|&i| {
                let c = &candidates[i];
                std::iter::once(source_id(c)).chain(pasted_media_post_ids(c))
            })
            .filter(|&id| seen.insert(id))
            .take(limit)
            .collect();
        if propagate_quoted_shares {
            let mut quoted_added = 0usize;
            for &i in &order {
                if quoted_added >= limit {
                    break;
                }
                let c = &candidates[i];
                if seen.contains(&source_id(c))
                    && let Some(quoted_id) = c.quoted_tweet_id
                    && seen.insert(quoted_id)
                {
                    ids.push(quoted_id);
                    quoted_added += 1;
                }
            }
        }
        let by_id = fetch_post_labels(self.safety_label_client.as_ref(), ids).await;
        candidates
            .iter()
            .map(|c| {
                let own = by_id.get(&source_id(c)).copied().unwrap_or_default();
                let with_quoted = if propagate_quoted_shares {
                    c.quoted_tweet_id
                        .and_then(|id| by_id.get(&id))
                        .map_or(own, |quoted| own.with_quoted_share_ineligible_of(*quoted))
                } else {
                    own
                };
                pasted_media_post_ids(c)
                    .filter_map(|id| by_id.get(&id))
                    .fold(with_quoted, |labels, original| {
                        labels.with_video_quality_of(*original)
                    })
            })
            .collect()
    }
}

fn top_by_weighted(weighted: &[f64], limit: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..weighted.len()).collect();
    order.sort_by(|&a, &b| weighted[b].total_cmp(&weighted[a]));
    order.truncate(limit);
    order
}

fn source_id(candidate: &PostCandidate) -> u64 {
    candidate.retweeted_tweet_id.unwrap_or(candidate.tweet_id)
}

fn pasted_media_post_ids(candidate: &PostCandidate) -> impl Iterator<Item = u64> + '_ {
    candidate
        .content_media
        .iter()
        .flat_map(|media| media.source_post_ids.iter().copied())
}

#[async_trait]
impl Scorer<ScoredPostsQuery, PostCandidate> for VMRanker {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(EnableRanking)
    }

    async fn score(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
    ) -> Vec<Result<PostCandidate, String>> {
        let shape = RequestShape::from_query(query);
        let local = self.local_scores(query, candidates);
        let slate_contexts = slate_contexts(query, candidates);

        let mut scored: Vec<PostCandidate> = (0..candidates.len())
            .map(|i| PostCandidate {
                weighted_score: Some(local.weighted[i]),
                score: Some(local.cold_start.scores[i]),
                cold_start_lift_to_rank: local.cold_start.lift_to_rank(i),
                negative_sentiment: candidates[i].negative_sentiment,
                video_quality: candidates[i].video_quality,
                slate_context: slate_contexts
                    .as_ref()
                    .map(|contexts| Box::new(contexts[i])),
                ..Default::default()
            })
            .collect();

        let response = match candidates.first().and_then(|c| c.ranker_vm_rank.clone()) {
            Some(ranked) => {
                record_ranker_vm_rank("used");
                ranked.response.clone()
            }
            None => {
                let topics = async {
                    if shape.sends_post_topics() {
                        self.candidate_topics(query, candidates, &local.weighted)
                            .await
                    } else {
                        Vec::new()
                    }
                };
                let labels = async {
                    if shape.sends_engagement_ineligible() {
                        self.post_labels(query, candidates, &local.weighted).await
                    } else {
                        Vec::new()
                    }
                };
                let (topics, labels) = tokio::join!(topics, labels);
                for (out, labels) in scored.iter_mut().zip(&labels) {
                    out.negative_sentiment |= labels.negative_sentiment;
                    out.video_quality = out.video_quality.union(labels.video_quality);
                }
                let cluster = VMRankerCluster::parse(&query.params.get(VMRankerClusterId));
                let request = shape.build(query, candidates, &scored, &topics, &labels);
                record_request(&cluster);
                if shape.sends_dpp_history()
                    && query.has_cached_posts
                    && !has_recent_served_response(query)
                {
                    record_dpp_history_stale_cached();
                }
                let want_cached_critic = query.reuses_cached_scores()
                    && query.params.get(EnableRankerVmRank)
                    && query.params.get(EnableCachedCritic)
                    && query.params.get(PageDecodeEta) > 0.0;
                let cached_resp = if want_cached_critic {
                    match (
                        &self.phoenix_dispatch,
                        query.cached_critic_blob.as_ref().filter(|b| !b.is_empty()),
                    ) {
                        (Some(dispatch), Some(blob)) => {
                            self.rank_with_cached_critic(dispatch, query, cluster, &request, blob)
                                .await
                        }
                        _ => {
                            record_ranker_vm_rank("cached_blob_miss");
                            None
                        }
                    }
                } else {
                    None
                };
                match cached_resp {
                    Some(resp) => resp,
                    None => match self.rank(query, cluster, request).await {
                        Ok(resp) => resp,
                        Err(msg) => {
                            tracing::warn!(error = %msg, "VMRanker rank failed; serving local weighted scores");
                            record_fallback("rpc_error", candidates.len());
                            return scored.into_iter().map(Ok).collect();
                        }
                    },
                }
            }
        };

        let mut returned: FxHashMap<u64, RankedCandidate> = response
            .candidates
            .into_iter()
            .map(|sc| (sc.tweet_id, sc))
            .collect();

        let mut missing = 0;
        for (c, out) in candidates.iter().zip(scored.iter_mut()) {
            match returned.remove(&c.tweet_id) {
                Some(sc) => {
                    out.score = Some(sc.score);
                    out.weighted_score = sc.weighted_score.or(out.weighted_score);
                    out.top_heads = sc
                        .top_heads
                        .into_iter()
                        .map(|h| (h.head, h.contribution, h.share))
                        .collect();
                }
                None => missing += 1,
            }
        }
        if missing > 0 {
            record_fallback("missing_candidate", missing);
        }
        scored.into_iter().map(Ok).collect()
    }

    fn update(&self, candidate: &mut PostCandidate, scored: PostCandidate) {
        candidate.weighted_score = scored.weighted_score;
        candidate.score = scored.score;
        candidate.cold_start_lift_to_rank = scored.cold_start_lift_to_rank;
        candidate.negative_sentiment = scored.negative_sentiment;
        candidate.video_quality = scored.video_quality;
        candidate.slate_context = scored.slate_context;
        candidate.top_heads = scored.top_heads;
    }
}

fn slate_contexts(
    query: &ScoredPostsQuery,
    candidates: &[PostCandidate],
) -> Option<Vec<SlateContext>> {
    let served: Option<Vec<SlateContext>> = candidates
        .iter()
        .map(|c| c.served_slate_context.as_deref().copied())
        .collect();
    served.or_else(|| {
        query
            .reuses_cached_scores()
            .then(|| {
                candidates
                    .iter()
                    .map(|c| c.slate_context.as_deref().copied())
                    .collect()
            })
            .flatten()
    })
}

fn record_request(cluster: &VMRankerCluster) {
    if let Some(receiver) = global_stats_receiver() {
        receiver.incr(
            &format!("{METRIC_PREFIX}.request"),
            &[("vm_cluster", &format!("{cluster:?}"))],
            1,
        );
    }
}

fn has_recent_served_response(query: &ScoredPostsQuery) -> bool {
    let cutoff_ms = query.request_time_ms - REDIS_TTL_SECONDS as i64 * 1_000;
    query
        .served_history
        .iter()
        .any(|response| response.served_time_ms.is_some_and(|t| t > cutoff_ms))
}

fn record_dpp_history_stale_cached() {
    if let Some(receiver) = global_stats_receiver() {
        receiver.incr(&format!("{METRIC_PREFIX}.dpp_history_stale_cached"), &[], 1);
    }
}

fn record_post_topics(outcome: &str) {
    if let Some(receiver) = global_stats_receiver() {
        receiver.incr(
            &format!("{METRIC_PREFIX}.post_topics"),
            &[("outcome", outcome)],
            1,
        );
    }
}

fn record_fallback(reason: &str, candidate_count: usize) {
    if let Some(receiver) = global_stats_receiver() {
        receiver.incr(
            &format!("{METRIC_PREFIX}.local_score_fallback"),
            &[("reason", reason)],
            candidate_count as u64,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::candidate::ContentMedia;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use tonic::Status;
    use xai_candidate_pipeline::component_library::clients::MockStratoClient;
    use xai_feature_switches::{AuthorRulesEvaluator, FeatureSwitches, RecipientBuilder};
    use xai_safety_label_store_client::SafetyLabelsBatch;
    use xai_vm_ranker_proto::experiment::CandidatePayload;
    use xai_x_thrift::tweet_safety_label::{SafetyLabel, SafetyLabelType};

    #[derive(Default)]
    struct Ranker {
        requests: Mutex<Vec<RankRequest>>,
    }

    #[async_trait]
    impl VMRankerClient for Ranker {
        async fn rank(
            &self,
            _cluster: VMRankerCluster,
            request: RankRequest,
        ) -> Result<RankResponse, Status> {
            self.requests.lock().unwrap().push(request);
            Ok(RankResponse::default())
        }
    }

    #[derive(Default)]
    struct Labels {
        lookups: Mutex<Vec<Vec<u64>>>,
    }

    #[async_trait]
    impl TweetSafetyLabelClient for Labels {
        async fn get_safety_labels(
            &self,
            tweet_ids: Vec<u64>,
        ) -> Result<SafetyLabelsBatch, Status> {
            let labeled = |types: &[SafetyLabelType]| {
                types
                    .iter()
                    .map(|label| (*label, SafetyLabel::default()))
                    .collect()
            };
            let mut labels = HashMap::from([
                (
                    1,
                    labeled(&[
                        SafetyLabelType::NEGATIVE_SENTIMENT,
                        SafetyLabelType::VIDEO_NOT_HIGH_RES,
                    ]),
                ),
                (
                    2,
                    labeled(&[
                        SafetyLabelType::VIDEO_HAS_THIRD_PARTY_WATERMARK,
                        SafetyLabelType::VIDEO_NOT_HIGH_RES,
                    ]),
                ),
                (
                    4,
                    labeled(&[
                        SafetyLabelType::NEGATIVE_SENTIMENT,
                        SafetyLabelType::VIDEO_STATIC_OR_NEAR_STATIC,
                    ]),
                ),
                (5, labeled(&[SafetyLabelType::NEGATIVE_SENTIMENT])),
            ]);
            labels.retain(|id, _| tweet_ids.contains(id));
            self.lookups.lock().unwrap().push(tweet_ids);
            Ok(SafetyLabelsBatch {
                labels,
                failures: HashMap::new(),
            })
        }
    }

    fn query(has_cached_posts: bool) -> ScoredPostsQuery {
        let fs = FeatureSwitches::new(vec![]).unwrap();
        let mut results = fs.match_recipient(&RecipientBuilder::new().build());
        for (key, value) in [
            (
                "rust_home_mixer_vm_ranker_send_engagement_ineligible",
                "true",
            ),
            ("rust_home_mixer_engagement_labels_max_candidates", "5"),
            ("rust_home_mixer_value_model_mode", "weighted"),
            ("rust_home_mixer_vm_ranker_send_pacing_inputs", "false"),
            ("rust_home_mixer_vm_ranker_send_post_topics", "false"),
        ] {
            results.override_fs(key.to_string(), value);
        }
        ScoredPostsQuery {
            params: results.into(),
            has_cached_posts,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn post_labels_are_sent_and_kept_on_cached_posts() {
        let (ranker, labels) = (Arc::new(Ranker::default()), Arc::new(Labels::default()));
        let scorer = VMRanker {
            client: ranker.clone(),
            xds_client: None,
            phoenix_dispatch: None,
            author_cold_start: AuthorColdStart {
                author_rules: Arc::new(AuthorRulesEvaluator::new(Arc::new(
                    FeatureSwitches::new(vec![]).unwrap(),
                ))),
            },
            strato_client: Arc::new(MockStratoClient::default()),
            safety_label_client: labels.clone(),
        };
        let sent = || -> Vec<(bool, [bool; 3])> {
            let requests = ranker.requests.lock().unwrap();
            let last = requests.last().unwrap();
            last.candidates
                .iter()
                .map(|c| {
                    let payload = CandidatePayload::decode(c.experiment_payload.as_ref()).unwrap();
                    (
                        payload.negative_sentiment,
                        [
                            payload.video_third_party_watermark,
                            payload.video_static_or_near_static,
                            payload.video_not_high_res,
                        ],
                    )
                })
                .collect()
        };
        let labeled = [
            (true, [false, false, true]),
            (true, [false, false, true]),
            (false, [false, true, false]),
            (false, [false, true, false]),
            (false, [false, true, false]),
            (false, [true, false, true]),
            (false, [false; 3]),
        ];
        let post = |tweet_id, reposted_post_id, pasted_media_post_ids| PostCandidate {
            tweet_id,
            retweeted_tweet_id: reposted_post_id,
            content_media: Some(ContentMedia {
                source_post_ids: pasted_media_post_ids,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut candidates = vec![
            post(10, Some(1), vec![]),
            post(12, Some(1), vec![]),
            post(3, None, vec![4]),
            post(11, Some(6), vec![4]),
            post(13, Some(6), vec![4]),
            post(2, None, vec![]),
            post(5, None, vec![]),
        ];

        let scored = scorer.score(&query(false), &candidates).await;
        for (candidate, scored) in candidates.iter_mut().zip(scored) {
            scorer.update(candidate, scored.unwrap());
        }
        assert_eq!(sent(), labeled);

        let cached: Vec<PostCandidate> =
            serde_json::from_slice(&serde_json::to_vec(&candidates).unwrap()).unwrap();
        scorer.score(&query(true), &cached).await;
        assert_eq!(sent(), labeled);
        assert_eq!(*labels.lookups.lock().unwrap(), [[1, 3, 4, 6, 2]]);
    }

    #[tokio::test]
    async fn propagates_quoted_promotes_shares_behind_feature_flag() {
        use xai_safety_label_store_client::InMemoryTweetSafetyLabelClient;

        let make_query = |propagate_quoted: bool| {
            let fs = FeatureSwitches::new(vec![]).unwrap();
            let mut results = fs.match_recipient(&RecipientBuilder::new().build());
            for (key, value) in [
                (
                    "rust_home_mixer_vm_ranker_send_engagement_ineligible",
                    "true",
                ),
                (
                    "rust_home_mixer_vm_ranker_propagate_quoted_promotes_shares",
                    if propagate_quoted { "true" } else { "false" },
                ),
                ("rust_home_mixer_engagement_labels_max_candidates", "20"),
                ("rust_home_mixer_value_model_mode", "weighted"),
                ("rust_home_mixer_vm_ranker_send_pacing_inputs", "false"),
                ("rust_home_mixer_vm_ranker_send_post_topics", "false"),
            ] {
                results.override_fs(key.to_string(), value);
            }
            ScoredPostsQuery {
                params: results.into(),
                ..Default::default()
            }
        };

        let label_client = Arc::new(
            InMemoryTweetSafetyLabelClient::new()
                .with_tweet_labels(
                    100,
                    [
                        SafetyLabelType::PROMOTES_SHARES,
                        SafetyLabelType::PROMOTES_CLICKS,
                        SafetyLabelType::VIDEO_NOT_HIGH_RES,
                    ],
                )
                .with_tweet_labels(
                    200,
                    [
                        SafetyLabelType::PROMOTES_CLICKS,
                        SafetyLabelType::NEGATIVE_SENTIMENT,
                    ],
                )
                .with_tweet_labels(
                    300,
                    [
                        SafetyLabelType::PROMOTES_REPLIES,
                        SafetyLabelType::NEGATIVE_SENTIMENT,
                    ],
                ),
        );

        let candidates = vec![
            PostCandidate {
                tweet_id: 100,
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 101,
                retweeted_tweet_id: Some(100),
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 300,
                quoted_tweet_id: Some(100),
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 301,
                quoted_tweet_id: Some(200),
                ..Default::default()
            },
        ];

        let decode_flags = |ranker: &Ranker| -> Vec<(bool, bool, bool, bool, bool)> {
            let requests = ranker.requests.lock().unwrap();
            let last = requests.last().unwrap();
            last.candidates
                .iter()
                .map(|c| {
                    if c.experiment_payload.is_empty() {
                        return (false, false, false, false, false);
                    }
                    let p = CandidatePayload::decode(c.experiment_payload.as_ref()).unwrap();
                    (
                        p.reply_ineligible,
                        p.share_ineligible,
                        p.click_ineligible,
                        p.negative_sentiment,
                        p.video_not_high_res,
                    )
                })
                .collect()
        };

        let ranker_on = Arc::new(Ranker::default());
        let scorer_on = VMRanker {
            client: ranker_on.clone(),
            xds_client: None,
            phoenix_dispatch: None,
            author_cold_start: AuthorColdStart {
                author_rules: Arc::new(AuthorRulesEvaluator::new(Arc::new(
                    FeatureSwitches::new(vec![]).unwrap(),
                ))),
            },
            strato_client: Arc::new(MockStratoClient::default()),
            safety_label_client: label_client.clone(),
        };
        scorer_on.score(&make_query(true), &candidates).await;
        assert_eq!(
            decode_flags(&ranker_on),
            vec![
                (false, true, true, false, true),
                (false, true, true, false, true),
                (true, true, false, true, false),
                (false, false, false, false, false),
            ]
        );
        assert_eq!(
            label_client.presence_tweet_ids(),
            vec![vec![100, 300, 301, 200]]
        );

        let ranker_off = Arc::new(Ranker::default());
        let scorer_off = VMRanker {
            client: ranker_off.clone(),
            xds_client: None,
            phoenix_dispatch: None,
            author_cold_start: AuthorColdStart {
                author_rules: Arc::new(AuthorRulesEvaluator::new(Arc::new(
                    FeatureSwitches::new(vec![]).unwrap(),
                ))),
            },
            strato_client: Arc::new(MockStratoClient::default()),
            safety_label_client: label_client.clone(),
        };
        scorer_off.score(&make_query(false), &candidates).await;
        assert_eq!(
            decode_flags(&ranker_off),
            vec![
                (false, true, true, false, true),
                (false, true, true, false, true),
                (true, false, false, true, false),
                (false, false, false, false, false),
            ]
        );
        assert_eq!(
            label_client.presence_tweet_ids(),
            vec![vec![100, 300, 301, 200], vec![100, 300, 301]]
        );
    }

    #[tokio::test]
    async fn quoted_lookups_do_not_displace_primary_candidate_labels() {
        use xai_safety_label_store_client::InMemoryTweetSafetyLabelClient;

        let fs = FeatureSwitches::new(vec![]).unwrap();
        let mut results = fs.match_recipient(&RecipientBuilder::new().build());
        for (key, value) in [
            (
                "rust_home_mixer_vm_ranker_send_engagement_ineligible",
                "true",
            ),
            (
                "rust_home_mixer_vm_ranker_propagate_quoted_promotes_shares",
                "true",
            ),
            ("rust_home_mixer_engagement_labels_max_candidates", "2"),
            ("rust_home_mixer_value_model_mode", "weighted"),
            ("rust_home_mixer_vm_ranker_send_pacing_inputs", "false"),
            ("rust_home_mixer_vm_ranker_send_post_topics", "false"),
        ] {
            results.override_fs(key.to_string(), value);
        }
        let query = ScoredPostsQuery {
            params: results.into(),
            ..Default::default()
        };

        let label_client = Arc::new(
            InMemoryTweetSafetyLabelClient::new()
                .with_tweet_labels(100, [SafetyLabelType::PROMOTES_SHARES])
                .with_tweet_labels(202, [SafetyLabelType::PROMOTES_REPLIES]),
        );
        let candidates = vec![
            PostCandidate {
                tweet_id: 201,
                quoted_tweet_id: Some(100),
                phoenix_scores: crate::models::candidate::PhoenixScores {
                    favorite_score: Some(0.9),
                    ..Default::default()
                },
                ..Default::default()
            },
            PostCandidate {
                tweet_id: 202,
                phoenix_scores: crate::models::candidate::PhoenixScores {
                    favorite_score: Some(0.5),
                    ..Default::default()
                },
                ..Default::default()
            },
        ];

        let ranker = Arc::new(Ranker::default());
        let scorer = VMRanker {
            client: ranker.clone(),
            xds_client: None,
            phoenix_dispatch: None,
            author_cold_start: AuthorColdStart {
                author_rules: Arc::new(AuthorRulesEvaluator::new(Arc::new(
                    FeatureSwitches::new(vec![]).unwrap(),
                ))),
            },
            strato_client: Arc::new(MockStratoClient::default()),
            safety_label_client: label_client.clone(),
        };
        scorer.score(&query, &candidates).await;

        let requests = ranker.requests.lock().unwrap();
        let last = requests.last().unwrap();
        let p0 = CandidatePayload::decode(last.candidates[0].experiment_payload.as_ref()).unwrap();
        let p1 = CandidatePayload::decode(last.candidates[1].experiment_payload.as_ref()).unwrap();
        assert!(p0.share_ineligible);
        assert!(p1.reply_ineligible);
        assert_eq!(label_client.presence_tweet_ids(), vec![vec![201, 202, 100]]);
    }
}
