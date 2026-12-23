use crate::models::candidate::{CandidateHelpers, PostCandidate, RetrievalSource};
use crate::models::query::ScoredPostsQuery;
use crate::params::{
    EnableUserSignupTime, PhoenixAuthorCountsClusters, PhoenixExperimentOverrides,
    PhoenixRankerFollowedUsersSize, PhoenixRequestCacheFollowedUsersSize, PhoenixScoresResultSize,
    RerankerHeadTag,
};
use crate::util::post_engagers::set_post_engagers;
use crate::util::shadow::shadow_followed_users_size_for_cluster;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};
use tracing::warn;
use xai_candidate_pipeline::component_library::clients::phoenix_prediction_client::{
    PhoenixCluster, TOP_LOG_PROBS_NUM,
};
use xai_candidate_pipeline::component_library::clients::phoenix_retrieval_client::PhoenixRetrievalCluster;
use xai_candidate_pipeline::component_library::utils::client_utils::{
    feed_cursor_direction, RequestContext,
};
use xai_geo_ip::zip_to_dma_code;
use xai_home_mixer_proto as pb;
use xai_recsys_proto::{
    country_code_string_to_enum, CandidateSet, ClientContext, DeviceFeature, FeedRequestContext,
    FollowedUsers, PredictNextActionsRequest, ProductSurface, RetrieveTopKCandidatesResponse,
    TweetInfo, UserContext,
};
use xai_stats_receiver::global_stats_receiver;

const PHOENIX_CLIENT_MAX_CANDIDATES: usize = 2800;
const RETRIEVAL_VALUE_MODEL_WEIGHTS_METRIC: &str = "PhoenixRetrieval.ValueModelWeights";
const COUNT_INPUTS_METRIC: &str = "PhoenixRequest.count_inputs";
const MAX_CACHED_VALUE_MODEL_WEIGHTS: usize = 64;

type ParsedValueModelWeights = Option<Arc<HashMap<String, f32>>>;

static VALUE_MODEL_WEIGHTS: LazyLock<RwLock<HashMap<String, ParsedValueModelWeights>>> =
    LazyLock::new(Default::default);

pub fn candidates_from_retrieval_response(
    response: RetrieveTopKCandidatesResponse,
    served_type_for_dataset: impl Fn(u32) -> pb::ServedType,
    cluster: PhoenixRetrievalCluster,
) -> Vec<PostCandidate> {
    let scored: Vec<RetrievedPost> = response
        .top_k_candidates
        .into_iter()
        .flat_map(|scored_candidates| scored_candidates.candidates)
        .filter_map(|scored_candidate| {
            let served_type = served_type_for_dataset(scored_candidate.dataset_type);
            scored_candidate.candidate.map(|tweet_info| RetrievedPost {
                tweet_id: tweet_info.tweet_id,
                author_id: tweet_info.author_id,
                in_reply_to_tweet_id: tweet_info.in_reply_to_tweet_id,
                retweeted_tweet_id: tweet_info.retweeted_tweet_id,
                score: scored_candidate.score,
                served_type,
            })
        })
        .collect();
    let positions = positions_within_served_type(&scored);

    scored
        .into_iter()
        .zip(positions)
        .map(|(post, position)| PostCandidate {
            tweet_id: post.tweet_id,
            author_id: post.author_id,
            in_reply_to_tweet_id: (post.in_reply_to_tweet_id != 0)
                .then_some(post.in_reply_to_tweet_id),
            retweeted_tweet_id: (post.retweeted_tweet_id != 0).then_some(post.retweeted_tweet_id),
            retrieval_sources: vec![RetrievalSource {
                served_type: post.served_type,
                cluster: Some(cluster),
                score: Some(post.score),
                position: Some(position),
            }],
            served_type: Some(post.served_type),
            ..Default::default()
        })
        .collect()
}

struct RetrievedPost {
    tweet_id: u64,
    author_id: u64,
    in_reply_to_tweet_id: u64,
    retweeted_tweet_id: u64,
    score: f32,
    served_type: pb::ServedType,
}

fn positions_within_served_type(scored: &[RetrievedPost]) -> Vec<u32> {
    let mut order: Vec<usize> = (0..scored.len()).collect();
    order.sort_by(|&a, &b| scored[b].score.total_cmp(&scored[a].score));
    let mut next = FxHashMap::default();
    let mut positions = vec![0; scored.len()];
    for idx in order {
        let position = next.entry(scored[idx].served_type).or_insert(0);
        *position += 1;
        positions[idx] = *position;
    }
    positions
}

pub fn build_client_context(query: &ScoredPostsQuery) -> Option<ClientContext> {
    if query.user_id == 0 {
        return None;
    }

    Some(ClientContext {
        user_id: query.user_id as i64,
        app_id: query.client_app_id as i64,
        country_code: query.country_code.clone(),
        language_code: query.language_code.clone(),
        user_roles: query.user_roles.clone(),
        ip_address: query.ip_address.clone(),
        client_version: query.client_version.clone(),
        battery_level: query.device_state.battery_level,
        is_charging: query.device_state.is_charging,
        brightness_level: query.device_state.brightness_level,
        video_muted: query.device_state.video_muted,
        volume_level: query.device_state.volume_level,
        audio_route: query.device_state.audio_route.clone(),
        curr_session_time: query.device_state.curr_session_time,
        curr_session_depth: query.device_state.curr_session_depth,
        prev_session_gap: query.device_state.prev_session_gap,
        ..Default::default()
    })
}

pub fn build_user_context(query: &ScoredPostsQuery) -> Option<UserContext> {
    Some(UserContext {
        user_age_bracket: query
            .user_demographics
            .as_ref()
            .map(|d| d.user_age_bracket)
            .unwrap_or(0),
        user_gender: query
            .user_demographics
            .as_ref()
            .map(|d| d.user_gender)
            .unwrap_or(0),
        user_state: query
            .user_demographics
            .as_ref()
            .map(|d| d.user_state)
            .unwrap_or(0),
        user_age_in_years: query.user_age_in_years.unwrap_or(0),
        user_inferred_gender: query.user_inferred_gender.map(|v| v as i32).unwrap_or(0),
        user_inferred_gender_score: query.user_inferred_gender_score.unwrap_or(0.0),
        followed_grok_topics: query
            .followed_grok_topics
            .map(|t| t.to_vec())
            .unwrap_or_default(),
        followed_starter_packs: query
            .followed_starter_packs
            .map(|p| p.to_vec())
            .unwrap_or_default(),
        user_longitude: query
            .ip_location
            .as_ref()
            .and_then(|l| l.longitude)
            .unwrap_or(0.0) as f32,
        user_latitude: query
            .ip_location
            .as_ref()
            .and_then(|l| l.latitude)
            .unwrap_or(0.0) as f32,
        user_dma_code: zip_to_dma_code(
            query
                .ip_location
                .as_ref()
                .and_then(|l| l.zip_code.as_deref()),
        ) as i32,
        user_installed_apps: query.user_installed_apps.clone().unwrap_or_default(),
        recent_search_queries: query.recent_search_queries.clone(),
        user_account_age_secs: if query.params.get(EnableUserSignupTime) {
            query
                .user_created_at_msec
                .filter(|&created_at_msec| created_at_msec > 0)
                .map(|created_at_msec| (query.request_time_ms - created_at_msec).max(0) / 1000)
        } else {
            None
        },
        ..Default::default()
    })
}

pub fn build_device_feature(query: &ScoredPostsQuery) -> DeviceFeature {
    DeviceFeature {
        engaging_ip_country_code: country_code_string_to_enum(query.country_code.as_ref()) as i32,
        device_network_type: query.device_network_type as i32,
        timezone: query.time_zone as i32,
        ip_address: query.ip_address.clone(),
    }
}

fn followed_user_ids(query: &ScoredPostsQuery) -> FxHashSet<u64> {
    query
        .user_features
        .followed_user_ids
        .iter()
        .copied()
        .map(|id| id as u64)
        .collect()
}

fn mix_viewer_account(viewer_id: u64, account_id: u64) -> u64 {
    let mut z = viewer_id ^ account_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn sample_followed_users(
    followed: impl IntoIterator<Item = u64>,
    size: usize,
    viewer_id: u64,
) -> FollowedUsers {
    let mut keyed: Vec<(u64, u64)> = followed
        .into_iter()
        .filter(|&id| id != 0 && id != viewer_id)
        .map(|id| (mix_viewer_account(viewer_id, id), id))
        .collect();
    let total = u32::try_from(keyed.len()).unwrap_or(u32::MAX);
    if keyed.len() > size {
        keyed.select_nth_unstable(size);
        keyed.truncate(size);
    }
    keyed.sort_unstable();
    FollowedUsers {
        user_ids: keyed.into_iter().map(|(_, id)| id).collect(),
        total,
    }
}

pub fn request_cache_followed_users(query: &ScoredPostsQuery) -> Option<FollowedUsers> {
    followed_users_of_size(
        query,
        query.params.get(PhoenixRequestCacheFollowedUsersSize),
    )
}

fn ranker_followed_users(query: &ScoredPostsQuery) -> Option<FollowedUsers> {
    followed_users_of_size(query, query.params.get(PhoenixRankerFollowedUsersSize))
}

pub fn set_shadow_followed_users(
    request: &mut PredictNextActionsRequest,
    query: &ScoredPostsQuery,
    cluster: PhoenixCluster,
) {
    let Some(size) = shadow_followed_users_size_for_cluster(&query.params, cluster) else {
        return;
    };
    if let Some(user_context) = request.user_context.as_mut() {
        user_context.followed_users = followed_users_of_size(query, size);
    }
}

pub fn author_counts_for(query: &ScoredPostsQuery, cluster: PhoenixCluster) -> bool {
    let name: &'static str = cluster.into();
    let sent = query
        .params
        .get(PhoenixAuthorCountsClusters)
        .iter()
        .any(|c| c.trim() == name);
    if let Some(receiver) = global_stats_receiver() {
        let author = if sent { "sent" } else { "omitted" };
        receiver.incr(
            COUNT_INPUTS_METRIC,
            &[("phoenix_cluster", name), ("author", author)],
            1,
        );
    }
    sent
}

fn followed_users_of_size(query: &ScoredPostsQuery, size: usize) -> Option<FollowedUsers> {
    let followed = &query.user_features.followed_user_ids;
    let known = query.followed_user_ids_hydrated || !followed.is_empty();
    if size == 0 || !known {
        return None;
    }
    Some(sample_followed_users(
        followed.iter().map(|&id| id as u64),
        size,
        query.user_id,
    ))
}

fn candidate_to_tweet_info(
    c: &PostCandidate,
    query: &ScoredPostsQuery,
    followed_ids: &FxHashSet<u64>,
    serve_time_ms: i64,
    author_counts: bool,
) -> xai_recsys_proto::TweetInfo {
    let is_followed = followed_ids.contains(&c.get_original_author_id())
        || c.get_original_author_id() == query.user_id;
    let mut tweet_info = c.as_tweet_info(is_followed, author_counts);
    if let Some(record) = &c.post_engagers {
        set_post_engagers(&mut tweet_info, record, query.user_id, serve_time_ms);
    }
    tweet_info
}

fn max_request_candidates(query: &ScoredPostsQuery) -> usize {
    PHOENIX_CLIENT_MAX_CANDIDATES.max(query.params.get(PhoenixScoresResultSize) as usize)
}

pub fn build_tweet_infos(
    query: &ScoredPostsQuery,
    candidates: &[PostCandidate],
    serve_time_ms: i64,
    author_counts: bool,
) -> Vec<xai_recsys_proto::TweetInfo> {
    let followed_ids = followed_user_ids(query);
    candidates
        .iter()
        .take(max_request_candidates(query))
        .map(|c| candidate_to_tweet_info(c, query, &followed_ids, serve_time_ms, author_counts))
        .collect()
}

pub fn build_request_without_sequence_and_candidates(
    query: &ScoredPostsQuery,
    product_surface: ProductSurface,
) -> PredictNextActionsRequest {
    let candidate_set = CandidateSet {
        user_id: query.user_id,
        product_surface: product_surface as i32,
        device_feature: Some(build_device_feature(query)),
        ..Default::default()
    };
    PredictNextActionsRequest {
        candidate_sets: vec![candidate_set],
        return_logprob: true,
        top_logprobs_num: TOP_LOG_PROBS_NUM,
        return_backbone_scores: query.return_backbone_scores,
        client_context: build_client_context(query),
        user_context: build_user_context(query),
        metadata: query.request_id.to_string(),
        experiment_overrides: parse_experiment_overrides(
            &query.params.get(PhoenixExperimentOverrides),
        ),
        feed_request_context: FeedRequestContext::from(RequestContext::parse(
            &query.request_context,
        )) as i32,
        feed_cursor_direction: feed_cursor_direction(query.cursor.as_ref()) as i32,
        ..Default::default()
    }
}

pub fn parse_experiment_overrides(spec: &str) -> std::collections::HashMap<String, String> {
    spec.split(';')
        .filter_map(|kv| {
            let (k, v) = kv.split_once('=')?;
            let (k, v) = (k.trim(), v.trim());
            (!k.is_empty()).then(|| (k.to_string(), v.to_string()))
        })
        .collect()
}

pub fn retrieval_value_model_weights(spec: &str) -> HashMap<String, f32> {
    if spec.is_empty() {
        return HashMap::new();
    }
    let parsed = cached_value_model_weights(spec);
    if let Some(receiver) = global_stats_receiver() {
        let result = if parsed.is_some() { "sent" } else { "invalid" };
        receiver.incr(
            RETRIEVAL_VALUE_MODEL_WEIGHTS_METRIC,
            &[("result", result)],
            1,
        );
    }
    parsed
        .map(|weights| weights.as_ref().clone())
        .unwrap_or_default()
}

fn cached_value_model_weights(spec: &str) -> ParsedValueModelWeights {
    if let Some(parsed) = VALUE_MODEL_WEIGHTS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(spec)
    {
        return parsed.clone();
    }
    let parsed = parse_value_model_weights(spec)
        .inspect_err(|e| {
            warn!("rust_home_mixer_retrieval_value_model_weights {spec:?} is not sent: {e}")
        })
        .ok()
        .map(Arc::new);
    let mut cache = VALUE_MODEL_WEIGHTS
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if cache.len() >= MAX_CACHED_VALUE_MODEL_WEIGHTS {
        cache.clear();
    }
    cache.insert(spec.to_string(), parsed.clone());
    parsed
}

pub fn parse_value_model_weights(spec: &str) -> Result<HashMap<String, f32>, String> {
    let weights: HashMap<String, f64> = serde_json::from_str(spec).map_err(|e| e.to_string())?;
    weights
        .into_iter()
        .map(|(name, weight)| {
            let weight = weight as f32;
            if weight.is_finite() {
                Ok((name, weight))
            } else {
                Err(format!("weight of {name:?} is not a finite f32"))
            }
        })
        .collect()
}

pub fn build_prediction_request(
    query: &ScoredPostsQuery,
    candidates: &[PostCandidate],
    product_surface: ProductSurface,
    serve_time_ms: i64,
    author_counts: bool,
) -> PredictNextActionsRequest {
    let mut request = build_request_without_sequence_and_candidates(query, product_surface);
    request.return_candidate_tweet_id_only = true;
    if let Some(user_context) = request.user_context.as_mut() {
        user_context.followed_users = ranker_followed_users(query);
    }
    request.candidate_sets[0].candidates =
        build_tweet_infos(query, candidates, serve_time_ms, author_counts);
    let mut sequence = query.scoring_sequence.clone().unwrap_or_default();
    sequence.reranker_head_tag = Some(query.params.get(RerankerHeadTag) as u32);
    request.sequences = vec![sequence];
    request.columnar_sequences = query.columnar_scoring_sequence.iter().cloned().collect();
    request
}

pub fn build_immersive_prediction_request(
    query: &ScoredPostsQuery,
    candidates: &[&PostCandidate],
) -> PredictNextActionsRequest {
    let mut request =
        build_request_without_sequence_and_candidates(query, ProductSurface::GalleryPage);
    request.return_backbone_scores = false;
    request.return_candidate_tweet_id_only = true;
    let followed_ids = followed_user_ids(query);
    request.candidate_sets[0].candidates = candidates
        .iter()
        .map(|candidate| {
            let tweet_info = candidate_to_tweet_info(
                candidate,
                query,
                &followed_ids,
                query.request_time_ms,
                true,
            );
            TweetInfo {
                first_video_duration_ms: tweet_info.min_video_duration_ms,
                ..tweet_info
            }
        })
        .collect();
    request.columnar_sequences = query
        .immersive_columnar_scoring_sequence
        .iter()
        .cloned()
        .collect();
    request
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_recsys_proto::{AuthorInfo, ScoredCandidate, ScoredCandidates, TweetBoolFeatures};

    fn query() -> ScoredPostsQuery {
        ScoredPostsQuery {
            user_id: 42,
            ..Default::default()
        }
    }

    fn candidate(tweet_id: u64) -> PostCandidate {
        PostCandidate {
            tweet_id,
            author_id: 7,
            ..Default::default()
        }
    }

    #[test]
    fn prediction_request_asks_for_tweet_id_only_candidates() {
        let request = build_prediction_request(
            &query(),
            &[candidate(1)],
            ProductSurface::HomeTimelineRanking,
            0,
            true,
        );
        assert!(request.return_candidate_tweet_id_only);
    }

    fn query_with_scores_result_size(size: &str) -> ScoredPostsQuery {
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "rust_home_mixer_phoenix_scores_result_size".to_string(),
            size,
        );
        ScoredPostsQuery {
            params: results.into(),
            ..query()
        }
    }

    fn sent_candidates(query: &ScoredPostsQuery, pool: u64) -> usize {
        let candidates: Vec<PostCandidate> = (1..=pool).map(candidate).collect();
        build_prediction_request(
            query,
            &candidates,
            ProductSurface::HomeTimelineRanking,
            0,
            true,
        )
        .candidate_sets[0]
            .candidates
            .len()
    }

    #[test]
    fn prediction_request_carries_at_most_2800_candidates_by_default() {
        assert_eq!(sent_candidates(&query(), 5_000), 2_800);
        assert_eq!(sent_candidates(&query(), 2_000), 2_000);
    }

    #[test]
    fn a_higher_scores_result_size_raises_the_request_candidate_limit() {
        let query = query_with_scores_result_size("4992");
        assert_eq!(sent_candidates(&query, 5_000), 4_992);
        assert_eq!(sent_candidates(&query, 3_500), 3_500);
    }

    #[test]
    fn a_lower_scores_result_size_leaves_the_request_candidate_limit_at_2800() {
        let query = query_with_scores_result_size("1024");
        assert_eq!(sent_candidates(&query, 5_000), 2_800);
    }

    #[test]
    fn ranker_request_carries_the_account_age_only_when_enabled() {
        let request_time_ms = 1_795_660_000_999;
        let created_at_msec = 1_142_974_214_000;
        for (flag, created, expected) in [
            ("true", Some(created_at_msec), Some(652_685_786)),
            ("false", Some(created_at_msec), None),
            ("true", None, None),
            ("true", Some(0), None),
            ("true", Some(request_time_ms + 5_000), Some(0)),
        ] {
            let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
            let mut results =
                fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
            results.override_fs("rust_home_mixer_enable_user_signup_time".to_string(), flag);
            let query = ScoredPostsQuery {
                user_created_at_msec: created,
                request_time_ms,
                params: results.into(),
                ..query()
            };
            let request = build_prediction_request(
                &query,
                &[candidate(1)],
                ProductSurface::HomeTimelineRanking,
                0,
                true,
            );
            let sent = request.user_context.unwrap().user_account_age_secs;
            assert_eq!(sent, expected, "switch {flag}, created {created:?}");
        }
    }

    const REQUEST_CACHE_SIZE: &str = "rust_home_mixer_phoenix_request_cache_followed_users_size";
    const RANKER_SIZE: &str = "rust_home_mixer_phoenix_ranker_followed_users_size";

    fn query_following(
        size: &str,
        followed_user_ids: Vec<i64>,
        followed_user_ids_hydrated: bool,
    ) -> ScoredPostsQuery {
        query_following_sized(
            &[(REQUEST_CACHE_SIZE, size), (RANKER_SIZE, "0")],
            followed_user_ids,
            followed_user_ids_hydrated,
        )
    }

    fn query_following_sized(
        sizes: &[(&str, &str)],
        followed_user_ids: Vec<i64>,
        followed_user_ids_hydrated: bool,
    ) -> ScoredPostsQuery {
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        for (name, size) in sizes {
            results.override_fs(name.to_string(), size);
        }
        ScoredPostsQuery {
            user_features: crate::models::user_features::UserFeatures {
                followed_user_ids,
                ..Default::default()
            },
            followed_user_ids_hydrated,
            params: results.into(),
            ..query()
        }
    }

    #[test]
    fn followed_users_that_fit_are_kept_whole_without_the_viewer_or_padding() {
        let sampled = sample_followed_users([0, 10, 1, 20], 16, 1);
        let mut ids = sampled.user_ids.clone();
        ids.sort_unstable();
        assert_eq!(ids, vec![10, 20]);
        assert_eq!(sampled.total, 2);
        assert!(sample_followed_users([], 16, 1).user_ids.is_empty());
    }

    #[test]
    fn followed_users_keep_the_hash_order_the_data_job_samples_by() {
        assert_eq!(
            sample_followed_users(2..=11, 10, 1).user_ids,
            vec![11, 3, 4, 8, 5, 2, 6, 9, 10, 7]
        );
    }

    #[test]
    fn followed_users_over_the_size_are_a_stable_uniform_sample_and_so_are_prefixes() {
        let followed: Vec<u64> = (2..=1001).collect();
        let sampled = sample_followed_users(followed.iter().copied(), 100, 1);
        assert_eq!(sampled.user_ids.len(), 100);
        assert_eq!(sampled.total, 1000);
        assert_eq!(
            sampled.user_ids[..10],
            sample_followed_users(followed.iter().copied(), 10, 1).user_ids
        );
        let reversed = sample_followed_users(followed.iter().rev().copied(), 100, 1);
        assert_eq!(sampled, reversed);
        let without_one = sample_followed_users(followed[1..].iter().copied(), 100, 1);
        let shared = without_one
            .user_ids
            .iter()
            .filter(|id| sampled.user_ids.contains(id))
            .count();
        assert!(shared >= 99, "{shared}");
        let older_half = sampled.user_ids.iter().filter(|&&id| id <= 501).count();
        assert!((35..=65).contains(&older_half), "{older_half}");
        assert_ne!(
            sampled.user_ids,
            sample_followed_users(followed.iter().copied(), 100, 2).user_ids
        );
    }

    #[test]
    fn request_cache_followed_users_are_sized_by_the_param_and_unset_only_when_unknown() {
        let followed = vec![7, 42, 8, 0, 9];
        let expected = sample_followed_users([7, 8, 9], 2, 42);
        assert_eq!(expected.user_ids.len(), 2);
        assert_eq!(expected.total, 3);
        assert_eq!(
            request_cache_followed_users(&query_following("2", followed.clone(), true)),
            Some(expected.clone())
        );
        assert_eq!(
            request_cache_followed_users(&query_following("2", followed.clone(), false)),
            Some(expected)
        );
        assert_eq!(
            request_cache_followed_users(&query_following("0", followed, true)),
            None
        );
        assert_eq!(
            request_cache_followed_users(&query_following("2", vec![], true)),
            Some(FollowedUsers::default())
        );
        assert_eq!(
            request_cache_followed_users(&query_following("2", vec![], false)),
            None
        );
    }

    #[test]
    fn request_without_sequence_and_candidates_never_carries_the_followed_users() {
        let query = query_following_sized(
            &[(REQUEST_CACHE_SIZE, "2"), (RANKER_SIZE, "2")],
            vec![7, 8, 9],
            true,
        );
        for product_surface in [
            ProductSurface::HomeTimelineRanking,
            ProductSurface::HomeTimelineRankedFollowing,
        ] {
            let request = build_request_without_sequence_and_candidates(&query, product_surface);
            assert_eq!(request.user_context.unwrap().followed_users, None);
        }
    }

    #[test]
    fn ranking_request_carries_the_followed_users_only_when_the_ranker_param_sizes_them() {
        let sent = |cache_size: &str, ranker_size: &str, followed: Vec<i64>, hydrated: bool| {
            let query = query_following_sized(
                &[(REQUEST_CACHE_SIZE, cache_size), (RANKER_SIZE, ranker_size)],
                followed,
                hydrated,
            );
            build_prediction_request(
                &query,
                &[candidate(1)],
                ProductSurface::HomeTimelineRanking,
                0,
                true,
            )
            .user_context
            .unwrap()
            .followed_users
        };
        let followed = vec![7, 42, 8, 0, 9];
        assert_eq!(sent("2", "0", followed.clone(), true), None);
        let expected = sample_followed_users([7, 8, 9], 2, 42);
        assert_eq!(expected.total, 3);
        assert_eq!(sent("0", "2", followed.clone(), true), Some(expected));
        let cached = request_cache_followed_users(&query_following_sized(
            &[(REQUEST_CACHE_SIZE, "3"), (RANKER_SIZE, "2")],
            followed.clone(),
            true,
        ))
        .unwrap();
        let ranked = sent("3", "2", followed, true).unwrap();
        assert_eq!(ranked.user_ids, cached.user_ids[..2]);
        assert_eq!(ranked.total, cached.total);
        assert_eq!(sent("0", "2", vec![], true), Some(FollowedUsers::default()));
        assert_eq!(sent("0", "2", vec![], false), None);
    }

    #[test]
    fn shadow_request_carries_the_followed_users_its_cluster_is_sized_for() {
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(RANKER_SIZE.to_string(), "0");
        results.override_value(
            "rust_home_mixer_shadow_traffic_phoenix_cluster_followed_users_sizes".to_string(),
            xai_feature_switches::Value::Array(vec![xai_feature_switches::Value::from(
                "Experiment29Fou:2",
            )]),
        );
        let query = ScoredPostsQuery {
            user_features: crate::models::user_features::UserFeatures {
                followed_user_ids: vec![7, 8, 9],
                ..Default::default()
            },
            followed_user_ids_hydrated: true,
            params: results.into(),
            ..query()
        };
        let sent = |cluster| {
            let mut request = build_prediction_request(
                &query,
                &[candidate(1)],
                ProductSurface::HomeTimelineRanking,
                0,
                true,
            );
            set_shadow_followed_users(&mut request, &query, cluster);
            request.user_context.unwrap().followed_users
        };
        assert_eq!(
            sent(PhoenixCluster::Experiment29Fou),
            Some(sample_followed_users([7, 8, 9], 2, 42))
        );
        assert_eq!(sent(PhoenixCluster::Experiment28Fou), None);
    }

    #[test]
    fn author_counts_reach_only_the_clusters_listed_for_them() {
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "rust_home_mixer_phoenix_author_counts_clusters".to_string(),
            r#"["Experiment12Fou", "Experiment5Fou"]"#,
        );
        let query = ScoredPostsQuery {
            params: results.into(),
            ..query()
        };
        let counted = PostCandidate {
            fav_count: Some(2),
            post_engagement_counts: Some(Arc::new(
                crate::models::candidate::PostEngagementCounts {
                    linger_lt10s_count: 3,
                    ..Default::default()
                },
            )),
            author_engagement_counts: Some(Arc::new(xai_recsys_proto::EngagementCounts {
                present: true,
                ..Default::default()
            })),
            ..candidate(1)
        };
        let sent = |cluster| {
            let request = build_prediction_request(
                &query,
                std::slice::from_ref(&counted),
                ProductSurface::HomeTimelineRanking,
                0,
                author_counts_for(&query, cluster),
            );
            let info = &request.candidate_sets[0].candidates[0];
            (
                info.fav_count,
                info.linger_lt10s_count,
                info.author_engagement_counts.is_some(),
            )
        };
        assert_eq!(sent(PhoenixCluster::Experiment12Fou), (2, 3, true));
        assert_eq!(sent(PhoenixCluster::Experiment5Fou), (2, 3, true));
        assert_eq!(sent(PhoenixCluster::Experiment1Fou), (2, 3, false));
    }

    #[test]
    fn immersive_prediction_request_asks_for_tweet_id_only_candidates() {
        let candidate = candidate(1);
        let request = build_immersive_prediction_request(&query(), &[&candidate]);
        assert!(request.return_candidate_tweet_id_only);
    }

    fn served(dataset_type: u32) -> pb::ServedType {
        if dataset_type == 0 {
            pb::ServedType::ForYouPhoenixRetrieval
        } else {
            pb::ServedType::ForYouPhoenixRetrievalCold
        }
    }

    fn tweet(id: u64, reply: u64, retweet: u64, dataset_type: u32, score: f32) -> ScoredCandidate {
        ScoredCandidate {
            candidate: Some(TweetInfo {
                tweet_id: id,
                author_id: id + 100,
                in_reply_to_tweet_id: reply,
                retweeted_tweet_id: retweet,
                fav_count: id * 3,
                ..Default::default()
            }),
            dataset_type,
            score,
            ..Default::default()
        }
    }

    #[test]
    fn retrieval_candidates_keep_order_fields_scores_and_served_type_positions() {
        let response = RetrieveTopKCandidatesResponse {
            encoded: None,
            top_k_candidates: vec![
                ScoredCandidates {
                    user_id: 1,
                    candidates: vec![
                        tweet(10, 0, 0, 0, 0.5),
                        tweet(11, 7, 0, 1, 0.9),
                        ScoredCandidate {
                            candidate: None,
                            dataset_type: 0,
                            score: 1.0,
                            ..Default::default()
                        },
                        tweet(12, 0, 99, 0, 0.7),
                    ],
                },
                ScoredCandidates {
                    user_id: 1,
                    candidates: vec![tweet(13, 0, 0, 1, 0.2), tweet(14, 0, 0, 0, 0.7)],
                },
            ],
        };
        let candidates = candidates_from_retrieval_response(
            response,
            served,
            PhoenixRetrievalCluster::Experiment1Fou,
        );
        let warm = pb::ServedType::ForYouPhoenixRetrieval;
        let cold = pb::ServedType::ForYouPhoenixRetrievalCold;
        let expected = [
            (10, None, None, warm, 0.5, 3),
            (11, Some(7), None, cold, 0.9, 1),
            (12, None, Some(99), warm, 0.7, 1),
            (13, None, None, cold, 0.2, 2),
            (14, None, None, warm, 0.7, 2),
        ];
        assert_eq!(candidates.len(), expected.len());
        for (candidate, (id, reply, retweet, served_type, score, position)) in
            candidates.iter().zip(expected)
        {
            assert_eq!(candidate.tweet_id, id);
            assert_eq!(candidate.author_id, id + 100);
            assert_eq!(candidate.in_reply_to_tweet_id, reply);
            assert_eq!(candidate.retweeted_tweet_id, retweet);
            assert_eq!(candidate.served_type, Some(served_type));
            assert_eq!(
                candidate.retrieval_sources,
                vec![RetrievalSource {
                    served_type,
                    cluster: Some(PhoenixRetrievalCluster::Experiment1Fou),
                    score: Some(score),
                    position: Some(position),
                }]
            );
            assert_eq!(candidate.fav_count, None);
        }
        assert!(candidates_from_retrieval_response(
            RetrieveTopKCandidatesResponse::default(),
            served,
            PhoenixRetrievalCluster::Experiment1Fou,
        )
        .is_empty());
    }

    fn response() -> RetrieveTopKCandidatesResponse {
        RetrieveTopKCandidatesResponse {
            encoded: None,
            top_k_candidates: vec![ScoredCandidates {
                user_id: 1,
                candidates: (0..3000u64)
                    .map(|i| ScoredCandidate {
                        candidate: Some(TweetInfo {
                            tweet_id: 1_000_000 + i,
                            author_id: 1000 + i % 600,
                            in_reply_to_tweet_id: if i % 7 == 3 { 2_000_000 + i } else { 0 },
                            retweeted_tweet_id: if i % 11 == 5 { 3_000_000 + i } else { 0 },
                            fav_count: i * 3,
                            retweet_count: i,
                            reply_count: i % 50,
                            view_count: i * 100,
                            author_info: Some(AuthorInfo {
                                author_id: 1000 + i % 600,
                                ..Default::default()
                            }),
                            tweet_bool_features: Some(TweetBoolFeatures {
                                has_media: i % 2 == 1,
                                ..Default::default()
                            }),
                            ..Default::default()
                        }),
                        dataset_type: (i % 3) as u32,
                        score: ((i * 7919) % 3000) as f32 / 3000.0,
                        ..Default::default()
                    })
                    .collect(),
            }],
        }
    }

    #[test]
    fn benchmark_candidates_from_retrieval_response_3000() {
        let template = response();
        let mut samples = Vec::with_capacity(50);
        for iteration in 0..55 {
            let input = template.clone();
            let start = std::time::Instant::now();
            let candidates = std::hint::black_box(candidates_from_retrieval_response(
                input,
                served,
                PhoenixRetrievalCluster::Experiment1Fou,
            ));
            let ns = start.elapsed().as_nanos();
            assert_eq!(candidates.len(), 3000);
            assert!(candidates
                .iter()
                .all(|c| c.retrieval_sources[0].position.is_some()));
            drop(candidates);
            if iteration >= 5 {
                samples.push(ns);
                println!("retrieval_conversion sample={} ns={ns}", iteration - 5);
            }
        }
        samples.sort_unstable();
        println!(
            "retrieval_conversion warmup=5 samples=50 median_ns={}",
            samples[samples.len() / 2]
        );
    }
}
