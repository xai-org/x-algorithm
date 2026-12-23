use crate::ads::drops::AdDrops;
use crate::models::candidate::PostCandidate;
use crate::models::engagement_signals::EngagementSignalsByType;
use crate::models::fs_recipient::FsRecipientInputs;
use crate::models::in_network_reply::{serialize_in_network_replies, InNetworkReplies};
use crate::models::user_features::UserFeatures;
use crate::params::{AdsOnlyTimelineViewerIds, EnableAdsOnlyTimeline};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};
use xai_candidate_pipeline::candidate_pipeline::PipelineQuery;
use xai_core_entities::entities::SubscriptionLevel;
use xai_decider::Decider;
use xai_feature_switches::Params;
use xai_recsys_proto::gender_prediction::InferredGenderLabel;
use xai_recsys_proto::{DeviceNetworkType, RecentSearchQueries, Timezone};
use xai_twittercontext_proto::{GetTwitterContextViewer, TwitterContextViewer};
use xai_urt_thrift::cursor::UrtOrderedCursor;
use xai_x_thrift::content_understanding::NsfwConsumptionLevel;
use xai_x_thrift::non_polling_timestamps::NonPollingTimestamps;
use xai_x_thrift::served_history::ServedHistory;

#[derive(Clone, Default, Debug, PartialEq, Serialize)]
pub struct DeviceState {
    pub battery_level: Option<f64>,
    pub is_charging: Option<bool>,
    pub brightness_level: Option<f64>,
    pub video_muted: Option<bool>,
    pub volume_level: Option<f64>,
    pub audio_route: Option<String>,
    pub curr_session_time: Option<u64>,
    pub curr_session_depth: Option<u64>,
    pub prev_session_gap: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct ImpressionBloomFilterEntry {
    pub bloom_filter: Vec<u64>,
    pub size_cap: i32,
    pub false_positive_rate: f64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, strum::Display)]
pub enum RequestType {
    #[default]
    ForYou,
    RankedFollowing,
    Following,
    ScoredPosts,
    PhoenixScores,
}

#[derive(Clone, Default, Debug)]
pub struct FollowingPaginationMeta {
    pub response_truncated: bool,
    pub bottom_tweet_id: Option<u64>,
}

#[derive(Clone, Default, Debug, Serialize)]
pub struct ScoredPostsQuery {
    pub user_id: u64,
    pub client_app_id: i32,
    pub country_code: String,
    pub language_code: String,
    pub seen_ids: Vec<u64>,
    pub served_ids: Vec<u64>,
    pub in_network_only: bool,
    pub request_type: RequestType,
    pub is_bottom_request: bool,
    pub is_top_request: bool,
    #[serde(skip)]
    pub bloom_filter_entries: Vec<ImpressionBloomFilterEntry>,
    #[serde(skip)]
    pub cross_account_bloom_filter_entries: Vec<ImpressionBloomFilterEntry>,
    #[serde(skip)]
    pub device_account_seen_ms: Option<i64>,
    #[serde(skip)]
    pub device_accounts_read: bool,
    #[serde(skip)]
    pub scoring_sequence: Option<xai_recsys_proto::UserActionSequence>,
    #[serde(skip)]
    pub columnar_scoring_sequence: Option<bytes::Bytes>,
    #[serde(skip)]
    pub history_topics: Option<xai_vm_ranker_proto::experiment::HistoryTopics>,
    #[serde(skip)]
    pub stats_history_topics: Option<xai_vm_ranker_proto::experiment::HistoryTopics>,
    #[serde(skip)]
    pub recent_views: Vec<xai_vm_ranker_proto::experiment::RecentView>,
    #[serde(skip)]
    pub recent_view_topics:
        std::collections::HashMap<u64, xai_vm_ranker_proto::experiment::PostTopics>,
    #[serde(skip)]
    pub immersive_columnar_scoring_sequence: Option<bytes::Bytes>,
    #[serde(skip)]
    pub retrieval_sequence: Option<xai_recsys_proto::UserActionSequence>,
    #[serde(skip)]
    pub columnar_retrieval_sequence: Option<bytes::Bytes>,
    pub user_features: UserFeatures,
    pub followed_user_ids_hydrated: bool,
    pub user_roles: Vec<String>,
    pub params: Params,
    #[serde(skip)]
    pub decider: Option<Decider>,
    pub request_id: u64,
    pub prediction_id: u64,
    pub request_time_ms: i64,
    pub cached_posts: Vec<PostCandidate>,
    pub has_cached_posts: bool,
    pub rescore_cached_posts: bool,
    #[serde(skip)]
    pub cached_critic_blob: Option<prost::bytes::Bytes>,
    pub return_backbone_scores: bool,
    pub is_debug_request: bool,
    pub topic_ids: Vec<i64>,
    pub excluded_topic_ids: Vec<i64>,
    pub exclude_videos: bool,
    #[serde(serialize_with = "serialize_in_network_replies")]
    pub in_network_replies: InNetworkReplies,
    pub viewer_minhash: Option<Vec<i64>>,
    pub ip_address: String,
    pub user_agent: String,
    #[serde(serialize_with = "serialize_debug")]
    pub time_zone: Timezone,
    pub time_zone_name: String,
    #[serde(serialize_with = "serialize_debug")]
    pub device_network_type: DeviceNetworkType,
    pub client_version: String,
    pub device_id: String,
    pub mobile_device_id: String,
    pub mobile_device_ad_id: String,
    pub device_state: DeviceState,
    #[serde(skip)]
    pub dsp_client_context: Option<xai_recsys_proto::DspClientContext>,
    pub user_demographics: Option<UserDemographics>,
    pub ip_location: Option<xai_geo_ip::LocationInfo>,
    pub user_age_in_years: Option<i32>,
    pub user_created_at_msec: Option<i64>,
    pub resurrection_time_ms: Option<i64>,
    #[serde(skip)]
    pub fs_recipient_inputs: Option<FsRecipientInputs>,
    #[serde(serialize_with = "serialize_debug")]
    pub user_inferred_gender: Option<InferredGenderLabel>,
    pub user_inferred_gender_score: Option<f32>,
    #[serde(serialize_with = "serialize_debug")]
    pub viewer_nsfw_consumption: Option<NsfwConsumptionLevel>,
    pub understood_languages: Option<Vec<String>>,
    pub followed_grok_topics: Option<[bool; 32]>,
    pub followed_starter_packs: Option<[bool; 20]>,
    pub explicit_engagement_signals: Option<EngagementSignalsByType>,
    pub implicit_engagement_signals: Option<EngagementSignalsByType>,
    #[serde(serialize_with = "serialize_debug")]
    pub user_installed_apps: Option<Vec<bool>>,
    #[serde(skip)]
    pub recent_search_queries: Option<RecentSearchQueries>,
    pub subscription_level: Option<SubscriptionLevel>,
    pub is_shadow_traffic: bool,
    pub is_under_the_hood_request: bool,
    pub under_the_hood_setting_enabled: bool,
    pub under_the_hood_trace_limited: bool,
    pub is_preview: bool,
    pub is_polling: bool,
    #[serde(serialize_with = "serialize_debug")]
    pub cursor: Option<UrtOrderedCursor>,
    pub request_context: String,
    #[serde(skip)]
    pub served_history: Vec<ServedHistory>,
    pub frame_dismissals: Option<HashMap<String, i64>>,
    pub who_to_follow_eligible: bool,
    pub feed_survey_eligible: bool,
    pub video_carousel_eligible: bool,
    pub video_carousel_hidden: bool,
    pub seen_carousel_video_ids: HashSet<u64>,
    #[serde(serialize_with = "serialize_debug")]
    pub non_polling_timestamps: Option<NonPollingTimestamps>,
    pub impressed_post_ids: Vec<u64>,
    pub push_to_home_post_id: Option<u64>,
    pub seed_candidate_post_ids: Vec<u64>,
    #[serde(serialize_with = "serialize_debug")]
    pub following_pagination_meta: Arc<OnceLock<FollowingPaginationMeta>>,
    #[serde(skip)]
    pub ad_drops: Arc<AdDrops>,
    #[serde(serialize_with = "serialize_debug")]
    pub video_carousel: Arc<OnceLock<Vec<PostCandidate>>>,
    #[serde(skip)]
    pub video_carousel_ctr_model:
        Arc<OnceLock<Arc<crate::util::video_carousel_ctr_model::CtrModel>>>,
    #[serde(skip)]
    pub served_post_score_infos: Arc<OnceLock<HashMap<u64, xai_recsys_proto::ScoreInfo>>>,
    #[serde(default)]
    pub disallowed_restricted_content_categories:
        Vec<xai_core_entities::entities::RestrictedContentCategory>,
}

pub use xai_candidate_pipeline::component_library::clients::strato_client::UserDemographics;

impl ScoredPostsQuery {
    pub fn new(
        user_id: u64,
        client_app_id: i32,
        country_code: String,
        language_code: String,
        seen_ids: Vec<u64>,
        served_ids: Vec<u64>,
        in_network_only: bool,
        is_bottom_request: bool,
        params: Params,
        decider: Decider,
        user_roles: Vec<String>,
        muted_keywords: Vec<String>,
        follower_count: Option<i64>,
        topic_ids: Vec<i64>,
        excluded_topic_ids: Vec<i64>,
        exclude_videos: bool,
        request_id: u64,
        prediction_id: u64,
        ip_address: String,
        user_agent: String,
        time_zone: Timezone,
        device_network_type: DeviceNetworkType,
        client_version: String,
        device_id: String,
        mobile_device_id: String,
        mobile_device_ad_id: String,
        subscription_level: Option<SubscriptionLevel>,
        is_shadow_traffic: bool,
        is_preview: bool,
        age_in_years: Option<i32>,
        created_at_msec: Option<i64>,
        push_to_home_post_id: Option<u64>,
    ) -> Self {
        Self {
            user_id,
            client_app_id,
            country_code,
            language_code,
            seen_ids,
            served_ids,
            in_network_only,
            request_type: RequestType::ForYou,
            is_bottom_request,
            is_top_request: false,
            bloom_filter_entries: vec![],
            cross_account_bloom_filter_entries: vec![],
            device_account_seen_ms: None,
            device_accounts_read: false,
            scoring_sequence: None,
            columnar_scoring_sequence: None,
            history_topics: None,
            stats_history_topics: None,
            recent_views: Vec::new(),
            recent_view_topics: std::collections::HashMap::new(),
            immersive_columnar_scoring_sequence: None,
            retrieval_sequence: None,
            columnar_retrieval_sequence: None,
            user_features: UserFeatures {
                muted_keywords,
                follower_count,
                ..Default::default()
            },
            followed_user_ids_hydrated: false,
            user_roles,
            params,
            decider: Some(decider),
            request_id,
            prediction_id,
            request_time_ms: current_time_ms(),
            cached_posts: vec![],
            has_cached_posts: false,
            rescore_cached_posts: false,
            cached_critic_blob: None,
            return_backbone_scores: false,
            is_debug_request: false,
            topic_ids,
            excluded_topic_ids,
            exclude_videos,
            in_network_replies: Default::default(),
            viewer_minhash: None,
            ip_address,
            user_agent,
            time_zone,
            time_zone_name: String::new(),
            device_network_type,
            client_version,
            device_id,
            mobile_device_id,
            mobile_device_ad_id,
            device_state: DeviceState::default(),
            dsp_client_context: None,
            user_demographics: None,
            ip_location: None,
            user_age_in_years: age_in_years,
            user_created_at_msec: created_at_msec,
            resurrection_time_ms: None,
            fs_recipient_inputs: None,
            user_inferred_gender: None,
            user_inferred_gender_score: None,
            viewer_nsfw_consumption: None,
            understood_languages: None,
            followed_grok_topics: None,
            followed_starter_packs: None,
            explicit_engagement_signals: None,
            implicit_engagement_signals: None,
            user_installed_apps: None,
            recent_search_queries: None,
            subscription_level,
            is_shadow_traffic,
            is_under_the_hood_request: false,
            under_the_hood_setting_enabled: false,
            under_the_hood_trace_limited: false,
            is_preview,
            is_polling: false,
            cursor: None,
            request_context: String::new(),
            served_history: vec![],
            frame_dismissals: None,
            who_to_follow_eligible: false,
            feed_survey_eligible: false,
            video_carousel_eligible: false,
            video_carousel_hidden: false,
            seen_carousel_video_ids: HashSet::new(),
            non_polling_timestamps: None,
            impressed_post_ids: Vec::new(),
            push_to_home_post_id,
            seed_candidate_post_ids: Vec::new(),
            following_pagination_meta: Arc::new(OnceLock::new()),
            ad_drops: Arc::default(),
            video_carousel: Arc::new(OnceLock::new()),
            video_carousel_ctr_model: Arc::new(OnceLock::new()),
            served_post_score_infos: Arc::new(OnceLock::new()),
            disallowed_restricted_content_categories: Vec::new(),
        }
    }

    pub fn is_licensed_gambling_disallowed(&self) -> bool {
        self.disallowed_restricted_content_categories
            .contains(&xai_core_entities::entities::RestrictedContentCategory::LicensedGambling)
    }

    pub fn is_topic_request(&self) -> bool {
        !self.topic_ids.is_empty()
    }

    pub fn reuses_cached_scores(&self) -> bool {
        self.has_cached_posts && !self.rescore_cached_posts
    }

    pub fn is_bulk_topic_request(&self) -> bool {
        self.topic_ids.len() > 6
    }

    pub fn has_excluded_topics(&self) -> bool {
        !self.excluded_topic_ids.is_empty()
    }

    pub fn is_ads_only_timeline(&self) -> bool {
        self.params.get(EnableAdsOnlyTimeline)
            && self
                .params
                .get(AdsOnlyTimelineViewerIds)
                .contains(&self.user_id)
    }
}

impl GetTwitterContextViewer for ScoredPostsQuery {
    fn get_viewer(&self) -> Option<TwitterContextViewer> {
        Some(TwitterContextViewer {
            user_id: self.user_id as i64,
            client_application_id: self.client_app_id as i64,
            request_country_code: self.country_code.clone(),
            request_language_code: self.language_code.clone(),
            ..Default::default()
        })
    }
}

impl PipelineQuery for ScoredPostsQuery {
    fn params(&self) -> &Params {
        &self.params
    }

    fn decider(&self) -> Option<&Decider> {
        self.decider.as_ref()
    }
}

pub fn current_time_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn serialize_debug<S, T: std::fmt::Debug>(value: &T, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(&format!("{:?}", value))
}
