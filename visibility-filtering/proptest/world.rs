use super::{Rng, Shrink, shrink_vec};
use crate::clients::socialgraph_client::Graph;
use crate::filter_tweets::FilterTweetsEndpoint;
use crate::hydration::decode::tweet::TweetState;
use crate::hydration::sources::{Fault, InMemorySources, Source};
use crate::hydration::{BEST_EFFORT_HYDRATION_TIMEOUT, FetcherId, HYDRATION_TIMEOUT};
use crate::ingress::{ParsedPost, post_batch};
use crate::metrics::{Endpoint, Metrics, RequestLevel};
use crate::models::viewer::Client;
use crate::models::{
    ArticleLifecycle, CommunityModeration, MediaFeature, NsfwFeature, PlacedCandidate, Placement,
    PostText, RawCandidate, ReactionContext, RequestViewer, RetweetMerge, SafetyLabelType,
    TweetFeatures, TweetId,
};
use crate::params::ClientSwitches;
use crate::post_evaluator::{PostEvaluation, PostEvaluator, PostObserver};
use crate::rules::{Rpc, SafetyLevel};
use crate::scenario::{Wire, tweet_data};
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use strum::VariantArray;
use tonic::Request;
use vf_pb::tweet_evaluation::Outcome;
use xai_core_entities::entities::{
    AccessPolicy, ConversationControl, ConversationControlArm, ExtendedProfile, GizmoduckAccount,
    GizmoduckUser, GizmoduckUserResult, Label, Labels, Safety, SubscriptionLevel, TakedownReason,
    UserResponseState, VerifiedType,
};
use xai_core_entities::entities::{PureCoreData, UniversalQualityFiltering};
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::user_labels::LabelValue;

pub(crate) fn post_levels() -> Vec<SafetyLevel> {
    SafetyLevel::VARIANTS
        .iter()
        .copied()
        .filter(|level| {
            level.is_carried_by(Rpc::FilterTweets)
                || level.is_carried_by(Rpc::EvaluateTweets)
                || level.is_carried_by(Rpc::FilterSearch)
        })
        .collect()
}

pub(crate) fn both_rpc_levels() -> Vec<SafetyLevel> {
    SafetyLevel::VARIANTS
        .iter()
        .copied()
        .filter(|level| {
            level.is_carried_by(Rpc::FilterTweets) && level.is_carried_by(Rpc::EvaluateTweets)
        })
        .collect()
}

pub(crate) fn evaluate_tweets_levels() -> Vec<SafetyLevel> {
    SafetyLevel::VARIANTS
        .iter()
        .copied()
        .filter(|level| level.is_carried_by(Rpc::EvaluateTweets))
        .collect()
}

const COUNTRIES: &[&str] = &["us", "gb", "de", "fr", "br", "in", "au", "jp", "ci", "ca"];

const TWEET_LABELS: &[SafetyLabelType] = &[
    SafetyLabelType::BOUNCE,
    SafetyLabelType::NSFW_HIGH_PRECISION,
    SafetyLabelType::NSFW_HIGH_RECALL,
    SafetyLabelType::NSFW_NEAR_PERFECT,
    SafetyLabelType::NSFW_CARD_IMAGE,
    SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION,
    SafetyLabelType::GORE_AND_VIOLENCE,
    SafetyLabelType::SPAM,
    SafetyLabelType::SPAM_HIGH_RECALL,
    SafetyLabelType::DO_NOT_AMPLIFY,
    SafetyLabelType::MALICIOUS_URL,
    SafetyLabelType::UNTRUSTED_URL,
    SafetyLabelType::LOW_QUALITY,
    SafetyLabelType::DUPLICATE_CONTENT,
    SafetyLabelType::FOSNR_ABUSE_INSULTS,
    SafetyLabelType::FOSNR_VIOLENT_SPEECH,
    SafetyLabelType::FOSNR_HATEFUL_CONDUCT,
    SafetyLabelType::MISINFO_CIVIC,
    SafetyLabelType::MISINFO_CRISIS,
    SafetyLabelType::MISINFO_GENERIC,
    SafetyLabelType::FOR_EMERGENCY_USE_ONLY,
    SafetyLabelType::IPI_DEVELOPMENT_ONLY,
    SafetyLabelType::DYNAMIC_PRODUCT_AD,
    SafetyLabelType::REGULATED_GOODS_GAMBLING,
];

const AUTHOR_LABELS: &[LabelValue] = &[
    LabelValue::NSFW_HIGH_RECALL,
    LabelValue::NSFW_HIGH_PRECISION,
    LabelValue::NSFW_NEAR_PERFECT,
    LabelValue::NSFW_AVATAR_IMAGE,
    LabelValue::NSFW_BANNER_IMAGE,
    LabelValue::SPAM_HIGH_RECALL,
    LabelValue::ABUSIVE_HIGH_RECALL,
    LabelValue::COMPROMISED,
    LabelValue::READ_ONLY,
    LabelValue::IMPERSONATION_HIGH_PRECISION,
    LabelValue::DO_NOT_AMPLIFY,
    LabelValue::NOT_GRADUATED,
    LabelValue::AGATHA_SPAM_TOP_USER,
    LabelValue::ENGAGEMENT_SPAMMER,
    LabelValue::BLINK_WORST,
    LabelValue::DOWNRANK_SPAM_REPLY,
];

const PUBLIC_INTEREST_SOURCES: &[&str] = &[
    "Episodic",
    "MisinfoCivic",
    "MisinfoGeneric",
    "AbuseEpisodicHatefulConduct",
    "DevelopmentOnlyPublicInterest",
    "Emergency headline text|https://help.x.com/emergency",
    "Emergency headline without link",
    "unknown_source",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FaultKind {
    Fails,
    Hangs,
    SlowBestEffort,
    SlowFull,
    AnswersPartial,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FaultSpec {
    pub(crate) fetcher_faults: Vec<(FetcherId, FaultKind)>,
    pub(crate) key_faults: Vec<(FetcherId, u64)>,
    pub(crate) failed_graphs: Vec<Graph>,
    pub(crate) failed_edges: Vec<(Graph, u64)>,
    pub(crate) hung_graphs: Vec<Graph>,
    pub(crate) missing_graphs: Vec<Graph>,
}

impl FaultSpec {
    pub(crate) fn is_empty(&self) -> bool {
        self.fetcher_faults.is_empty()
            && self.key_faults.is_empty()
            && self.failed_graphs.is_empty()
            && self.failed_edges.is_empty()
            && self.hung_graphs.is_empty()
            && self.missing_graphs.is_empty()
    }

    pub(crate) fn generate(rng: &mut Rng, tweet_ids: &[u64], author_ids: &[u64]) -> Self {
        let mut spec = Self::default();
        let all_fetchers: Vec<FetcherId> = FetcherId::all().collect();
        let graphs = [
            Graph::Follows,
            Graph::Blocks,
            Graph::Mutes,
            Graph::MuteRetweets,
            Graph::SuperFollows,
        ];
        let n_fetchers = rng.next_usize(4);
        for _ in 0..n_fetchers {
            let fetcher = *rng.choose(&all_fetchers);
            if spec.fetcher_faults.iter().any(|(f, _)| *f == fetcher) {
                continue;
            }
            let kind = if matches!(
                fetcher.source,
                Source::GizmoduckAuthor | Source::GizmoduckActor
            ) {
                *rng.choose(&[
                    FaultKind::Fails,
                    FaultKind::Hangs,
                    FaultKind::SlowBestEffort,
                    FaultKind::SlowFull,
                    FaultKind::AnswersPartial,
                ])
            } else {
                *rng.choose(&[
                    FaultKind::Fails,
                    FaultKind::Hangs,
                    FaultKind::SlowBestEffort,
                    FaultKind::SlowFull,
                ])
            };
            spec.fetcher_faults.push((fetcher, kind));
        }
        let n_keys = rng.next_usize(4);
        for _ in 0..n_keys {
            let fetcher = *rng.choose(&all_fetchers);
            let key = if rng.bool() && !tweet_ids.is_empty() {
                *rng.choose(tweet_ids)
            } else if !author_ids.is_empty() {
                *rng.choose(author_ids)
            } else {
                1
            };
            if !spec.key_faults.contains(&(fetcher, key)) {
                spec.key_faults.push((fetcher, key));
            }
        }
        for _ in 0..rng.next_usize(3) {
            let g = *rng.choose(&graphs);
            match rng.next_usize(4) {
                0 if !spec.failed_graphs.contains(&g) => spec.failed_graphs.push(g),
                1 if !spec.hung_graphs.contains(&g) => spec.hung_graphs.push(g),
                2 if !spec.missing_graphs.contains(&g) => spec.missing_graphs.push(g),
                _ if !author_ids.is_empty() => {
                    let dest = *rng.choose(author_ids);
                    if !spec.failed_edges.contains(&(g, dest)) {
                        spec.failed_edges.push((g, dest));
                    }
                }
                _ => {}
            }
        }
        spec
    }

    pub(crate) fn apply(&self, mut sources: InMemorySources) -> InMemorySources {
        for &(fetcher, kind) in &self.fetcher_faults {
            let fault = match kind {
                FaultKind::Fails => Fault::Fails,
                FaultKind::Hangs => Fault::Hangs,
                FaultKind::SlowBestEffort => Fault::Delays(BEST_EFFORT_HYDRATION_TIMEOUT * 2),
                FaultKind::SlowFull => Fault::Delays(HYDRATION_TIMEOUT * 2),
                FaultKind::AnswersPartial => Fault::AnswersPartial,
            };
            sources = sources.fault(fetcher, fault);
        }
        for &(fetcher, key) in &self.key_faults {
            sources = sources.fail_key(fetcher, key);
        }
        for &g in &self.failed_graphs {
            sources = sources.fail_graph(g);
        }
        for &(g, dest) in &self.failed_edges {
            sources = sources.fail_edge(g, dest);
        }
        for &g in &self.hung_graphs {
            sources = sources.hang_graph(g);
        }
        for &g in &self.missing_graphs {
            sources = sources.miss_graph(g);
        }
        sources
    }
}

impl Shrink for FaultSpec {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.is_empty() {
            return out;
        }
        out.push(Self::default());
        for fetcher_faults in shrink_vec(&self.fetcher_faults, 0) {
            out.push(Self {
                fetcher_faults,
                ..self.clone()
            });
        }
        for key_faults in shrink_vec(&self.key_faults, 0) {
            out.push(Self {
                key_faults,
                ..self.clone()
            });
        }
        for failed_graphs in shrink_vec(&self.failed_graphs, 0) {
            out.push(Self {
                failed_graphs,
                ..self.clone()
            });
        }
        for failed_edges in shrink_vec(&self.failed_edges, 0) {
            out.push(Self {
                failed_edges,
                ..self.clone()
            });
        }
        for hung_graphs in shrink_vec(&self.hung_graphs, 0) {
            out.push(Self {
                hung_graphs,
                ..self.clone()
            });
        }
        for missing_graphs in shrink_vec(&self.missing_graphs, 0) {
            out.push(Self {
                missing_graphs,
                ..self.clone()
            });
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ViewerSpec {
    pub(crate) id: Option<u64>,
    pub(crate) present: bool,
    pub(crate) nsfw_view: Option<bool>,
    pub(crate) age_in_years: Option<i32>,
    pub(crate) is_blue_verified: bool,
    pub(crate) verified_type: Option<VerifiedType>,
    pub(crate) subscription_level: Option<SubscriptionLevel>,
    pub(crate) read_only: bool,
    pub(crate) age_verified_18: bool,
    pub(crate) uqf: bool,
    pub(crate) country: Option<String>,
    pub(crate) viewer_geo_country: Option<String>,
    pub(crate) client: Client,
    pub(crate) located_places: Vec<u64>,
    pub(crate) moderated_communities: Vec<u64>,
    pub(crate) removed_communities: Vec<u64>,
    pub(crate) trusted_friends_lists: Vec<u64>,
}

impl Default for ViewerSpec {
    fn default() -> Self {
        Self {
            id: Some(100),
            present: true,
            nsfw_view: Some(false),
            age_in_years: Some(25),
            is_blue_verified: false,
            verified_type: None,
            subscription_level: None,
            read_only: false,
            age_verified_18: false,
            uqf: false,
            country: Some("us".to_owned()),
            viewer_geo_country: None,
            client: Client::Web,
            located_places: Vec::new(),
            moderated_communities: Vec::new(),
            removed_communities: Vec::new(),
            trusted_friends_lists: Vec::new(),
        }
    }
}

impl ViewerSpec {
    pub(crate) fn generate(rng: &mut Rng) -> Self {
        let id = match rng.next_usize(10) {
            0 => None,
            1 => Some(0),
            2 => Some(10),
            _ => Some(100),
        };
        let mut located_places = Vec::new();
        if rng.weighted(1, 3) {
            located_places.push(*rng.choose(&[5001u64, 5002]));
        }
        let mut moderated_communities = Vec::new();
        if rng.weighted(1, 4) {
            moderated_communities.push(*rng.choose(&[700u64, 701]));
        }
        let mut removed_communities = Vec::new();
        if rng.weighted(1, 4) {
            removed_communities.push(*rng.choose(&[700u64, 701]));
        }
        let mut trusted_friends_lists = Vec::new();
        if rng.weighted(1, 4) {
            trusted_friends_lists.push(*rng.choose(&[0u64, 800, 801]));
        }
        Self {
            id,
            present: rng.weighted(7, 8),
            nsfw_view: match rng.next_usize(3) {
                0 => None,
                1 => Some(false),
                _ => Some(true),
            },
            age_in_years: *rng.choose(&[None, Some(15), Some(17), Some(18), Some(30)]),
            is_blue_verified: rng.weighted(1, 4),
            verified_type: *rng.choose(&[
                None,
                Some(VerifiedType::Business),
                Some(VerifiedType::Government),
                Some(VerifiedType::User),
            ]),
            subscription_level: *rng.choose(&[
                None,
                Some(SubscriptionLevel::Basic),
                Some(SubscriptionLevel::Premium),
                Some(SubscriptionLevel::PremiumPlus),
            ]),
            read_only: rng.weighted(1, 5),
            age_verified_18: rng.weighted(1, 4),
            uqf: rng.weighted(1, 4),
            country: rng
                .weighted(4, 5)
                .then(|| (*rng.choose(COUNTRIES)).to_owned()),
            viewer_geo_country: rng
                .weighted(1, 2)
                .then(|| (*rng.choose(COUNTRIES)).to_owned()),
            client: *rng.choose(Client::VARIANTS),
            located_places,
            moderated_communities,
            removed_communities,
            trusted_friends_lists,
        }
    }

    pub(crate) fn normalized_id(&self) -> Option<u64> {
        self.id.filter(|&id| id.cast_signed() > 0)
    }

    fn to_gizmoduck_user(&self, id: u64) -> GizmoduckUser {
        let mut labels = Vec::new();
        if self.age_verified_18 {
            labels.push(Label {
                label_value: LabelValue::AGE_VERIFIED_18.0,
                created_at_msec: 0,
            });
        }
        GizmoduckUser {
            user_id: id,
            account: GizmoduckAccount {
                nsfw_view: self.nsfw_view.unwrap_or(false),
                ..Default::default()
            },
            safety: Safety {
                is_blue_verified: self.is_blue_verified,
                verified_type: self.verified_type,
                subscription_level: self.subscription_level,
                access_policy: if self.read_only {
                    AccessPolicy::BounceAllPublicWrites
                } else {
                    AccessPolicy::Normal
                },
                universal_quality_filtering: if self.uqf {
                    UniversalQualityFiltering::Enabled
                } else {
                    UniversalQualityFiltering::Disabled
                },
                ..Default::default()
            },
            extended_profile: Some(ExtendedProfile {
                age_in_years: self.age_in_years,
                ..Default::default()
            }),
            labels: Labels { labels },
            ..Default::default()
        }
    }
}

impl Shrink for ViewerSpec {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        let default = Self::default();
        if self.id.is_some() {
            out.push(Self {
                id: None,
                ..self.clone()
            });
        }
        if !self.present {
            out.push(Self {
                present: true,
                ..self.clone()
            });
        }
        if self.client != Client::Web {
            out.push(Self {
                client: Client::Web,
                ..self.clone()
            });
        }
        if self.country.is_some() {
            out.push(Self {
                country: None,
                ..self.clone()
            });
        }
        if self.viewer_geo_country.is_some() {
            out.push(Self {
                viewer_geo_country: None,
                ..self.clone()
            });
        }
        if self.uqf {
            out.push(Self {
                uqf: false,
                ..self.clone()
            });
        }
        if self.read_only {
            out.push(Self {
                read_only: false,
                ..self.clone()
            });
        }
        if self.age_verified_18 {
            out.push(Self {
                age_verified_18: false,
                ..self.clone()
            });
        }
        if self.is_blue_verified {
            out.push(Self {
                is_blue_verified: false,
                ..self.clone()
            });
        }
        if self.verified_type.is_some() {
            out.push(Self {
                verified_type: None,
                ..self.clone()
            });
        }
        if self.subscription_level.is_some() {
            out.push(Self {
                subscription_level: None,
                ..self.clone()
            });
        }
        if !self.located_places.is_empty() {
            out.push(Self {
                located_places: Vec::new(),
                ..self.clone()
            });
        }
        if !self.moderated_communities.is_empty() {
            out.push(Self {
                moderated_communities: Vec::new(),
                ..self.clone()
            });
        }
        if !self.removed_communities.is_empty() {
            out.push(Self {
                removed_communities: Vec::new(),
                ..self.clone()
            });
        }
        if !self.trusted_friends_lists.is_empty() {
            out.push(Self {
                trusted_friends_lists: Vec::new(),
                ..self.clone()
            });
        }
        if self.nsfw_view != default.nsfw_view || self.age_in_years != default.age_in_years {
            out.push(Self {
                nsfw_view: default.nsfw_view,
                age_in_years: default.age_in_years,
                ..self.clone()
            });
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct AuthorSpec {
    pub(crate) user_id: u64,
    pub(crate) present: bool,
    pub(crate) response_state: Option<UserResponseState>,
    pub(crate) suspended: bool,
    pub(crate) deactivated: bool,
    pub(crate) is_protected: bool,
    pub(crate) nsfw_user: bool,
    pub(crate) nsfw_admin: bool,
    pub(crate) erased: bool,
    pub(crate) offboarded: bool,
    pub(crate) labels: Vec<LabelValue>,
}

impl AuthorSpec {
    fn clean(user_id: u64) -> Self {
        Self {
            user_id,
            present: true,
            response_state: Some(UserResponseState::Found),
            suspended: false,
            deactivated: false,
            is_protected: false,
            nsfw_user: false,
            nsfw_admin: false,
            erased: false,
            offboarded: false,
            labels: Vec::new(),
        }
    }

    pub(crate) fn generate(rng: &mut Rng, user_id: u64) -> Self {
        let present = rng.weighted(7, 8);
        let response_state = match rng.next_usize(12) {
            0 => Some(UserResponseState::NotFound),
            1 => Some(UserResponseState::Partial),
            2 => None,
            3 => Some(UserResponseState::SoftUser),
            _ => Some(UserResponseState::Found),
        };
        let mut labels = Vec::new();
        for _ in 0..rng.next_usize(3) {
            let label = *rng.choose(AUTHOR_LABELS);
            if !labels.contains(&label) {
                labels.push(label);
            }
        }
        Self {
            user_id,
            present,
            response_state,
            suspended: rng.weighted(1, 7),
            deactivated: rng.weighted(1, 8),
            is_protected: rng.weighted(1, 5),
            nsfw_user: rng.weighted(1, 5),
            nsfw_admin: rng.weighted(1, 6),
            erased: rng.weighted(1, 10),
            offboarded: rng.weighted(1, 10),
            labels,
        }
    }

    fn to_result(&self) -> GizmoduckUserResult {
        GizmoduckUserResult {
            user: Some(GizmoduckUser {
                user_id: self.user_id,
                safety: Safety {
                    suspended: self.suspended,
                    deactivated: self.deactivated,
                    is_protected: self.is_protected,
                    nsfw_user: self.nsfw_user,
                    nsfw_admin: self.nsfw_admin,
                    erased: self.erased,
                    offboarded: self.offboarded,
                    ..Default::default()
                },
                labels: Labels {
                    labels: self
                        .labels
                        .iter()
                        .map(|lv| Label {
                            label_value: lv.0,
                            created_at_msec: 0,
                        })
                        .collect(),
                },
                ..Default::default()
            }),
            response_state: self.response_state,
        }
    }
}

impl Shrink for AuthorSpec {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        let clean = Self::clean(self.user_id);
        if self.present != clean.present
            || self.response_state != clean.response_state
            || self.suspended
            || self.deactivated
            || self.is_protected
            || self.nsfw_user
            || self.nsfw_admin
            || self.erased
            || self.offboarded
            || !self.labels.is_empty()
        {
            out.push(clean);
        }
        if !self.labels.is_empty() {
            for labels in shrink_vec(&self.labels, 0) {
                out.push(Self {
                    labels,
                    ..self.clone()
                });
            }
        }
        if self.suspended {
            out.push(Self {
                suspended: false,
                ..self.clone()
            });
        }
        if self.deactivated {
            out.push(Self {
                deactivated: false,
                ..self.clone()
            });
        }
        if self.is_protected {
            out.push(Self {
                is_protected: false,
                ..self.clone()
            });
        }
        if self.nsfw_user {
            out.push(Self {
                nsfw_user: false,
                ..self.clone()
            });
        }
        if self.nsfw_admin {
            out.push(Self {
                nsfw_admin: false,
                ..self.clone()
            });
        }
        if self.erased {
            out.push(Self {
                erased: false,
                ..self.clone()
            });
        }
        if self.offboarded {
            out.push(Self {
                offboarded: false,
                ..self.clone()
            });
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplySpec {
    Direct {
        conversation_id: u64,
        root_author_id: u64,
    },
    Nested {
        conversation_id: u64,
        parent_id: u64,
        parent_author_id: u64,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct LabelSpec {
    pub(crate) label_type: SafetyLabelType,
    pub(crate) by_agent: bool,
    pub(crate) source: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct TweetSpec {
    pub(crate) tweet_id: u64,
    pub(crate) author_id: u64,
    pub(crate) has_pure_core: bool,
    pub(crate) has_tweet_row: bool,
    pub(crate) tweet_state: Option<TweetState>,
    pub(crate) source_tweet_id: Option<u64>,
    pub(crate) source_user_id: Option<u64>,
    pub(crate) reply: Option<ReplySpec>,
    pub(crate) has_media: bool,
    pub(crate) has_uploaded_media: bool,
    pub(crate) has_dmca_media: bool,
    pub(crate) geo_deny: Vec<String>,
    pub(crate) takedown: Option<TakedownReason>,
    pub(crate) nsfw_user: bool,
    pub(crate) nsfw_admin: bool,
    pub(crate) is_nullcast: bool,
    pub(crate) community_id: Option<u64>,
    pub(crate) community_moderation: CommunityModeration,
    pub(crate) trusted_friends_list_id: Option<u64>,
    pub(crate) latest_edit_tweet_id: Option<u64>,
    pub(crate) exclusive_author_id: Option<u64>,
    pub(crate) article_id: Option<u64>,
    pub(crate) article_lifecycle: Option<ArticleLifecycle>,
    pub(crate) article_media: Option<bool>,
    pub(crate) narrowcast_place_id: Option<u64>,
    pub(crate) reaction_context: Option<ReactionContext>,
    pub(crate) quoted_tweet_id: Option<u64>,
    pub(crate) quoted_tweet_ref: Option<(u64, u64)>,
    pub(crate) control: Option<ConversationControl>,
    pub(crate) labels: Vec<LabelSpec>,
}

impl TweetSpec {
    pub(crate) fn clean(tweet_id: u64, author_id: u64) -> Self {
        Self {
            tweet_id,
            author_id,
            has_pure_core: true,
            has_tweet_row: true,
            tweet_state: None,
            source_tweet_id: None,
            source_user_id: None,
            reply: None,
            has_media: false,
            has_uploaded_media: false,
            has_dmca_media: false,
            geo_deny: Vec::new(),
            takedown: None,
            nsfw_user: false,
            nsfw_admin: false,
            is_nullcast: false,
            community_id: None,
            community_moderation: CommunityModeration::default(),
            trusted_friends_list_id: None,
            latest_edit_tweet_id: None,
            exclusive_author_id: None,
            article_id: None,
            article_lifecycle: None,
            article_media: None,
            narrowcast_place_id: None,
            reaction_context: None,
            quoted_tweet_id: None,
            quoted_tweet_ref: None,
            control: None,
            labels: Vec::new(),
        }
    }

    pub(crate) fn generate(
        rng: &mut Rng,
        tweet_id: u64,
        all_tweets: &[u64],
        authors: &[u64],
    ) -> Self {
        let author_id = *rng.choose(authors);
        let has_pure_core = rng.weighted(7, 8);
        let has_tweet_row = rng.weighted(7, 8);
        let tweet_state = if !has_tweet_row {
            *rng.choose(&[
                None,
                Some(TweetState::Found),
                Some(TweetState::NotFound),
                Some(TweetState::Deleted),
                Some(TweetState::BounceDeleted),
            ])
        } else {
            None
        };

        let (source_tweet_id, source_user_id) = if rng.weighted(1, 4) && !all_tweets.is_empty() {
            let candidate_src = if rng.weighted(4, 5) {
                *rng.choose(all_tweets)
            } else {
                99
            };
            if candidate_src == tweet_id {
                (None, None)
            } else {
                let src_user = match rng.next_usize(4) {
                    0 => None,
                    1 => Some(0),
                    _ => Some(*rng.choose(authors)),
                };
                (Some(candidate_src), src_user)
            }
        } else {
            (None, None)
        };

        let reply = if source_tweet_id.is_none() && rng.weighted(1, 4) {
            let conv_id = *rng.choose(all_tweets);
            if rng.bool() {
                Some(ReplySpec::Direct {
                    conversation_id: conv_id,
                    root_author_id: *rng.choose(authors),
                })
            } else {
                let parent_id = if rng.bool() {
                    *rng.choose(all_tweets)
                } else {
                    conv_id + 50
                };
                Some(ReplySpec::Nested {
                    conversation_id: conv_id,
                    parent_id,
                    parent_author_id: *rng.choose(authors),
                })
            }
        } else {
            None
        };

        let has_media = rng.weighted(1, 3);
        let has_uploaded_media = has_media && rng.bool();
        let has_dmca_media = rng.weighted(1, 10);
        let geo_deny = if rng.weighted(1, 10) {
            vec![(*rng.choose(COUNTRIES)).to_owned()]
        } else {
            Vec::new()
        };
        let takedown = match rng.next_usize(14) {
            0 => Some(TakedownReason::Dmca),
            1 => Some(TakedownReason::LegalRequest {
                country_code: (*rng.choose(COUNTRIES)).to_owned(),
            }),
            2 => Some(TakedownReason::BystanderReport {
                country_code: (*rng.choose(COUNTRIES)).to_owned(),
            }),
            3 => Some(TakedownReason::UnspecifiedReason {
                country_code: "xx".to_owned(),
            }),
            _ => None,
        };
        let community_id = rng.weighted(1, 6).then(|| *rng.choose(&[700u64, 701]));
        let community_moderation = if community_id.is_some() && rng.weighted(1, 3) {
            CommunityModeration {
                is_hidden: rng.bool(),
                is_author_removed: rng.bool(),
            }
        } else {
            CommunityModeration::default()
        };
        let trusted_friends_list_id = rng.weighted(1, 8).then(|| *rng.choose(&[0u64, 800, 801]));
        let latest_edit_tweet_id = match rng.next_usize(8) {
            0 => Some(tweet_id + 1),
            1 => Some(tweet_id),
            2 => Some(tweet_id.saturating_sub(1)),
            _ => None,
        };
        let exclusive_author_id = rng.weighted(1, 8).then(|| *rng.choose(authors));
        let article_id = rng.weighted(1, 7).then(|| *rng.choose(&[900u64, 901]));
        let article_lifecycle = article_id.and_then(|_| {
            *rng.choose(&[
                None,
                Some(ArticleLifecycle::Published),
                Some(ArticleLifecycle::Draft),
                Some(ArticleLifecycle::SoftDeleted),
            ])
        });
        let article_media = article_id.and_then(|_| *rng.choose(&[None, Some(false), Some(true)]));
        let narrowcast_place_id = rng.weighted(1, 8).then(|| *rng.choose(&[5001u64, 5002]));
        let reaction_context = if rng.weighted(1, 7) {
            Some(ReactionContext {
                reacted_to_post_id: *rng.choose(all_tweets),
                reacted_to_user_id: *rng.choose(authors),
            })
        } else {
            None
        };
        let quoted_tweet_id = if rng.weighted(1, 3) && !all_tweets.is_empty() {
            Some(*rng.choose(all_tweets))
        } else {
            None
        };
        let quoted_tweet_ref =
            quoted_tweet_id.and_then(|qid| rng.weighted(3, 4).then(|| (qid, *rng.choose(authors))));
        let control = if rng.weighted(1, 5) {
            let arm = *rng.choose(&[
                ConversationControlArm::ByInvitation,
                ConversationControlArm::Community,
                ConversationControlArm::Followers,
                ConversationControlArm::MyNetwork,
                ConversationControlArm::Subscribers,
                ConversationControlArm::Co,
            ]);
            let allowed_country_codes = if arm == ConversationControlArm::Co {
                vec![(*rng.choose(&["us", "gb", "afr", "eu"])).to_owned()]
            } else {
                Vec::new()
            };
            Some(ConversationControl {
                arm,
                conversation_tweet_author_id: *rng.choose(authors),
                invited_user_ids: if rng.weighted(1, 3) {
                    vec![100]
                } else {
                    Vec::new()
                },
                invite_via_mention: None,
                allowed_country_codes,
            })
        } else {
            None
        };
        let mut labels = Vec::new();
        for _ in 0..rng.next_usize(3) {
            let lt = *rng.choose(TWEET_LABELS);
            if labels.iter().any(|l: &LabelSpec| l.label_type == lt) {
                continue;
            }
            let source = if matches!(
                lt,
                SafetyLabelType::MISINFO_CIVIC
                    | SafetyLabelType::MISINFO_CRISIS
                    | SafetyLabelType::MISINFO_GENERIC
                    | SafetyLabelType::FOR_EMERGENCY_USE_ONLY
                    | SafetyLabelType::IPI_DEVELOPMENT_ONLY
                    | SafetyLabelType::LOW_QUALITY
            ) {
                Some((*rng.choose(PUBLIC_INTEREST_SOURCES)).to_owned())
            } else {
                None
            };
            labels.push(LabelSpec {
                label_type: lt,
                by_agent: rng.bool(),
                source,
            });
        }
        Self {
            tweet_id,
            author_id,
            has_pure_core,
            has_tweet_row,
            tweet_state,
            source_tweet_id,
            source_user_id,
            reply,
            has_media,
            has_uploaded_media,
            has_dmca_media,
            geo_deny,
            takedown,
            nsfw_user: rng.weighted(1, 6),
            nsfw_admin: rng.weighted(1, 7),
            is_nullcast: rng.weighted(1, 10),
            community_id,
            community_moderation,
            trusted_friends_list_id,
            latest_edit_tweet_id,
            exclusive_author_id,
            article_id,
            article_lifecycle,
            article_media,
            narrowcast_place_id,
            reaction_context,
            quoted_tweet_id,
            quoted_tweet_ref,
            control,
            labels,
        }
    }

    fn to_pure_core(&self) -> PureCoreData {
        let (conversation_id, in_reply_to_tweet_id, in_reply_to_user_id) = match self.reply {
            None => (None, None, None),
            Some(ReplySpec::Direct {
                conversation_id,
                root_author_id,
            }) => (
                Some(conversation_id),
                Some(conversation_id),
                Some(root_author_id),
            ),
            Some(ReplySpec::Nested {
                conversation_id,
                parent_id,
                parent_author_id,
            }) => (
                Some(conversation_id),
                Some(parent_id),
                Some(parent_author_id),
            ),
        };
        PureCoreData {
            author_id: self.author_id,
            source_tweet_id: self.source_tweet_id,
            source_user_id: self.source_user_id,
            conversation_id,
            in_reply_to_tweet_id,
            in_reply_to_user_id,
            ..Default::default()
        }
    }

    fn to_tweet_features(&self) -> TweetFeatures {
        TweetFeatures {
            text: PostText::from("synthetic post text"),
            media: MediaFeature {
                has_media: self.has_media,
                has_uploaded_media: self.has_uploaded_media,
                has_dmca_media: self.has_dmca_media,
                geo_allow_list: Vec::new(),
                geo_deny_list: self.geo_deny.clone(),
            },
            takedown_reasons: self.takedown.iter().cloned().collect(),
            nsfw: NsfwFeature {
                user: self.nsfw_user,
                admin: self.nsfw_admin,
            },
            is_nullcast: self.is_nullcast,
            community_id: self.community_id.and_then(NonZeroU64::new),
            trusted_friends_list_id: self.trusted_friends_list_id,
            latest_edit_tweet_id: self.latest_edit_tweet_id,
            exclusive_conversation_author_id: self.exclusive_author_id,
            article_id: self.article_id.and_then(NonZeroU64::new),
            narrowcast_place_id: self.narrowcast_place_id,
            reaction_context: self.reaction_context,
            quoted_tweet_id: self.quoted_tweet_id.and_then(NonZeroU64::new),
        }
    }

    fn to_label_map(&self) -> xai_safety_label_store_proto::SafetyLabelMap {
        use xai_safety_label_store_proto as sls_pb;
        let labels = self
            .labels
            .iter()
            .map(|l| {
                let safety_label_source = l.by_agent.then(|| {
                    sls_pb::safety_label::SafetyLabelSource::ToolAction(sls_pb::ToolAction {
                        agent_tool: 1,
                        actor_ldap: "agent".to_owned(),
                    })
                });
                (
                    l.label_type.0,
                    sls_pb::SafetyLabel {
                        source: l.source.clone(),
                        safety_label_source,
                        ..Default::default()
                    },
                )
            })
            .collect();
        sls_pb::SafetyLabelMap { labels }
    }
}

impl Shrink for TweetSpec {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        let clean = Self::clean(self.tweet_id, self.author_id);
        let is_dirty = !self.has_pure_core
            || !self.has_tweet_row
            || self.tweet_state.is_some()
            || self.source_tweet_id.is_some()
            || self.reply.is_some()
            || !self.labels.is_empty()
            || self.control.is_some()
            || self.reaction_context.is_some()
            || self.quoted_tweet_id.is_some()
            || self.article_id.is_some()
            || self.community_id.is_some()
            || self.exclusive_author_id.is_some()
            || self.trusted_friends_list_id.is_some()
            || self.narrowcast_place_id.is_some()
            || self.latest_edit_tweet_id.is_some()
            || self.takedown.is_some()
            || self.nsfw_user
            || self.nsfw_admin
            || self.is_nullcast
            || self.has_media
            || self.has_uploaded_media
            || self.has_dmca_media
            || !self.geo_deny.is_empty();
        if is_dirty {
            out.push(clean);
        }
        if !self.has_pure_core {
            out.push(Self {
                has_pure_core: true,
                ..self.clone()
            });
        }
        if !self.has_tweet_row {
            out.push(Self {
                has_tweet_row: true,
                tweet_state: None,
                ..self.clone()
            });
        } else if self.tweet_state.is_some() {
            out.push(Self {
                tweet_state: None,
                ..self.clone()
            });
        }
        if !self.labels.is_empty() {
            for labels in shrink_vec(&self.labels, 0) {
                out.push(Self {
                    labels,
                    ..self.clone()
                });
            }
        }
        if self.control.is_some() {
            out.push(Self {
                control: None,
                ..self.clone()
            });
        }
        if self.reply.is_some() {
            out.push(Self {
                reply: None,
                ..self.clone()
            });
        }
        if self.source_tweet_id.is_some() {
            out.push(Self {
                source_tweet_id: None,
                source_user_id: None,
                ..self.clone()
            });
        }
        if self.reaction_context.is_some() {
            out.push(Self {
                reaction_context: None,
                ..self.clone()
            });
        }
        if self.quoted_tweet_id.is_some() {
            out.push(Self {
                quoted_tweet_id: None,
                quoted_tweet_ref: None,
                ..self.clone()
            });
        }
        if self.article_id.is_some() {
            out.push(Self {
                article_id: None,
                article_lifecycle: None,
                article_media: None,
                ..self.clone()
            });
        }
        if self.community_id.is_some() {
            out.push(Self {
                community_id: None,
                community_moderation: CommunityModeration::default(),
                ..self.clone()
            });
        }
        if self.exclusive_author_id.is_some() {
            out.push(Self {
                exclusive_author_id: None,
                ..self.clone()
            });
        }
        if self.trusted_friends_list_id.is_some() {
            out.push(Self {
                trusted_friends_list_id: None,
                ..self.clone()
            });
        }
        if self.narrowcast_place_id.is_some() {
            out.push(Self {
                narrowcast_place_id: None,
                ..self.clone()
            });
        }
        if self.latest_edit_tweet_id.is_some() {
            out.push(Self {
                latest_edit_tweet_id: None,
                ..self.clone()
            });
        }
        if self.takedown.is_some() {
            out.push(Self {
                takedown: None,
                ..self.clone()
            });
        }
        if self.nsfw_user
            || self.nsfw_admin
            || self.is_nullcast
            || self.has_media
            || self.has_uploaded_media
            || self.has_dmca_media
            || !self.geo_deny.is_empty()
        {
            out.push(Self {
                nsfw_user: false,
                nsfw_admin: false,
                is_nullcast: false,
                has_media: false,
                has_uploaded_media: false,
                has_dmca_media: false,
                geo_deny: Vec::new(),
                ..self.clone()
            });
        }
        out
    }
}

#[derive(Clone, Debug)]
pub(crate) struct WorldSpec {
    pub(crate) viewer: ViewerSpec,
    pub(crate) authors: Vec<AuthorSpec>,
    pub(crate) tweets: Vec<TweetSpec>,
    pub(crate) edges: Vec<(Graph, u64, u64)>,
    pub(crate) second_degree_paths: Vec<(u64, u64)>,
    pub(crate) faults: FaultSpec,
}

impl WorldSpec {
    pub(crate) fn generate(rng: &mut Rng, with_faults: bool) -> Self {
        Self::generate_inner(rng, with_faults, false)
    }

                pub(crate) fn generate_consistent(rng: &mut Rng, with_faults: bool) -> Self {
        Self::generate_inner(rng, with_faults, true)
    }

    fn generate_inner(rng: &mut Rng, with_faults: bool, consistent: bool) -> Self {
        let viewer = ViewerSpec::generate(rng);
        let author_ids: Vec<u64> = (10..=14).collect();
        let mut authors: Vec<AuthorSpec> = author_ids
            .iter()
            .map(|&id| AuthorSpec::generate(rng, id))
            .collect();
        if let Some(vid) = viewer.normalized_id()
            && !author_ids.contains(&vid)
        {
            authors.push(AuthorSpec::generate(rng, vid));
        }
        let all_author_ids: Vec<u64> = authors.iter().map(|a| a.user_id).collect();
        let tweet_count = rng.range_usize(1, 6);
        let tweet_ids: Vec<u64> = (1..=tweet_count as u64).collect();
        let mut tweets: Vec<TweetSpec> = tweet_ids
            .iter()
            .map(|&tid| TweetSpec::generate(rng, tid, &tweet_ids, &all_author_ids))
            .collect();
        if consistent {
            let author_by_tweet: HashMap<u64, u64> = tweets
                .iter()
                .filter(|t| t.has_pure_core)
                .map(|t| (t.tweet_id, t.author_id))
                .collect();
            let mut missing_quoted_author: HashMap<u64, u64> = HashMap::new();
            for tweet in &mut tweets {
                if let Some(src_id) = tweet.source_tweet_id
                    && let Some(&src_author) = author_by_tweet.get(&src_id)
                    && let Some(share_author) = tweet.source_user_id
                    && share_author != 0
                {
                    tweet.source_user_id = Some(src_author);
                }
                if let Some(reply) = &mut tweet.reply {
                    match reply {
                        ReplySpec::Direct {
                            conversation_id,
                            root_author_id,
                        } => {
                            if let Some(&root_author) = author_by_tweet.get(conversation_id) {
                                *root_author_id = root_author;
                            }
                        }
                        ReplySpec::Nested { .. } => {}
                    }
                }
                if let Some(control) = &mut tweet.control {
                    let conv_id = match tweet.reply {
                        Some(ReplySpec::Direct {
                            conversation_id, ..
                        })
                        | Some(ReplySpec::Nested {
                            conversation_id, ..
                        }) => Some(conversation_id),
                        None => Some(tweet.tweet_id),
                    };
                    if let Some(cid) = conv_id
                        && let Some(&root_author) = author_by_tweet.get(&cid)
                    {
                        control.conversation_tweet_author_id = root_author;
                    }
                }
                if let Some((qid, qauthor)) = &mut tweet.quoted_tweet_ref {
                    if let Some(&actual) = author_by_tweet.get(qid) {
                        *qauthor = actual;
                    } else {
                        let canonical = *missing_quoted_author.entry(*qid).or_insert(*qauthor);
                        *qauthor = canonical;
                    }
                }
            }
        }
        let graphs = [
            Graph::Follows,
            Graph::Blocks,
            Graph::Mutes,
            Graph::MuteRetweets,
            Graph::SuperFollows,
        ];
        let mut edges = Vec::new();
        for _ in 0..rng.next_usize(10) {
            let g = *rng.choose(&graphs);
            let src = if rng.bool() {
                viewer.normalized_id().unwrap_or(100)
            } else {
                *rng.choose(&all_author_ids)
            };
            let dst = if rng.bool() {
                *rng.choose(&all_author_ids)
            } else {
                viewer.normalized_id().unwrap_or(100)
            };
            let edge = (g, src, dst);
            if !edges.contains(&edge) {
                edges.push(edge);
            }
        }
        let mut second_degree_paths = Vec::new();
        if let Some(vid) = viewer.normalized_id()
            && rng.weighted(1, 3)
        {
            second_degree_paths.push((*rng.choose(&all_author_ids), vid));
        }
        let faults = if with_faults {
            FaultSpec::generate(rng, &tweet_ids, &all_author_ids)
        } else {
            FaultSpec::default()
        };
        Self {
            viewer,
            authors,
            tweets,
            edges,
            second_degree_paths,
            faults,
        }
    }

    pub(crate) fn build_sources(&self) -> InMemorySources {
        let mut sources = InMemorySources::default();
        if let Some(vid) = self.viewer.normalized_id() {
            if self.viewer.present {
                sources = sources.viewer(vid, self.viewer.to_gizmoduck_user(vid));
            }
            if let Some(country) = &self.viewer.viewer_geo_country {
                sources = sources.country(vid, country);
            }
            for &list_id in &self.viewer.trusted_friends_lists {
                sources = sources.trusted_friend(list_id, vid);
            }
        }
        for &place in &self.viewer.located_places {
            sources = sources.located_in(place);
        }
        for &cid in &self.viewer.moderated_communities {
            sources = sources.moderator_of(cid);
        }
        for &cid in &self.viewer.removed_communities {
            sources = sources.removed_from(cid);
        }
        for author in &self.authors {
            if author.present {
                sources = sources.user(author.user_id, author.to_result());
            }
        }
        let mut articles_seen: HashMap<u64, (Option<ArticleLifecycle>, Option<bool>)> =
            HashMap::new();
        for tweet in &self.tweets {
            if tweet.has_pure_core {
                sources = sources.pure_core(tweet.tweet_id, tweet.to_pure_core());
            }
            if tweet.has_tweet_row {
                sources = sources.tweet_features(tweet.tweet_id, tweet.to_tweet_features());
            } else {
                sources = sources.without_tweet_row(tweet.tweet_id);
            }
            if let Some(state) = tweet.tweet_state {
                sources = sources.tweet_state(tweet.tweet_id, state);
            }
            if let Some(control) = &tweet.control {
                sources = sources.control(tweet.tweet_id, control.clone());
            }
            if !tweet.labels.is_empty() {
                sources = sources.labels(tweet.tweet_id, tweet.to_label_map());
            }
            if tweet.community_id.is_some() {
                sources = sources.community_moderation(tweet.tweet_id, tweet.community_moderation);
            }
            if let Some((qid, qauthor)) = tweet.quoted_tweet_ref {
                sources =
                    sources.hold::<crate::hydration::sources::source::TesQuotedTweet>(|map| {
                        map.insert(
                            tweet.tweet_id,
                            xai_core_entities::entities::QuotedTweet {
                                tweet_id: qid,
                                user_id: qauthor,
                            },
                        );
                    });
            }
            if let Some(aid) = tweet.article_id {
                articles_seen
                    .entry(aid)
                    .or_insert((tweet.article_lifecycle, tweet.article_media));
            }
        }
        for (aid, (lifecycle, media)) in articles_seen {
            if let Some(lc) = lifecycle {
                sources = sources.lifecycle(aid, lc);
            }
            if let Some(has_media) = media {
                sources = sources.article_media(aid, has_media);
            }
        }
        for &(g, src, dst) in &self.edges {
            sources = sources.edge(g, src, dst);
        }
        for &(root_author, vid) in &self.second_degree_paths {
            sources = sources.second_degree_path(root_author, vid);
        }
        self.faults.apply(sources)
    }

    pub(crate) fn tweet_ids(&self) -> Vec<u64> {
        self.tweets.iter().map(|t| t.tweet_id).collect()
    }
}

impl Shrink for WorldSpec {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for faults in self.faults.shrink() {
            out.push(Self {
                faults,
                ..self.clone()
            });
        }
        for edges in shrink_vec(&self.edges, 0) {
            out.push(Self {
                edges,
                ..self.clone()
            });
        }
        for second_degree_paths in shrink_vec(&self.second_degree_paths, 0) {
            out.push(Self {
                second_degree_paths,
                ..self.clone()
            });
        }
        for tweets in shrink_vec(&self.tweets, 1) {
            out.push(Self {
                tweets,
                ..self.clone()
            });
        }
        for i in 0..self.tweets.len() {
            for shrunk_tweet in self.tweets[i].shrink() {
                let mut tweets = self.tweets.clone();
                tweets[i] = shrunk_tweet;
                out.push(Self {
                    tweets,
                    ..self.clone()
                });
            }
        }
        for i in 0..self.authors.len() {
            for shrunk_author in self.authors[i].shrink() {
                let mut authors = self.authors.clone();
                authors[i] = shrunk_author;
                out.push(Self {
                    authors,
                    ..self.clone()
                });
            }
        }
        for viewer in self.viewer.shrink() {
            out.push(Self {
                viewer,
                ..self.clone()
            });
        }
        out
    }
}

pub(crate) fn proto_level_for(level: SafetyLevel) -> Option<vf_pb::SafetyLevel> {
    if !level.is_carried_by(Rpc::FilterTweets) {
        return None;
    }
    (0..=255)
        .filter_map(|n| vf_pb::SafetyLevel::try_from(n).ok())
        .find(|&proto| {
            SafetyLevel::parse(crate::rules::WireLevel::FilterTweets(proto)) == Ok(level)
        })
}

pub(crate) fn thrift_level_for(level: SafetyLevel) -> Option<i32> {
    if !level.is_carried_by(Rpc::EvaluateTweets) {
        return None;
    }
    xai_x_thrift::safety_level::SafetyLevel::ENUM_VALUES
        .iter()
        .copied()
        .find(|&thrift| {
            SafetyLevel::parse(crate::rules::WireLevel::EvaluateTweets(thrift.0)) == Ok(level)
        })
        .map(|thrift| thrift.0)
}

pub(crate) fn search_level_for(level: SafetyLevel) -> Option<i32> {
    if !level.is_carried_by(Rpc::FilterSearch) {
        return None;
    }
    xai_x_thrift::safety_level::SafetyLevel::ENUM_VALUES
        .iter()
        .copied()
        .find(|&thrift| {
            SafetyLevel::parse(crate::rules::WireLevel::FilterSearch(thrift.0)) == Ok(level)
        })
        .map(|thrift| thrift.0)
}

pub(crate) fn best_effort_fetchers() -> Vec<FetcherId> {
    use crate::hydration::{Stake, fetchers_matching_stake};
    let mut fetchers = fetchers_matching_stake(|s| matches!(s, Stake::BestEffort));
    fetchers.retain(|&f| f != FetcherId::from(Source::Flock));
    fetchers
}

pub(crate) fn absent_fetchers() -> Vec<FetcherId> {
    use crate::hydration::{Stake, fetchers_matching_stake};
    fetchers_matching_stake(|s| matches!(s, Stake::Absent(_)))
}

pub(crate) struct SwappableSources(std::sync::Mutex<std::sync::Arc<InMemorySources>>);

impl SwappableSources {
    pub(crate) fn new() -> Self {
        Self(std::sync::Mutex::new(std::sync::Arc::new(
            InMemorySources::default(),
        )))
    }

    pub(crate) fn set(&self, sources: InMemorySources) {
        *self.0.lock().unwrap() = std::sync::Arc::new(sources);
    }
}

impl<F: crate::hydration::sources::Held> crate::hydration::sources::Fetches<F>
    for SwappableSources
{
    fn fetch<'c>(
        &'c self,
        input: &'c crate::hydration::sources::Input<'c>,
    ) -> futures::future::BoxFuture<'c, Result<F::Reply, crate::hydration::sources::Expired>> {
        let current = std::sync::Arc::clone(&self.0.lock().unwrap());
        Box::pin(async move {
            <InMemorySources as crate::hydration::sources::Fetches<F>>::fetch(&current, input).await
        })
    }
}

pub(crate) async fn run_post_evaluator<O: PostObserver>(
    sources_slot: &Arc<SwappableSources>,
    evaluator: &PostEvaluator,
    switches: &ClientSwitches,
    world: &WorldSpec,
    level: SafetyLevel,
    tweets: &[(u64, Option<u64>)],
    retweet_merge: RetweetMerge,
    observer: &mut O,
) -> Vec<PostEvaluation> {
    sources_slot.set(world.build_sources());
    let viewer = match retweet_merge {
        RetweetMerge::Merged => RequestViewer::with_context(
            world.viewer.id,
            Some(
                world
                    .viewer
                    .client
                    .context(world.viewer.id, world.viewer.country.as_deref()),
            ),
        ),
        RetweetMerge::Unmerged => RequestViewer::new(world.viewer.id, world.viewer.country.clone()),
    };
    let candidates: Vec<PlacedCandidate> = tweets
        .iter()
        .map(|&(tid, outer)| PlacedCandidate {
            candidate: RawCandidate {
                tweet_id: TweetId(tid),
                request_author_id: None,
            },
            placement: match outer {
                Some(outer) => Placement::InnerQuoted {
                    outer: TweetId(outer),
                },
                None => Placement::Standalone,
            },
        })
        .collect();
    let (rpc, endpoint) = match retweet_merge {
        RetweetMerge::Merged => (crate::rules::Rpc::EvaluateTweets, Endpoint::EvaluateTweets),
        RetweetMerge::Unmerged => (crate::rules::Rpc::FilterTweets, Endpoint::FilterTweets),
    };
    let batch = post_batch(
        rpc,
        evaluator.rule_engine(),
        switches,
        level,
        ParsedPost {
            viewer,
            candidates,
            search: None,
        },
    );
    let metrics = Metrics::none().request(endpoint, RequestLevel::Named(level));
    let (_, outcomes) = evaluator.run(batch, &metrics, observer).await;
    outcomes
}

pub(crate) struct WorldHarness {
    pub(crate) sources: Arc<SwappableSources>,
    pub(crate) switches: ClientSwitches,
    wire: Wire,
    filter_tweets: FilterTweetsEndpoint,
}

impl WorldHarness {
    pub(crate) fn new() -> Self {
        let sources = Arc::new(SwappableSources::new());
        let switches = ClientSwitches::for_tests();
        let wire = Wire::new(Arc::clone(&sources) as _);
        let filter_tweets =
            FilterTweetsEndpoint::new(Arc::clone(wire.post_evaluator()), switches.clone());
        Self {
            sources,
            switches,
            wire,
            filter_tweets,
        }
    }

    pub(crate) async fn evaluate_world<O: PostObserver>(
        &self,
        world: &WorldSpec,
        level: SafetyLevel,
        tweets: &[(u64, Option<u64>)],
        retweet_merge: RetweetMerge,
        observer: &mut O,
    ) -> Vec<PostEvaluation> {
        run_post_evaluator(
            &self.sources,
            self.wire.post_evaluator(),
            &self.switches,
            world,
            level,
            tweets,
            retweet_merge,
            observer,
        )
        .await
    }

    pub(crate) async fn evaluate_tweets(
        &self,
        world: &WorldSpec,
        level: SafetyLevel,
        tweets: &[(u64, Option<u64>)],
    ) -> Vec<Outcome> {
        self.sources.set(world.build_sources());
        let ctx = world
            .viewer
            .client
            .context(world.viewer.id, world.viewer.country.as_deref());
        let req = vf_pb::EvaluateTweetsRequest {
            safety_level: thrift_level_for(level).unwrap(),
            viewer_id: world.viewer.id,
            tweets: tweets
                .iter()
                .map(|&(tid, outer)| tweet_data(tid, outer))
                .collect(),
        };
        self.wire.send_with_context(&ctx, req).await.unwrap()
    }

    pub(crate) async fn filter_tweets(
        &self,
        world: &WorldSpec,
        level: SafetyLevel,
        tweets: &[(u64, Option<u64>)],
    ) -> Vec<vf_pb::TweetVisibilityResult> {
        self.sources.set(world.build_sources());
        let req = vf_pb::VisibilityFilterRequest {
            safety_level: proto_level_for(level).unwrap().into(),
            viewer_id: world.viewer.id,
            country_code: world.viewer.country.clone(),
            tweets: tweets
                .iter()
                .map(|&(tid, _)| vf_pb::TweetInput {
                    tweet_id: tid,
                    author_id: None,
                })
                .collect(),
        };
        self.filter_tweets
            .handle(Request::new(req))
            .await
            .unwrap()
            .into_inner()
            .results
    }
}
