use super::{check_prop, Rng, Shrink};
use crate::hydration::{Hydrator, Hydrators};
use crate::models::viewer::ClientSwitchSet;
use crate::models::{
    ArticleLifecycle, AuthorFeatures, AuthorLabel, AuthorLabelSet, ClientCapability, ClientSwitch,
    CommunityModeration, ConversationControlFeatures, EdgeSet, MediaFeature, NsfwFeature,
    Placement, PostCandidate, PostEntity, PostText, RequestFacts, RequestViewer, RuleSwitch,
    RuleSwitchSet, SafetyLabelMap, SafetyLabelType, TweetFeatures, TweetId, UserCandidate,
    UserEntity, VerifyBlurSupport, Viewer, ViewerAge, ViewerFeatures, ViewerProfile,
};
use crate::rules::{Experiment, ExperimentSet, RequestExperiments, RuleEngine, SafetyLevel};
use std::num::NonZeroU64;
use strum::VariantArray;
use xai_core_entities::entities::{ConversationControl, ConversationControlArm, TakedownReason};

#[derive(Clone, Debug)]
struct PolicyFoldCase {
    level: SafetyLevel,
    viewer: ViewerFeatures,
    candidate: PostCandidate,
    placement: Placement,
}

impl PolicyFoldCase {
    fn generate(rng: &mut Rng) -> Self {
        let level = *rng.choose(SafetyLevel::VARIANTS);
        let viewer_id = rng.weighted(3, 4).then(|| *rng.choose(&[10u64, 100]));
        let mut switches_on = ClientSwitchSet::NONE;
        for &sw in ClientSwitch::VARIANTS {
            if rng.bool() {
                switches_on = switches_on.with(sw);
            }
        }
        let verify_blur_support = rng
            .weighted(3, 4)
            .then(|| *rng.choose(VerifyBlurSupport::VARIANTS));
        let mut rule_switches = RuleSwitchSet::NONE;
        for &sw in RuleSwitch::VARIANTS {
            if rng.bool() {
                rule_switches = rule_switches.with(sw);
            }
        }
        let mut exp_set = ExperimentSet::NONE;
        for &exp in Experiment::VARIANTS {
            if rng.bool() {
                exp_set = exp_set.with(exp);
            }
        }
        let country = rng
            .weighted(3, 4)
            .then(|| (*rng.choose(&["us", "gb", "de", "in", "ci"])).to_owned());
        let facts = RequestFacts::new(
            RequestViewer::new(viewer_id, country),
            ClientCapability {
                verify_blur_support,
                switches_on,
            },
        )
        .with_rule_switches(rule_switches)
        .with_experiments(RequestExperiments::resolved(exp_set));
        let viewer = match viewer_id {
            None => Viewer::LoggedOut,
            Some(id) => Viewer::LoggedIn {
                id,
                profile: ViewerProfile {
                    allows_sensitive_media: rng.bool(),
                    viewer_age: *rng.choose(&[
                        ViewerAge::Unknown,
                        ViewerAge::NotStated,
                        ViewerAge::Known(15),
                        ViewerAge::Known(25),
                    ]),
                    has_verified_badge: rng.bool(),
                    has_idv_premium: rng.bool(),
                    is_read_only: rng.bool(),
                    account_country_code: rng
                        .bool()
                        .then(|| (*rng.choose(&["us", "gb"])).to_owned()),
                    is_suspended: rng.weighted(1, 5),
                    is_deactivated: rng.weighted(1, 5),
                    has_uqf_enabled: rng.bool(),
                    mention_filter_is_following: rng.bool(),
                    has_blink_label: rng.bool(),
                    ..Default::default()
                },
                has_age_verified_18_label: rng.bool(),
            },
        };
        let viewer_features = ViewerFeatures { viewer, facts };

        let mut author_labels = AuthorLabelSet::default();
        for &al in AuthorLabel::VARIANTS {
            if rng.weighted(1, 8) {
                author_labels.insert(al);
            }
        }
        let author = UserEntity {
            id: *rng.choose(&[10u64, 20]),
            features: AuthorFeatures {
                is_suspended: rng.weighted(1, 6),
                is_deactivated: rng.weighted(1, 6),
                is_protected: rng.weighted(1, 5),
                is_nsfw_user: rng.weighted(1, 5),
                is_nsfw_admin: rng.weighted(1, 5),
                is_erased: rng.weighted(1, 8),
                is_offboarded: rng.weighted(1, 8),
            },
            labels: author_labels,
            ..Default::default()
        };
        let mut edges = EdgeSet::default();
        let mut failed = Hydrators::empty();
        for &h in Hydrator::VARIANTS {
            if rng.weighted(1, 6) {
                failed = failed.with(h);
            }
            if h.is_viewer_edge() && rng.weighted(1, 4) {
                edges = edges.with(h);
            }
        }
        let mut labels = SafetyLabelMap::default();
        for &lt in &[
            SafetyLabelType::BOUNCE,
            SafetyLabelType::NSFW_HIGH_PRECISION,
            SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION,
            SafetyLabelType::SPAM_HIGH_RECALL,
            SafetyLabelType::DO_NOT_AMPLIFY,
            SafetyLabelType::FOSNR_ABUSE_INSULTS,
            SafetyLabelType::FOSNR_VIOLENT_SPEECH,
            SafetyLabelType::MISINFO_CIVIC,
            SafetyLabelType::FOR_EMERGENCY_USE_ONLY,
            SafetyLabelType::REGULATED_GOODS_GAMBLING,
        ] {
            if rng.weighted(1, 5) {
                labels = labels.with_source(lt, "Episodic");
                if rng.bool() {
                    labels = labels.assigned_by_agent(lt);
                }
            }
        }
        let candidate = PostCandidate {
            author,
            edges,
            post: PostEntity {
                tweet_id: 1,
                source_tweet_id: rng.weighted(1, 4).then_some(5),
                tweet_features: TweetFeatures {
                    text: PostText::from("hello world"),
                    media: MediaFeature {
                        has_media: rng.bool(),
                        has_uploaded_media: rng.bool(),
                        has_dmca_media: rng.weighted(1, 6),
                        geo_allow_list: Vec::new(),
                        geo_deny_list: if rng.weighted(1, 6) {
                            vec!["us".to_owned()]
                        } else {
                            Vec::new()
                        },
                    },
                    takedown_reasons: if rng.weighted(1, 6) {
                        vec![TakedownReason::Dmca]
                    } else {
                        Vec::new()
                    },
                    nsfw: NsfwFeature {
                        user: rng.weighted(1, 5),
                        admin: rng.weighted(1, 5),
                    },
                    is_nullcast: rng.weighted(1, 6),
                    community_id: rng.weighted(1, 5).then(|| NonZeroU64::new(700).unwrap()),
                    trusted_friends_list_id: rng.weighted(1, 6).then_some(800),
                    latest_edit_tweet_id: rng.weighted(1, 5).then_some(2),
                    exclusive_conversation_author_id: rng.weighted(1, 6).then_some(20),
                    article_id: rng.weighted(1, 6).then(|| NonZeroU64::new(900).unwrap()),
                    narrowcast_place_id: rng.weighted(1, 6).then_some(5001),
                    reaction_context: None,
                    quoted_tweet_id: None,
                },
                safety_labels: labels,
                conversation_control: rng.weighted(1, 4).then(|| ConversationControlFeatures {
                    viewer_country: Some("us".into()),
                    control: ConversationControl {
                        arm: *rng.choose(&[
                            ConversationControlArm::ByInvitation,
                            ConversationControlArm::Community,
                            ConversationControlArm::Followers,
                            ConversationControlArm::MyNetwork,
                            ConversationControlArm::Subscribers,
                            ConversationControlArm::Co,
                        ]),
                        conversation_tweet_author_id: 20,
                        invited_user_ids: Vec::new(),
                        invite_via_mention: None,
                        allowed_country_codes: vec!["us".to_owned()],
                    },
                }),
                community_moderation: CommunityModeration {
                    is_hidden: rng.weighted(1, 6),
                    is_author_removed: rng.weighted(1, 6),
                },
                viewer_is_community_moderator: *rng.choose(&[None, Some(false), Some(true)]),
                viewer_is_removed_from_community: rng.weighted(1, 6),
                article_lifecycle: *rng.choose(&[
                    None,
                    Some(ArticleLifecycle::Published),
                    Some(ArticleLifecycle::Draft),
                    Some(ArticleLifecycle::SoftDeleted),
                ]),
                article_has_media: rng.bool(),
                reacted_to_post_safety_labels: SafetyLabelMap::default(),
                reacted_to_author_is_protected: rng.weighted(1, 6),
                conversation_root_author_blocks_viewer: rng.weighted(1, 6),
            },
            failed,
        };
        let placement = match rng.next_usize(3) {
            0 => Placement::Standalone,
            1 => Placement::InnerQuoted { outer: TweetId(9) },
            _ => Placement::RetweetSource,
        };
        Self {
            level,
            viewer: viewer_features,
            candidate,
            placement,
        }
    }
}

impl Shrink for PolicyFoldCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for h in self.candidate.failed.iter() {
            let mut candidate = self.candidate.clone();
            candidate.failed = candidate.failed.without(h);
            out.push(Self {
                candidate,
                ..self.clone()
            });
        }
        out
    }
}

#[test]
fn compiled_fold_agrees_with_uncompiled_interpreter_across_multi_hydrator_failures_and_switches() {
    let engine = RuleEngine::for_tests();
    check_prop(
        "compiled_fold_agrees_with_uncompiled_interpreter_across_multi_hydrator_failures_and_switches",
        400,
        PolicyFoldCase::generate,
        |case| {
            let served = engine.evaluate(case.level, &case.viewer, &case.candidate, case.placement);
            let uncompiled = engine.evaluate_uncompiled(
                case.level,
                &case.viewer,
                &case.candidate,
                case.placement,
            );
            if served != uncompiled {
                return Err(format!(
                    "Post Policy compiled vs uncompiled mismatch on {:?}:\n  compiled:   {served:?}\n  uncompiled: {uncompiled:?}",
                    case.level
                ));
            }
            let user = UserCandidate::author_of(&case.candidate);
            let user_served = engine.evaluate_user(case.level, &case.viewer, &user, case.placement);
            let user_uncompiled =
                engine.evaluate_user_uncompiled(case.level, &case.viewer, &user, case.placement);
            if user_served != user_uncompiled {
                return Err(format!(
                    "User Policy compiled vs uncompiled mismatch on {:?}:\n  compiled:   {user_served:?}\n  uncompiled: {user_uncompiled:?}",
                    case.level
                ));
            }
            Ok(())
        },
    );
}
