use super::{check_prop, Rng, Shrink};
use crate::hydration::{Hydrator, Hydrators};
use crate::models::viewer::ClientSwitchSet;
use crate::models::{
    ArticleLifecycle, AuthorFeatures, AuthorLabel, AuthorProfile, ClientCapability, ClientSwitch,
    CommunityModeration, ConversationControlFeatures, EdgeSet, HomeTimelineMutedKeywords,
    MediaFeature, NotificationFilters, NotificationMutedKeywords, NsfwFeature, Placement,
    PostCandidate, PostText, Quote, QuoteLink, ReplyMutedKeywords, RequestFacts, RequestViewer,
    RestrictedKeywords, RuleSwitch, RuleSwitchSet, SafetyLabelType, SearchContext,
    SearchQueryScope, TweetFeatures, TweetId, UserCandidate, VerifyBlurSupport, Viewer, ViewerAge,
    ViewerFeatures, ViewerProfile,
};
use crate::rules::fixtures::candidate;
use crate::rules::{
    Experiment, ExperimentSet, LevelSpec, RequestExperiments, RuleEngine, SafetyLevel,
};
use std::num::NonZeroU64;
use strum::VariantArray;
use xai_core_entities::entities::{
    ConversationControl, ConversationControlArm, GizmoduckMutedKeyword, MuteOption, MuteSurface,
    TakedownReason,
};
use xai_visibility_filtering::search::SearchPreferences;

const POLICY_FOLD_LABELS: &[SafetyLabelType] = &[
    SafetyLabelType::BOUNCE,
    SafetyLabelType::PDNA,
    SafetyLabelType::SPAM,
    SafetyLabelType::NSFW_HIGH_PRECISION,
    SafetyLabelType::NSFW_HIGH_RECALL,
    SafetyLabelType::NSFW_CARD_IMAGE,
    SafetyLabelType::NSFW_TEXT,
    SafetyLabelType::NSFW_TEXT_HIGH_PRECISION,
    SafetyLabelType::NSFW_VIDEO,
    SafetyLabelType::NSFW_REPORTED_HEURISTICS,
    SafetyLabelType::GORE_AND_VIOLENCE,
    SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION,
    SafetyLabelType::GORE_AND_VIOLENCE_REPORTED_HEURISTICS,
    SafetyLabelType::GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL,
    SafetyLabelType::GROK_NSFA,
    SafetyLabelType::SOFT_NSFW,
    SafetyLabelType::SPAM_HIGH_RECALL,
    SafetyLabelType::SMYTE_SPAM_TWEET,
    SafetyLabelType::COPYPASTA_SPAM,
    SafetyLabelType::LOW_QUALITY,
    SafetyLabelType::DUPLICATE_CONTENT,
    SafetyLabelType::DUPLICATE_MENTION,
    SafetyLabelType::DO_NOT_AMPLIFY,
    SafetyLabelType::MALICIOUS_URL,
    SafetyLabelType::UNTRUSTED_URL,
    SafetyLabelType::ABUSIVE,
    SafetyLabelType::BYSTANDER_ABUSIVE,
    SafetyLabelType::DOWNRANK_SPAM_REPLY,
    SafetyLabelType::HIGH_PROACTIVE_TOS_SCORE,
    SafetyLabelType::SEARCH_BLACKLIST,
    SafetyLabelType::SEARCH_BLACKLIST_HIGH_RECALL,
    SafetyLabelType::RISKY_HIGH_VIZ_REPLY,
    SafetyLabelType::BRAZIL_ELECTION_LEGAL,
    SafetyLabelType::DYNAMIC_PRODUCT_AD,
    SafetyLabelType::FOSNR_ABUSE,
    SafetyLabelType::FOSNR_ABUSE_INSULTS,
    SafetyLabelType::FOSNR_APPEAL_SUBMITTED,
    SafetyLabelType::FOSNR_CIVIC_INTEGRITY,
    SafetyLabelType::FOSNR_HATEFUL_CONDUCT,
    SafetyLabelType::FOSNR_VIOLENT_SPEECH,
    SafetyLabelType::MISINFO_CIVIC,
    SafetyLabelType::MISINFO_GENERIC,
    SafetyLabelType::MISINFO_MEDICAL,
    SafetyLabelType::MISINFO_CRISIS,
    SafetyLabelType::IPI_DEVELOPMENT_ONLY,
    SafetyLabelType::FOR_EMERGENCY_USE_ONLY,
    SafetyLabelType::REGULATED_GOODS_GAMBLING,
];

const COUNTRIES: &[&str] = &["us", "gb", "de", "br", "in", "sa", "tr", "jp", "kw", "ci"];

#[derive(Clone, Debug)]
struct PolicyFoldCase {
    level: SafetyLevel,
    viewer: ViewerFeatures,
    candidate: PostCandidate,
    quote: Option<Quote>,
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
            .weighted(4, 5)
            .then(|| (*rng.choose(COUNTRIES)).to_owned());
        let search = SearchContext {
            preferences: SearchPreferences {
                safe_search: rng.bool(),
                hide_blocked_and_muted: rng.bool(),
            },
            query_scope: if rng.bool() {
                SearchQueryScope::FromAuthor
            } else {
                SearchQueryScope::Unspecified
            },
        };
        let facts = RequestFacts::new(
            RequestViewer::new(viewer_id, country.clone()),
            ClientCapability {
                verify_blur_support,
                switches_on,
            },
        )
        .with_rule_switches(rule_switches)
        .with_experiments(RequestExperiments::resolved(exp_set))
        .with_search(search);

        let viewer = match viewer_id {
            None => Viewer::LoggedOut,
            Some(id) => {
                let account_country_code = match rng.next_usize(4) {
                    0 | 1 => country.clone(),
                    2 => Some((*rng.choose(COUNTRIES)).to_owned()),
                    _ => None,
                };
                let mut muted_keywords = Vec::new();
                for (keyword_id, surface) in [
                    (1i64, MuteSurface::Notifications),
                    (2, MuteSurface::HomeTimeline),
                    (3, MuteSurface::TweetReplies),
                ] {
                    if rng.weighted(1, 3) {
                        let word = *rng.choose(&["hello", "spoiler"]);
                        let mute_options = if rng.bool() {
                            vec![MuteOption::ExcludeFollowingAccounts]
                        } else {
                            Vec::new()
                        };
                        muted_keywords.push(GizmoduckMutedKeyword {
                            id: keyword_id,
                            keyword: word.to_owned(),
                            mute_surfaces: vec![surface],
                            mute_options,
                        });
                    }
                }
                let restricted: Vec<String> = if rng.weighted(1, 3) {
                    vec![(*rng.choose(&["hello", "restricted"])).to_owned()]
                } else {
                    Vec::new()
                };
                Viewer::LoggedIn {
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
                        account_country_code,
                        is_suspended: rng.weighted(1, 5),
                        is_deactivated: rng.weighted(1, 5),
                        has_uqf_enabled: rng.bool(),
                        mention_filter_is_following: rng.bool(),
                        has_blink_label: rng.bool(),
                        notification_filters: NotificationFilters {
                            no_confirmed_email: rng.weighted(1, 4),
                            no_confirmed_phone: rng.weighted(1, 4),
                            default_profile_image: rng.weighted(1, 4),
                            new_users: rng.weighted(1, 4),
                            not_followed_by: rng.weighted(1, 4),
                        },
                        notification_muted_keywords: NotificationMutedKeywords::of(
                            &muted_keywords,
                            &restricted,
                        ),
                        home_timeline_muted_keywords: HomeTimelineMutedKeywords::of(
                            &muted_keywords,
                        ),
                        reply_muted_keywords: ReplyMutedKeywords::of(&muted_keywords),
                        restricted_keywords: RestrictedKeywords::of(&restricted),
                    },
                    has_age_verified_18_label: rng.bool(),
                }
            }
        };
        let viewer_features = ViewerFeatures { viewer, facts };

        let author_id = *rng.choose(&[10u64, 20]);
        let post_text = *rng.choose(&["hello world", "spoiler alert", "plain text"]);
        let mut builder = candidate()
            .tweet_id(1)
            .author_id(author_id)
            .with_author_features(AuthorFeatures {
                is_suspended: rng.weighted(1, 6),
                is_deactivated: rng.weighted(1, 6),
                is_protected: rng.weighted(1, 5),
                is_nsfw_user: rng.weighted(1, 5),
                is_nsfw_admin: rng.weighted(1, 5),
                is_erased: rng.weighted(1, 8),
                is_offboarded: rng.weighted(1, 8),
            })
            .with_tweet_features(TweetFeatures {
                text: PostText::from(post_text),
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
                exclusive_conversation_author_id: rng.weighted(1, 5).then_some(20),
                article_id: rng.weighted(1, 6).then(|| NonZeroU64::new(900).unwrap()),
                narrowcast_place_id: rng.weighted(1, 6).then_some(5001),
                reaction_context: None,
                quoted_tweet_id: None,
            })
            .with_community_moderation(CommunityModeration {
                is_hidden: rng.weighted(1, 6),
                is_author_removed: rng.weighted(1, 6),
            })
            .with_viewer_is_community_moderator(*rng.choose(&[None, Some(false), Some(true)]))
            .with_article_lifecycle(*rng.choose(&[
                None,
                Some(ArticleLifecycle::Published),
                Some(ArticleLifecycle::Draft),
                Some(ArticleLifecycle::SoftDeleted),
            ]));
        for &al in AuthorLabel::VARIANTS {
            if rng.weighted(1, 8) {
                builder = builder.with_author_user_label(al);
            }
        }
        for &h in Hydrator::VARIANTS {
            if rng.weighted(1, 6) {
                builder = builder.with_failed_node(h);
            }
            if h.is_viewer_edge()
                && !Hydrators::BLOCKED_BY_CONVERSATION_ROOT_AUTHOR.contains(h)
                && rng.weighted(1, 4)
            {
                builder = builder.with_edge(h);
            }
        }
        for &lt in POLICY_FOLD_LABELS {
            if rng.weighted(1, 10) {
                builder = builder.with_label_source(lt, "Episodic");
                if rng.bool() {
                    builder = builder.with_agent_label(lt);
                }
            }
        }
        if rng.weighted(1, 4) {
            builder = builder.retweet_of(5);
        }
        if rng.weighted(1, 4) {
            builder = builder.with_conversation_control(ConversationControlFeatures {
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
            });
        }
        if rng.weighted(1, 6) {
            builder = builder.viewer_removed_from_community();
        }
        if rng.bool() {
            builder = builder.with_article_media();
        }
        if rng.weighted(1, 6) {
            builder = builder.with_reacted_to_post_labels(&[SafetyLabelType::NSFW_HIGH_PRECISION]);
        }
        if rng.weighted(1, 6) {
            builder = builder.with_protected_reacted_to_author();
        }
        if rng.weighted(1, 6) {
            builder = builder.root_author_blocks_viewer();
        }
        let mut candidate = builder.build();
        candidate.post.is_reply = rng.bool();
        candidate.author.profile = AuthorProfile {
            has_default_profile_image: rng.weighted(1, 4),
            is_new_account: rng.weighted(1, 4),
        };
        candidate.author.lacks_confirmed_email = rng.weighted(1, 4);
        candidate.author.lacks_verified_phone = rng.weighted(1, 4);

        let quote = rng.bool().then(|| {
            let mut pair_edges = EdgeSet::default();
            if rng.weighted(1, 3) {
                pair_edges = pair_edges.with(Hydrator::AuthorBlocksOuterAuthor);
            }
            if rng.weighted(1, 3) {
                pair_edges = pair_edges.with(Hydrator::OuterAuthorFollowsAuthor);
            }
            Quote {
                link: QuoteLink {
                    outer: TweetId(9),
                    quoting_author: *rng.choose(&[author_id, 30]),
                },
                pair_edges,
            }
        });

        let placement = match rng.next_usize(3) {
            0 => Placement::Standalone,
            1 => Placement::InnerQuoted { outer: TweetId(9) },
            _ => Placement::RetweetSource,
        };
        Self {
            level,
            viewer: viewer_features,
            candidate,
            quote,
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
        600,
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
            if matches!(
                case.level.spec(),
                LevelSpec::QuotePass { .. } | LevelSpec::Notifications { .. }
            ) {
                let user = UserCandidate {
                    quote: case.quote,
                    ..UserCandidate::author_of(&case.candidate)
                };
                let user_served =
                    engine.evaluate_user(case.level, &case.viewer, &user, case.placement);
                let user_uncompiled = engine.evaluate_user_uncompiled(
                    case.level,
                    &case.viewer,
                    &user,
                    case.placement,
                );
                if user_served != user_uncompiled {
                    return Err(format!(
                        "User Policy compiled vs uncompiled mismatch on {:?}:\n  compiled:   {user_served:?}\n  uncompiled: {user_uncompiled:?}",
                        case.level
                    ));
                }
            }
            Ok(())
        },
    );
}
