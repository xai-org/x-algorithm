use super::{Role, Row, Subject};
use crate::hydration::Hydrator::{BlockedByAuthor, Blocks, Mutes, SuperFollowsExclusive};
use crate::models::{
    ArticleLifecycle, AuthorFeatures, CommunityModeration, LabelInterstitial,
    LimitedEngagementReason, Notice, PostCandidate, PostText, ReplyMutedKeywords,
    RestrictedKeywords, RuleSwitch, SafetyLabelType, TombstoneReason, TweetFeatures, ViewerAge,
    ViewerFeatures, ViewerProfile,
};
use crate::rules::fixtures::{
    allow, author_candidate, candidate, dropped, fosnr_abusive_quality, fosnr_level, fosnr_notice,
    label_interstitial, labeled, legacy_interstitial, limited, no_stated_age_viewer, tombstoned,
    viewer, viewer_in_country, viewer_with_age, viewer_with_profile, VIEWER_ID,
};
use crate::rules::SafetyLevel::{ConversationFocalTweet, DesTweetDetail};
use std::num::NonZeroU64;
use xai_core_entities::entities::{GizmoduckMutedKeyword, MuteOption, MuteSurface, TakedownReason};
use xai_visibility_filtering::models::FilteredReason;
use xai_x_thrift::action::AppealablePolicy;

fn exclusive(mut post: PostCandidate, is_reply: bool) -> PostCandidate {
    post.post.tweet_features.exclusive_conversation_author_id = Some(42);
    post.post.is_reply = is_reply;
    post
}

fn reply_muted_viewer(keyword: &str, option: Option<MuteOption>) -> ViewerFeatures {
    let keywords = [GizmoduckMutedKeyword {
        id: 1,
        keyword: keyword.to_owned(),
        mute_surfaces: vec![MuteSurface::TweetReplies],
        mute_options: option.into_iter().collect(),
    }];
    viewer_with_profile(ViewerProfile {
        reply_muted_keywords: ReplyMutedKeywords::of(&keywords),
        ..ViewerProfile::default()
    })
}

fn restricted_keyword_viewer(keyword: &str) -> ViewerFeatures {
    viewer_with_profile(ViewerProfile {
        restricted_keywords: RestrictedKeywords::of(&[keyword.to_owned()]),
        ..ViewerProfile::default()
    })
}

fn gambling_switch(viewer: ViewerFeatures) -> ViewerFeatures {
    let rule_switches = viewer
        .facts
        .rule_switches()
        .with(RuleSwitch::RegulatedGoodsGambling);
    ViewerFeatures {
        facts: viewer.facts.with_rule_switches(rule_switches),
        ..viewer
    }
}

fn community_post(moderation: CommunityModeration, author_protected: bool) -> PostCandidate {
    let mut post = candidate()
        .with_tweet_features(TweetFeatures {
            community_id: NonZeroU64::new(500),
            ..Default::default()
        })
        .with_author_features(AuthorFeatures {
            is_protected: author_protected,
            ..Default::default()
        })
        .build();
    post.post.community_moderation = moderation;
    post.post.viewer_is_community_moderator = Some(false);
    post
}

fn takedown_post(reason: TakedownReason) -> PostCandidate {
    candidate()
        .with_tweet_features(TweetFeatures {
            takedown_reasons: vec![reason],
            ..Default::default()
        })
        .build()
}

pub(super) fn rows() -> Vec<Row> {
    vec![
        Row {
            name: "conversation_reply_exclusive_reply",
            subject: Subject::Post(exclusive(candidate().build(), true)),
            expect: vec![
                (
                    Role::each([Role::NonFollower, Role::LoggedOut]),
                    dropped(
                        FilteredReason::ExclusiveTweet,
                        "exclusive_reply/drop/exclusive_tweet",
                    ),
                ),
                (Role::Author, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_exclusive_non_reply",
            subject: Subject::Post(exclusive(candidate().build(), false)),
            expect: vec![
                (
                    Role::each([Role::NonFollower, Role::LoggedOut]),
                    tombstoned(TombstoneReason::ExclusiveTweet, "exclusive_tweet/tombstone"),
                ),
                (Role::Author, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_root_author_blocks_viewer_exclusive",
            subject: Subject::Post(exclusive(
                candidate()
                    .with_edge(SuperFollowsExclusive)
                    .root_author_blocks_viewer()
                    .build(),
                false,
            )),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "root_author_blocks_viewer_exclusive_content/drop/unspecified",
                    ),
                ),
                (
                    Role::Author,
                    limited(
                        LimitedEngagementReason::RootAuthorBlockedViewer,
                        "blocked_viewer/limited_engagement/root_author_blocked_viewer",
                    ),
                ),
            ],
            at: vec![(
                DesTweetDetail,
                Role::Author,
                dropped(FilteredReason::ExclusiveTweet, "all_exclusive_tweets/drop"),
            )],
        },
        Row {
            name: "conversation_reply_risky_high_viz_reply_with_nsfw_hp",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::RISKY_HIGH_VIZ_REPLY)
                    .with_label(SafetyLabelType::NSFW_HIGH_PRECISION)
                    .build(),
            ),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "risky_high_viz_reply_with_nsfw_hp/drop/unspecified",
                    ),
                ),
                (
                    Role::Author,
                    legacy_interstitial("nsfw_high_precision/legacy_interstitial"),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_restricted_keyword",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        text: PostText::from("contains forbidden word"),
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::As("restricted", restricted_keyword_viewer("forbidden")),
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "restricted_keyword/drop/unspecified",
                    ),
                ),
                (Role::NonFollower, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_protected_community_tweet",
            subject: Subject::Post(community_post(CommunityModeration::default(), true)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "protected_community_tweet/tombstone/unspecified",
                ),
            )],
            at: vec![(
                ConversationFocalTweet,
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::ProtectedAuthor,
                    "protected_author/tombstone",
                ),
            )],
        },
        Row {
            name: "conversation_reply_hidden_community_tweet",
            subject: Subject::Post(community_post(
                CommunityModeration {
                    is_hidden: true,
                    is_author_removed: false,
                },
                false,
            )),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::CommunityTweetHidden,
                    "hidden_community_tweet/tombstone/community_tweet_hidden",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_author_removed_community_tweet",
            subject: Subject::Post(community_post(
                CommunityModeration {
                    is_hidden: false,
                    is_author_removed: true,
                },
                false,
            )),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "author_removed_community_tweet/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_spam_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::SPAM)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(TombstoneReason::Unspecified, "spam/tombstone/unspecified"),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_pdna_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::PDNA)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(TombstoneReason::Unspecified, "pdna/tombstone/unspecified"),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_bounce_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::BOUNCE)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(TombstoneReason::Bounced, "bounce/tombstone/bounced"),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_trusted_friends_tombstone",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        trusted_friends_list_id: Some(7),
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "trusted_friends_tweet/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_legal_takedown_tombstone",
            subject: Subject::Post(takedown_post(TakedownReason::LegalRequest {
                country_code: "us".to_owned(),
            })),
            expect: vec![(
                Role::As("in_us", viewer_in_country("us")),
                tombstoned(
                    TombstoneReason::LegalDemandsWithheldPost,
                    "legal_takedown/tombstone/legal_demands_withheld_post",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_local_laws_takedown_tombstone",
            subject: Subject::Post(takedown_post(TakedownReason::BystanderReport {
                country_code: "de".to_owned(),
            })),
            expect: vec![(
                Role::As("in_de", viewer_in_country("de")),
                tombstoned(
                    TombstoneReason::LocalLawsWithheldPost,
                    "local_laws_takedown/tombstone/local_laws_withheld_post",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_gambling_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::REGULATED_GOODS_GAMBLING)),
            expect: vec![(
                Role::As("switch_on", gambling_switch(viewer(VIEWER_ID))),
                tombstoned(
                    TombstoneReason::LocalLawsWithheldPost,
                    "regulated_goods_gambling/tombstone/local_laws_withheld_post",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_unpublished_article_tombstone",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        article_id: NonZeroU64::new(1),
                        ..Default::default()
                    })
                    .with_article_lifecycle(Some(ArticleLifecycle::Draft))
                    .build(),
            ),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "article_tweet_content/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_age_gating_tombstones",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::NSFW_HIGH_PRECISION)
                    .with_media()
                    .build(),
            ),
            expect: vec![
                (
                    Role::LoggedOut,
                    tombstoned(
                        TombstoneReason::NsfwLoggedOut,
                        "sensitive_viewer_logged_out/tombstone/nsfw_logged_out",
                    ),
                ),
                (
                    Role::As("underage", viewer_with_age(ViewerAge::Known(17))),
                    tombstoned(
                        TombstoneReason::NsfwViewerIsUnderage,
                        "sensitive_viewer_underage/tombstone",
                    ),
                ),
                (
                    Role::As("no_age_in_gb", no_stated_age_viewer("gb")),
                    tombstoned(
                        TombstoneReason::NsfwViewerHasNoStatedAge,
                        "sensitive_viewer_no_stated_age/tombstone",
                    ),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_low_quality_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::LOW_QUALITY)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "low_quality/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_spam_high_recall_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::SPAM_HIGH_RECALL)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "spam_high_recall/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_brazil_election_legal_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::BRAZIL_ELECTION_LEGAL)),
            expect: vec![(
                Role::As("in_br", viewer_in_country("br")),
                tombstoned(
                    TombstoneReason::Unspecified,
                    "brazil_election_legal/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_duplicate_content_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::DUPLICATE_CONTENT)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "duplicate_content/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_smyte_spam_tweet_tombstone",
            subject: Subject::Post(labeled(SafetyLabelType::SMYTE_SPAM_TWEET)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "smyte_spam_tweet/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_erased_author_tombstone",
            subject: Subject::Post(author_candidate(|a| a.is_erased = true)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "erased_author/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_deactivated_author_tombstone",
            subject: Subject::Post(author_candidate(|a| a.is_deactivated = true)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::DeactivatedAuthor,
                    "deactivated_author/tombstone",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_suspended_author_tombstone",
            subject: Subject::Post(author_candidate(|a| a.is_suspended = true)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::SuspendedAuthor,
                    "suspended_author/tombstone",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_offboarded_author_tombstone",
            subject: Subject::Post(author_candidate(|a| a.is_offboarded = true)),
            expect: vec![(
                Role::NonFollower,
                tombstoned(
                    TombstoneReason::Unspecified,
                    "offboarded_author/tombstone/unspecified",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_protected_author_tombstone",
            subject: Subject::Post(author_candidate(|a| a.is_protected = true)),
            expect: vec![
                (
                    Role::NonFollower,
                    tombstoned(
                        TombstoneReason::ProtectedAuthor,
                        "protected_author/tombstone",
                    ),
                ),
                (Role::Follower, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_muted_keyword_interstitial",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        text: PostText::from("major spoiler ahead"),
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::As("mutes_anyone", reply_muted_viewer("spoiler", None)),
                    label_interstitial(
                        LabelInterstitial::MatchesMutedKeyword("spoiler".to_owned()),
                        "muted_keyword_tweet_replies/interstitial",
                        None,
                    ),
                ),
                (
                    Role::As(
                        "mutes_oon",
                        reply_muted_viewer("spoiler", Some(MuteOption::ExcludeFollowingAccounts)),
                    ),
                    label_interstitial(
                        LabelInterstitial::MatchesMutedKeyword("spoiler".to_owned()),
                        "muted_keyword_tweet_replies/interstitial",
                        None,
                    ),
                ),
                (Role::NonFollower, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_viewer_blocks_author_interstitial",
            subject: Subject::Post(candidate().with_edge(Blocks).build()),
            expect: vec![
                (
                    Role::NonFollower,
                    label_interstitial(
                        LabelInterstitial::ViewerBlocksAuthor,
                        "reply_viewer_blocks_author/interstitial",
                        None,
                    ),
                ),
                (Role::LoggedOut, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_viewer_mutes_author_interstitial",
            subject: Subject::Post(candidate().with_edge(Mutes).build()),
            expect: vec![
                (
                    Role::NonFollower,
                    label_interstitial(
                        LabelInterstitial::ViewerMutesAuthor,
                        "reply_viewer_mutes_author/interstitial",
                        None,
                    ),
                ),
                (Role::LoggedOut, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_mutes_and_blocked_by_author_composed",
            subject: Subject::Post(
                candidate()
                    .with_edge(Mutes)
                    .with_edge(BlockedByAuthor)
                    .build(),
            ),
            expect: vec![(
                Role::NonFollower,
                label_interstitial(
                    LabelInterstitial::ViewerMutesAuthor,
                    "reply_viewer_mutes_author/interstitial",
                    Some((
                        LimitedEngagementReason::BlockedViewer,
                        "blocked_viewer/limited_engagement",
                    )),
                ),
            )],
            at: vec![],
        },
        Row {
            name: "conversation_reply_fosnr_l3_outranks_muted_and_does_not_compose",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::FOSNR_HATEFUL_CONDUCT)
                    .with_edge(Mutes)
                    .with_edge(BlockedByAuthor)
                    .build(),
            ),
            expect: vec![
                (
                    Role::Follower,
                    fosnr_level(
                        AppealablePolicy::HATEFUL_CONDUCT,
                        3,
                        true,
                        false,
                        "fosnr_hateful_conduct/soft_intervention/hateful_conduct",
                    ),
                ),
                (
                    Role::NonFollower,
                    fosnr_notice(
                        Notice::Interstitial,
                        AppealablePolicy::HATEFUL_CONDUCT,
                        3,
                        true,
                        false,
                        "fosnr_hateful_conduct/fosnr_interstitial",
                    ),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "conversation_reply_fosnr_l1_non_follower_outranks_muted_while_follower_yields",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::FOSNR_ABUSE_INSULTS)
                    .with_edge(Mutes)
                    .build(),
            ),
            expect: vec![
                (
                    Role::NonFollower,
                    fosnr_abusive_quality(
                        true,
                        false,
                        "fosnr_abuse_insults_non_follower/soft_intervention_abusive_quality",
                    ),
                ),
                (
                    Role::Follower,
                    label_interstitial(
                        LabelInterstitial::ViewerMutesAuthor,
                        "reply_viewer_mutes_author/interstitial",
                        None,
                    ),
                ),
            ],
            at: vec![],
        },
    ]
}
