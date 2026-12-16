use super::{Role, Row, Subject};
use crate::hydration::Hydrator;
use crate::models::{
    AuthorFeatures, AuthorLabel, NsfwFeature, RequestFacts, SafetyLabelType, SearchContext,
    SearchQueryScope, TweetFeatures, ViewerFeatures,
};
use crate::rules::fixtures::{allow, candidate, dropped, labeled, viewer, VIEWER_ID};
use xai_visibility_filtering::models::FilteredReason;
use xai_visibility_filtering::search::SearchPreferences;

fn viewer_with_search(search: SearchContext) -> ViewerFeatures {
    let mut v = viewer(VIEWER_ID);
    v.facts = RequestFacts::default().with_search(search);
    v
}

fn safe_search_off() -> Role {
    Role::As(
        "safe_search_off",
        viewer_with_search(SearchContext {
            preferences: SearchPreferences {
                safe_search: false,
                hide_blocked_and_muted: true,
            },
            query_scope: SearchQueryScope::Unspecified,
        }),
    )
}

fn from_author() -> Role {
    Role::As(
        "from_author",
        viewer_with_search(SearchContext {
            preferences: SearchPreferences::default(),
            query_scope: SearchQueryScope::FromAuthor,
        }),
    )
}

fn show_blocked_and_muted() -> Role {
    Role::As(
        "show_blocked_and_muted",
        viewer_with_search(SearchContext {
            preferences: SearchPreferences {
                safe_search: true,
                hide_blocked_and_muted: false,
            },
            query_scope: SearchQueryScope::Unspecified,
        }),
    )
}

pub(super) fn rows() -> Vec<Row> {
    let mut rows = vec![
        Row {
            name: "search_viewer_blocks_author",
            subject: Subject::Post(candidate().with_edge(Hydrator::Blocks).build()),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::ViewerBlocksAuthor,
                        "search_viewer_blocks_author/drop",
                    ),
                ),
                (
                    Role::each([Role::LoggedOut, show_blocked_and_muted()]),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "search_viewer_mutes_author",
            subject: Subject::Post(candidate().with_edge(Hydrator::Mutes).build()),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::ViewerMutesAuthor,
                        "search_viewer_mutes_author/drop",
                    ),
                ),
                (
                    Role::each([Role::LoggedOut, show_blocked_and_muted()]),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "search_safe_search_nsfw_admin_author",
            subject: Subject::Post(
                candidate()
                    .with_author_features(AuthorFeatures {
                        is_nsfw_admin: true,
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "safe_search_nsfw_admin_author/drop/nsfw_media",
                    ),
                ),
                (
                    Role::each([Role::Author, safe_search_off(), from_author()]),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "search_safe_search_nsfw_user_author",
            subject: Subject::Post(
                candidate()
                    .with_author_features(AuthorFeatures {
                        is_nsfw_user: true,
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "safe_search_nsfw_user_author/drop/nsfw_media",
                    ),
                ),
                (
                    Role::each([Role::Author, safe_search_off(), from_author()]),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "search_safe_search_nsfw_admin_tweet_flag",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        nsfw: NsfwFeature {
                            admin: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "safe_search_nsfw_admin_tweet_flag/drop/nsfw_media",
                    ),
                ),
                (
                    Role::each([Role::Author, safe_search_off(), from_author()]),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "search_safe_search_nsfw_user_tweet_flag",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        nsfw: NsfwFeature {
                            user: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "safe_search_nsfw_user_tweet_flag/drop/nsfw_media",
                    ),
                ),
                (
                    Role::each([Role::Author, safe_search_off(), from_author()]),
                    allow(),
                ),
            ],
            at: vec![],
        },
    ];

    let author_label_rules = [
        (
            "search_blacklist_user_label",
            AuthorLabel::SearchBlacklist,
            FilteredReason::UnspecifiedReason,
            "search_blacklist_user_label/drop/unspecified",
            false,
            true,
            false,
        ),
        (
            "search_delayed_remediation_user_label",
            AuthorLabel::DelayedRemediation,
            FilteredReason::UnspecifiedReason,
            "delayed_remediation_user_label/drop/unspecified",
            false,
            false,
            false,
        ),
        (
            "search_egregious_nsfw_user_label",
            AuthorLabel::EgregiousNsfw,
            FilteredReason::ContainNsfwMedia,
            "egregious_nsfw_user_label/drop/nsfw_media",
            false,
            false,
            false,
        ),
        (
            "search_spammy_user_model_high_precision",
            AuthorLabel::SpammyUserModelHighPrecision,
            FilteredReason::UnspecifiedReason,
            "spammy_user_model_high_precision_user_label/drop/unspecified",
            true,
            true,
            false,
        ),
        (
            "search_not_graduated_user_label",
            AuthorLabel::NotGraduated,
            FilteredReason::UnspecifiedReason,
            "not_graduated_user_label/drop/unspecified",
            true,
            false,
            false,
        ),
        (
            "search_safe_search_nsfw_high_precision_user_label",
            AuthorLabel::NsfwHighPrecision,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_high_precision_user_label/drop/nsfw_media",
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_high_recall_user_label",
            AuthorLabel::NsfwHighRecall,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_high_recall_user_label/drop/nsfw_media",
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_avatar_user_label",
            AuthorLabel::NsfwAvatarImage,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_avatar_user_label/drop/nsfw_media",
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_banner_user_label",
            AuthorLabel::NsfwBannerImage,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_banner_user_label/drop/nsfw_media",
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_text_user_label",
            AuthorLabel::NsfwText,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_text_user_label/drop/nsfw_media",
            false,
            true,
            true,
        ),
        (
            "search_safe_search_abusive_high_recall_user_label",
            AuthorLabel::AbusiveHighRecall,
            FilteredReason::UnspecifiedReason,
            "safe_search_abusive_high_recall_user_label/drop/unspecified",
            true,
            true,
            true,
        ),
        (
            "search_safe_search_not_graduated_user_label",
            AuthorLabel::NotGraduated,
            FilteredReason::UnspecifiedReason,
            "safe_search_not_graduated_user_label/drop/unspecified",
            true,
            true,
            true,
        ),
        (
            "search_safe_search_downrank_spam_reply_user_label",
            AuthorLabel::DownrankSpamReply,
            FilteredReason::UnspecifiedReason,
            "safe_search_downrank_spam_reply_user_label/drop/unspecified",
            false,
            true,
            true,
        ),
    ];

    for (name, label, reason, rule, non_followers_only, relaxed_by_from, safe_search_only) in
        author_label_rules
    {
        let mut allowed = vec![Role::Author];
        if non_followers_only {
            allowed.push(Role::Follower);
        }
        if relaxed_by_from {
            allowed.push(from_author());
        }
        if safe_search_only {
            allowed.push(safe_search_off());
        }
        rows.push(Row {
            name,
            subject: Subject::Post(candidate().with_author_user_label(label).build()),
            expect: vec![
                (Role::NonFollower, dropped(reason, rule)),
                (Role::Each(allowed), allow()),
            ],
            at: vec![],
        });
    }

    let post_label_rules = [
        (
            "search_risky_high_viz_reply",
            SafetyLabelType::RISKY_HIGH_VIZ_REPLY,
            FilteredReason::UnspecifiedReason,
            "risky_high_viz_reply/drop/unspecified",
            false,
            false,
            false,
            false,
        ),
        (
            "search_low_quality",
            SafetyLabelType::LOW_QUALITY,
            FilteredReason::UnspecifiedReason,
            "low_quality/drop/unspecified",
            false,
            false,
            false,
            false,
        ),
        (
            "search_duplicate_content",
            SafetyLabelType::DUPLICATE_CONTENT,
            FilteredReason::UnspecifiedReason,
            "duplicate_content/drop/unspecified",
            false,
            false,
            false,
            false,
        ),
        (
            "search_blacklist_tweet",
            SafetyLabelType::SEARCH_BLACKLIST,
            FilteredReason::UnspecifiedReason,
            "search_blacklist_tweet/drop/unspecified",
            false,
            false,
            true,
            false,
        ),
        (
            "search_blacklist_high_recall_tweet",
            SafetyLabelType::SEARCH_BLACKLIST_HIGH_RECALL,
            FilteredReason::UnspecifiedReason,
            "search_blacklist_high_recall_tweet/drop/unspecified",
            false,
            false,
            true,
            false,
        ),
        (
            "search_smyte_spam_tweet",
            SafetyLabelType::SMYTE_SPAM_TWEET,
            FilteredReason::UnspecifiedReason,
            "smyte_spam_tweet/drop/unspecified",
            false,
            false,
            false,
            false,
        ),
        (
            "search_copypasta_spam_all_viewers",
            SafetyLabelType::COPYPASTA_SPAM,
            FilteredReason::UnspecifiedReason,
            "copypasta_spam_all_viewers/drop/unspecified",
            true,
            false,
            true,
            false,
        ),
        (
            "search_copypasta_spam_non_follower",
            SafetyLabelType::COPYPASTA_SPAM,
            FilteredReason::UnspecifiedReason,
            "copypasta_spam_non_follower/drop/unspecified",
            false,
            true,
            true,
            false,
        ),
        (
            "search_safe_search_gore_topic_high_recall",
            SafetyLabelType::GORE_AND_VIOLENCE_TOPIC_HIGH_RECALL,
            FilteredReason::UnspecifiedReason,
            "safe_search_gore_and_violence_topic_high_recall/drop/unspecified",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_high_precision",
            SafetyLabelType::NSFW_HIGH_PRECISION,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_high_precision/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_text_high_precision",
            SafetyLabelType::NSFW_TEXT_HIGH_PRECISION,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_text_high_precision/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_gore_high_precision",
            SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION,
            FilteredReason::ContainNsfwMedia,
            "safe_search_gore_and_violence_high_precision/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_reported_heuristics",
            SafetyLabelType::NSFW_REPORTED_HEURISTICS,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_reported_heuristics/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_gore_reported_heuristics",
            SafetyLabelType::GORE_AND_VIOLENCE_REPORTED_HEURISTICS,
            FilteredReason::ContainNsfwMedia,
            "safe_search_gore_and_violence_reported_heuristics/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_card_image",
            SafetyLabelType::NSFW_CARD_IMAGE,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_card_image/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_high_recall",
            SafetyLabelType::NSFW_HIGH_RECALL,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_high_recall/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_video",
            SafetyLabelType::NSFW_VIDEO,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_video/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_nsfw_text",
            SafetyLabelType::NSFW_TEXT,
            FilteredReason::ContainNsfwMedia,
            "safe_search_nsfw_text/drop/nsfw_media",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_abusive",
            SafetyLabelType::ABUSIVE,
            FilteredReason::UnspecifiedReason,
            "safe_search_abusive/drop/unspecified",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_gore_and_violence",
            SafetyLabelType::GORE_AND_VIOLENCE,
            FilteredReason::UnspecifiedReason,
            "safe_search_gore_and_violence/drop/unspecified",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_untrusted_url",
            SafetyLabelType::UNTRUSTED_URL,
            FilteredReason::UnspecifiedReason,
            "safe_search_untrusted_url/drop/unspecified",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_downrank_spam_reply",
            SafetyLabelType::DOWNRANK_SPAM_REPLY,
            FilteredReason::UnspecifiedReason,
            "safe_search_downrank_spam_reply/drop/unspecified",
            false,
            false,
            true,
            true,
        ),
        (
            "search_safe_search_bystander_abusive",
            SafetyLabelType::BYSTANDER_ABUSIVE,
            FilteredReason::UnspecifiedReason,
            "safe_search_bystander_abusive/drop/unspecified",
            false,
            false,
            true,
            true,
        ),
    ];

    for (
        name,
        label,
        reason,
        rule,
        everyone,
        non_followers_only,
        relaxed_by_from,
        safe_search_only,
    ) in post_label_rules
    {
        let mut allowed = Vec::new();
        if !everyone {
            allowed.push(Role::Author);
        }
        if non_followers_only {
            allowed.push(Role::Follower);
        }
        if relaxed_by_from {
            allowed.push(from_author());
        }
        if safe_search_only {
            allowed.push(safe_search_off());
        }
        let mut expect = vec![(Role::NonFollower, dropped(reason, rule))];
        if !allowed.is_empty() {
            expect.push((Role::Each(allowed), allow()));
        }
        rows.push(Row {
            name,
            subject: Subject::Post(labeled(label)),
            expect,
            at: vec![],
        });
    }

    rows
}
