use super::{Role, Row, Subject};
use crate::hydration::Hydrator;
use crate::models::{
    ArticleLifecycle, AuthorMediaWarningReason, LabelInterstitial, NsfwViewerDropReason,
    PostCandidate, SafetyLabelType, TombstoneReason, Verdict, Viewer, ViewerAge,
};
use crate::rules::fixtures::{
    allow, author_viewer, blurred, candidate, dropped, label_interstitial, nsfw_viewer_dropped,
    on_client, sensitive_opt_in_viewer, tombstoned, tweet_candidate, viewer_with_age, AUTHOR_ID,
};
use crate::rules::SafetyLevel::{
    ConversationFocalTweet, ExploreNsfwRecommendations, ImmersiveExpandedRecommendations,
    SearchLatest, SearchTop, TimelineHome, TimelineHomeHydration, TimelineHomeRecommendations,
    TweetDetail,
};
use std::num::NonZeroU64;
use xai_visibility_filtering::models::FilteredReason;
use xai_x_thrift::action::InterstitialReason;

fn article_post(lifecycle: Option<ArticleLifecycle>) -> PostCandidate {
    let mut candidate = tweet_candidate(|t| t.article_id = NonZeroU64::new(1));
    candidate.post.article_lifecycle = lifecycle;
    candidate
}

fn every_role(verdict: fn() -> Verdict) -> Vec<(Role, Verdict)> {
    vec![
        (Role::NonFollower, verdict()),
        (Role::Follower, verdict()),
        (Role::LoggedOut, verdict()),
        (Role::Author, verdict()),
    ]
}

fn unpublished() -> Verdict {
    dropped(
        FilteredReason::UnspecifiedReason,
        "article_tweet_content/drop/unspecified",
    )
}

pub(super) fn rows() -> Vec<Row> {
    let mut author_sensitive_opt_in = sensitive_opt_in_viewer();
    if let Viewer::LoggedIn { id, .. } = &mut author_sensitive_opt_in.viewer {
        *id = AUTHOR_ID;
    }
    let mut rows = vec![
        Row {
            name: "article_draft",
            subject: Subject::Post(article_post(Some(ArticleLifecycle::Draft))),
            expect: every_role(unpublished),
            at: vec![(
                ConversationFocalTweet,
                Role::each([
                    Role::NonFollower,
                    Role::Follower,
                    Role::LoggedOut,
                    Role::Author,
                ]),
                tombstoned(
                    TombstoneReason::Unspecified,
                    "article_tweet_content/tombstone/unspecified",
                ),
            )],
        },
        Row {
            name: "article_soft_deleted",
            subject: Subject::Post(article_post(Some(ArticleLifecycle::SoftDeleted))),
            expect: every_role(unpublished),
            at: vec![],
        },
        Row {
            name: "article_without_lifecycle",
            subject: Subject::Post(article_post(None)),
            expect: every_role(unpublished),
            at: vec![],
        },
        Row {
            name: "article_published",
            subject: Subject::Post(article_post(Some(ArticleLifecycle::Published))),
            expect: every_role(allow),
            at: vec![],
        },
    ];
    for (name, has_media, flagged, restricts) in [
        ("nsfw_article_with_media", true, true, true),
        ("nsfw_article_without_media", false, true, false),
        ("unflagged_article_with_media", true, false, false),
    ] {
        let mut post = article_post(Some(ArticleLifecycle::Published));
        post.author.features.is_nsfw_user = flagged;
        post.post.tweet_features.nsfw.user = flagged;
        post.post.article_has_media = has_media;
        let underage = || Role::As("underage", viewer_with_age(ViewerAge::Known(17)));
        let no_stated_age = || {
            Role::As(
                "no_stated_age",
                on_client("web", "de", viewer_with_age(ViewerAge::NotStated)),
            )
        };
        let restricted = |reason, by| {
            if restricts {
                nsfw_viewer_dropped(reason, by)
            } else {
                allow()
            }
        };
        let author_dropped = |by| {
            if flagged {
                dropped(FilteredReason::ContainNsfwMedia, by)
            } else {
                allow()
            }
        };
        let sensitive_user_blur = || {
            if restricts {
                blurred(
                    InterstitialReason::SensitiveUser(true),
                    "nsfw_user/blur/sensitive_user",
                )
            } else {
                allow()
            }
        };
        let expect = vec![
            (
                underage(),
                restricted(
                    NsfwViewerDropReason::IsUnderage,
                    "sensitive_viewer_underage/drop",
                ),
            ),
            (
                no_stated_age(),
                restricted(
                    NsfwViewerDropReason::HasNoStatedAge,
                    "sensitive_viewer_no_stated_age/drop",
                ),
            ),
            (
                Role::LoggedOut,
                restricted(
                    NsfwViewerDropReason::LoggedOut,
                    "sensitive_viewer_logged_out/drop",
                ),
            ),
        ];
        let mut at = vec![(
            TimelineHomeHydration,
            Role::As(
                "adult_sensitive_off",
                on_client("web", "us", viewer_with_age(ViewerAge::Known(18))),
            ),
            sensitive_user_blur(),
        )];
        if flagged {
            let age_gated_viewers = Role::each([underage(), no_stated_age(), Role::LoggedOut]);
            at.extend([
                (
                    TimelineHomeRecommendations,
                    age_gated_viewers.clone(),
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "nsfw_user_author/drop/nsfw_media",
                    ),
                ),
                (
                    ExploreNsfwRecommendations,
                    age_gated_viewers.clone(),
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "nsfw_sensitive_viewer_user/drop/nsfw_media",
                    ),
                ),
                (
                    ImmersiveExpandedRecommendations,
                    age_gated_viewers.clone(),
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "nsfw_sensitive_viewer_user/drop/nsfw_media",
                    ),
                ),
                (
                    SearchTop,
                    age_gated_viewers.clone(),
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "safe_search_nsfw_user_author/drop/nsfw_media",
                    ),
                ),
                (
                    SearchLatest,
                    age_gated_viewers,
                    dropped(
                        FilteredReason::ContainNsfwMedia,
                        "safe_search_nsfw_user_author/drop/nsfw_media",
                    ),
                ),
            ]);
        }
        at.extend([
            (
                TimelineHomeHydration,
                Role::As(
                    "author_sensitive_opt_in",
                    on_client("web", "us", author_sensitive_opt_in.clone()),
                ),
                allow(),
            ),
            (
                TimelineHomeHydration,
                Role::As(
                    "author_sensitive_off",
                    on_client("web", "us", author_viewer()),
                ),
                sensitive_user_blur(),
            ),
            (
                TimelineHome,
                Role::As("adult_sensitive_off", viewer_with_age(ViewerAge::Known(18))),
                sensitive_user_blur(),
            ),
            (
                TimelineHome,
                Role::As("sensitive_opt_in", sensitive_opt_in_viewer()),
                allow(),
            ),
            (TimelineHome, Role::Author, allow()),
            (
                TimelineHomeRecommendations,
                Role::NonFollower,
                author_dropped("nsfw_user_author/drop/nsfw_media"),
            ),
            (
                ExploreNsfwRecommendations,
                Role::NonFollower,
                author_dropped("nsfw_sensitive_viewer_user/drop/nsfw_media"),
            ),
            (
                ExploreNsfwRecommendations,
                Role::As("sensitive_opt_in", sensitive_opt_in_viewer()),
                allow(),
            ),
            (ExploreNsfwRecommendations, Role::Author, allow()),
            (
                ImmersiveExpandedRecommendations,
                Role::NonFollower,
                author_dropped("nsfw_sensitive_viewer_user/drop/nsfw_media"),
            ),
            (
                ImmersiveExpandedRecommendations,
                Role::As("sensitive_opt_in", sensitive_opt_in_viewer()),
                allow(),
            ),
            (ImmersiveExpandedRecommendations, Role::Author, allow()),
        ]);
        rows.push(Row {
            name,
            subject: Subject::Post(post),
            expect,
            at,
        });
    }
    let mut creator = candidate()
        .with_label(SafetyLabelType::NSFW_HIGH_PRECISION)
        .with_edge(Hydrator::SuperFollowsExclusive)
        .build();
    creator.post.tweet_features.article_id = NonZeroU64::new(1);
    creator.post.tweet_features.exclusive_conversation_author_id = Some(42);
    creator.post.article_lifecycle = Some(ArticleLifecycle::Published);
    creator.post.article_has_media = true;
    rows.push(Row {
        name: "exclusive_nsfw_article_media_super_followed",
        subject: Subject::Post(creator),
        expect: vec![
            (
                Role::As(
                    "sensitive_opt_in",
                    on_client("web", "us", sensitive_opt_in_viewer()),
                ),
                dropped(
                    FilteredReason::ContainNsfwMedia,
                    "creator_tweet_nsfw/drop/nsfw_media",
                ),
            ),
            (
                Role::As(
                    "author_sensitive_opt_in",
                    on_client("web", "us", author_sensitive_opt_in.clone()),
                ),
                allow(),
            ),
        ],
        at: vec![(
            TweetDetail,
            Role::As(
                "author_sensitive_opt_in",
                on_client("web", "us", author_sensitive_opt_in),
            ),
            label_interstitial(
                LabelInterstitial::AuthorMediaWarning(AuthorMediaWarningReason::Nudity),
                "nsfw_high_precision/author_warning/nudity",
                None,
            ),
        )],
    });
    rows
}
