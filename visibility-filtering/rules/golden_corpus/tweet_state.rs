use super::{Role, Row, Subject};
use crate::hydration::Hydrator;
use crate::models::{
    AuthorFeatures, ClientCapability, ClientSwitch, HomeTimelineMutedKeywords,
    LimitedEngagementReason, NotificationMutedKeywords, PostCandidate, PostText, RequestFacts,
    TombstoneReason, TweetFeatures, Viewer, ViewerFeatures, ViewerProfile,
};
use crate::rules::fixtures::{
    allow, candidate, dropped, limited, tombstoned, tweet_candidate, viewer, AUTHOR_ID, VIEWER_ID,
};
use crate::rules::SafetyLevel::{
    ConversationFocalTweet, ExploreNsfwRecommendations, TimelineHome, TimelineHomeHydration,
};
use std::num::NonZeroU64;
use xai_core_entities::entities::{GizmoduckMutedKeyword, MuteOption, MuteSurface};
use xai_visibility_filtering::models::FilteredReason;

pub(super) fn rows() -> Vec<Row> {
    vec![
        Row {
            name: "nullcast",
            subject: Subject::Post(tweet_candidate(|t| t.is_nullcast = true)),
            expect: vec![(
                Role::each([Role::NonFollower, Role::Author]),
                dropped(FilteredReason::TweetIsNullcast, "nullcasted_tweet/drop"),
            )],
            at: vec![],
        },
        Row {
            name: "nullcast_retweet",
            subject: Subject::Post({
                let features = TweetFeatures {
                    is_nullcast: true,
                    ..Default::default()
                };
                candidate()
                    .with_tweet_features(features)
                    .retweet_of(2)
                    .build()
            }),
            expect: vec![(Role::NonFollower, allow())],
            at: vec![],
        },
        Row {
            name: "nullcast_community",
            subject: Subject::Post(tweet_candidate(|t| {
                t.is_nullcast = true;
                t.community_id = NonZeroU64::new(500);
            })),
            expect: vec![(Role::NonFollower, allow())],
            at: vec![
                (
                    ExploreNsfwRecommendations,
                    Role::each([Role::NonFollower, Role::Author]),
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "outer_community_tweet/drop/unspecified",
                    ),
                ),
                (
                    ExploreNsfwRecommendations,
                    Role::InnerQuoted(Box::new(Role::NonFollower)),
                    allow(),
                ),
            ],
        },
        Row {
            name: "muted_keyword_home_timeline",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        text: PostText::from("spoiler alert"),
                        ..Default::default()
                    })
                    .with_edge(Hydrator::Follows)
                    .build(),
            ),
            expect: vec![
                (
                    Role::As(
                        "muting_follower",
                        home_timeline_muting(VIEWER_ID, "spoiler"),
                    ),
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "muted_keyword_home_timeline/drop/unspecified",
                    ),
                ),
                (
                    Role::As("muting_author", home_timeline_muting(AUTHOR_ID, "spoiler")),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "muted_keyword_notifications_on_post",
            subject: Subject::Post(
                candidate()
                    .with_tweet_features(TweetFeatures {
                        text: PostText::from("spoiler alert"),
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::As(
                        "muting_non_follower",
                        notifications_muting(VIEWER_ID, "spoiler"),
                    ),
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "muted_keyword/drop/unspecified",
                    ),
                ),
                (
                    Role::As("muting_author", notifications_muting(AUTHOR_ID, "spoiler")),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "protected_author_community_post",
            subject: Subject::Post(
                candidate()
                    .with_author_features(AuthorFeatures {
                        is_protected: true,
                        ..Default::default()
                    })
                    .with_tweet_features(TweetFeatures {
                        community_id: NonZeroU64::new(500),
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![
                (
                    Role::Follower,
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "protected_community_tweet/drop/unspecified",
                    ),
                ),
                (
                    Role::NonFollower,
                    dropped(FilteredReason::AuthorIsProtected, "protected_author/drop"),
                ),
                (Role::Author, allow()),
            ],
            at: vec![
                (
                    ConversationFocalTweet,
                    Role::Follower,
                    tombstoned(
                        TombstoneReason::Unspecified,
                        "protected_community_tweet/tombstone/unspecified",
                    ),
                ),
                (
                    ConversationFocalTweet,
                    Role::NonFollower,
                    tombstoned(
                        TombstoneReason::ProtectedAuthor,
                        "protected_author/tombstone",
                    ),
                ),
                (ConversationFocalTweet, Role::Author, allow()),
            ],
        },
        Row {
            name: "stale_edit",
            subject: Subject::Post(stale_candidate()),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::UnspecifiedReason,
                        "stale_tweet/drop/unspecified",
                    ),
                ),
                (
                    Role::Author,
                    limited(
                        LimitedEngagementReason::StaleTweet,
                        "stale_tweet/limited_engagement",
                    ),
                ),
            ],
            at: vec![
                (
                    TimelineHome,
                    Role::RetweetSource(Box::new(Role::NonFollower)),
                    allow(),
                ),
                (
                    TimelineHomeHydration,
                    Role::As(
                        "client_without_stale_tweet_limits",
                        ViewerFeatures {
                            facts: RequestFacts::default().with_client(
                                ClientCapability::DEFAULT.without(ClientSwitch::StaleTweetLimits),
                            ),
                            ..viewer(VIEWER_ID)
                        },
                    ),
                    allow(),
                ),
                (
                    TimelineHomeHydration,
                    Role::NonFollower,
                    limited(
                        LimitedEngagementReason::StaleTweet,
                        "stale_tweet/limited_engagement",
                    ),
                ),
            ],
        },
        Row {
            name: "stale_edit_retweet",
            subject: Subject::Post({
                let mut retweet = stale_candidate();
                retweet.post.source_tweet_id = Some(2);
                retweet
            }),
            expect: vec![],
            at: vec![(TimelineHome, Role::NonFollower, allow())],
        },
        Row {
            name: "current_edit",
            subject: Subject::Post(tweet_candidate(|t| t.latest_edit_tweet_id = Some(1))),
            expect: vec![(Role::NonFollower, allow())],
            at: vec![],
        },
        Row {
            name: "edit_ahead_of_its_chain",
            subject: Subject::Post(
                candidate()
                    .tweet_id(3)
                    .with_tweet_features(TweetFeatures {
                        latest_edit_tweet_id: Some(2),
                        ..Default::default()
                    })
                    .build(),
            ),
            expect: vec![(Role::NonFollower, allow())],
            at: vec![],
        },
    ]
}

fn stale_candidate() -> PostCandidate {
    tweet_candidate(|t| t.latest_edit_tweet_id = Some(2))
}

fn notifications_muting(viewer_id: u64, keyword: &str) -> ViewerFeatures {
    let keywords = [GizmoduckMutedKeyword {
        id: 1,
        keyword: keyword.to_owned(),
        mute_surfaces: vec![MuteSurface::Notifications],
        mute_options: vec![MuteOption::ExcludeFollowingAccounts],
    }];
    ViewerFeatures {
        viewer: Viewer::LoggedIn {
            id: viewer_id,
            profile: ViewerProfile {
                notification_muted_keywords: NotificationMutedKeywords::of(&keywords, &[]),
                ..ViewerProfile::default()
            },
            has_age_verified_18_label: false,
        },
        facts: RequestFacts::default(),
    }
}

fn home_timeline_muting(viewer_id: u64, keyword: &str) -> ViewerFeatures {
    let keywords = [GizmoduckMutedKeyword {
        id: 1,
        keyword: keyword.to_owned(),
        mute_surfaces: vec![MuteSurface::HomeTimeline],
        mute_options: vec![MuteOption::ExcludeFollowingAccounts],
    }];
    ViewerFeatures {
        viewer: Viewer::LoggedIn {
            id: viewer_id,
            profile: ViewerProfile {
                home_timeline_muted_keywords: HomeTimelineMutedKeywords::of(&keywords),
                ..ViewerProfile::default()
            },
            has_age_verified_18_label: false,
        },
        facts: RequestFacts::default(),
    }
}
