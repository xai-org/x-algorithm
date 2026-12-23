use super::{Role, Row, Subject};
use crate::hydration::Hydrator::TrustedFriends;
use crate::models::{TombstoneReason, TweetFeatures};
use crate::rules::fixtures::{
    allow, candidate, dropped, tombstoned, trusted_friends_dropped, CandidateBuilder,
};
use crate::rules::SafetyLevel::{ConversationFocalTweet, DesTweetDetail};
use xai_visibility_filtering::models::FilteredReason;

pub(super) fn rows() -> Vec<Row> {
    let trusted_friends = || {
        dropped(
            FilteredReason::UnspecifiedReason,
            "trusted_friends_tweet/drop/unspecified",
        )
    };
    let all_trusted_friends = || trusted_friends_dropped("all_trusted_friends_tweets/drop");
    vec![
        Row {
            name: "trusted_friends",
            subject: Subject::Post(trusted_friends_post().build()),
            expect: vec![
                (
                    Role::each([Role::NonFollower, Role::Follower, Role::LoggedOut]),
                    trusted_friends(),
                ),
                (Role::Author, allow()),
            ],
            at: vec![
                (
                    DesTweetDetail,
                    Role::each([
                        Role::NonFollower,
                        Role::Follower,
                        Role::LoggedOut,
                        Role::Author,
                    ]),
                    all_trusted_friends(),
                ),
                (
                    ConversationFocalTweet,
                    Role::each([Role::NonFollower, Role::Follower, Role::LoggedOut]),
                    tombstoned(
                        TombstoneReason::Unspecified,
                        "trusted_friends_tweet/tombstone/unspecified",
                    ),
                ),
                (ConversationFocalTweet, Role::Author, allow()),
            ],
        },
        Row {
            name: "trusted_friends_list_member_or_owner",
            subject: Subject::Post(trusted_friends_post().with_edge(TrustedFriends).build()),
            expect: vec![(Role::NonFollower, allow())],
            at: vec![(DesTweetDetail, Role::NonFollower, all_trusted_friends())],
        },
    ]
}

fn trusted_friends_post() -> CandidateBuilder {
    candidate().with_tweet_features(TweetFeatures {
        trusted_friends_list_id: Some(7),
        ..TweetFeatures::default()
    })
}
