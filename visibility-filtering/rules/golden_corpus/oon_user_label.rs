use super::{Role, Row, Subject};
use crate::models::{AuthorLabel, PostCandidate};
use crate::rules::fixtures::{allow, candidate, dropped};
use crate::rules::SafetyLevel::TimelineHome;
use xai_visibility_filtering::models::FilteredReason;

enum HomePolicy {
    Allow,
    Skip,
}

pub(super) fn rows() -> Vec<Row> {
    let non_authors = [
        (
            "nsfw_high_recall_user_label",
            AuthorLabel::NsfwHighRecall,
            "nsfw_high_recall_user_label/drop/unspecified",
            HomePolicy::Allow,
        ),
        (
            "nsfw_high_precision_user_label",
            AuthorLabel::NsfwHighPrecision,
            "nsfw_high_precision_user_label/drop/unspecified",
            HomePolicy::Skip,
        ),
        (
            "spam_high_recall_user_label",
            AuthorLabel::SpamHighRecall,
            "spam_high_recall_user_label/drop/unspecified",
            HomePolicy::Skip,
        ),
        (
            "compromised_user_label",
            AuthorLabel::Compromised,
            "compromised_user_label/drop/unspecified",
            HomePolicy::Skip,
        ),
        (
            "read_only_user_label",
            AuthorLabel::ReadOnly,
            "read_only_user_label/drop/unspecified",
            HomePolicy::Skip,
        ),
        (
            "impersonation_user_label",
            AuthorLabel::ImpersonationHighPrecision,
            "impersonation_high_precision_user_label/drop/unspecified",
            HomePolicy::Skip,
        ),
        (
            "nsfw_avatar_user_label",
            AuthorLabel::NsfwAvatarImage,
            "nsfw_avatar_image_user_label/drop/unspecified",
            HomePolicy::Skip,
        ),
        (
            "nsfw_banner_user_label",
            AuthorLabel::NsfwBannerImage,
            "nsfw_banner_image_user_label/drop/unspecified",
            HomePolicy::Skip,
        ),
        (
            "nsfw_near_perfect_user_label",
            AuthorLabel::NsfwNearPerfect,
            "nsfw_near_perfect_user_label/drop/unspecified",
            HomePolicy::Allow,
        ),
    ];
    let non_followers = [
        (
            "abusive_high_recall_user_label",
            AuthorLabel::AbusiveHighRecall,
            "abusive_high_recall_user_label/drop/unspecified",
        ),
        (
            "do_not_amplify_user_label",
            AuthorLabel::DoNotAmplify,
            "do_not_amplify_user_label/drop/unspecified",
        ),
    ];
    non_authors
        .into_iter()
        .map(|(name, label, by, home)| Row {
            name,
            subject: Subject::Post(user_labeled(label)),
            expect: vec![
                (
                    Role::each([Role::NonFollower, Role::Follower]),
                    dropped(FilteredReason::UnspecifiedReason, by),
                ),
                (Role::Author, allow()),
            ],
            at: match home {
                HomePolicy::Allow => vec![(TimelineHome, Role::NonFollower, allow())],
                HomePolicy::Skip => vec![],
            },
        })
        .chain(non_followers.into_iter().map(|(name, label, by)| Row {
            name,
            subject: Subject::Post(user_labeled(label)),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(FilteredReason::UnspecifiedReason, by),
                ),
                (Role::each([Role::Follower, Role::Author]), allow()),
            ],
            at: vec![],
        }))
        .collect()
}

fn user_labeled(label: AuthorLabel) -> PostCandidate {
    candidate().with_author_user_label(label).build()
}
