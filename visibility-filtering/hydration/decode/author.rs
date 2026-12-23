use super::viewer::is_younger_than;
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::fallback_cache::{Column, FallbackCache};
use crate::models::{AuthorFeatures, AuthorLabel, AuthorLabelSet, AuthorProfile};
use std::time::Duration;
use xai_core_entities::entities::{GizmoduckUser, GizmoduckUserResult, UserResponseState};
use xai_x_thrift::user_labels::LabelValue;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecodedAuthor {
    pub(crate) features: AuthorFeatures,
    pub(crate) labels: AuthorLabelSet,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecodedActor {
    pub(crate) author: DecodedAuthor,
    pub(crate) profile: AuthorProfile,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CachedAuthor {
    #[default]
    Empty,
    Safety(AuthorFeatures),
    Full {
        features: AuthorFeatures,
        labels: AuthorLabelSet,
    },
}

pub(crate) type AuthorFallbackCache = FallbackCache<CachedAuthor>;

const _: () = assert!(size_of::<CachedAuthor>() == 16);

pub(crate) fn fallback_cache(capacity: usize) -> AuthorFallbackCache {
    FallbackCache::new("author", capacity)
}

pub(crate) struct AuthorSafetyColumn;

impl Column for AuthorSafetyColumn {
    type Entry = CachedAuthor;
    type Value = DecodedAuthor;
    type Stored = AuthorFeatures;
    const NAME: &'static str = "author";
    const EVICTS_ENTRY_ON_NOT_FOUND: bool = true;

    fn store(_key: u64, value: &DecodedAuthor) -> AuthorFeatures {
        value.features
    }
    fn read(_key: u64, entry: &CachedAuthor) -> Option<DecodedAuthor> {
        match *entry {
            CachedAuthor::Empty => None,
            CachedAuthor::Safety(features) | CachedAuthor::Full { features, .. } => {
                Some(DecodedAuthor {
                    features,
                    labels: AuthorLabelSet::default(),
                })
            }
        }
    }
    fn matches(_key: u64, entry: &CachedAuthor, value: &DecodedAuthor) -> bool {
        match entry {
            CachedAuthor::Empty => false,
            CachedAuthor::Safety(features) | CachedAuthor::Full { features, .. } => {
                *features == value.features
            }
        }
    }
    fn write(entry: &mut CachedAuthor, stored: AuthorFeatures) -> (bool, Option<AuthorFeatures>) {
        match entry {
            CachedAuthor::Empty => {
                *entry = CachedAuthor::Safety(stored);
                (false, None)
            }
            CachedAuthor::Safety(features) | CachedAuthor::Full { features, .. } => {
                (true, Some(std::mem::replace(features, stored)))
            }
        }
    }
    fn clear(entry: &mut CachedAuthor) -> Option<AuthorFeatures> {
        match std::mem::take(entry) {
            CachedAuthor::Empty => None,
            CachedAuthor::Safety(features) | CachedAuthor::Full { features, .. } => Some(features),
        }
    }
    fn holds(entry: &CachedAuthor) -> bool {
        !matches!(entry, CachedAuthor::Empty)
    }
}

pub(crate) struct AuthorWithLabelsColumn;

impl Column for AuthorWithLabelsColumn {
    type Entry = CachedAuthor;
    type Value = DecodedAuthor;
    type Stored = DecodedAuthor;
    const NAME: &'static str = "author";
    const EVICTS_ENTRY_ON_NOT_FOUND: bool = true;

    fn store(_key: u64, value: &DecodedAuthor) -> DecodedAuthor {
        *value
    }
    fn read(_key: u64, entry: &CachedAuthor) -> Option<DecodedAuthor> {
        match *entry {
            CachedAuthor::Full { features, labels } => Some(DecodedAuthor { features, labels }),
            CachedAuthor::Empty | CachedAuthor::Safety(_) => None,
        }
    }
    fn matches(_key: u64, entry: &CachedAuthor, value: &DecodedAuthor) -> bool {
        match entry {
            CachedAuthor::Empty | CachedAuthor::Safety(_) => false,
            CachedAuthor::Full { features, labels } => {
                *features == value.features && *labels == value.labels
            }
        }
    }
    fn write(entry: &mut CachedAuthor, stored: DecodedAuthor) -> (bool, Option<DecodedAuthor>) {
        let previous = Self::read(0, entry);
        *entry = CachedAuthor::Full {
            features: stored.features,
            labels: stored.labels,
        };
        (previous.is_some(), previous)
    }
    fn clear(entry: &mut CachedAuthor) -> Option<DecodedAuthor> {
        let previous = Self::read(0, entry);
        *entry = CachedAuthor::Empty;
        previous
    }
    fn holds(entry: &CachedAuthor) -> bool {
        matches!(entry, CachedAuthor::Full { .. })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AuthorNotFound {
    #[default]
    Unresolves,
    ReadsErased,
}

impl AuthorNotFound {
    pub(crate) fn read(
        self,
        authors: RawHydrationBatch<DecodedAuthor>,
    ) -> RawHydrationBatch<DecodedAuthor> {
        match self {
            AuthorNotFound::Unresolves => authors,
            AuthorNotFound::ReadsErased => {
                let mut authors = authors.into_hydrated();
                for decoded in authors.values_mut() {
                    if let Hydrated::NotFound = decoded {
                        *decoded = Hydrated::Found(erased_author());
                    }
                }
                HydrationBatch::from_hydrated(authors)
            }
        }
    }
}

fn erased_author() -> DecodedAuthor {
    DecodedAuthor {
        features: AuthorFeatures {
            is_erased: true,
            ..AuthorFeatures::default()
        },
        labels: AuthorLabelSet::default(),
    }
}

pub(crate) fn decoded_author(user: Hydrated<GizmoduckUserResult>) -> Hydrated<DecodedAuthor> {
    match user {
        Hydrated::Found(result) | Hydrated::Partial(result) => evaluable_author_features(result),
        Hydrated::NotFound => Hydrated::NotFound,
        Hydrated::Failed => Hydrated::Failed,
        Hydrated::Unanswered => Hydrated::Unanswered,
    }
}

pub(crate) fn decoded_actor(user: Hydrated<GizmoduckUserResult>) -> Hydrated<DecodedActor> {
    match user {
        Hydrated::Found(result) | Hydrated::Partial(result) => {
            let profile = result.user.as_ref().map(author_profile).unwrap_or_default();
            evaluable_author_features(result).map(|author| DecodedActor { author, profile })
        }
        Hydrated::NotFound => Hydrated::NotFound,
        Hydrated::Failed => Hydrated::Failed,
        Hydrated::Unanswered => Hydrated::Unanswered,
    }
}

const NEW_AUTHOR_AGE: Duration = Duration::from_secs(72 * 60 * 60);

fn author_profile(user: &GizmoduckUser) -> AuthorProfile {
    AuthorProfile {
        has_default_profile_image: !user.profile.has_profile_image,
        is_new_account: is_younger_than(user.created_at_msec, NEW_AUTHOR_AGE),
    }
}

fn evaluable_author_features(result: GizmoduckUserResult) -> Hydrated<DecodedAuthor> {
    match result.response_state {
        Some(UserResponseState::Failed | UserResponseState::Filtered) => Hydrated::Failed,
        Some(
            UserResponseState::NotFound
            | UserResponseState::SoftUser
            | UserResponseState::PeriscopeUser
            | UserResponseState::NoScreenNameUser,
        ) => Hydrated::NotFound,
        None | Some(UserResponseState::Found | UserResponseState::Partial)
            if result.user.is_none() =>
        {
            Hydrated::NotFound
        }
        None | Some(UserResponseState::Partial) => Hydrated::Partial(author_features(result)),
        Some(
            UserResponseState::Found
            | UserResponseState::DeactivatedUser
            | UserResponseState::SuspendedUser
            | UserResponseState::ProtectedUser
            | UserResponseState::ErasedUser
            | UserResponseState::UnsafeUser
            | UserResponseState::OffboardedUser,
        ) => Hydrated::Found(author_features(result)),
    }
}

fn author_features(user_result: GizmoduckUserResult) -> DecodedAuthor {
    user_result
        .user
        .map(|user| {
            let mut labels = AuthorLabelSet::default();
            for label in &user.labels.labels {
                if let Some(modeled) = author_label(LabelValue(label.label_value)) {
                    labels.insert(modeled);
                }
            }
            let features = AuthorFeatures {
                is_suspended: user.safety.suspended,
                is_deactivated: user.safety.deactivated,
                is_protected: user.safety.is_protected,
                is_nsfw_user: user.safety.nsfw_user,
                is_nsfw_admin: user.safety.nsfw_admin,
                is_erased: user.safety.erased,
                is_offboarded: user.safety.offboarded,
            };
            DecodedAuthor { features, labels }
        })
        .unwrap_or_default()
}

#[inline]
const fn author_label(value: LabelValue) -> Option<AuthorLabel> {
    Some(match value {
        LabelValue::NSFW_HIGH_RECALL => AuthorLabel::NsfwHighRecall,
        LabelValue::NSFW_HIGH_PRECISION => AuthorLabel::NsfwHighPrecision,
        LabelValue::NSFW_NEAR_PERFECT => AuthorLabel::NsfwNearPerfect,
        LabelValue::NSFW_AVATAR_IMAGE => AuthorLabel::NsfwAvatarImage,
        LabelValue::NSFW_BANNER_IMAGE => AuthorLabel::NsfwBannerImage,
        LabelValue::SPAM_HIGH_RECALL => AuthorLabel::SpamHighRecall,
        LabelValue::ABUSIVE_HIGH_RECALL => AuthorLabel::AbusiveHighRecall,
        LabelValue::COMPROMISED => AuthorLabel::Compromised,
        LabelValue::READ_ONLY => AuthorLabel::ReadOnly,
        LabelValue::IMPERSONATION_HIGH_PRECISION => AuthorLabel::ImpersonationHighPrecision,
        LabelValue::DO_NOT_AMPLIFY => AuthorLabel::DoNotAmplify,
        LabelValue::NOT_GRADUATED => AuthorLabel::NotGraduated,
        LabelValue::AGATHA_SPAM_TOP_USER => AuthorLabel::AgathaSpamTopUser,
        LabelValue::ENGAGEMENT_SPAMMER => AuthorLabel::EngagementSpammer,
        LabelValue::BLINK_WORST => AuthorLabel::BlinkWorst,
        LabelValue::DOWNRANK_SPAM_REPLY => AuthorLabel::DownrankSpamReply,
        LabelValue::SEARCH_BLACKLIST => AuthorLabel::SearchBlacklist,
        LabelValue::NSFW_TEXT => AuthorLabel::NsfwText,
        LabelValue::EGREGIOUS_NSFW => AuthorLabel::EgregiousNsfw,
        LabelValue::SPAMMY_USER_MODEL_HIGH_PRECISION => AuthorLabel::SpammyUserModelHighPrecision,
        LabelValue::DELAYED_REMEDIATION => AuthorLabel::DelayedRemediation,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_core_entities::entities::{GizmoduckUser, Label, Labels, Safety};

    #[test]
    fn response_states_decode_as_tweetypie_reads_them() {
        let suspended = GizmoduckUserResult {
            user: Some(GizmoduckUser {
                safety: Safety {
                    suspended: true,
                    ..Default::default()
                },
                ..Default::default()
            }),
            ..Default::default()
        };
        let found = Hydrated::Found(());
        for (state, expected) in [
            (Some(UserResponseState::Found), found.clone()),
            (Some(UserResponseState::DeactivatedUser), found.clone()),
            (Some(UserResponseState::SuspendedUser), found.clone()),
            (Some(UserResponseState::ProtectedUser), found.clone()),
            (Some(UserResponseState::ErasedUser), found.clone()),
            (Some(UserResponseState::OffboardedUser), found.clone()),
            (Some(UserResponseState::UnsafeUser), found),
            (Some(UserResponseState::Partial), Hydrated::Partial(())),
            (None, Hydrated::Partial(())),
            (Some(UserResponseState::NotFound), Hydrated::NotFound),
            (Some(UserResponseState::SoftUser), Hydrated::NotFound),
            (Some(UserResponseState::PeriscopeUser), Hydrated::NotFound),
            (
                Some(UserResponseState::NoScreenNameUser),
                Hydrated::NotFound,
            ),
            (Some(UserResponseState::Failed), Hydrated::Failed),
            (Some(UserResponseState::Filtered), Hydrated::Failed),
        ] {
            let author = evaluable_author_features(GizmoduckUserResult {
                response_state: state,
                ..suspended.clone()
            });
            assert_eq!(shape(&author), expected, "{state:?}");
            if let Some(author) = author.value() {
                assert!(author.features.is_suspended, "{state:?}");
            }
        }
        for state in [
            None,
            Some(UserResponseState::Found),
            Some(UserResponseState::Partial),
        ] {
            let author = evaluable_author_features(GizmoduckUserResult {
                response_state: state,
                user: None,
            });
            assert_eq!(shape(&author), Hydrated::NotFound, "{state:?} without user");
        }
    }

    fn shape(author: &Hydrated<DecodedAuthor>) -> Hydrated<()> {
        match author {
            Hydrated::Found(_) => Hydrated::Found(()),
            Hydrated::Partial(_) => Hydrated::Partial(()),
            Hydrated::NotFound => Hydrated::NotFound,
            Hydrated::Failed => Hydrated::Failed,
            Hydrated::Unanswered => Hydrated::Unanswered,
        }
    }

    fn user_with_labels(label_values: &[i32]) -> GizmoduckUserResult {
        GizmoduckUserResult {
            user: Some(GizmoduckUser {
                user_id: 1,
                labels: Labels {
                    labels: label_values
                        .iter()
                        .map(|&label_value| Label {
                            label_value,
                            created_at_msec: 0,
                        })
                        .collect(),
                },
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn every_author_label_variant_round_trips_from_its_thrift_constant() {
        use strum::VariantArray;

        let mappings = [
            (LabelValue::NSFW_HIGH_RECALL, AuthorLabel::NsfwHighRecall),
            (
                LabelValue::NSFW_HIGH_PRECISION,
                AuthorLabel::NsfwHighPrecision,
            ),
            (LabelValue::NSFW_NEAR_PERFECT, AuthorLabel::NsfwNearPerfect),
            (LabelValue::NSFW_AVATAR_IMAGE, AuthorLabel::NsfwAvatarImage),
            (LabelValue::NSFW_BANNER_IMAGE, AuthorLabel::NsfwBannerImage),
            (LabelValue::SPAM_HIGH_RECALL, AuthorLabel::SpamHighRecall),
            (
                LabelValue::ABUSIVE_HIGH_RECALL,
                AuthorLabel::AbusiveHighRecall,
            ),
            (LabelValue::COMPROMISED, AuthorLabel::Compromised),
            (LabelValue::READ_ONLY, AuthorLabel::ReadOnly),
            (
                LabelValue::IMPERSONATION_HIGH_PRECISION,
                AuthorLabel::ImpersonationHighPrecision,
            ),
            (LabelValue::DO_NOT_AMPLIFY, AuthorLabel::DoNotAmplify),
            (LabelValue::NOT_GRADUATED, AuthorLabel::NotGraduated),
            (
                LabelValue::AGATHA_SPAM_TOP_USER,
                AuthorLabel::AgathaSpamTopUser,
            ),
            (
                LabelValue::ENGAGEMENT_SPAMMER,
                AuthorLabel::EngagementSpammer,
            ),
            (LabelValue::BLINK_WORST, AuthorLabel::BlinkWorst),
            (
                LabelValue::DOWNRANK_SPAM_REPLY,
                AuthorLabel::DownrankSpamReply,
            ),
            (LabelValue::SEARCH_BLACKLIST, AuthorLabel::SearchBlacklist),
            (LabelValue::NSFW_TEXT, AuthorLabel::NsfwText),
            (LabelValue::EGREGIOUS_NSFW, AuthorLabel::EgregiousNsfw),
            (
                LabelValue::SPAMMY_USER_MODEL_HIGH_PRECISION,
                AuthorLabel::SpammyUserModelHighPrecision,
            ),
            (
                LabelValue::DELAYED_REMEDIATION,
                AuthorLabel::DelayedRemediation,
            ),
        ];

        let mut seen = AuthorLabelSet::default();
        for (thrift, variant) in mappings {
            assert_eq!(author_label(thrift), Some(variant), "{thrift:?}");
            let labels = author_features(user_with_labels(&[thrift.0])).labels;
            assert!(labels.has_label(variant), "{thrift:?}");
            seen.insert(variant);
        }
        for &variant in AuthorLabel::VARIANTS {
            assert!(
                seen.has_label(variant),
                "{variant:?} has no thrift mapping in author_label"
            );
        }

        let unmodelled = LabelValue::RECOMMENDATIONS_BLACKLIST;
        let labels = author_features(user_with_labels(&[
            unmodelled.0,
            LabelValue::SPAM_HIGH_RECALL.0,
        ]))
        .labels;
        let mut expected = AuthorLabelSet::default();
        expected.insert(AuthorLabel::SpamHighRecall);
        assert_eq!(labels, expected, "{unmodelled:?}");
    }

    #[test]
    fn author_columns_match_and_preserve_full_entries() {
        let mut labels = AuthorLabelSet::default();
        labels.insert(AuthorLabel::SpamHighRecall);
        let safety_only = DecodedAuthor {
            features: AuthorFeatures {
                is_protected: true,
                ..Default::default()
            },
            labels: AuthorLabelSet::default(),
        };
        let full = DecodedAuthor {
            features: safety_only.features,
            labels,
        };
        let changed_features = DecodedAuthor {
            features: AuthorFeatures {
                is_suspended: true,
                ..safety_only.features
            },
            labels: AuthorLabelSet::default(),
        };

        let empty = CachedAuthor::Empty;
        assert!(!AuthorSafetyColumn::matches(1, &empty, &safety_only));
        assert!(!AuthorWithLabelsColumn::matches(1, &empty, &full));

        let safety_entry = CachedAuthor::Safety(safety_only.features);
        assert!(AuthorSafetyColumn::matches(1, &safety_entry, &safety_only));
        assert!(AuthorSafetyColumn::matches(1, &safety_entry, &full));
        assert!(!AuthorSafetyColumn::matches(
            1,
            &safety_entry,
            &changed_features
        ));
        assert!(!AuthorWithLabelsColumn::matches(1, &safety_entry, &full));

        let full_entry = CachedAuthor::Full {
            features: full.features,
            labels: full.labels,
        };
        assert!(AuthorSafetyColumn::matches(1, &full_entry, &safety_only));
        assert!(AuthorWithLabelsColumn::matches(1, &full_entry, &full));
        assert!(!AuthorWithLabelsColumn::matches(
            1,
            &full_entry,
            &safety_only
        ));
        assert!(!AuthorWithLabelsColumn::matches(
            1,
            &full_entry,
            &changed_features
        ));

        let cache = fallback_cache(8);
        assert_eq!(
            cache
                .record_put_residency::<AuthorSafetyColumn>(1, safety_only)
                .as_deref(),
            Some("absent")
        );
        assert_eq!(
            cache
                .record_put_residency::<AuthorSafetyColumn>(1, safety_only)
                .as_deref(),
            Some("resident")
        );
        assert_eq!(
            cache
                .record_put_residency::<AuthorWithLabelsColumn>(1, full)
                .as_deref(),
            Some("absent")
        );
        assert_eq!(
            cache
                .record_put_residency::<AuthorWithLabelsColumn>(1, full)
                .as_deref(),
            Some("resident")
        );
        assert_eq!(
            cache
                .record_put_residency::<AuthorSafetyColumn>(1, safety_only)
                .as_deref(),
            Some("resident")
        );
        assert_eq!(cache.get::<AuthorWithLabelsColumn>(1), Some(full));
        assert_eq!(
            cache
                .record_put_residency::<AuthorSafetyColumn>(1, changed_features)
                .as_deref(),
            Some("resident")
        );
        assert_eq!(
            cache.get::<AuthorWithLabelsColumn>(1),
            Some(DecodedAuthor {
                features: changed_features.features,
                labels,
            })
        );
    }
}
