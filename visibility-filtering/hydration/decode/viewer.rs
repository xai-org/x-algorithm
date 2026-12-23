use crate::models::{
    HomeTimelineMutedKeywords, NotificationFilters, NotificationMutedKeywords, ReplyMutedKeywords,
    RestrictedKeywords, ViewerAge, ViewerProfile,
};
use std::time::Duration;
use xai_core_entities::entities::{
    AccessPolicy, GizmoduckMuteSettings, GizmoduckUser, Labels, MentionFilter, Safety,
    SubscriptionLevel, UniversalQualityFiltering, VerifiedType,
};
use xai_core_entities::gizmoduck_client::QueryFields;
use xai_x_thrift::user_labels::LabelValue;

fn has_verified_badge(verified_type: Option<VerifiedType>, is_blue_verified: bool) -> bool {
    matches!(
        verified_type,
        Some(VerifiedType::Business | VerifiedType::Government)
    ) || is_blue_verified
}

fn has_idv_premium(
    subscription_level: Option<SubscriptionLevel>,
    verified_type: Option<VerifiedType>,
) -> bool {
    matches!(
        subscription_level,
        Some(SubscriptionLevel::Premium | SubscriptionLevel::PremiumPlus)
    ) || matches!(
        verified_type,
        Some(VerifiedType::Business | VerifiedType::Government)
    )
}

fn has_age_verified_18_label(labels: &Labels) -> bool {
    labels
        .labels
        .iter()
        .any(|label| LabelValue(label.label_value) == LabelValue::AGE_VERIFIED_18)
}

fn has_blink_label(labels: &Labels) -> bool {
    labels.labels.iter().any(|label| {
        matches!(
            LabelValue(label.label_value),
            LabelValue::BLINK_WORST | LabelValue::BLINK_BAD | LabelValue::BLINK_QUESTIONABLE
        )
    })
}

fn notification_filters(settings: &GizmoduckMuteSettings) -> NotificationFilters {
    let filters = &settings.advanced_notification_filters;
    NotificationFilters {
        no_confirmed_email: filters.filter_no_confirmed_email,
        no_confirmed_phone: filters.filter_no_confirmed_phone,
        default_profile_image: filters.filter_default_profile_image,
        new_users: filters.filter_new_users,
        not_followed_by: filters.filter_not_followed_by,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum ViewerState {
    Offboarded,
    Erased,
    Deactivated,
    Suspended,
    Active,
}

impl ViewerState {
    fn of(safety: &Safety) -> Self {
        if safety.offboarded {
            Self::Offboarded
        } else if safety.erased {
            Self::Erased
        } else if safety.deactivated {
            Self::Deactivated
        } else if safety.suspended {
            Self::Suspended
        } else {
            Self::Active
        }
    }
}

#[derive(Default)]
pub(crate) struct DecodedViewer {
    pub(crate) profile: ViewerProfile,
    pub(crate) has_age_verified_18_label: bool,
    pub(crate) found: bool,
    pub(crate) state: Option<ViewerState>,
}

pub(crate) fn decode_viewer(user: Option<&GizmoduckUser>, fields: &[QueryFields]) -> DecodedViewer {
    let Some(user) = user else {
        return DecodedViewer::default();
    };
    let (
        mut has_account,
        mut has_safety,
        mut has_extended_profile,
        mut has_labels,
        mut has_mutes,
        mut has_extended_account,
    ) = (false, false, false, false, false, false);
    for &field in fields {
        match field {
            QueryFields::ACCOUNT => has_account = true,
            QueryFields::SAFETY => has_safety = true,
            QueryFields::EXTENDED_PROFILE => has_extended_profile = true,
            QueryFields::LABELS => has_labels = true,
            QueryFields::MUTE_SETTINGS => has_mutes = true,
            QueryFields::EXTENDED_ACCOUNT => has_extended_account = true,
            QueryFields::ALL
            | QueryFields::PROFILE
            | QueryFields::PROFILE_DESIGN
            | QueryFields::COUNTS
            | QueryFields::NOTIFICATION
            | QueryFields::ROLES
            | QueryFields::TAKEDOWNS
            | QueryFields::DISCOVERABILITY
            | QueryFields::URL_ENTITIES
            | QueryFields::DEVICES
            | QueryFields::MEDIA_VIEW
            | QueryFields::DIRECT_MESSAGE_VIEW
            | QueryFields::PERSPECTIVE
            | QueryFields::PROFILE_LOCATION
            | QueryFields::ADVERTISER_ACCOUNT
            | QueryFields::MENTION_ENTITIES
            | QueryFields::HASHTAG_ENTITIES
            | QueryFields::CASHTAG_ENTITIES => {}
        }
    }
    let mute_settings = has_mutes.then_some(user.mute_settings.as_ref()).flatten();
    let restricted_keywords = has_extended_account
        .then_some(user.extended_account.as_ref())
        .flatten()
        .and_then(|account| account.supervision.as_ref())
        .filter(|supervision| {
            supervision
                .guardian_user_ids
                .as_ref()
                .is_some_and(|ids| !ids.is_empty())
        })
        .and_then(|supervision| supervision.restricted_keywords.as_deref())
        .unwrap_or_default();
    let viewer_age = if has_extended_profile {
        user.extended_profile
            .as_ref()
            .and_then(|profile| profile.age_in_years)
            .map_or(ViewerAge::NotStated, ViewerAge::Known)
    } else {
        ViewerAge::Unknown
    };
    let verified_type = has_safety.then_some(user.safety.verified_type).flatten();
    let subscription_level = has_safety
        .then_some(user.safety.subscription_level)
        .flatten();
    let is_blue_verified = has_safety && user.safety.is_blue_verified;
    let access_policy = if has_safety {
        user.safety.access_policy
    } else {
        AccessPolicy::Normal
    };
    let muted_keywords =
        mute_settings.map_or(&[][..], |settings| settings.muted_keywords.as_slice());
    DecodedViewer {
        profile: ViewerProfile {
            allows_sensitive_media: has_account && user.account.nsfw_view,
            viewer_age,
            has_verified_badge: has_verified_badge(verified_type, is_blue_verified),
            has_idv_premium: has_idv_premium(subscription_level, verified_type),
            is_read_only: access_policy == AccessPolicy::BounceAllPublicWrites,
            account_country_code: has_account
                .then(|| {
                    user.account
                        .country_code
                        .as_deref()
                        .map(str::to_ascii_lowercase)
                })
                .flatten(),
            is_suspended: has_safety && user.safety.suspended,
            is_deactivated: has_safety && user.safety.deactivated,
            has_uqf_enabled: has_safety
                && user.safety.universal_quality_filtering == UniversalQualityFiltering::Enabled,
            mention_filter_is_following: has_account
                && user.account.mention_filter == Some(MentionFilter::Following),
            has_blink_label: has_labels && has_blink_label(&user.labels),
            notification_filters: mute_settings.map(notification_filters).unwrap_or_default(),
            notification_muted_keywords: NotificationMutedKeywords::of(
                muted_keywords,
                restricted_keywords,
            ),
            home_timeline_muted_keywords: HomeTimelineMutedKeywords::of(muted_keywords),
            reply_muted_keywords: ReplyMutedKeywords::of(muted_keywords),
            restricted_keywords: RestrictedKeywords::of(restricted_keywords),
        },
        has_age_verified_18_label: has_labels && has_age_verified_18_label(&user.labels),
        found: true,
        state: has_safety.then(|| ViewerState::of(&user.safety)),
    }
}

pub(super) fn is_younger_than(created_at_msec: Option<i64>, age: Duration) -> bool {
    let Some(created_at) = created_at_msec
        .and_then(|ms| u64::try_from(ms).ok())
        .map(|ms| std::time::UNIX_EPOCH + Duration::from_millis(ms))
    else {
        return false;
    };
    std::time::SystemTime::now()
        .duration_since(created_at)
        .unwrap_or_default()
        < age
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_core_entities::entities::{ExtendedProfile, GizmoduckAccount, Label};

    #[test]
    fn viewer_age_and_sensitive_media_decode_for_found_missing_profile_and_not_found() {
        let fields = [
            QueryFields::ACCOUNT,
            QueryFields::EXTENDED_PROFILE,
            QueryFields::SAFETY,
        ];
        for (name, user, expected_age, expected_sensitive_media, expected_state) in [
            (
                "found without age",
                Some(GizmoduckUser {
                    account: GizmoduckAccount {
                        nsfw_view: false,
                        ..Default::default()
                    },
                    extended_profile: Some(ExtendedProfile {
                        age_in_years: None,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ViewerAge::NotStated,
                false,
                Some(ViewerState::Active),
            ),
            (
                "found suspended without extended profile",
                Some(GizmoduckUser {
                    account: GizmoduckAccount {
                        nsfw_view: false,
                        ..Default::default()
                    },
                    safety: Safety {
                        suspended: true,
                        ..Default::default()
                    },
                    extended_profile: None,
                    ..Default::default()
                }),
                ViewerAge::NotStated,
                false,
                Some(ViewerState::Suspended),
            ),
            (
                "found with age and sensitive media",
                Some(GizmoduckUser {
                    account: GizmoduckAccount {
                        nsfw_view: true,
                        ..Default::default()
                    },
                    extended_profile: Some(ExtendedProfile {
                        age_in_years: Some(30),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ViewerAge::Known(30),
                true,
                Some(ViewerState::Active),
            ),
            ("not found", None, ViewerAge::Unknown, false, None),
        ] {
            let decoded = decode_viewer(user.as_ref(), &fields);
            assert_eq!(decoded.profile.viewer_age, expected_age, "{name}");
            assert_eq!(
                decoded.profile.allows_sensitive_media, expected_sensitive_media,
                "{name}"
            );
            assert_eq!(decoded.state, expected_state, "{name}");
        }
    }

    #[test]
    fn verified_badge_requires_org_type_or_blue_check() {
        let cases = [
            (Some(VerifiedType::Business), false, true),
            (Some(VerifiedType::Government), false, true),
            (None, true, true),
            (Some(VerifiedType::User), false, false),
            (Some(VerifiedType::Notable), false, false),
            (None, false, false),
        ];
        for (verified_type, is_blue_verified, expected) in cases {
            let user = GizmoduckUser {
                safety: Safety {
                    verified_type,
                    is_blue_verified,
                    ..Default::default()
                },
                ..Default::default()
            };
            assert_eq!(
                decode_viewer(Some(&user), &[QueryFields::SAFETY])
                    .profile
                    .has_verified_badge,
                expected,
                "{verified_type:?} blue={is_blue_verified}"
            );
        }
    }

    #[test]
    fn only_bounce_all_public_writes_makes_the_viewer_read_only() {
        for (access_policy, expected) in [
            (AccessPolicy::Normal, false),
            (AccessPolicy::BounceAll, false),
            (AccessPolicy::BounceAllWritesAndNpci, false),
            (AccessPolicy::BounceAllPublicWrites, true),
            (AccessPolicy::BounceOnUnsuspension, false),
        ] {
            let user = GizmoduckUser {
                safety: Safety {
                    access_policy,
                    ..Default::default()
                },
                ..Default::default()
            };
            let viewer = decode_viewer(Some(&user), &[QueryFields::SAFETY]).profile;
            assert_eq!(viewer.is_read_only, expected, "{access_policy:?}");
        }
    }

    #[test]
    fn idv_premium_is_a_premium_tier_or_an_org_verified_type() {
        use SubscriptionLevel::{Basic, Premium, PremiumPlus};
        use VerifiedType::{Business, Government, Notable, User};
        let cases = [
            (Some(Premium), None, true),
            (Some(PremiumPlus), None, true),
            (Some(Basic), Some(Business), true),
            (None, Some(Government), true),
            (Some(Basic), Some(User), false),
            (None, Some(Notable), false),
            (None, None, false),
        ];
        for (subscription_level, verified_type, expected) in cases {
            let user = GizmoduckUser {
                safety: Safety {
                    subscription_level,
                    verified_type,
                    ..Default::default()
                },
                ..Default::default()
            };
            assert_eq!(
                decode_viewer(Some(&user), &[QueryFields::SAFETY])
                    .profile
                    .has_idv_premium,
                expected,
                "{subscription_level:?} {verified_type:?}"
            );
        }
    }

    #[test]
    fn only_the_age_verified_18_label_marks_the_viewer() {
        let labels = |values: &[LabelValue]| Labels {
            labels: values
                .iter()
                .map(|value| Label {
                    label_value: value.0,
                    created_at_msec: 0,
                })
                .collect(),
        };
        for (values, expected) in [
            (
                &[LabelValue::AGE_VERIFIED_16, LabelValue::AGE_VERIFIED_18][..],
                true,
            ),
            (&[LabelValue::AGE_VERIFIED_16], false),
            (&[], false),
        ] {
            let user = GizmoduckUser {
                labels: labels(values),
                ..Default::default()
            };
            let fields = [QueryFields::SAFETY, QueryFields::LABELS];
            assert_eq!(
                decode_viewer(Some(&user), &fields).has_age_verified_18_label,
                expected,
                "{values:?}"
            );
        }
    }

    #[test]
    fn viewer_state_takes_the_first_set_flag_and_a_missing_viewer_has_none() {
        let all = Safety {
            offboarded: true,
            erased: true,
            deactivated: true,
            suspended: true,
            ..Default::default()
        };
        for (safety, expected) in [
            (all.clone(), ViewerState::Offboarded),
            (
                Safety {
                    offboarded: false,
                    ..all.clone()
                },
                ViewerState::Erased,
            ),
            (
                Safety {
                    suspended: true,
                    deactivated: true,
                    ..Default::default()
                },
                ViewerState::Deactivated,
            ),
            (
                Safety {
                    suspended: true,
                    ..Default::default()
                },
                ViewerState::Suspended,
            ),
            (Safety::default(), ViewerState::Active),
        ] {
            let user = GizmoduckUser {
                safety,
                ..Default::default()
            };
            let decoded = decode_viewer(Some(&user), &[QueryFields::SAFETY]);
            assert_eq!(decoded.state, Some(expected));
            assert!(decoded.found);
            assert_eq!(decoded.profile.viewer_age, ViewerAge::Unknown);
        }
        let without_safety = decode_viewer(
            Some(&GizmoduckUser {
                safety: all,
                ..Default::default()
            }),
            &[QueryFields::ACCOUNT],
        );
        assert!(without_safety.found);
        assert_eq!(without_safety.state, None);
        let missing = decode_viewer(None, &[QueryFields::SAFETY]);
        assert!(!missing.found);
        assert_eq!(missing.state, None);
    }

    #[test]
    fn a_creation_time_ahead_of_the_clock_reads_as_new() {
        let ahead = std::time::SystemTime::now() + Duration::from_secs(60);
        let since = ahead.duration_since(std::time::UNIX_EPOCH).unwrap();
        let ms = i64::try_from(since.as_millis()).unwrap();
        assert!(is_younger_than(Some(ms), Duration::from_secs(24 * 60 * 60)));
    }

    #[test]
    fn guardian_restricted_keywords_need_extended_account_and_a_linked_guardian() {
        use crate::models::PostText;
        use xai_core_entities::entities::{ExtendedAccount, Supervision};
        const GUARDIAN: u64 = 5;
        let post = PostText::from("a big spoiler");
        for (name, guardian_user_ids, fields, expected) in [
            (
                "linked_without_mute_settings",
                Some(vec![GUARDIAN]),
                &[QueryFields::EXTENDED_ACCOUNT][..],
                true,
            ),
            (
                "linked_without_extended_account_field",
                Some(vec![GUARDIAN]),
                &[QueryFields::MUTE_SETTINGS][..],
                false,
            ),
            (
                "missing_guardians",
                None,
                &[QueryFields::EXTENDED_ACCOUNT][..],
                false,
            ),
        ] {
            let user = GizmoduckUser {
                mute_settings: None,
                extended_account: Some(ExtendedAccount {
                    supervision: Some(Supervision {
                        guardian_user_ids,
                        restricted_keywords: Some(vec!["spoiler".to_owned()]),
                        ..Supervision::default()
                    }),
                    ..ExtendedAccount::default()
                }),
                ..Default::default()
            };
            let keywords = decode_viewer(Some(&user), fields)
                .profile
                .notification_muted_keywords;
            assert_eq!(keywords.mutes_from_anyone(&post), expected, "{name}");
        }
    }
}
