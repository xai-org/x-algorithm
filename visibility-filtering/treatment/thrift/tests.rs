use super::*;
use crate::models::VerdictAction;
use crate::rules::fixtures::{
    allow, appealed, blurred, blurred_and_limited, dropped, fosnr, fosnr_abusive_quality,
    fosnr_level, label_interstitial, legacy_interstitial, limited, limited_for,
    local_laws_withheld, tombstoned, trusted_friends_dropped, verify_blurred,
    with_label_interstitial,
};
use crate::rules::RuleId;
use crate::treatment::proto_action;
use crate::treatment::rpc::{decided_rows, verdict_action};
use vf_pb::action::Kind;
use xai_visibility_filtering::graphql_results::{
    is_dropped_media_blur, resolve_blurred_image_interstitial,
};
use xai_visibility_filtering::models::{KeywordMatch, SafetyResult};
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::safety_result::SafetyResult as ThriftSafetyResult;
use SafetyLevel::{FilterAll, TimelineHome};

fn policies() -> LimitedActionsPolicies {
    LimitedActionsPolicies::for_tests(vec![(
        LimitedEngagementReason::ConversationControl,
        vec![LimitedActionType::Reply],
    )])
}

fn thrift_media(reason: InterstitialReason) -> ComposedMediaVisibilityActions {
    ComposedMediaVisibilityActions {
        media_interstitial: Some(Box::new(ThriftMediaInterstitial::BlurredImageInterstitial(
            BlurredImageInterstitial {
                reason: Some(reason),
                opacity: Some(0.8.into()),
                interstitial_action: None,
                available_verification_options: None,
            },
        ))),
    }
}

fn thrift_blur(reason: InterstitialReason) -> Action {
    Action::ComposedMediaVisibilityResults(thrift_media(reason))
}

fn thrift_limit_for(
    reason: action::LimitedEngagementReason,
    policy: Option<LimitedActionsPolicy>,
    limited_actions: &str,
) -> Action {
    Action::LimitedEngagements(LimitedEngagements::new(
        reason,
        policy,
        limited_actions.to_string(),
    ))
}

fn thrift_limit() -> LimitedEngagements {
    LimitedEngagements::new(
        Some(action::LimitedEngagementReason::ConversationControl(
            action::ConversationControl::new(),
        )),
        LimitedActionsPolicy::new(vec![LimitedAction::new(
            action::LimitedActionType::REPLY,
            None,
        )]),
        "limited_replies".to_string(),
    )
}

fn limit() -> Verdict {
    limited(LimitedEngagementReason::ConversationControl, "limit_rule")
}

fn blur(reason: InterstitialReason) -> Verdict {
    blurred(reason, "blur_rule")
}

fn sent_action(
    verdict: &Verdict,
    level: SafetyLevel,
    policies: &LimitedActionsPolicies,
) -> Option<Action> {
    let (TweetFieldsResultState::Found(TweetFieldsResultFound {
        suppress_reason: Some(reason),
    })
    | TweetFieldsResultState::Filtered(TweetFieldsResultFiltered { reason })) =
        thrift_result_state(verdict, level, policies)
    else {
        return None;
    };
    let ThriftFilteredReason::SafetyResult(result) = reason else {
        return None;
    };
    Some(result.action)
}

struct Projected {
    thrift: Option<Action>,
    proto: Kind,
    reason: Option<FilteredReason>,
    label: &'static str,
    rows: &'static [(&'static str, &'static str)],
}

fn verdict_cases() -> [(Verdict, Projected); 25] {
    let proto_drop = Kind::Drop(vf_pb::DropReason {});
    let tombstone = |reason, code| {
        (
            tombstoned(reason, "rule"),
            Projected {
                thrift: Some(Action::Tombstone(Tombstone::new(
                    Some(action::TombstoneReason(code)),
                    None,
                ))),
                proto: proto_drop,
                reason: Some(FilteredReason::UnspecifiedReason),
                label: "tombstone",
                rows: &[("rule", "tombstone")],
            },
        )
    };
    let nsfw_viewer_drop = |reason, thrift| {
        (
            Verdict::Withheld(Decided {
                value: Withholding::Drop(DropReason::NsfwViewer(reason)),
                id: RuleId::FilterAll,
                by: "rule",
            }),
            Projected {
                thrift: Some(Action::Drop(action::Drop::new(Some(thrift), None))),
                proto: proto_drop,
                reason: Some(FilteredReason::ContainNsfwMedia),
                label: "drop",
                rows: &[("rule", "drop")],
            },
        )
    };
    [
        (
            allow(),
            Projected {
                thrift: None,
                proto: Kind::Allow(true),
                reason: None,
                label: "allow",
                rows: &[],
            },
        ),
        (
            dropped(FilteredReason::AuthorIsSuspended, "rule"),
            Projected {
                thrift: None,
                proto: proto_drop,
                reason: Some(FilteredReason::AuthorIsSuspended),
                label: "drop",
                rows: &[("rule", "drop")],
            },
        ),
        nsfw_viewer_drop(
            NsfwViewerDropReason::IsUnderage,
            action::DropReason::NsfwViewerIsUnderage(true),
        ),
        nsfw_viewer_drop(
            NsfwViewerDropReason::HasNoStatedAge,
            action::DropReason::NsfwViewerHasNoStatedAge(true),
        ),
        nsfw_viewer_drop(
            NsfwViewerDropReason::LoggedOut,
            action::DropReason::NsfwLoggedOut(true),
        ),
        (
            local_laws_withheld("rule"),
            Projected {
                thrift: Some(Action::Drop(action::Drop::new(
                    Some(action::DropReason::LocalLawsWithheld(true)),
                    None,
                ))),
                proto: proto_drop,
                reason: Some(FilteredReason::UnspecifiedReason),
                label: "drop",
                rows: &[("rule", "drop")],
            },
        ),
        (
            trusted_friends_dropped("rule"),
            Projected {
                thrift: Some(Action::Drop(action::Drop::new(
                    Some(action::DropReason::TrustedFriendsTweet(true)),
                    None,
                ))),
                proto: proto_drop,
                reason: Some(FilteredReason::UnspecifiedReason),
                label: "drop",
                rows: &[("rule", "drop")],
            },
        ),
        tombstone(TombstoneReason::Bounced, 2),
        tombstone(TombstoneReason::NsfwLoggedOut, 10),
        tombstone(TombstoneReason::SensitiveViewerAgeVerification, 30),
        tombstone(TombstoneReason::UpdateAppIos, 31),
        tombstone(TombstoneReason::UpdateAppAndroid, 32),
        tombstone(TombstoneReason::LocalRegulations, 33),
        (
            blur(InterstitialReason::Sensitive(true)),
            Projected {
                thrift: Some(thrift_blur(InterstitialReason::Sensitive(true))),
                proto: Kind::Interstitial(true),
                reason: Some(FilteredReason::ContainNsfwMedia),
                label: "interstitial",
                rows: &[("blur_rule", "interstitial")],
            },
        ),
        (
            limit(),
            Projected {
                thrift: Some(Action::LimitedEngagements(thrift_limit())),
                proto: Kind::Allow(true),
                reason: None,
                label: "limited_engagement",
                rows: &[("limit_rule", "limited_engagement")],
            },
        ),
        (
            limited_for(&[LimitedEngagementReason::StaleTweet], "limit_rule"),
            Projected {
                thrift: Some(thrift_limit_for(
                    action::LimitedEngagementReason::StaleTweet(action::StaleTweet::new()),
                    None,
                    "stale_tweet",
                )),
                proto: Kind::Allow(true),
                reason: None,
                label: "limited_engagement",
                rows: &[("limit_rule", "limited_engagement")],
            },
        ),
        (
            blurred_and_limited(blur(InterstitialReason::Sensitive(true)), limit()),
            Projected {
                thrift: Some(Action::TweetInterstitial(TweetInterstitial {
                    limited_engagements: Some(thrift_limit()),
                    all_media_visibility_results: Some(thrift_media(
                        InterstitialReason::Sensitive(true),
                    )),
                    ..TweetInterstitial::default()
                })),
                proto: Kind::Interstitial(true),
                reason: Some(FilteredReason::ContainNsfwMedia),
                label: "tweet_interstitial",
                rows: &[
                    ("blur_rule", "interstitial"),
                    ("limit_rule", "limited_engagement"),
                ],
            },
        ),
        (
            legacy_interstitial("fallback_rule"),
            Projected {
                thrift: None,
                proto: Kind::Interstitial(true),
                reason: Some(FilteredReason::ContainNsfwMedia),
                label: "interstitial",
                rows: &[("fallback_rule", "interstitial")],
            },
        ),
        (
            blurred_and_limited(legacy_interstitial("fallback_rule"), limit()),
            Projected {
                thrift: Some(Action::TweetInterstitial(TweetInterstitial {
                    interstitial: Some(AnyInterstitial::Interstitial(Interstitial::new(
                        InterstitialReason::ContainsNsfwMedia(true),
                        None,
                    ))),
                    limited_engagements: Some(thrift_limit()),
                    ..TweetInterstitial::default()
                })),
                proto: Kind::Interstitial(true),
                reason: Some(FilteredReason::ContainNsfwMedia),
                label: "tweet_interstitial",
                rows: &[
                    ("fallback_rule", "interstitial"),
                    ("limit_rule", "limited_engagement"),
                ],
            },
        ),
        (
            fosnr(true, false, "fosnr_rule"),
            Projected {
                thrift: Some(Action::TweetInterstitial(TweetInterstitial {
                    soft_intervention: Some(ThriftSoftIntervention {
                        soft_intervention_reason: Some(SoftInterventionReason::Fosnr(Box::new(
                            AppealableReason::new(
                                1,
                                Box::new(action::AppealablePolicy::ABUSE),
                                true,
                                false,
                            ),
                        ))),
                        engagement_nudge: Some(false),
                        suppress_autoplay: Some(true),
                        warning: None,
                        details_url: None,
                        display_type: Some(SoftInterventionDisplayType::FOSNR),
                    }),
                    avoid: Some(Avoid::new(None, Some(BrandSafetyRiskLevel::NORMAL), None)),
                    ..TweetInterstitial::default()
                })),
                proto: Kind::Allow(true),
                reason: None,
                label: "soft_intervention",
                rows: &[("fosnr_rule", "soft_intervention")],
            },
        ),
        appeal(AppealablePolicy::VIOLENT_SPEECH, 3),
        appeal(AppealablePolicy::ABUSE, 1),
        (
            fosnr_abusive_quality(true, false, "fosnr_abusive_quality_rule"),
            Projected {
                thrift: Some(Action::TweetInterstitial(TweetInterstitial {
                    soft_intervention: Some(ThriftSoftIntervention {
                        soft_intervention_reason: Some(SoftInterventionReason::Fosnr(Box::new(
                            AppealableReason::new(
                                1,
                                Box::new(action::AppealablePolicy::ABUSE),
                                true,
                                false,
                            ),
                        ))),
                        engagement_nudge: Some(false),
                        suppress_autoplay: Some(true),
                        warning: None,
                        details_url: None,
                        display_type: Some(SoftInterventionDisplayType::FOSNR),
                    }),
                    avoid: Some(Avoid::new(None, Some(BrandSafetyRiskLevel::NORMAL), None)),
                    abusive_quality: Some(ConversationSectionAbusiveQuality::new()),
                    ..TweetInterstitial::default()
                })),
                proto: Kind::Allow(true),
                reason: None,
                label: "soft_intervention",
                rows: &[("fosnr_abusive_quality_rule", "soft_intervention")],
            },
        ),
        (
            label_interstitial(
                LabelInterstitial::Fosnr(FosnrReason {
                    policy: AppealablePolicy::HATEFUL_CONDUCT,
                    level: 3,
                    proactive: true,
                    appeal_submitted: false,
                }),
                "fosnr_hateful_conduct/label_interstitial",
                None,
            ),
            Projected {
                thrift: Some(Action::TweetInterstitial(TweetInterstitial {
                    interstitial: Some(AnyInterstitial::Interstitial(Interstitial::new(
                        InterstitialReason::FosnrReason(Box::new(AppealableReason::new(
                            3,
                            Box::new(action::AppealablePolicy::HATEFUL_CONDUCT),
                            true,
                            false,
                        ))),
                        None,
                    ))),
                    avoid: Some(Avoid::new(None, Some(BrandSafetyRiskLevel::NORMAL), None)),
                    ..TweetInterstitial::default()
                })),
                proto: Kind::Allow(true),
                reason: None,
                label: "tweet_interstitial",
                rows: &[("fosnr_hateful_conduct/label_interstitial", "interstitial")],
            },
        ),
        (
            label_interstitial(
                LabelInterstitial::AuthorMediaWarning(AuthorMediaWarningReason::Nudity),
                "nsfw_high_precision/author_warning/nudity",
                None,
            ),
            Projected {
                thrift: Some(Action::Interstitial(Interstitial::new(
                    InterstitialReason::Nudity(true),
                    None,
                ))),
                proto: Kind::Allow(true),
                reason: None,
                label: "interstitial",
                rows: &[("nsfw_high_precision/author_warning/nudity", "interstitial")],
            },
        ),
    ]
}

fn appeal(policy: AppealablePolicy, level: i8) -> (Verdict, Projected) {
    let reason = AppealableReason::new(level, Box::new(policy), false, true);
    (
        appealed(policy, level, false, true, "fosnr_author"),
        Projected {
            thrift: Some(Action::TweetInterstitial(TweetInterstitial {
                avoid: Some(Avoid::new(None, Some(BrandSafetyRiskLevel::NORMAL), None)),
                appealable: Some(Appealable::new(reason, None)),
                ..TweetInterstitial::default()
            })),
            proto: Kind::Allow(true),
            reason: None,
            label: "appealable",
            rows: &[("fosnr_author", "appealable")],
        },
    )
}

#[test]
fn every_verdict_case_projects_per_the_table() {
    for (verdict, expected) in verdict_cases() {
        let name = format!("{verdict:?}");
        assert_eq!(
            sent_action(&verdict, TimelineHome, &policies()),
            expected.thrift,
            "{name}"
        );
        assert_eq!(
            <&str>::from(verdict_action(&verdict)),
            expected.label,
            "{name}"
        );
        assert_eq!(
            decided_rows(&verdict)
                .map(|(rule, action)| (rule, <&str>::from(action)))
                .collect::<Vec<_>>(),
            expected.rows,
            "{name}"
        );
        for (rule, action) in decided_rows(&verdict) {
            assert!(
                !matches!(
                    action,
                    VerdictAction::Allow | VerdictAction::TweetInterstitial
                ),
                "{name}: {rule}"
            );
        }
        let (proto, reason) = proto_action(&verdict);
        assert_eq!(proto.kind, Some(expected.proto), "{name}");
        assert_eq!(reason, expected.reason.map(Into::into), "{name}");
    }
}

#[test]
fn a_limit_sends_its_first_reason_and_the_union_of_its_reasons_policies() {
    use LimitedActionType::{Like, Reply, Retweet};
    use LimitedEngagementReason::{BlockedViewer, ConversationControl, StaleTweet};
    let policies = LimitedActionsPolicies::for_tests(vec![
        (BlockedViewer, vec![Retweet, Reply, Like]),
        (ConversationControl, vec![Reply]),
    ]);
    let verdict = limited_for(
        &[StaleTweet, ConversationControl, BlockedViewer],
        "limit_rule",
    );
    let action = |action_type| LimitedAction::new(action_type, None);
    assert_eq!(
        sent_action(&verdict, TimelineHome, &policies),
        Some(thrift_limit_for(
            action::LimitedEngagementReason::StaleTweet(action::StaleTweet::new()),
            Some(LimitedActionsPolicy::new(vec![
                action(action::LimitedActionType::REPLY),
                action(action::LimitedActionType::RETWEET),
                action(action::LimitedActionType::LIKE),
            ])),
            "stale_tweet",
        ))
    );
    assert_eq!(<&str>::from(verdict_action(&verdict)), "limited_engagement");
    assert_eq!(
        decided_rows(&verdict)
            .map(|(rule, action)| (rule, <&str>::from(action)))
            .collect::<Vec<_>>(),
        [("limit_rule", "limited_engagement")]
    );
}

#[test]
fn a_label_interstitials_limit_leads_and_its_repeat_in_the_engagement_slot_adds_no_action() {
    use LimitedActionType::{Like, Reply, Retweet};
    use LimitedEngagementReason::{BlockedViewer, ConversationControl};
    let policies = LimitedActionsPolicies::for_tests(vec![
        (BlockedViewer, vec![Retweet, Reply, Like]),
        (ConversationControl, vec![Reply]),
    ]);
    let verdict = with_label_interstitial(
        limited_for(&[BlockedViewer, ConversationControl], "limit_rule"),
        LabelInterstitial::PublicInterest(PublicInterest {
            reason: SafetyResultReason::ONE_OFF,
            limit: Some(ConversationControl),
        }),
        "public_interest/label_interstitial",
    );
    let Some(Action::TweetInterstitial(composite)) = sent_action(&verdict, TimelineHome, &policies)
    else {
        panic!("a label interstitial sends a TweetInterstitial");
    };
    let action = |action_type| LimitedAction::new(action_type, None);
    assert_eq!(
        composite.limited_engagements,
        Some(LimitedEngagements::new(
            action::LimitedEngagementReason::ConversationControl(action::ConversationControl::new()),
            Some(LimitedActionsPolicy::new(vec![
                action(action::LimitedActionType::REPLY),
                action(action::LimitedActionType::RETWEET),
                action(action::LimitedActionType::LIKE),
            ])),
            ConversationControl.limited_actions_string().to_string(),
        ))
    );
}

#[test]
fn each_limited_engagement_reason_sends_its_thrift_arm_and_legacy_string() {
    use action::LimitedEngagementReason as T;
    use LimitedEngagementReason as R;
    for (reason, arm, legacy) in [
        (
            R::ConversationControl,
            T::ConversationControl(action::ConversationControl::new()),
            "limited_replies",
        ),
        (
            R::ReadonlyViewer,
            T::ReadonlyViewer(action::ReadonlyViewer::new()),
            "readonly_viewer",
        ),
        (
            R::BlockedViewer,
            T::BlockedViewer(action::BlockedViewer::new()),
            "blocked_viewer",
        ),
        (
            R::RootAuthorBlockedViewer,
            T::RootAuthorBlockedViewer(action::RootAuthorBlockedViewer::new()),
            "root_author_blocked_viewer",
        ),
        (
            R::StaleTweet,
            T::StaleTweet(action::StaleTweet::new()),
            "stale_tweet",
        ),
        (
            R::CommunityTweetHidden,
            T::CommunityTweetHidden(action::CommunityTweetHidden::new()),
            "community_tweet_hidden",
        ),
        (
            R::CommunityTweetMemberRemoved,
            T::CommunityTweetMemberRemoved(action::CommunityTweetMemberRemoved::new()),
            "community_tweet_member_removed",
        ),
        (
            R::CommunityTweetCommunityNotFound,
            T::CommunityTweetCommunityNotFound(action::CommunityTweetCommunityNotFound::new()),
            "community_tweet_community_not_found",
        ),
        (
            R::CommunityTweetCommunityDeleted,
            T::CommunityTweetCommunityDeleted(action::CommunityTweetCommunityDeleted::new()),
            "community_tweet_community_deleted",
        ),
        (
            R::CommunityTweetCommunitySuspended,
            T::CommunityTweetCommunitySuspended(action::CommunityTweetCommunitySuspended::new()),
            "community_tweet_community_suspended",
        ),
        (
            R::CommunityTweetViewerRemoved,
            T::CommunityTweetViewerRemoved(action::CommunityTweetViewerRemoved::new()),
            "community_tweet_viewer_removed",
        ),
        (
            R::DynamicProductAd,
            T::DynamicProductAd(action::DynamicProductAd::new()),
            "dynamic_product_ad",
        ),
        (
            R::LocalTweet,
            T::LocalTweet(action::LocalTweet::new()),
            "local_tweet",
        ),
    ] {
        assert_eq!(
            sent_action(
                &limited_for(&[reason], "limit_rule"),
                TimelineHome,
                &LimitedActionsPolicies::default(),
            ),
            Some(thrift_limit_for(arm, None, legacy)),
            "{reason:?}"
        );
    }
}

#[test]
fn entity_mixer_resolves_the_blur_and_its_prompt_from_both_media_arms() {
    let reason = InterstitialReason::Nudity(true);
    let verify = verify_blurred(reason.clone(), "blur_rule");
    for verdict in [verify.clone(), blurred_and_limited(verify, limit())] {
        let action = sent_action(&verdict, TimelineHome, &policies()).expect("a blur is sent");
        let rendered = resolve_blurred_image_interstitial(&ThriftSafetyResult::new(None, action));
        assert_eq!(
            rendered,
            Some(BlurredImageInterstitial {
                reason: Some(reason.clone()),
                opacity: Some(0.8.into()),
                interstitial_action: Some(InterstitialAction::AGE_VERIFICATION_PROMPT),
                available_verification_options: Some(vec![
                    AgeVerificationOption::SELFIE,
                    AgeVerificationOption::PERSONA,
                ]),
            }),
            "{verdict:?}"
        );
    }
}

#[test]
fn drop_reasons_without_a_canonical_form_drop_without_a_reason() {
    let policies = LimitedActionsPolicies::default();
    for (reason, level, expected) in [
        (
            FilteredReason::ViewerBlocksAuthor,
            TimelineHome,
            action::DropReason::ViewerBlocksAuthor(true),
        ),
        (
            FilteredReason::ViewerMutesAuthor,
            TimelineHome,
            action::DropReason::ViewerMutesAuthor(true),
        ),
        (
            FilteredReason::ExclusiveTweet,
            TimelineHome,
            action::DropReason::ExclusiveTweet(true),
        ),
        (
            FilteredReason::UnspecifiedReason,
            FilterAll,
            action::DropReason::Unspecified(true),
        ),
    ] {
        assert_eq!(
            sent_action(&dropped(reason.clone(), "rule"), level, &policies),
            Some(Action::Drop(action::Drop::new(Some(expected), None))),
            "{reason:?} {level:?}"
        );
    }
    let lossy = [
        FilteredReason::UnspecifiedReason,
        FilteredReason::ContainNsfwMedia,
        FilteredReason::PossiblyUndesirable,
        FilteredReason::AuthorAccountIsInactive,
        FilteredReason::AuthorIsUnsafe,
        FilteredReason::ReportedTweet,
        FilteredReason::TweetMatchesViewerMutedKeyword(KeywordMatch {
            keyword: "kw".into(),
        }),
        FilteredReason::SafetyResult(SafetyResult::default()),
        FilteredReason::AuthorIsDeactivated,
        FilteredReason::TweetIsNullcast,
    ];
    for reason in lossy {
        assert_eq!(
            sent_action(&dropped(reason.clone(), "rule"), TimelineHome, &policies),
            Some(Action::Drop(action::Drop::new(None, None))),
            "{reason:?}"
        );
    }
}

#[test]
fn thrift_result_state_uses_a_legacy_arm_only_where_it_renders_differently() {
    use ThriftFilteredReason as T;
    let found = |reason| TweetFieldsResultState::Found(TweetFieldsResultFound::new(reason));
    let filtered =
        |reason| TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(reason));
    let safety_result_with = |reason, verdict: &Verdict| {
        let action = sent_action(verdict, TimelineHome, &policies()).expect("a SafetyResult");
        T::SafetyResult(ThriftSafetyResult::new(reason, action))
    };
    let safety_result = |verdict: &Verdict| safety_result_with(None, verdict);
    let nsfw = legacy_interstitial("nsfw_rule");
    let mut cases = vec![
        (
            dropped(FilteredReason::TweetIsBounced, "rule"),
            filtered(T::TweetIsBounced(true)),
        ),
        (
            dropped(FilteredReason::AuthorBlockViewer, "rule"),
            filtered(T::AuthorBlockViewer(true)),
        ),
        (
            dropped(FilteredReason::AuthorIsProtected, "rule"),
            filtered(T::AuthorIsProtected(true)),
        ),
        (
            dropped(FilteredReason::AuthorIsSuspended, "rule"),
            filtered(T::AuthorIsSuspended(true)),
        ),
        (allow(), found(None)),
        (nsfw.clone(), found(Some(T::ContainNsfwMedia(true)))),
    ];
    for verdict in [
        dropped(FilteredReason::AuthorIsDeactivated, "rule"),
        dropped(FilteredReason::ExclusiveTweet, "rule"),
        Verdict::Withheld(Decided {
            value: Withholding::Drop(DropReason::NsfwViewer(NsfwViewerDropReason::IsUnderage)),
            id: RuleId::FilterAll,
            by: "rule",
        }),
        tombstoned(TombstoneReason::LocalRegulations, "rule"),
    ] {
        cases.push((verdict.clone(), filtered(safety_result(&verdict))));
    }
    for verdict in [
        limit(),
        blurred_and_limited(nsfw, limit()),
        fosnr(true, false, "fosnr_rule"),
    ] {
        cases.push((verdict.clone(), found(Some(safety_result(&verdict)))));
    }
    for (policy, reason) in [
        (
            AppealablePolicy::HATEFUL_CONDUCT,
            SafetyResultReason::FOSNR_HATEFUL_CONDUCT,
        ),
        (AppealablePolicy::ABUSE, SafetyResultReason::FOSNR_ABUSE),
        (
            AppealablePolicy::VIOLENT_SPEECH,
            SafetyResultReason::FOSNR_VIOLENT_SPEECH,
        ),
        (
            AppealablePolicy::CIVIC_INTEGRITY,
            SafetyResultReason::FOSNR_CIVIC_INTEGRITY,
        ),
    ] {
        let verdict = appealed(policy, 3, true, false, "fosnr_author");
        let expected = found(Some(safety_result_with(Some(reason), &verdict)));
        cases.push((verdict, expected));
    }
    for (verdict, expected) in cases {
        assert_eq!(
            thrift_result_state(&verdict, TimelineHome, &policies()),
            expected,
            "{verdict:?}"
        );
    }
}

#[test]
fn a_public_interest_post_is_sent_as_tweetypie_sends_it() {
    let verdict = label_interstitial(
        LabelInterstitial::PublicInterest(PublicInterest {
            reason: SafetyResultReason::ONE_OFF,
            limit: Some(LimitedEngagementReason::NonCompliant),
        }),
        "public_interest/label_interstitial",
        None,
    );
    let policies = LimitedActionsPolicies::for_tests(vec![(
        LimitedEngagementReason::NonCompliant,
        vec![LimitedActionType::Reply, LimitedActionType::Like],
    )]);
    let non_compliant =
        || action::LimitedEngagementReason::NonCompliant(action::NonCompliant::new());
    let sent = Action::TweetInterstitial(TweetInterstitial {
        interstitial: Some(AnyInterstitial::InterstitialLimitedEngagements(
            InterstitialLimitedEngagements::new(
                non_compliant(),
                LocalizedMessage::new(
                    "This Post violated the X Rules. However, X has determined that it may \
                     be in the public\u{2019}s interest for the Post to remain accessible. \
                     {learnmore}"
                        .to_string(),
                    "en".to_string(),
                    vec![MessageLink::new(
                        "learnmore".to_string(),
                        "Learn more".to_string(),
                        "https://help.x.com/rules-and-policies/public-interest".to_string(),
                    )],
                ),
                None,
            ),
        )),
        limited_engagements: Some(LimitedEngagements::new(
            non_compliant(),
            LimitedActionsPolicy::new(vec![
                LimitedAction::new(action::LimitedActionType::REPLY, None),
                LimitedAction::new(action::LimitedActionType::LIKE, None),
            ]),
            "non_compliant".to_string(),
        )),
        ..TweetInterstitial::default()
    });
    assert_eq!(
        thrift_result_state(&verdict, SafetyLevel::TimelineHomeHydration, &policies),
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(
            ThriftFilteredReason::SafetyResult(ThriftSafetyResult::new(
                SafetyResultReason::ONE_OFF,
                sent,
            ))
        ))
    );
}

#[test]
fn a_label_interstitial_over_the_legacy_nsfw_interstitial_drops_as_tweetypie_does() {
    let verdict = with_label_interstitial(
        crate::rules::fixtures::legacy_interstitial("nsfw_high_precision/legacy_interstitial"),
        LabelInterstitial::PublicInterest(PublicInterest {
            reason: SafetyResultReason::ONE_OFF,
            limit: Some(LimitedEngagementReason::NonCompliant),
        }),
        "public_interest/label_interstitial",
    );
    let TweetFieldsResultState::Found(found) = thrift_result_state(
        &verdict,
        SafetyLevel::TimelineHomeHydration,
        &LimitedActionsPolicies::default(),
    ) else {
        panic!("a label interstitial is found");
    };
    let reason = found
        .suppress_reason
        .expect("a label interstitial suppresses");
    assert!(is_dropped_media_blur(&reason), "{reason:?}");
}

#[test]
fn an_emergency_post_carries_its_copy_and_a_later_limit() {
    let verdict = label_interstitial(
        LabelInterstitial::EmergencyDynamic(Box::new(EmergencyCopy {
            copy: "Stay safe.".to_owned(),
            link: Some("https://help.x.com/emergency".to_owned()),
        })),
        "for_emergency_use_only/label_interstitial",
        Some((
            LimitedEngagementReason::ReadonlyViewer,
            "read_only_viewer/limited_engagement",
        )),
    );
    let Some(Action::TweetInterstitial(sent)) = sent_action(
        &verdict,
        SafetyLevel::TimelineHomeHydration,
        &LimitedActionsPolicies::default(),
    ) else {
        panic!("an emergency notice is sent as a TweetInterstitial");
    };
    assert_eq!(
        sent.interstitial,
        Some(AnyInterstitial::EmergencyDynamicInterstitial(
            EmergencyDynamicInterstitial::new(
                "Stay safe.".to_string(),
                "https://help.x.com/emergency".to_string(),
                Box::new(LocalizedMessage::new(
                    "Stay safe. {learnmore}".to_string(),
                    "en".to_string(),
                    vec![MessageLink::new(
                        "learnmore".to_string(),
                        "Learn more".to_string(),
                        "https://help.x.com/emergency".to_string(),
                    )],
                )),
            )
        ))
    );
    assert_eq!(
        sent.limited_engagements.map(|limit| limit.limited_actions),
        Some(Some("non_compliant".to_string()))
    );
    assert_eq!(<&str>::from(verdict_action(&verdict)), "tweet_interstitial");
    assert_eq!(
        decided_rows(&verdict)
            .map(|(rule, action)| (rule, <&str>::from(action)))
            .collect::<Vec<_>>(),
        [
            ("for_emergency_use_only/label_interstitial", "interstitial"),
            ("read_only_viewer/limited_engagement", "limited_engagement"),
        ]
    );
}

#[test]
fn each_public_interest_reason_has_english_copy() {
    for &reason in SafetyResultReason::ENUM_VALUES {
        let (resname, _) = public_interest_copy(reason);
        assert!(translate(resname, "en").is_some(), "{reason:?} {resname}");
    }
}

#[test]
fn a_learn_more_prompt_links_its_subtext_in_the_request_language() {
    let prompt = Prompt {
        headline: "返信できません".into(),
        subtext: "このポストには返信できません {learnmore}".into(),
        kind: PromptKind::LearnMore {
            link_text: "詳細はこちら",
            url: "https://example.com/rules".to_string(),
        },
    };
    assert_eq!(
        limited_action_prompt(&prompt, "ja"),
        LimitedActionPrompt::LocalizedMessageLimitedActionPrompt(
            LocalizedMessageLimitedActionPrompt::new(
                LocalizedMessage::new("返信できません".to_string(), "ja".to_string(), Vec::new()),
                LocalizedMessage::new(
                    "このポストには返信できません {learnmore}".to_string(),
                    "ja".to_string(),
                    vec![MessageLink::new(
                        "learnmore".to_string(),
                        "詳細はこちら".to_string(),
                        "https://example.com/rules".to_string(),
                    )],
                ),
            )
        )
    );
}

#[test]
fn each_quote_rerender_sends_tweetypies_filtered_reason() {
    use crate::models::TombstoneReason as TR;
    use crate::rules::QuoteEntries;
    use ThriftFilteredReason as T;

    let rendered_for = |level: SafetyLevel| -> Vec<(RuleId, Option<TweetFieldsResultState>)> {
        let QuoteEntries::JudgedWithQuotePass { rerenders } = level.spec().quote_entries() else {
            return Vec::new();
        };
        rerenders
            .iter()
            .map(|&(by, reason)| (by, reason.map(rerendered_state)))
            .collect()
    };
    let filtered = |reason| {
        Some(TweetFieldsResultState::Filtered(
            TweetFieldsResultFiltered::new(reason),
        ))
    };
    let tombstoned = |reason| {
        filtered(T::SafetyResult(ThriftSafetyResult::new(
            None,
            Action::Tombstone(Tombstone::new(Some(tombstone_reason(reason)), None)),
        )))
    };

    assert_eq!(
        rendered_for(SafetyLevel::TimelineHomeHydration),
        vec![
            (
                RuleId::DeactivatedAuthor,
                filtered(T::AuthorIsDeactivated(true))
            ),
            (RuleId::ErasedAuthor, filtered(T::AuthorIsDeactivated(true))),
            (
                RuleId::OffboardedAuthor,
                filtered(T::AuthorAccountIsInactive(true))
            ),
            (
                RuleId::SuspendedAuthor,
                filtered(T::AuthorIsSuspended(true))
            ),
            (
                RuleId::QuotedAuthorBlocksQuotingAuthor,
                filtered(T::AuthorBlockViewer(true)),
            ),
            (
                RuleId::ViewerBlocksAuthor,
                filtered(T::UnspecifiedReason(true))
            ),
            (
                RuleId::QuotedViewerMutesAuthorNotFollowing,
                filtered(T::UnspecifiedReason(true)),
            ),
            (
                RuleId::ProtectedQuotedAuthor,
                filtered(T::AuthorIsProtected(true))
            ),
        ]
    );
    assert_eq!(
        rendered_for(SafetyLevel::ConversationFocalTweet),
        vec![
            (RuleId::DeactivatedAuthor, tombstoned(TR::DeactivatedAuthor)),
            (RuleId::ErasedAuthor, tombstoned(TR::DeactivatedAuthor)),
            (RuleId::OffboardedAuthor, tombstoned(TR::Unspecified)),
            (RuleId::SuspendedAuthor, tombstoned(TR::SuspendedAuthor)),
            (
                RuleId::QuotedAuthorBlocksQuotingAuthor,
                filtered(T::AuthorBlockViewer(true)),
            ),
            (RuleId::ViewerBlocksAuthor, None),
            (RuleId::QuotedViewerMutesAuthorNotFollowing, None),
            (
                RuleId::ProtectedQuotedAuthor,
                tombstoned(TR::ProtectedAuthor)
            ),
        ]
    );
    assert_eq!(
        rendered_for(SafetyLevel::ConversationReply),
        [
            (RuleId::DeactivatedAuthor, TR::DeactivatedAuthor),
            (RuleId::ErasedAuthor, TR::Unspecified),
            (RuleId::OffboardedAuthor, TR::Unspecified),
            (RuleId::SuspendedAuthor, TR::SuspendedAuthor),
            (
                RuleId::QuotedAuthorBlocksQuotingAuthor,
                TR::AuthorBlocksViewer,
            ),
            (RuleId::ViewerBlocksAuthor, TR::Unspecified),
            (RuleId::QuotedViewerMutesAuthorNotFollowing, TR::Unspecified),
            (RuleId::ProtectedQuotedAuthor, TR::ProtectedAuthor),
        ]
        .into_iter()
        .map(|(rule, reason)| (rule, tombstoned(reason)))
        .collect::<Vec<_>>()
    );
}

#[test]
fn every_verdict_combination_obeys_non_composition_projection_and_reason_completeness() {
    use LimitedEngagementReason as R;
    let all_reasons = [
        R::NonCompliant,
        R::ConversationControl,
        R::ReadonlyViewer,
        R::BlockedViewer,
        R::RootAuthorBlockedViewer,
        R::StaleTweet,
        R::CommunityTweetHidden,
        R::CommunityTweetMemberRemoved,
        R::CommunityTweetCommunityNotFound,
        R::CommunityTweetCommunityDeleted,
        R::CommunityTweetCommunitySuspended,
        R::CommunityTweetViewerRemoved,
        R::DynamicProductAd,
        R::LocalTweet,
    ];
    let all_policies = LimitedActionsPolicies::for_tests(
        all_reasons
            .iter()
            .copied()
            .map(|reason| {
                (
                    reason,
                    vec![LimitedActionType::Reply, LimitedActionType::Like],
                )
            })
            .collect(),
    );
    let policies_for = |verdict: &Verdict| {
        LimitedActionsPolicies::for_tests(
            verdict
                .limited_engagement_reasons()
                .map(|reason| {
                    (
                        reason,
                        vec![LimitedActionType::Reply, LimitedActionType::Like],
                    )
                })
                .collect(),
        )
    };
    let check_common = |verdict: &Verdict| {
        let with_all =
            thrift_result_state(verdict, SafetyLevel::TimelineHomeHydration, &all_policies);
        let with_advertised = thrift_result_state(
            verdict,
            SafetyLevel::TimelineHomeHydration,
            &policies_for(verdict),
        );
        assert_eq!(
            with_advertised, with_all,
            "Verdict::limited_engagement_reasons missed a reason projected for {verdict:?}"
        );
        let bytes = xai_x_thrift::serialize_compact(&with_all).expect("compact encode");
        let decoded: TweetFieldsResultState =
            xai_x_thrift::deserialize_compact(&bytes).expect("compact decode");
        assert_eq!(decoded, with_all, "compact round-trip for {verdict:?}");
        with_all
    };

    for verdict in [
        dropped(FilteredReason::AuthorIsSuspended, "r"),
        dropped(FilteredReason::AuthorIsDeactivated, "r"),
        dropped(FilteredReason::UnspecifiedReason, "r"),
        local_laws_withheld("r"),
        tombstoned(TombstoneReason::Bounced, "r"),
        tombstoned(TombstoneReason::SensitiveViewerAgeVerification, "r"),
    ] {
        let state = check_common(&verdict);
        assert!(
            matches!(state, TweetFieldsResultState::Filtered(_)),
            "{verdict:?}"
        );
        let (proto, reason) = proto_action(&verdict);
        assert_eq!(
            proto.kind,
            Some(Kind::Drop(vf_pb::DropReason {})),
            "{verdict:?}"
        );
        assert!(reason.is_some(), "{verdict:?}");
        assert!(matches!(
            verdict_action(&verdict),
            VerdictAction::Drop | VerdictAction::Tombstone
        ));
    }

    for verdict in [
        fosnr(true, false, "fosnr_si"),
        fosnr(false, true, "fosnr_si"),
        fosnr_level(
            AppealablePolicy::HATEFUL_CONDUCT,
            3,
            true,
            false,
            "fosnr_si",
        ),
        fosnr_abusive_quality(true, false, "fosnr_aq"),
        Verdict::Fosnr(Decided {
            value: Notice::Interstitial(FosnrReason {
                policy: AppealablePolicy::HATEFUL_CONDUCT,
                level: 3,
                proactive: true,
                appeal_submitted: false,
            }),
            id: RuleId::FosnrHatefulConduct,
            by: "fosnr_int",
        }),
        appealed(AppealablePolicy::ABUSE, 1, true, false, "fosnr_ap"),
        appealed(AppealablePolicy::VIOLENT_SPEECH, 3, false, true, "fosnr_ap"),
    ] {
        let state = check_common(&verdict);
        let TweetFieldsResultState::Found(TweetFieldsResultFound {
            suppress_reason: Some(ThriftFilteredReason::SafetyResult(result)),
        }) = state
        else {
            panic!("FOSNR must project as Found(SafetyResult): {verdict:?}");
        };
        let Action::TweetInterstitial(ti) = result.action else {
            panic!("FOSNR must project as TweetInterstitial: {verdict:?}");
        };
        assert!(
            ti.media_action.is_none(),
            "FOSNR never composes with media_action"
        );
        assert!(
            ti.all_media_visibility_results.is_none(),
            "FOSNR never composes with media blur"
        );
        assert!(ti.avoid.is_some(), "FOSNR always sets avoid");
        match &verdict {
            Verdict::Fosnr(Decided {
                value: Notice::SoftIntervention(_),
                ..
            }) => {
                assert!(ti.interstitial.is_none());
                assert!(ti.soft_intervention.is_some());
                assert!(ti.abusive_quality.is_none());
                assert!(ti.appealable.is_none());
                assert!(ti.limited_engagements.is_none());
                assert_eq!(verdict_action(&verdict), VerdictAction::SoftIntervention);
            }
            Verdict::Fosnr(Decided {
                value: Notice::SoftInterventionAbusiveQuality(_),
                ..
            }) => {
                assert!(ti.interstitial.is_none());
                assert!(ti.soft_intervention.is_some());
                assert!(ti.abusive_quality.is_some());
                assert!(ti.appealable.is_none());
                assert!(ti.limited_engagements.is_none());
                assert!(result.reason.is_some());
                assert_eq!(verdict_action(&verdict), VerdictAction::SoftIntervention);
            }
            Verdict::Fosnr(Decided {
                value: Notice::Interstitial(_),
                ..
            }) => {
                assert!(ti.interstitial.is_some());
                assert!(ti.soft_intervention.is_none());
                assert!(ti.abusive_quality.is_none());
                assert!(ti.appealable.is_none());
                assert!(ti.limited_engagements.is_none());
                assert!(result.reason.is_some());
                assert_eq!(verdict_action(&verdict), VerdictAction::Interstitial);
            }
            Verdict::Fosnr(Decided {
                value: Notice::Appealable(_),
                ..
            }) => {
                assert!(result.reason.is_some());
                assert!(ti.interstitial.is_none());
                assert!(ti.soft_intervention.is_none());
                assert!(ti.abusive_quality.is_none());
                assert!(ti.appealable.is_some());
                assert!(ti.limited_engagements.is_none());
                assert_eq!(verdict_action(&verdict), VerdictAction::Appealable);
            }
            Verdict::Withheld(_) | Verdict::Shown { .. } => unreachable!(),
        }
        let (proto, reason) = proto_action(&verdict);
        assert_eq!(proto.kind, Some(Kind::Allow(true)));
        assert!(reason.is_none());
    }

    let label_interstitials: [Option<LabelInterstitial>; 8] = [
        None,
        Some(LabelInterstitial::PublicInterest(PublicInterest {
            reason: SafetyResultReason::ONE_OFF,
            limit: Some(R::ConversationControl),
        })),
        Some(LabelInterstitial::EmergencyDynamic(Box::new(
            EmergencyCopy {
                copy: "Emergency".to_owned(),
                link: Some("https://help.x.com/emergency".to_owned()),
            },
        ))),
        Some(LabelInterstitial::Fosnr(FosnrReason {
            policy: AppealablePolicy::ABUSE,
            level: 3,
            proactive: true,
            appeal_submitted: false,
        })),
        Some(LabelInterstitial::AuthorMediaWarning(
            AuthorMediaWarningReason::Violence,
        )),
        Some(LabelInterstitial::ViewerBlocksAuthor),
        Some(LabelInterstitial::ViewerMutesAuthor),
        Some(LabelInterstitial::MatchesMutedKeyword("spoiler".to_owned())),
    ];
    let medias: [Option<MediaRestriction>; 4] = [
        None,
        Some(MediaRestriction::MediaInterstitial(MediaInterstitial {
            reason: InterstitialReason::Sensitive(true),
            prompt: None,
        })),
        Some(MediaRestriction::MediaInterstitial(MediaInterstitial {
            reason: InterstitialReason::Nudity(true),
            prompt: Some(InterstitialAction::AGE_VERIFICATION_PROMPT),
        })),
        Some(MediaRestriction::NsfwInterstitial),
    ];
    let engagements: [Option<LimitedEngagement>; 3] = [
        None,
        Some(LimitedEngagement::new(R::ReadonlyViewer)),
        Some({
            let mut multi = LimitedEngagement::new(R::BlockedViewer);
            multi.add(R::LocalTweet);
            multi
        }),
    ];
    for li in &label_interstitials {
        for media in &medias {
            for engagement in &engagements {
                let verdict = Verdict::Shown {
                    label_interstitial: li.clone().map(|value| Decided {
                        value,
                        id: RuleId::PublicInterest,
                        by: "li_rule",
                    }),
                    media: media.clone().map(|value| Decided {
                        value,
                        id: RuleId::NsfwHighPrecision,
                        by: "media_rule",
                    }),
                    engagement: engagement.clone().map(|value| Decided {
                        value,
                        id: RuleId::ReadOnlyViewer,
                        by: "limit_rule",
                    }),
                };
                let state = check_common(&verdict);
                assert!(
                    matches!(state, TweetFieldsResultState::Found(_)),
                    "{verdict:?}"
                );
                let (proto, reason) = proto_action(&verdict);
                if media.is_some() {
                    assert_eq!(proto.kind, Some(Kind::Interstitial(true)), "{verdict:?}");
                    assert_eq!(reason, Some(FilteredReason::ContainNsfwMedia.into()));
                } else {
                    assert_eq!(proto.kind, Some(Kind::Allow(true)), "{verdict:?}");
                    assert!(reason.is_none());
                }
                let expected_action = match (li, media.is_some(), engagement.is_some()) {
                    (None, false, false) => VerdictAction::Allow,
                    (None, true, false)
                    | (
                        Some(
                            LabelInterstitial::AuthorMediaWarning(_)
                            | LabelInterstitial::ViewerBlocksAuthor
                            | LabelInterstitial::ViewerMutesAuthor
                            | LabelInterstitial::MatchesMutedKeyword(_),
                        ),
                        false,
                        false,
                    ) => VerdictAction::Interstitial,
                    (None, false, true) => VerdictAction::LimitedEngagement,
                    _ => VerdictAction::TweetInterstitial,
                };
                assert_eq!(verdict_action(&verdict), expected_action, "{verdict:?}");
            }
        }
    }
}
