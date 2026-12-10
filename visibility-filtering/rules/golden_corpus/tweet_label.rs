use super::{Role, Row, Subject};
use crate::models::{
    ArticleLifecycle, LimitedEngagementReason, RuleSwitch, SafetyLabelType, TombstoneReason,
    TweetFeatures, ViewerFeatures,
};
use crate::rules::fixtures::{
    allow, appealed, author_viewer, candidate, dropped, labeled, limited, local_laws_withheld,
    logged_out_viewer, tombstoned, viewer, VIEWER_ID,
};
use crate::rules::SafetyLevel::{DesTweetDetail, TimelineHome, TimelineHomeHydration};
use std::num::NonZeroU64;
use xai_visibility_filtering::models::{
    Action, DropReason, FilteredReason, SafetyResult, SafetyResultReason,
};
use xai_x_thrift::action::AppealablePolicy;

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

pub(super) fn rows() -> Vec<Row> {
    let fosnr_level_3 = [
        (
            "fosnr_hateful_conduct_label",
            SafetyLabelType::FOSNR_HATEFUL_CONDUCT,
            AppealablePolicy::HATEFUL_CONDUCT,
            "fosnr_hateful_conduct/drop/undesirable",
        ),
        (
            "fosnr_violent_speech_label",
            SafetyLabelType::FOSNR_VIOLENT_SPEECH,
            AppealablePolicy::VIOLENT_SPEECH,
            "fosnr_violent_speech/drop/undesirable",
        ),
        (
            "fosnr_abuse_label",
            SafetyLabelType::FOSNR_ABUSE,
            AppealablePolicy::ABUSE,
            "fosnr_abuse/drop/undesirable",
        ),
        (
            "fosnr_civic_integrity_label",
            SafetyLabelType::FOSNR_CIVIC_INTEGRITY,
            AppealablePolicy::CIVIC_INTEGRITY,
            "fosnr_civic_integrity/drop/undesirable",
        ),
    ];
    let mut rows = vec![
        Row {
            name: "dynamic_product_ad_label",
            subject: Subject::Post(labeled(SafetyLabelType::DYNAMIC_PRODUCT_AD)),
            expect: vec![(
                Role::each([Role::NonFollower, Role::Author]),
                limited(
                    LimitedEngagementReason::DynamicProductAd,
                    "dynamic_product_ad/limited_engagement",
                ),
            )],
            at: vec![],
        },
        Row {
            name: "for_emergency_use_only_label",
            subject: Subject::Post(labeled(SafetyLabelType::FOR_EMERGENCY_USE_ONLY)),
            expect: vec![(
                Role::each([Role::NonFollower, Role::Follower, Role::Author]),
                dropped(
                    FilteredReason::UnspecifiedReason,
                    "for_emergency_use_only/drop/unspecified",
                ),
            )],
            at: vec![(TimelineHomeHydration, Role::Author, allow())],
        },
        Row {
            name: "pdna_label",
            subject: Subject::Post(labeled(SafetyLabelType::PDNA)),
            expect: vec![
                (
                    Role::each([Role::NonFollower, Role::Follower]),
                    dropped(nsfw_high_precision_reason(), "pdna/drop/safety_result"),
                ),
                (Role::Author, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "bounce_label",
            subject: Subject::Post(labeled(SafetyLabelType::BOUNCE)),
            expect: vec![
                (
                    Role::each([
                        Role::NonFollower,
                        Role::Follower,
                        Role::InnerQuoted(Box::new(Role::NonFollower)),
                        Role::InnerQuoted(Box::new(Role::LoggedOut)),
                    ]),
                    dropped(FilteredReason::TweetIsBounced, "bounce/drop/bounced"),
                ),
                (Role::Author, allow()),
                (
                    Role::InnerQuoted(Box::new(Role::Author)),
                    tombstoned(TombstoneReason::Bounced, "bounce_quoted/tombstone/bounced"),
                ),
            ],
            at: vec![(
                DesTweetDetail,
                Role::InnerQuoted(Box::new(Role::Author)),
                allow(),
            )],
        },
        Row {
            name: "spam_label",
            subject: Subject::Post(labeled(SafetyLabelType::SPAM)),
            expect: vec![
                (
                    Role::each([Role::NonFollower, Role::Follower]),
                    dropped(FilteredReason::PossiblyUndesirable, "spam/drop/undesirable"),
                ),
                (Role::Author, allow()),
            ],
            at: vec![],
        },
        Row {
            name: "spam_and_bounce_labels",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::SPAM)
                    .with_label(SafetyLabelType::BOUNCE)
                    .build(),
            ),
            expect: vec![],
            at: vec![
                (
                    TimelineHome,
                    Role::NonFollower,
                    dropped(FilteredReason::TweetIsBounced, "bounce/drop/bounced"),
                ),
                (
                    TimelineHomeHydration,
                    Role::NonFollower,
                    dropped(FilteredReason::PossiblyUndesirable, "spam/drop/undesirable"),
                ),
            ],
        },
        Row {
            name: "fosnr_level_3_and_level_1_labels",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::FOSNR_VIOLENT_SPEECH)
                    .with_label(SafetyLabelType::FOSNR_ABUSE_INSULTS)
                    .with_agent_label(SafetyLabelType::FOSNR_CIVIC_INTEGRITY)
                    .build(),
            ),
            expect: vec![
                (
                    Role::Author,
                    appealed(
                        AppealablePolicy::CIVIC_INTEGRITY,
                        3,
                        false,
                        false,
                        "fosnr_author/appealable",
                    ),
                ),
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::PossiblyUndesirable,
                        "fosnr_violent_speech/drop/undesirable",
                    ),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "fosnr_hateful_conduct_and_bounce_labels",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::FOSNR_HATEFUL_CONDUCT)
                    .with_label(SafetyLabelType::BOUNCE)
                    .build(),
            ),
            expect: vec![],
            at: vec![
                (
                    TimelineHome,
                    Role::NonFollower,
                    dropped(FilteredReason::TweetIsBounced, "bounce/drop/bounced"),
                ),
                (
                    TimelineHomeHydration,
                    Role::NonFollower,
                    dropped(
                        FilteredReason::PossiblyUndesirable,
                        "fosnr_hateful_conduct/drop/undesirable",
                    ),
                ),
            ],
        },
        Row {
            name: "fosnr_abuse_insults_and_bounce_labels",
            subject: Subject::Post(
                candidate()
                    .with_label(SafetyLabelType::FOSNR_ABUSE_INSULTS)
                    .with_label(SafetyLabelType::BOUNCE)
                    .build(),
            ),
            expect: vec![
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::PossiblyUndesirable,
                        "fosnr_abuse_insults_non_follower/drop/undesirable",
                    ),
                ),
                (
                    Role::Follower,
                    dropped(FilteredReason::TweetIsBounced, "bounce/drop/bounced"),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "regulated_goods_gambling_label",
            subject: Subject::Post(labeled(SafetyLabelType::REGULATED_GOODS_GAMBLING)),
            expect: vec![
                (
                    Role::each([
                        Role::As("switch_on", gambling_switch(viewer(VIEWER_ID))),
                        Role::As("logged_out_switch_on", gambling_switch(logged_out_viewer())),
                    ]),
                    local_laws_withheld("regulated_goods_gambling/drop/local_laws_withheld"),
                ),
                (
                    Role::each([
                        Role::NonFollower,
                        Role::As("author_switch_on", gambling_switch(author_viewer())),
                    ]),
                    allow(),
                ),
            ],
            at: vec![],
        },
        Row {
            name: "fosnr_appealable_outranks_everyone_drop_for_author",
            subject: Subject::Post({
                let mut post = candidate()
                    .with_label(SafetyLabelType::FOSNR_HATEFUL_CONDUCT)
                    .with_tweet_features(TweetFeatures {
                        article_id: NonZeroU64::new(1),
                        ..TweetFeatures::default()
                    })
                    .build();
                post.post.article_lifecycle = Some(ArticleLifecycle::Draft);
                post
            }),
            expect: vec![
                (
                    Role::Author,
                    appealed(
                        AppealablePolicy::HATEFUL_CONDUCT,
                        3,
                        true,
                        false,
                        "fosnr_author/appealable",
                    ),
                ),
                (
                    Role::NonFollower,
                    dropped(
                        FilteredReason::PossiblyUndesirable,
                        "fosnr_hateful_conduct/drop/undesirable",
                    ),
                ),
            ],
            at: vec![],
        },
    ];
    rows.extend(
        fosnr_level_3
            .into_iter()
            .map(|(name, label, policy, by)| Row {
                name,
                subject: Subject::Post(labeled(label)),
                expect: vec![
                    (
                        Role::each([Role::NonFollower, Role::Follower]),
                        dropped(FilteredReason::PossiblyUndesirable, by),
                    ),
                    (
                        Role::Author,
                        appealed(policy, 3, true, false, "fosnr_author/appealable"),
                    ),
                ],
                at: vec![(TimelineHome, Role::Author, allow())],
            }),
    );
    rows
}

fn nsfw_high_precision_reason() -> FilteredReason {
    FilteredReason::SafetyResult(SafetyResult {
        reason: Some(SafetyResultReason::NsfwHighPrecision),
        action: Action::Drop(DropReason {}),
    })
}
