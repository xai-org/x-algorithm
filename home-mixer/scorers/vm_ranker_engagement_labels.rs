use crate::models::candidate::VideoQualityLabels;
use std::collections::HashMap;
use std::time::Duration;
use xai_safety_label_store_client::{
    label_schema, Presence, TweetSafetyLabelClient, TweetSafetyLabelClientExt,
};

const TIMEOUT: Duration = Duration::from_millis(80);

label_schema!(
    VmRankerLabel:
    PROMOTES_REPLIES,
    PROMOTES_SHARES,
    PROMOTES_CLICKS,
    NEGATIVE_SENTIMENT,
    VIDEO_HAS_THIRD_PARTY_WATERMARK,
    VIDEO_STATIC_OR_NEAR_STATIC,
    VIDEO_NOT_HIGH_RES,
);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct EngagementIneligible {
    pub(crate) reply: bool,
    pub(crate) share: bool,
    pub(crate) click: bool,
}

impl EngagementIneligible {
    fn from_presence(presence: Presence<VmRankerLabel>) -> Self {
        Self {
            reply: presence.has(VmRankerLabel::PROMOTES_REPLIES),
            share: presence.has(VmRankerLabel::PROMOTES_SHARES),
            click: presence.has(VmRankerLabel::PROMOTES_CLICKS),
        }
    }

    pub(crate) fn any(self) -> bool {
        self.reply || self.share || self.click
    }
}

fn video_quality(presence: Presence<VmRankerLabel>) -> VideoQualityLabels {
    VideoQualityLabels {
        third_party_watermark: presence.has(VmRankerLabel::VIDEO_HAS_THIRD_PARTY_WATERMARK),
        static_or_near_static: presence.has(VmRankerLabel::VIDEO_STATIC_OR_NEAR_STATIC),
        not_high_res: presence.has(VmRankerLabel::VIDEO_NOT_HIGH_RES),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PostLabels {
    pub(crate) ineligible: EngagementIneligible,
    pub(crate) negative_sentiment: bool,
    pub(crate) video_quality: VideoQualityLabels,
}

impl PostLabels {
    fn from_presence(presence: Presence<VmRankerLabel>) -> Self {
        Self {
            ineligible: EngagementIneligible::from_presence(presence),
            negative_sentiment: presence.has(VmRankerLabel::NEGATIVE_SENTIMENT),
            video_quality: video_quality(presence),
        }
    }

    pub(crate) fn any(self) -> bool {
        self.ineligible.any() || self.negative_sentiment || !self.video_quality.is_empty()
    }

    pub(crate) fn with_video_quality_of(mut self, other: Self) -> Self {
        self.video_quality = self.video_quality.union(other.video_quality);
        self
    }

    pub(crate) fn with_quoted_share_ineligible_of(mut self, other: Self) -> Self {
        self.ineligible.share |= other.ineligible.share;
        self
    }
}

pub(crate) async fn fetch_post_labels(
    client: &dyn TweetSafetyLabelClient,
    post_ids: Vec<u64>,
) -> HashMap<u64, PostLabels> {
    let Ok(Ok(batch)) = tokio::time::timeout(
        TIMEOUT,
        client.get_label_presence::<VmRankerLabel>(&post_ids),
    )
    .await
    else {
        return HashMap::new();
    };
    post_ids
        .into_iter()
        .zip(batch.results())
        .filter_map(|(id, result)| {
            result
                .ok()
                .map(|presence| (id, PostLabels::from_presence(presence)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_safety_label_store_client::{
        InMemoryTweetSafetyLabelClient, LabelPresenceSpec, SafetyLabelFailure, SafetyLabelType,
    };

    #[test]
    fn each_promotes_label_marks_its_own_head() {
        assert_eq!(
            EngagementIneligible::from_presence(Presence::from(VmRankerLabel::PROMOTES_REPLIES)),
            EngagementIneligible {
                reply: true,
                ..Default::default()
            }
        );
        assert_eq!(
            EngagementIneligible::from_presence(Presence::from(VmRankerLabel::PROMOTES_SHARES)),
            EngagementIneligible {
                share: true,
                ..Default::default()
            }
        );
        assert_eq!(
            EngagementIneligible::from_presence(Presence::from(VmRankerLabel::PROMOTES_CLICKS)),
            EngagementIneligible {
                click: true,
                ..Default::default()
            }
        );
        assert!(!EngagementIneligible::from_presence(Presence::from(
            VmRankerLabel::NEGATIVE_SENTIMENT
        ))
        .any());
    }

    #[test]
    fn each_video_label_sets_its_own_flag() {
        assert_eq!(
            video_quality(Presence::from(
                VmRankerLabel::VIDEO_HAS_THIRD_PARTY_WATERMARK
            )),
            VideoQualityLabels {
                third_party_watermark: true,
                ..Default::default()
            }
        );
        assert_eq!(
            video_quality(Presence::from(VmRankerLabel::VIDEO_STATIC_OR_NEAR_STATIC)),
            VideoQualityLabels {
                static_or_near_static: true,
                ..Default::default()
            }
        );
        assert_eq!(
            video_quality(Presence::from(VmRankerLabel::VIDEO_NOT_HIGH_RES)),
            VideoQualityLabels {
                not_high_res: true,
                ..Default::default()
            }
        );
        assert!(video_quality(Presence::from(VmRankerLabel::NEGATIVE_SENTIMENT)).is_empty());
    }

    #[tokio::test]
    async fn uses_presence_rpc_and_maps_flags_failures_and_errors() {
        let client = InMemoryTweetSafetyLabelClient::new()
            .with_tweet_labels(
                10,
                [
                    SafetyLabelType::PROMOTES_REPLIES,
                    SafetyLabelType::PROMOTES_SHARES,
                    SafetyLabelType::PROMOTES_CLICKS,
                    SafetyLabelType::NEGATIVE_SENTIMENT,
                    SafetyLabelType::VIDEO_HAS_THIRD_PARTY_WATERMARK,
                    SafetyLabelType::VIDEO_STATIC_OR_NEAR_STATIC,
                    SafetyLabelType::VIDEO_NOT_HIGH_RES,
                ],
            )
            .with_tweet_labels(30, [SafetyLabelType::NEGATIVE_SENTIMENT])
            .with_failure(40, SafetyLabelFailure::LookupFailed);

        let result = fetch_post_labels(&client, vec![10, 20, 30, 40]).await;

        assert!(client.label_requests().is_empty());
        assert_eq!(
            client.presence_specs(),
            vec![LabelPresenceSpec::for_schema::<VmRankerLabel>()]
        );
        assert_eq!(client.presence_tweet_ids(), vec![vec![10, 20, 30, 40]]);
        assert_eq!(
            result.get(&10),
            Some(&PostLabels {
                ineligible: EngagementIneligible {
                    reply: true,
                    share: true,
                    click: true,
                },
                negative_sentiment: true,
                video_quality: VideoQualityLabels {
                    third_party_watermark: true,
                    static_or_near_static: true,
                    not_high_res: true,
                },
            })
        );
        assert_eq!(result.get(&20), Some(&PostLabels::default()));
        assert_eq!(
            result.get(&30),
            Some(&PostLabels {
                negative_sentiment: true,
                ..Default::default()
            })
        );
        assert!(!result.contains_key(&40));

        let failing = InMemoryTweetSafetyLabelClient::failing_unavailable("down");
        assert!(fetch_post_labels(&failing, vec![10, 20]).await.is_empty());
    }

    #[test]
    fn with_quoted_share_ineligible_propagates_only_share() {
        let outer = PostLabels {
            ineligible: EngagementIneligible {
                reply: true,
                share: false,
                click: false,
            },
            negative_sentiment: true,
            video_quality: VideoQualityLabels {
                not_high_res: true,
                ..Default::default()
            },
        };
        let quoted = PostLabels {
            ineligible: EngagementIneligible {
                reply: false,
                share: true,
                click: true,
            },
            negative_sentiment: false,
            video_quality: VideoQualityLabels {
                third_party_watermark: true,
                ..Default::default()
            },
        };

        assert_eq!(
            outer.with_quoted_share_ineligible_of(quoted),
            PostLabels {
                ineligible: EngagementIneligible {
                    reply: true,
                    share: true,
                    click: false,
                },
                negative_sentiment: true,
                video_quality: VideoQualityLabels {
                    not_high_res: true,
                    ..Default::default()
                },
            }
        );

        let unflagged_quoted = PostLabels {
            ineligible: EngagementIneligible {
                reply: true,
                share: false,
                click: true,
            },
            negative_sentiment: true,
            video_quality: VideoQualityLabels {
                static_or_near_static: true,
                ..Default::default()
            },
        };
        assert_eq!(
            outer.with_quoted_share_ineligible_of(unflagged_quoted),
            outer
        );
    }
}
