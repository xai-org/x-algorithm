use crate::models::candidate::{PhoenixScores, VideoQualityLabels};
use std::collections::HashMap;
use std::time::Duration;
use xai_safety_label_store::types::SafetyLabelMap;
use xai_visibility_filtering::tweet_safety_label::TweetSafetyLabelClient;
use xai_x_thrift::tweet_safety_label::SafetyLabelType;

const TIMEOUT: Duration = Duration::from_millis(80);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct EngagementIneligible {
    pub(crate) reply: bool,
    pub(crate) share: bool,
    pub(crate) click: bool,
}

impl EngagementIneligible {
    fn from_labels(labels: &SafetyLabelMap) -> Self {
        Self {
            reply: labels.contains_key(&SafetyLabelType::PROMOTES_REPLIES),
            share: labels.contains_key(&SafetyLabelType::PROMOTES_SHARES),
            click: labels.contains_key(&SafetyLabelType::PROMOTES_CLICKS),
        }
    }

    pub(crate) fn any(self) -> bool {
        self.reply || self.share || self.click
    }

    // Mirrors `exclude_ineligible_heads` in vm-ranker/scoring/value_model.rs.
    pub(crate) fn exclude_heads(self, scores: &mut PhoenixScores) {
        if self.reply {
            scores.reply_score = None;
        }
        if self.share {
            scores.share_score = None;
            scores.share_via_dm_score = None;
            scores.share_via_copy_link_score = None;
        }
        if self.click {
            scores.click_score = None;
            scores.click_dwell_time = None;
        }
    }
}

fn video_quality(labels: &SafetyLabelMap) -> VideoQualityLabels {
    VideoQualityLabels {
        third_party_watermark: labels
            .contains_key(&SafetyLabelType::VIDEO_HAS_THIRD_PARTY_WATERMARK),
        static_or_near_static: labels.contains_key(&SafetyLabelType::VIDEO_STATIC_OR_NEAR_STATIC),
        not_high_res: labels.contains_key(&SafetyLabelType::VIDEO_NOT_HIGH_RES),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PostLabels {
    pub(crate) ineligible: EngagementIneligible,
    pub(crate) negative_sentiment: bool,
    pub(crate) video_quality: VideoQualityLabels,
}

impl PostLabels {
    fn from_labels(labels: &SafetyLabelMap) -> Self {
        Self {
            ineligible: EngagementIneligible::from_labels(labels),
            negative_sentiment: labels.contains_key(&SafetyLabelType::NEGATIVE_SENTIMENT),
            video_quality: video_quality(labels),
        }
    }

    pub(crate) fn any(self) -> bool {
        self.ineligible.any() || self.negative_sentiment || !self.video_quality.is_empty()
    }
}

pub(crate) async fn fetch_post_labels(
    client: &dyn TweetSafetyLabelClient,
    post_ids: Vec<u64>,
) -> HashMap<u64, PostLabels> {
    match tokio::time::timeout(TIMEOUT, client.get_safety_labels(post_ids)).await {
        Ok(Ok(batch)) => batch
            .labels
            .iter()
            .map(|(id, labels)| (*id, PostLabels::from_labels(labels)))
            .collect(),
        _ => HashMap::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_x_thrift::tweet_safety_label::SafetyLabel;

    #[test]
    fn each_promotes_label_marks_its_own_head() {
        let flags = |label| {
            EngagementIneligible::from_labels(&HashMap::from([(label, SafetyLabel::default())]))
        };

        assert_eq!(
            flags(SafetyLabelType::PROMOTES_REPLIES),
            EngagementIneligible {
                reply: true,
                ..Default::default()
            }
        );
        assert_eq!(
            flags(SafetyLabelType::PROMOTES_SHARES),
            EngagementIneligible {
                share: true,
                ..Default::default()
            }
        );
        assert_eq!(
            flags(SafetyLabelType::PROMOTES_CLICKS),
            EngagementIneligible {
                click: true,
                ..Default::default()
            }
        );
        assert!(!flags(SafetyLabelType::SOFT_NSFW).any());
    }

    #[test]
    fn each_video_label_sets_its_own_flag() {
        let flags = |label| video_quality(&HashMap::from([(label, SafetyLabel::default())]));

        assert_eq!(
            flags(SafetyLabelType::VIDEO_HAS_THIRD_PARTY_WATERMARK),
            VideoQualityLabels {
                third_party_watermark: true,
                ..Default::default()
            }
        );
        assert_eq!(
            flags(SafetyLabelType::VIDEO_STATIC_OR_NEAR_STATIC),
            VideoQualityLabels {
                static_or_near_static: true,
                ..Default::default()
            }
        );
        assert_eq!(
            flags(SafetyLabelType::VIDEO_NOT_HIGH_RES),
            VideoQualityLabels {
                not_high_res: true,
                ..Default::default()
            }
        );
        assert!(flags(SafetyLabelType::NEGATIVE_SENTIMENT).is_empty());
    }
}
