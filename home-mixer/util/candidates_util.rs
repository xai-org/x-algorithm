use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use xai_home_mixer_proto::SafetyLabelType as HM;
use xai_x_thrift::tweet_safety_label::SafetyLabelType;

const MAX_FOLLOWERS_THRESHOLD: i64 = 10_000;

pub fn get_related_post_ids(candidate: &PostCandidate) -> Vec<u64> {
    let mut ids = vec![candidate.tweet_id];
    ids.extend(candidate.retweeted_tweet_id);
    ids.extend(candidate.in_reply_to_tweet_id);
    ids
}

pub fn related_post_ids_iter(candidate: &PostCandidate) -> impl Iterator<Item = u64> {
    std::iter::once(candidate.tweet_id)
        .chain(candidate.retweeted_tweet_id)
        .chain(candidate.in_reply_to_tweet_id)
}

pub fn vqv_eligible(
    query: &ScoredPostsQuery,
    candidate: &PostCandidate,
    min_video_duration_ms: i32,
) -> bool {
    let exceeds_followers = query
        .user_features
        .follower_count
        .map(|count| count >= MAX_FOLLOWERS_THRESHOLD)
        .unwrap_or(false);

    !exceeds_followers
        && candidate
            .min_video_duration_ms
            .is_some_and(|ms| ms > min_video_duration_ms)
}

pub fn quoted_vqv_eligible(
    candidate: &PostCandidate,
    min_video_duration_ms: i32,
    enable_duration_check: bool,
) -> bool {
    !enable_duration_check
        || candidate
            .quoted_video_duration_ms
            .is_some_and(|ms| ms > min_video_duration_ms)
}

pub fn vqv_weight(
    query: &ScoredPostsQuery,
    candidate: &PostCandidate,
    min_video_duration_ms: i32,
    vqv_weight_value: f64,
) -> f64 {
    if vqv_eligible(query, candidate, min_video_duration_ms) {
        vqv_weight_value
    } else {
        0.0
    }
}

pub fn quoted_vqv_weight(
    candidate: &PostCandidate,
    min_video_duration_ms: i32,
    quoted_vqv_weight_value: f64,
    enable_duration_check: bool,
) -> f64 {
    if quoted_vqv_eligible(candidate, min_video_duration_ms, enable_duration_check) {
        quoted_vqv_weight_value
    } else {
        0.0
    }
}

pub fn safety_label_to_proto(label: SafetyLabelType) -> Option<i32> {
    let v = match label {
        SafetyLabelType::NSFW_HIGH_PRECISION => HM::NsfwHighPrecision,
        SafetyLabelType::NSFW_HIGH_RECALL => HM::NsfwHighRecall,
        SafetyLabelType::NSFA_HIGH_PRECISION => HM::NsfaHighPrecision,
        SafetyLabelType::NSFA_KEYWORDS_HIGH_PRECISION => HM::NsfaKeywordsHighPrecision,
        SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION => HM::GoreAndViolenceHighPrecision,
        SafetyLabelType::NSFW_REPORTED_HEURISTICS => HM::NsfwReportedHeuristics,
        SafetyLabelType::GORE_AND_VIOLENCE_REPORTED_HEURISTICS => {
            HM::GoreAndViolenceReportedHeuristics
        }
        SafetyLabelType::NSFW_CARD_IMAGE => HM::NsfwCardImage,
        SafetyLabelType::DO_NOT_AMPLIFY => HM::DoNotAmplify,
        SafetyLabelType::NSFA_COMMUNITY_NOTE => HM::NsfaCommunityNote,
        SafetyLabelType::PDNA => HM::Pdna,
        SafetyLabelType::EGREGIOUS_NSFW => HM::EgregiousNsfw,
        SafetyLabelType::GROK_NSFA => HM::GrokNsfa,
        SafetyLabelType::NSFW_TEXT => HM::NsfwText,
        SafetyLabelType::NSFA_LIMITED_INVENTORY => HM::NsfaLimitedInventory,
        SafetyLabelType::GROK_NSFA_LIMITED => HM::GrokNsfaLimited,
        SafetyLabelType::NSFA_HIGH_RECALL => HM::NsfaHighRecall,
        SafetyLabelType::GROK_SFA => HM::GrokSfa,
        SafetyLabelType::MALICIOUS_URL => HM::MaliciousUrl,
        SafetyLabelType::GROK_SFA_V2 => HM::GrokSfaV2,
        SafetyLabelType::GROK_NSFA_LIMITED_V2 => HM::GrokNsfaLimitedV2,
        SafetyLabelType::GROK_NSFA_V2 => HM::GrokNsfaV2,
        SafetyLabelType::GROK_NSFA_EXPANDED_V2 => HM::GrokNsfaExpandedV2,
        SafetyLabelType::PTOS_REVIEWED => HM::PtosReviewed,
        _ => return None,
    };
    Some(v.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoted_vqv_returns_weight_when_check_disabled() {
        let candidate = PostCandidate {
            quoted_video_duration_ms: None,
            ..Default::default()
        };
        assert!((quoted_vqv_weight(&candidate, 10_000, 0.5, false) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn quoted_vqv_returns_weight_when_duration_exceeds_threshold() {
        let candidate = PostCandidate {
            quoted_video_duration_ms: Some(15_000),
            ..Default::default()
        };
        assert!((quoted_vqv_weight(&candidate, 10_000, 0.5, true) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn quoted_vqv_returns_zero_when_duration_below_threshold() {
        let candidate = PostCandidate {
            quoted_video_duration_ms: Some(5_000),
            ..Default::default()
        };
        assert!((quoted_vqv_weight(&candidate, 10_000, 0.5, true)).abs() < 1e-9);
    }

    #[test]
    fn quoted_vqv_returns_zero_when_duration_equals_threshold() {
        let candidate = PostCandidate {
            quoted_video_duration_ms: Some(10_000),
            ..Default::default()
        };
        assert!((quoted_vqv_weight(&candidate, 10_000, 0.5, true)).abs() < 1e-9);
    }

    #[test]
    fn quoted_vqv_returns_zero_when_duration_is_none() {
        let candidate = PostCandidate {
            quoted_video_duration_ms: None,
            ..Default::default()
        };
        assert!((quoted_vqv_weight(&candidate, 10_000, 0.5, true)).abs() < 1e-9);
    }
}
