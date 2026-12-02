use xai_feature_switches::Params;
use xai_vm_ranker_proto::RankRequest;

use crate::metrics::NEGATIVITY_DEMOTED;
use crate::params::*;

struct Config {
    multiplier: f64,
    repost_like_ratio: f64,
    min_likes: i64,
    open_link_ratio: f64,
    reference_size: usize,
    require_both: bool,
}

impl Config {
    fn from_params(params: &Params) -> Option<Self> {
        params.get(NegativityDemotionEnabled).then(|| Self {
            multiplier: params.get(NegativityDemotionMultiplier),
            repost_like_ratio: params.get(NegativityDemotionRepostLikeRatio),
            min_likes: i64::from(params.get(NegativityDemotionMinLikes)),
            open_link_ratio: params.get(NegativityDemotionOpenLinkRatio),
            reference_size: params.get(NegativityDemotionReferenceSize) as usize,
            require_both: params.get(NegativityDemotionRequireBoth),
        })
    }
}

pub(crate) fn apply(req: &RankRequest, params: Option<&Params>, scores: &mut [Option<f64>]) {
    if let Some(config) = params.and_then(Config::from_params) {
        demote(req, &config, scores);
    }
}

fn demote(req: &RankRequest, config: &Config, scores: &mut [Option<f64>]) {
    let open_link = |i: usize| {
        req.candidates[i]
            .phoenix_scores
            .as_ref()
            .and_then(|p| p.open_link_score)
    };
    let mut order: Vec<usize> = (0..scores.len()).filter(|&i| scores[i].is_some()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .unwrap_or(0.0)
            .total_cmp(&scores[a].unwrap_or(0.0))
    });
    let mut reference: Vec<f64> = order
        .iter()
        .take(config.reference_size)
        .filter_map(|&i| open_link(i))
        .collect();
    let median = median(&mut reference).filter(|m| *m > 0.0);

    for (i, c) in req.candidates.iter().enumerate() {
        let Some(score) = scores[i] else { continue };
        if c.in_network || score <= 0.0 {
            continue;
        }
        let repost_like = match (c.fav_count, c.repost_count) {
            (Some(likes), Some(reposts)) if likes >= config.min_likes.max(1) => {
                reposts as f64 / likes as f64 > config.repost_like_ratio
            }
            _ => false,
        };
        let open_link = match (median, open_link(i)) {
            (Some(m), Some(p)) => p / m > config.open_link_ratio,
            _ => false,
        };
        let condition = match (repost_like, open_link) {
            (true, true) => "both",
            _ if config.require_both => continue,
            (true, false) => "repost_like",
            (false, true) => "open_link",
            (false, false) => continue,
        };
        scores[i] = Some(score * config.multiplier);
        NEGATIVITY_DEMOTED.with_label_values(&[condition]).inc();
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_vm_ranker_proto::{PhoenixScores, RankCandidate};

    #[test]
    fn demotes_negativity() {
        let c = |in_network, reposts, open_link| RankCandidate {
            in_network,
            fav_count: Some(1000),
            repost_count: Some(reposts),
            phoenix_scores: Some(PhoenixScores {
                open_link_score: Some(open_link),
                ..Default::default()
            }),
            ..Default::default()
        };
        let req = RankRequest {
            candidates: vec![
                c(false, 100, 0.01),
                c(false, 10, 0.05),
                c(true, 100, 0.05),
                c(false, 10, 0.01),
                c(false, 100, 0.05),
                c(false, 10, 0.01),
            ],
            ..Default::default()
        };
        let mut config = Config {
            multiplier: 0.3,
            repost_like_ratio: 0.07,
            min_likes: 50,
            open_link_ratio: 1.5,
            reference_size: 35,
            require_both: false,
        };
        let (hit, miss) = (Some(0.3), Some(1.0));
        let mut scores = vec![miss; 6];
        demote(&req, &config, &mut scores);
        assert_eq!(scores, vec![hit, hit, miss, miss, hit, miss]);
        config.require_both = true;
        let mut scores = vec![miss; 6];
        demote(&req, &config, &mut scores);
        assert_eq!(scores, vec![miss, miss, miss, miss, hit, miss]);
    }
}
