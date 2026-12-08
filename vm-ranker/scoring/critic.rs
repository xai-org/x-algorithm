use prost::Message;
use xai_feature_switches::Params;
use xai_vm_ranker_proto::experiment::CandidatePayload;
use xai_vm_ranker_proto::RankRequest;

use crate::params::{CriticPoolTopK, CriticWeight};

const MIN_ADJUSTED_SCORE: f64 = 1e-6;

pub(crate) fn apply(req: &RankRequest, params: Option<&Params>, scores: &mut [Option<f64>]) {
    let Some(params) = params else {
        return;
    };
    let weight = params.get(CriticWeight);
    let pool_top_k = params.get(CriticPoolTopK) as usize;
    if !weight.is_finite() || weight == 0.0 || pool_top_k == 0 || scores.is_empty() {
        return;
    }

    let mut eligible: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (*s).filter(|&v| v.is_finite() && v > 0.0).map(|v| (i, v)))
        .collect();
    eligible.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    eligible.truncate(pool_top_k);
    if eligible.len() < 2 {
        return;
    }

    let score_sd = std_dev(eligible.iter().map(|&(_, s)| s));
    if score_sd == 0.0 {
        return;
    }

    let mut scored: Vec<(usize, f64, f64)> = Vec::with_capacity(eligible.len());
    for &(i, s) in &eligible {
        let Some(cand) = req.candidates.get(i) else {
            continue;
        };
        if cand.experiment_payload.is_empty() {
            continue;
        }
        let Some(v) = CandidatePayload::decode(cand.experiment_payload.as_ref())
            .ok()
            .and_then(|p| p.critic_value)
            .map(f64::from)
            .filter(|v| v.is_finite())
        else {
            continue;
        };
        scored.push((i, s, v));
    }
    if scored.len() < 2 {
        return;
    }

    let mean = scored.iter().map(|&(_, _, v)| v).sum::<f64>() / scored.len() as f64;
    let crit_sd = std_dev(scored.iter().map(|&(_, _, v)| v));
    if crit_sd == 0.0 {
        return;
    }

    for (i, s, v) in scored {
        let adjusted = s + weight * score_sd * (v - mean) / crit_sd;
        scores[i] = Some(adjusted.max(MIN_ADJUSTED_SCORE));
    }
}

fn std_dev(xs: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<f64> = xs.collect();
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}
