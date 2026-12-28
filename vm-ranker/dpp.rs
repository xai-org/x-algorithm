use std::collections::HashSet;
use std::sync::Arc;

use half::f16;

use crate::helpers::dot_product;
use crate::metrics::{
    DPP_AVG_SIMILARITY, DPP_EMBEDDING_MISS_RATIO, DPP_LOG_DET, DPP_POOL_SCORES, DPP_POOL_SIZE,
    DPP_RESCALING, DPP_SELECTED_COUNT, DPP_TERMINAL_CV, DPP_TOP_K_OVERLAP, DPP_WINDOW_ADJACENT_COS,
};

const EPSILON: f64 = 1e-6;

#[derive(Clone, Copy)]
pub struct DppConfig {
    pub top_k: usize,
    pub theta: f64,
    pub max_selected_rank: usize,
    pub debug_viewer_id: u64,
    pub greedy_order: bool,
    pub window: Option<SlidingWindow>,
}

#[derive(Clone, Copy, Default)]
pub struct SlidingWindow {
    pub size: usize,
    pub half_distance: f64,
    pub sid_lambda: f64,
}

pub struct DppInput {
    pub id: u64,
    pub score: f64,
    pub embedding: Arc<Vec<f16>>,
    pub norm: f64,
    pub embedding_missing: bool,
    pub l1: Option<i32>,
}

pub struct DppResult {
    pub id: u64,
    pub score: f64,
}

pub fn rescore(
    inputs: &[DppInput],
    seed: Option<&DppInput>,
    history: &[DppInput],
    config: &DppConfig,
    _viewer_id: u64,
) -> Vec<DppResult> {
    let n = inputs.len();
    if n == 0 {
        return Vec::new();
    }

    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_unstable_by(|&a, &b| {
        inputs[b]
            .score
            .partial_cmp(&inputs[a].score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let top_count = config.max_selected_rank.min(n);
    let top_indices: &[usize] = &sorted[..top_count];
    let m: usize = top_count;

    DPP_POOL_SIZE
        .with_label_values(&[&config.max_selected_rank.to_string()])
        .observe(m as f64);

    let miss_count = top_indices
        .iter()
        .filter(|&&i| inputs[i].embedding_missing)
        .count();
    DPP_EMBEDDING_MISS_RATIO
        .with_label_values(&[&m.to_string()])
        .observe(miss_count as f64 / m as f64);

    {
        let top_score = inputs[top_indices[0]].score;
        let bot_score = inputs[top_indices[m - 1]].score;
        let med_score = inputs[top_indices[m / 2]].score;
        DPP_POOL_SCORES
            .with_label_values(&["max"])
            .observe(top_score);
        DPP_POOL_SCORES
            .with_label_values(&["min"])
            .observe(bot_score);
        DPP_POOL_SCORES
            .with_label_values(&["median"])
            .observe(med_score);
        let safe_max = top_score.max(EPSILON);
        DPP_POOL_SCORES
            .with_label_values(&["q_min"])
            .observe(bot_score / safe_max);
        DPP_POOL_SCORES
            .with_label_values(&["q_median"])
            .observe(med_score / safe_max);
    }

    let max_score = inputs[top_indices[0]].score.max(EPSILON);

    let theta = config.theta.clamp(0.0, 1.0 - EPSILON);
    let alpha = theta / (2.0 * (1.0 - theta));

    if let Some(window) = config.window {
        let pool: Vec<&DppInput> = top_indices.iter().map(|&i| &inputs[i]).collect();
        let quality: Vec<f64> = pool
            .iter()
            .map(|c| (2.0 * alpha * c.score / max_score).exp())
            .collect();
        let context: Vec<&DppInput> = seed.into_iter().chain(history).collect();
        let picks = window_greedy(&pool, &quality, &context, window, config.top_k);
        return serve(inputs, &sorted, picks, config, &mut CosineCache::new(pool));
    }

    let total = m + usize::from(seed.is_some());
    let item_at = |ki: usize| -> &DppInput {
        if ki < m {
            &inputs[top_indices[ki]]
        } else {
            seed.expect("index m only exists when seed is present")
        }
    };

    let qf: Vec<f64> = (0..total)
        .map(|ki| {
            let q = if ki < m {
                item_at(ki).score / max_score
            } else {
                1.0
            };
            (alpha * q).exp()
        })
        .collect();

    let mut cosines = CosineCache::new((0..total).map(item_at).collect());
    let pinned = seed.map(|_| m);
    let dpp_result = greedy_dpp(&qf, &mut cosines, config.top_k, pinned);
    let selected: Vec<(usize, f64)> = dpp_result
        .selected
        .iter()
        .copied()
        .filter(|&(ki, _)| ki < m)
        .collect();
    let selected = &selected;

    let reason = if dpp_result.rank_exhausted {
        "rank_exhausted"
    } else {
        "top_k_reached"
    };
    DPP_TERMINAL_CV
        .with_label_values(&[reason])
        .observe(dpp_result.terminal_cv);

    if let Some(&(_, log_det)) = selected.last() {
        DPP_LOG_DET
            .with_label_values(&[&config.top_k.to_string()])
            .observe(log_det);
    }

    let picks: Vec<usize> = selected.iter().map(|&(ki, _)| ki).collect();
    serve(inputs, &sorted, picks, config, &mut cosines)
}

/// Cosine similarities between pool items, each computed the first time it is
/// needed. The greedy selection only compares the pool with the items it picks,
/// and the similarity metrics mostly ask for pairs it has already compared.
struct CosineCache<'a> {
    items: Vec<&'a DppInput>,
    values: Vec<f64>,
}

impl<'a> CosineCache<'a> {
    fn new(items: Vec<&'a DppInput>) -> Self {
        let values = vec![f64::NAN; items.len() * items.len()];
        Self { items, values }
    }

    fn get(&mut self, i: usize, j: usize) -> f64 {
        let slot = i.min(j) * self.items.len() + i.max(j);
        if self.values[slot].is_nan() {
            let (a, b) = (self.items[i], self.items[j]);
            let denom = a.norm * b.norm;
            self.values[slot] = if denom > EPSILON {
                dot_product(&a.embedding, &b.embedding) / denom
            } else {
                0.0
            };
        }
        self.values[slot]
    }
}

fn serve(
    inputs: &[DppInput],
    sorted: &[usize],
    picks: Vec<usize>,
    config: &DppConfig,
    cosines: &mut CosineCache,
) -> Vec<DppResult> {
    let n = inputs.len();

    let mut picks_by_score = picks.clone();
    picks_by_score.sort_unstable_by(|&a, &b| {
        inputs[sorted[b]]
            .score
            .partial_cmp(&inputs[sorted[a]].score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let greedy: Vec<usize> = picks.iter().map(|&p| sorted[p]).collect();
    let dpp_selected: Vec<usize> = picks_by_score.iter().map(|&p| sorted[p]).collect();

    let order = if config.greedy_order || config.window.is_some() {
        &greedy
    } else {
        &dpp_selected
    };
    let results: Vec<DppResult> = order
        .iter()
        .zip(&dpp_selected)
        .map(|(&orig_idx, &score_idx)| DppResult {
            id: inputs[orig_idx].id,
            score: inputs[score_idx].score,
        })
        .collect();

    let k = results.len();
    let top_k_label = config.top_k.to_string();

    DPP_SELECTED_COUNT
        .with_label_values(&[&top_k_label])
        .observe(k as f64);

    if config.window.is_some() && k >= 2 {
        let adjacent: f64 = order
            .windows(2)
            .map(|pair| cosine(&inputs[pair[0]], &inputs[pair[1]]))
            .sum();
        DPP_WINDOW_ADJACENT_COS.observe(adjacent / (k - 1) as f64);
    }

    if k >= 2 {
        let baseline_top_k: Vec<usize> = (0..k).collect();
        DPP_AVG_SIMILARITY
            .with_label_values(&["before"])
            .observe(avg_pairwise_cosine(cosines, &baseline_top_k));

        DPP_AVG_SIMILARITY
            .with_label_values(&["after"])
            .observe(avg_pairwise_cosine(cosines, &picks_by_score));
    }

    DPP_RESCALING
        .with_label_values(&["unchanged"])
        .observe(k as f64);

    let original_top_k: HashSet<u64> = sorted[..k.min(n)]
        .iter()
        .map(|&idx| inputs[idx].id)
        .collect();
    let overlap = results
        .iter()
        .filter(|r| original_top_k.contains(&r.id))
        .count();
    DPP_TOP_K_OVERLAP
        .with_label_values(&[&k.to_string()])
        .observe(overlap as f64);

    results
}

struct GreedyDppResult {
    selected: Vec<(usize, f64)>,
    terminal_cv: f64,
    rank_exhausted: bool,
}

/// Greedy MAP inference with incremental Cholesky updates. The kernel is
/// `qf[i] * qf[j] * cosine(i, j)`; only the rows of selected items are computed.
fn greedy_dpp(
    qf: &[f64],
    cosines: &mut CosineCache,
    k: usize,
    pinned_first: Option<usize>,
) -> GreedyDppResult {
    let n = qf.len();
    if n == 0 || k == 0 {
        return GreedyDppResult {
            selected: Vec::new(),
            terminal_cv: 0.0,
            rank_exhausted: true,
        };
    }

    // Volume each item would add given what is already selected.
    let mut volume: Vec<f64> = qf.iter().map(|q| q * q).collect();
    let pinned = pinned_first.filter(|&p| volume[p] > EPSILON);
    let max_items = match pinned {
        Some(_) => (k + 1).min(n),
        None => k.min(n),
    };
    let mut selected: Vec<(usize, f64)> = Vec::with_capacity(max_items);
    let mut available = vec![true; n];

    let (first, first_val) = match pinned {
        Some(p) => (p, volume[p]),
        None => largest(&volume, &available),
    };
    let mut log_det = first_val.ln();
    selected.push((first, log_det));
    available[first] = false;

    let mut cholesky = vec![0.0f64; max_items * n];
    let mut last = first;
    let mut terminal_cv = first_val;
    let mut rank_exhausted = false;

    for s in 1..max_items {
        let (above, rest) = cholesky.split_at_mut((s - 1) * n);
        let row = &mut rest[..n];
        let pivot = terminal_cv.sqrt();
        if pivot > EPSILON {
            for i in (0..n).filter(|&i| available[i]) {
                row[i] = qf[last] * qf[i] * cosines.get(last, i);
            }
            for prev in above.chunks_exact(n) {
                let scale = prev[last];
                for (value, p) in row.iter_mut().zip(prev) {
                    *value -= scale * p;
                }
            }
            for (v, value) in volume.iter_mut().zip(row.iter_mut()) {
                *value /= pivot;
                *v -= *value * *value;
            }
        }

        let (best_idx, best_vol) = largest(&volume, &available);
        terminal_cv = best_vol;
        if best_vol <= EPSILON {
            rank_exhausted = true;
            break;
        }

        log_det += best_vol.ln();
        selected.push((best_idx, log_det));
        available[best_idx] = false;
        last = best_idx;
    }

    GreedyDppResult {
        selected,
        terminal_cv,
        rank_exhausted,
    }
}

fn largest(values: &[f64], available: &[bool]) -> (usize, f64) {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, &value) in values.iter().enumerate() {
        if available[i] && value > best.1 {
            best = (i, value);
        }
    }
    best
}

fn window_greedy(
    pool: &[&DppInput],
    quality: &[f64],
    context: &[&DppInput],
    window: SlidingWindow,
    k: usize,
) -> Vec<usize> {
    let size = window.size.min(context.len() + k);
    let weights: Vec<f64> = (0..size)
        .map(|d| {
            if window.half_distance > 0.0 {
                0.5f64.powf(d as f64 / window.half_distance).min(1.0)
            } else {
                1.0
            }
        })
        .collect();
    let penalty_row = |item: &DppInput| -> Vec<f64> {
        pool.iter()
            .map(|c| {
                let same_l1 = item.l1.is_some() && item.l1 == c.l1;
                (cosine(item, c).powi(2) + if same_l1 { window.sid_lambda } else { 0.0 }).min(1.0)
            })
            .collect()
    };
    let mut sequence: Vec<Vec<f64>> = context
        .iter()
        .take(size)
        .rev()
        .map(|&item| penalty_row(item))
        .collect();
    let mut available = vec![true; pool.len()];
    let mut picks = Vec::with_capacity(k.min(pool.len()));
    for _ in 0..k.min(pool.len()) {
        let recent = &sequence[sequence.len().saturating_sub(size)..];
        let mut best: Option<(usize, f64)> = None;
        for i in (0..pool.len()).filter(|&i| available[i]) {
            let gain = recent
                .iter()
                .rev()
                .zip(&weights)
                .fold(quality[i], |g, (row, w)| g * (1.0 - w * row[i]));
            if best.is_none_or(|(_, b)| gain > b) {
                best = Some((i, gain));
            }
        }
        let Some((pick, _)) = best else { break };
        available[pick] = false;
        picks.push(pick);
        sequence.push(penalty_row(pool[pick]));
    }
    picks
}

fn cosine(a: &DppInput, b: &DppInput) -> f64 {
    let denom = a.norm * b.norm;
    if a.embedding_missing || b.embedding_missing || denom <= EPSILON {
        return 0.0;
    }
    dot_product(&a.embedding, &b.embedding) / denom
}

fn avg_pairwise_cosine(cosines: &mut CosineCache, items: &[usize]) -> f64 {
    if items.len() < 2 {
        return 0.0;
    }
    let mut sim_sum = 0.0f64;
    let mut count = 0u64;
    for (n, &i) in items.iter().enumerate() {
        for &j in &items[n + 1..] {
            sim_sum += cosines.get(i, j);
            count += 1;
        }
    }
    sim_sum / count as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_input(id: u64, score: f64, embedding: &[f32]) -> DppInput {
        let emb: Vec<f16> = embedding.iter().map(|&v| f16::from_f32(v)).collect();
        let norm = emb
            .iter()
            .map(|x| {
                let xf = x.to_f32();
                xf * xf
            })
            .sum::<f32>()
            .sqrt() as f64;
        DppInput {
            id,
            score,
            embedding: Arc::new(emb),
            norm,
            embedding_missing: false,
            l1: None,
        }
    }

    fn default_config() -> DppConfig {
        DppConfig {
            top_k: 10,
            theta: 0.5,
            max_selected_rank: 50,
            debug_viewer_id: 0,
            greedy_order: false,
            window: None,
        }
    }

    #[test]
    fn empty_input() {
        let result = rescore(&[], None, &[], &default_config(), 0);
        assert!(result.is_empty());
    }

    #[test]
    fn single_candidate() {
        let inputs = vec![make_input(1, 5.0, &[1.0, 0.0, 0.0])];
        let result = rescore(&inputs, None, &[], &default_config(), 0);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].id, 1);
        assert!((result[0].score - 5.0).abs() < 1e-9);
    }

    #[test]
    fn identical_embeddings_select_top_scorer_only() {
        let emb = vec![1.0, 0.0, 0.0];
        let inputs = vec![
            make_input(1, 10.0, &emb),
            make_input(2, 5.0, &emb),
            make_input(3, 1.0, &emb),
        ];
        let config = DppConfig {
            top_k: 3,
            theta: 0.5,
            max_selected_rank: 10,

            debug_viewer_id: 0,
            greedy_order: false,
            window: None,
        };
        let result = rescore(&inputs, None, &[], &config, 0);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].id, 1);
    }

    #[test]
    fn orthogonal_embeddings_promote_diversity() {
        let inputs = vec![
            make_input(1, 10.0, &[1.0, 0.0]),
            make_input(2, 9.5, &[1.0, 0.0]),
            make_input(3, 5.0, &[0.0, 1.0]),
        ];
        let config = DppConfig {
            top_k: 3,
            theta: 0.5,
            max_selected_rank: 10,

            debug_viewer_id: 0,
            greedy_order: false,
            window: None,
        };
        let result = rescore(&inputs, None, &[], &config, 0);
        let ids: Vec<u64> = result.iter().map(|r| r.id).collect();
        assert!(ids.contains(&3), "orthogonal candidate should be selected");
        assert!(
            !ids.contains(&2),
            "duplicate candidate should not be selected"
        );
    }

    #[test]
    fn filter_only_preserves_original_scores() {
        let inputs: Vec<DppInput> = (0..20)
            .map(|i| {
                let angle = i as f32 * std::f32::consts::PI / 10.0;
                make_input(i as u64, 10.0 - i as f64 * 0.4, &[angle.cos(), angle.sin()])
            })
            .collect();
        let config = DppConfig {
            top_k: 10,
            theta: 0.5,
            max_selected_rank: 20,

            debug_viewer_id: 0,
            greedy_order: false,
            window: None,
        };
        let result = rescore(&inputs, None, &[], &config, 0);
        assert!(result.len() <= 10, "at most top_k items returned");
        assert!(!result.is_empty(), "should select at least one item");
        for w in result.windows(2) {
            assert!(w[0].score >= w[1].score, "descending");
        }
        for r in &result {
            let orig = &inputs[r.id as usize];
            assert!(
                (r.score - orig.score).abs() < 1e-9,
                "id={} score={} should match original={}",
                r.id,
                r.score,
                orig.score
            );
        }
    }

    #[test]
    fn max_selected_rank_limits_pool() {
        let inputs: Vec<DppInput> = (0..100)
            .map(|i| {
                let angle = i as f32 * std::f32::consts::PI / 100.0;
                make_input(i, 100.0 - i as f64, &[angle.cos(), angle.sin()])
            })
            .collect();
        let config = DppConfig {
            top_k: 5,
            theta: 0.5,
            max_selected_rank: 10,

            debug_viewer_id: 0,
            greedy_order: false,
            window: None,
        };
        let result = rescore(&inputs, None, &[], &config, 0);
        assert!(result.len() <= 5, "at most top_k items");
        assert!(!result.is_empty());
        for r in &result {
            assert!(r.id < 10, "from top-10 pool");
        }
    }

    #[test]
    fn seed_suppresses_near_duplicate() {
        let seed = make_input(999, 0.0, &[1.0, 0.0]);
        let inputs = vec![
            make_input(1, 10.0, &[1.0, 0.0]),
            make_input(2, 5.0, &[0.0, 1.0]),
        ];
        let config = DppConfig {
            top_k: 2,
            theta: 0.5,
            max_selected_rank: 10,
            debug_viewer_id: 0,
            greedy_order: false,
            window: None,
        };

        let ids: Vec<u64> = rescore(&inputs, None, &[], &config, 0)
            .iter()
            .map(|r| r.id)
            .collect();
        assert!(ids.contains(&1) && ids.contains(&2));

        let result = rescore(&inputs, Some(&seed), &[], &config, 0);
        let ids: Vec<u64> = result.iter().map(|r| r.id).collect();
        assert!(
            !ids.contains(&1),
            "seed near-duplicate should be suppressed, got {ids:?}"
        );
        assert!(ids.contains(&2), "orthogonal candidate should survive");
        assert!(!ids.contains(&999), "seed itself never returned");
    }

    #[test]
    fn seed_does_not_consume_top_k_budget() {
        let seed = make_input(999, 0.0, &[0.0, 0.0, 1.0]);
        let inputs = vec![
            make_input(1, 10.0, &[1.0, 0.0, 0.0]),
            make_input(2, 5.0, &[0.0, 1.0, 0.0]),
        ];
        let config = DppConfig {
            top_k: 2,
            theta: 0.5,
            max_selected_rank: 10,
            debug_viewer_id: 0,
            greedy_order: false,
            window: None,
        };
        let result = rescore(&inputs, Some(&seed), &[], &config, 0);
        let ids: Vec<u64> = result.iter().map(|r| r.id).collect();
        assert_eq!(ids.len(), 2, "seed must not eat top_k budget, got {ids:?}");
        assert!(ids.contains(&1) && ids.contains(&2));
    }

    #[test]
    fn greedy_order_serves_picks_in_selection_order_with_sorted_scores() {
        let inputs = vec![
            make_input(1, 10.0, &[1.0, 0.0, 0.0]),
            make_input(2, 9.0, &[0.8, 0.0, 0.6]),
            make_input(3, 5.0, &[0.0, 1.0, 0.0]),
        ];
        let mut config = DppConfig {
            top_k: 3,
            ..default_config()
        };
        let served = |config: &DppConfig| -> Vec<(u64, f64)> {
            rescore(&inputs, None, &[], config, 0)
                .iter()
                .map(|r| (r.id, r.score))
                .collect()
        };

        assert_eq!(served(&config), [(1, 10.0), (2, 9.0), (3, 5.0)]);

        config.greedy_order = true;
        assert_eq!(served(&config), [(1, 10.0), (3, 9.0), (2, 5.0)]);
    }

    fn window_picks(
        inputs: &[DppInput],
        history: &[DppInput],
        size: usize,
        half_distance: f64,
    ) -> Vec<u64> {
        let config = DppConfig {
            greedy_order: false,
            window: Some(SlidingWindow {
                size,
                half_distance,
                ..Default::default()
            }),
            ..default_config()
        };
        rescore(inputs, None, history, &config, 0)
            .iter()
            .map(|r| r.id)
            .collect()
    }

    #[test]
    fn window_suppresses_a_duplicate_only_inside_the_window() {
        let inputs = vec![
            make_input(1, 10.0, &[1.0, 0.0, 0.0, 0.0]),
            make_input(2, 9.0, &[1.0, 0.0, 0.0, 0.0]),
            make_input(3, 5.0, &[0.0, 1.0, 0.0, 0.0]),
            make_input(4, 4.0, &[0.0, 0.0, 1.0, 0.0]),
            make_input(5, 3.0, &[0.0, 0.0, 0.0, 1.0]),
        ];
        assert_eq!(window_picks(&inputs, &[], 2, 5.0), [1, 3, 4, 2, 5]);
        assert_eq!(window_picks(&inputs, &[], usize::MAX, 5.0), [1, 3, 4, 5, 2]);
        assert_eq!(window_picks(&inputs, &[], 2, 0.0), [1, 3, 4, 2, 5]);
    }

    #[test]
    fn window_ignores_missing_embeddings() {
        let missing = |mut input: DppInput| {
            input.embedding_missing = true;
            input
        };
        let history = [missing(make_input(9, 0.0, &[1.0, 0.0]))];
        let inputs = vec![
            make_input(1, 10.0, &[1.0, 0.0]),
            missing(make_input(2, 9.0, &[1.0, 0.0])),
            make_input(3, 5.0, &[0.0, 1.0]),
        ];
        assert_eq!(window_picks(&inputs, &history, 1, 5.0), [1, 2, 3]);
    }

    fn f16_vec(vals: &[f32]) -> Vec<f16> {
        vals.iter().map(|&v| f16::from_f32(v)).collect()
    }

    #[test]
    fn dot_product_identical_unit_vectors() {
        let v = f16_vec(&[0.0, 1.0]);
        let d = dot_product(&v, &v);
        assert!((d - 1.0).abs() < 1e-3, "identical unit vectors: dot=1.0");
    }

    #[test]
    fn dot_product_opposite_vectors() {
        let a = f16_vec(&[1.0, 0.0]);
        let b = f16_vec(&[-1.0, 0.0]);
        let d = dot_product(&a, &b);
        assert!((d - (-1.0)).abs() < 1e-3, "opposite vectors: dot=-1.0");
    }

    #[test]
    fn dot_product_orthogonal_vectors() {
        let a = f16_vec(&[1.0, 0.0]);
        let b = f16_vec(&[0.0, 1.0]);
        let d = dot_product(&a, &b);
        assert!(d.abs() < 1e-3, "orthogonal vectors: dot=0.0");
    }

    #[test]
    fn dot_product_zero_vector() {
        let a = f16_vec(&[1.0, 0.0]);
        let b = f16_vec(&[0.0, 0.0]);
        let d = dot_product(&a, &b);
        assert!(d.abs() < 1e-3, "zero vector: dot=0.0");
    }
}
