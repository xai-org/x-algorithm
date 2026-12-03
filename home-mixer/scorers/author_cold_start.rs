use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use crate::params::{
    AuthorIsControl, AuthorIsTreatment, ColdStartBetaAlpha0, ColdStartBetaBeta0,
    ColdStartFollowerCap, ColdStartImpressionScale, ColdStartImpressionThreshold,
    ColdStartMaxPostAgeSecs, ColdStartSlotMax, ColdStartSlotMin, ColdStartTrackedIds,
    ColdStartTsTopK, EnableColdStartThompsonSampling, EnableViewerColdStart,
    LowImpressionsMaxPositionRatio, PhoenixMoeCodivertViewerIsControl,
    PhoenixMoeCodivertViewerIsTreatment,
};
use rand::Rng;
use rand_distr::{Beta, Distribution};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use xai_candidate_pipeline::component_library::utils::duration_since_creation_opt;
use xai_feature_switches::AuthorRulesEvaluator;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewerArm {
    Holdout,
    Control,
    Treatment,
}

impl ViewerArm {
    fn as_str(self) -> &'static str {
        match self {
            Self::Holdout => "holdout",
            Self::Control => "control",
            Self::Treatment => "treatment",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthorCorpus {
    NotBucketed,
    Control,
    Treatment,
}

struct ColdStartParams {
    enabled: bool,
    tracked_ids: String,
    arm: ViewerArm,
    follower_cap: i64,
    impression_threshold: u64,
    max_post_age: Duration,
    max_position_ratio: f64,
    slot_min: usize,
    slot_max: usize,
    use_thompson_sampling: bool,
    beta_alpha0: f64,
    beta_beta0: f64,
    impression_scale: f64,
    ts_top_k: usize,
    viewer_languages: Option<HashSet<String>>,
}

impl ColdStartParams {
    fn read(query: &ScoredPostsQuery) -> Self {
        Self {
            enabled: query.params.get(EnableViewerColdStart),
            tracked_ids: query.params.get(ColdStartTrackedIds),
            arm: viewer_arm(query),
            follower_cap: query.params.get(ColdStartFollowerCap),
            impression_threshold: query.params.get(ColdStartImpressionThreshold) as u64,
            max_post_age: Duration::from_secs(query.params.get(ColdStartMaxPostAgeSecs)),
            max_position_ratio: query.params.get(LowImpressionsMaxPositionRatio),
            slot_min: query.params.get(ColdStartSlotMin) as usize,
            slot_max: query.params.get(ColdStartSlotMax) as usize,
            use_thompson_sampling: query.params.get(EnableColdStartThompsonSampling),
            beta_alpha0: query.params.get(ColdStartBetaAlpha0),
            beta_beta0: query.params.get(ColdStartBetaBeta0),
            impression_scale: query.params.get(ColdStartImpressionScale),
            ts_top_k: query.params.get(ColdStartTsTopK) as usize,
            viewer_languages: viewer_languages(query),
        }
    }
}

const TEXTLESS_LANGUAGES: [&str; 9] = [
    "art",
    "art-x-emoji",
    "qam",
    "qct",
    "qht",
    "qme",
    "qst",
    "und",
    "zxx",
];

fn viewer_languages(query: &ScoredPostsQuery) -> Option<HashSet<String>> {
    let languages = query.understood_languages.as_ref()?;
    languages
        .iter()
        .any(|language| !TEXTLESS_LANGUAGES.contains(&language.as_str()))
        .then(|| languages.iter().cloned().collect())
}

const TWEET_LANGUAGE_ALIASES: [(&str, &str); 16] = [
    ("ar-x-fm", "ar"),
    ("en-gb", "en"),
    ("en-ss", "en"),
    ("en-xx", "en"),
    ("eo", "en"),
    ("fil", "tl"),
    ("ga", "en"),
    ("gl", "sp"),
    ("he", "iw"),
    ("hr", "en"),
    ("id", "in"),
    ("msa", "ms"),
    ("sq", "en"),
    ("xx-lc", "en"),
    ("zh-cn", "zh"),
    ("zh-tw", "zh"),
];

fn readable_by_viewer(viewer_languages: &HashSet<String>, candidate: &PostCandidate) -> bool {
    candidate.language_code.as_ref().is_none_or(|language| {
        let lowercase = language.to_ascii_lowercase();
        let normalized = TWEET_LANGUAGE_ALIASES
            .iter()
            .find(|(alias, _)| *alias == lowercase)
            .map_or(language.as_str(), |(_, tweet_language)| tweet_language);
        viewer_languages.contains(normalized)
    })
}

fn viewer_arm(query: &ScoredPostsQuery) -> ViewerArm {
    let is_treatment = query.params.get(PhoenixMoeCodivertViewerIsTreatment);
    let is_control = query.params.get(PhoenixMoeCodivertViewerIsControl);
    match (is_treatment, is_control) {
        (true, _) => ViewerArm::Treatment,
        (false, true) => ViewerArm::Control,
        (false, false) => ViewerArm::Holdout,
    }
}

fn positions_among_nonzero(scores: &[f64]) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = scores
        .iter()
        .enumerate()
        .filter(|(_, s)| **s != 0.0)
        .map(|(i, _)| i)
        .collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let nonzero = order.len();
    let mut positions = vec![usize::MAX; scores.len()];
    for (position, &i) in order.iter().enumerate() {
        positions[i] = position;
    }
    (positions, nonzero)
}

fn record_cold_started_posts(viewer_arm: &str, count: u64) {
    if count == 0 {
        return;
    }
    if let Some(receiver) = xai_stats_receiver::global_stats_receiver() {
        receiver.incr(
            "home_mixer.cold_started_posts_total",
            &[("viewer_arm", viewer_arm)],
            count,
        );
    }
}

fn slot_labels(query: &ScoredPostsQuery) -> [(&'static str, &'static str); 2] {
    let surface = if query.in_network_only {
        "ranked_following"
    } else {
        "for_you"
    };
    let cache = if query.has_cached_posts {
        "cached"
    } else {
        "non_cached"
    };
    [("surface", surface), ("cache", cache)]
}

fn record_cold_start_slot(query: &ScoredPostsQuery, filled: bool) {
    let Some(receiver) = xai_stats_receiver::global_stats_receiver() else {
        return;
    };
    let labels = slot_labels(query);
    receiver.incr("home_mixer.cold_start_slot_requests_total", &labels, 1);
    if !filled {
        receiver.incr("home_mixer.cold_start_slot_empty_total", &labels, 1);
    }
}

fn parse_tracked_ids(raw: &str) -> HashSet<u64> {
    raw.split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect()
}

fn count_tracked_ids(
    candidates: &[PostCandidate],
    tracked: &HashSet<u64>,
) -> HashMap<(u64, i32), u64> {
    let mut counts = HashMap::new();
    if tracked.is_empty() {
        return counts;
    }
    for c in candidates {
        if !tracked.contains(&c.tweet_id) && !tracked.contains(&c.author_id) {
            continue;
        }
        let source = c.served_type.map(|t| t as i32).unwrap_or(0);
        *counts.entry((c.tweet_id, source)).or_insert(0) += 1;
    }
    counts
}

fn record_tracked_ids(candidates: &[PostCandidate], raw: &str) {
    let tracked = parse_tracked_ids(raw);
    if tracked.is_empty() {
        return;
    }
    let Some(receiver) = xai_stats_receiver::global_stats_receiver() else {
        return;
    };
    for ((id, source), count) in count_tracked_ids(candidates, &tracked) {
        let id_str = id.to_string();
        let source_str = source.to_string();
        receiver.incr(
            "home_mixer.cold_start_tracked_ids_total",
            &[("id", id_str.as_str()), ("source", source_str.as_str())],
            count,
        );
    }
}

fn cold_start_base_eligible(c: &PostCandidate, follower_cap: i64) -> bool {
    c.in_reply_to_tweet_id.is_none()
        && c.retweeted_tweet_id.is_none()
        && c.author_followers_count
            .is_some_and(|followers| (followers as i64) <= follower_cap)
}

fn author_corpus(
    author_rules: &AuthorRulesEvaluator,
    candidates: &[PostCandidate],
) -> Vec<AuthorCorpus> {
    let mut by_author = HashMap::<u64, AuthorCorpus>::new();
    candidates
        .iter()
        .map(|c| {
            *by_author.entry(c.author_id).or_insert_with(|| {
                let is_treatment = author_rules.get(c.author_id, AuthorIsTreatment);
                let is_control = author_rules.get(c.author_id, AuthorIsControl);
                match (is_treatment, is_control) {
                    (true, _) => AuthorCorpus::Treatment,
                    (false, true) => AuthorCorpus::Control,
                    (false, false) => AuthorCorpus::NotBucketed,
                }
            })
        })
        .collect()
}

fn cold_start_target(params: &ColdStartParams, scores: &[f64]) -> Option<(usize, f64)> {
    let mut ranked = scores.to_vec();
    ranked.sort_by(|a, b| b.total_cmp(a));
    let hi = params.slot_max.min(ranked.len());
    let lo = params.slot_min.min(hi);
    if lo >= hi {
        return None;
    }
    let rank = rand::rng().random_range(lo..hi);
    Some((rank, ranked[rank]))
}

fn cold_start_corpus_eligible(arm: ViewerArm, corpus: AuthorCorpus) -> bool {
    match arm {
        ViewerArm::Holdout => true,
        ViewerArm::Control => corpus == AuthorCorpus::Control,
        ViewerArm::Treatment => corpus == AuthorCorpus::Treatment,
    }
}

fn pick_by_score(eligible: &[usize], scores: &[f64]) -> Option<usize> {
    eligible
        .iter()
        .copied()
        .max_by(|&i, &j| scores[i].total_cmp(&scores[j]).then(i.cmp(&j)))
}

fn sample_reward<R: Rng + ?Sized>(
    candidate: &PostCandidate,
    alpha0: f64,
    beta0: f64,
    scale: f64,
    rng: &mut R,
) -> f64 {
    let n = scale * candidate.view_count_on_home.unwrap_or(0) as f64;
    let x = (candidate.fav_count.unwrap_or(0).max(0) as f64).min(n);
    let alpha = alpha0 + x;
    let beta = beta0 + (n - x).max(0.0);
    Beta::new(alpha, beta).map(|d| d.sample(rng)).unwrap_or(0.5)
}

fn pick_thompson<R: Rng + ?Sized>(
    eligible: &[usize],
    candidates: &[PostCandidate],
    scores: &[f64],
    alpha0: f64,
    beta0: f64,
    scale: f64,
    top_k: usize,
    rng: &mut R,
) -> Option<usize> {
    if eligible.is_empty() {
        return None;
    }
    if top_k == 0 || alpha0 <= 0.0 || beta0 <= 0.0 {
        return pick_by_score(eligible, scores);
    }
    let mut sampled: Vec<(usize, f64)> = eligible
        .iter()
        .map(|&i| (i, sample_reward(&candidates[i], alpha0, beta0, scale, rng)))
        .collect();
    sampled.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let k = top_k.min(sampled.len());
    sampled[..k]
        .iter()
        .map(|(i, _)| *i)
        .max_by(|&i, &j| scores[i].total_cmp(&scores[j]).then(i.cmp(&j)))
}

fn apply_cold_start(
    params: &ColdStartParams,
    candidates: &[PostCandidate],
    scores: &[f64],
    corpus: &[AuthorCorpus],
    target: f64,
) -> (Vec<f64>, Option<usize>) {
    let arm = params.arm;
    let (positions, nonzero) = positions_among_nonzero(scores);
    let max_cold_start_slot = (params.max_position_ratio * nonzero as f64) as usize;

    let eligible: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(i, c)| {
            cold_start_base_eligible(c, params.follower_cap)
                && cold_start_corpus_eligible(arm, corpus[*i])
                && duration_since_creation_opt(c.tweet_id)
                    .is_some_and(|age| age <= params.max_post_age)
                && positions[*i] < max_cold_start_slot
                && c.view_count_on_home
                    .is_some_and(|imp| imp < params.impression_threshold)
                && params
                    .viewer_languages
                    .as_ref()
                    .is_none_or(|viewer| readable_by_viewer(viewer, c))
        })
        .map(|(i, _)| i)
        .collect();

    let best_idx = if params.use_thompson_sampling {
        pick_thompson(
            &eligible,
            candidates,
            scores,
            params.beta_alpha0,
            params.beta_beta0,
            params.impression_scale,
            params.ts_top_k,
            &mut rand::rng(),
        )
    } else {
        pick_by_score(&eligible, scores)
    };

    let Some(best_idx) = best_idx else {
        return (scores.to_vec(), None);
    };

    let mut effective = scores.to_vec();
    effective[best_idx] = effective[best_idx].max(target);
    record_cold_started_posts(arm.as_str(), 1);
    (effective, Some(best_idx))
}

pub(crate) struct ColdStartLift {
    pub index: usize,
    pub rank: usize,
}

pub(crate) struct ColdStartOutcome {
    pub scores: Vec<f64>,
    pub lift: Option<ColdStartLift>,
}

impl ColdStartOutcome {
    fn unchanged(scores: &[f64]) -> Self {
        Self {
            scores: scores.to_vec(),
            lift: None,
        }
    }

    pub fn lift_to_rank(&self, index: usize) -> Option<u32> {
        self.lift
            .as_ref()
            .filter(|lift| lift.index == index)
            .map(|lift| lift.rank as u32)
    }
}

#[derive(Clone)]
pub struct AuthorColdStart {
    pub author_rules: Arc<AuthorRulesEvaluator>,
}

impl AuthorColdStart {
    #[cfg(test)]
    fn apply(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        scores: &[f64],
    ) -> Vec<f64> {
        self.apply_with_decisions(query, candidates, scores).scores
    }

    pub(crate) fn apply_with_decisions(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        scores: &[f64],
    ) -> ColdStartOutcome {
        if query.is_topic_request() {
            return ColdStartOutcome::unchanged(scores);
        }
        let outcome = self.decide(query, candidates, scores);
        record_cold_start_slot(query, outcome.lift.is_some());
        outcome
    }

    fn decide(
        &self,
        query: &ScoredPostsQuery,
        candidates: &[PostCandidate],
        scores: &[f64],
    ) -> ColdStartOutcome {
        let params = ColdStartParams::read(query);
        record_tracked_ids(candidates, &params.tracked_ids);
        let corpus = match params.arm {
            ViewerArm::Holdout => vec![AuthorCorpus::NotBucketed; candidates.len()],
            ViewerArm::Control | ViewerArm::Treatment => {
                author_corpus(&self.author_rules, candidates)
            }
        };

        if !params.enabled {
            return ColdStartOutcome::unchanged(scores);
        }

        match cold_start_target(&params, scores) {
            Some((rank, target)) => {
                let (lifted, index) =
                    apply_cold_start(&params, candidates, scores, &corpus, target);
                ColdStartOutcome {
                    scores: lifted,
                    lift: index.map(|index| ColdStartLift { index, rank }),
                }
            }
            None => ColdStartOutcome::unchanged(scores),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use xai_candidate_pipeline::component_library::utils::current_time_to_id;
    use xai_feature_switches::{
        BucketMembership, ExperimentBucket, ExperimentBucketsChooser, FeatureSwitches,
        MockExperimentBucketsChooser, NullBucketImpressor, Recipient, RecipientBuilder,
        SpyingBucketImpressor,
    };
    use xai_home_mixer_proto as pb;

    #[derive(Debug)]
    struct ArmChooser {
        treatment: Vec<u64>,
        control: Vec<u64>,
    }

    impl ExperimentBucketsChooser for ArmChooser {
        fn choose_buckets(&self, _recipient: &dyn Recipient) -> BucketMembership {
            BucketMembership::new()
        }

        fn choose_bucket_without_overrides(
            &self,
            experiment_key: &str,
            recipient: &dyn Recipient,
        ) -> Option<ExperimentBucket> {
            let uid = recipient.user_id()?;
            if experiment_key != "moe_exp" {
                return None;
            }
            let arm = if self.treatment.contains(&uid) {
                "treatment"
            } else if self.control.contains(&uid) {
                "control"
            } else {
                return None;
            };
            Some(ExperimentBucket::new(experiment_key, arm).with_version(1))
        }
    }

    fn cold_start_with_arms(treatment: Vec<u64>, control: Vec<u64>) -> AuthorColdStart {
        cold_start_with_author_impressor(treatment, control, Arc::new(NullBucketImpressor::new()))
    }

    fn cold_start_with_author_impressor(
        treatment: Vec<u64>,
        control: Vec<u64>,
        impressor: Arc<dyn xai_feature_switches::ExperimentBucketImpressor>,
    ) -> AuthorColdStart {
        let yaml = r#"
rust_home_mixer:
  description: "x"
  owner: "t@example.com"
  parameters:
    rust_home_mixer_author_is_control:
      type: boolean
      default: false
    rust_home_mixer_author_is_treatment:
      type: boolean
      default: false
  rules:
    - description: "moe treatment corpus"
      query: >
        [moe_exp author_bucket_membership treatment]
      values:
        rust_home_mixer_author_is_treatment: true
        rust_home_mixer_author_is_control: false
    - description: "moe control corpus"
      query: >
        [moe_exp author_bucket_membership control]
      values:
        rust_home_mixer_author_is_treatment: false
        rust_home_mixer_author_is_control: true
"#;
        let features = xai_feature_switches::load_yaml_string(yaml).unwrap();
        let fs = Arc::new(
            FeatureSwitches::with_options(
                features,
                Arc::new(ArmChooser { treatment, control }),
                impressor,
                None,
                false,
            )
            .unwrap(),
        );
        AuthorColdStart {
            author_rules: Arc::new(AuthorRulesEvaluator::new(fs)),
        }
    }

    fn minutes(n: u64) -> Duration {
        Duration::from_secs(n * 60)
    }

    fn tweet_id_with_age(age: Duration) -> u64 {
        current_time_to_id() as u64 - ((age.as_millis() as u64) << 22)
    }

    fn cold_start_candidate(
        author_id: u64,
        age: Duration,
        view_count_on_home: u64,
    ) -> PostCandidate {
        cold_start_candidate_with_favs(author_id, age, view_count_on_home, 0)
    }

    fn cold_start_candidate_with_favs(
        author_id: u64,
        age: Duration,
        view_count_on_home: u64,
        fav_count: i64,
    ) -> PostCandidate {
        PostCandidate {
            author_id,
            tweet_id: tweet_id_with_age(age),
            author_followers_count: Some(100),
            view_count_on_home: Some(view_count_on_home),
            fav_count: Some(fav_count),
            ..Default::default()
        }
    }

    fn moe_candidate(author_id: u64, age: Duration, view_count_on_home: u64) -> PostCandidate {
        moe_candidate_with_favs(author_id, age, view_count_on_home, 0)
    }

    fn moe_candidate_with_favs(
        author_id: u64,
        age: Duration,
        view_count_on_home: u64,
        fav_count: i64,
    ) -> PostCandidate {
        PostCandidate {
            served_type: Some(pb::ServedType::ForYouPhoenixRetrievalMoe),
            ..cold_start_candidate_with_favs(author_id, age, view_count_on_home, fav_count)
        }
    }

    fn base_query() -> ScoredPostsQuery {
        let mut query = ScoredPostsQuery::default();
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "rust_home_mixer_enable_viewer_cold_start_boost".to_string(),
            "true",
        );
        results.override_fs(
            "rust_home_mixer_low_impressions_max_boost_position_ratio".to_string(),
            "1.0",
        );
        results.override_fs(
            "rust_home_mixer_cold_start_impression_threshold".to_string(),
            "100",
        );
        results.override_fs("rust_home_mixer_cold_start_slot_min".to_string(), "0");
        results.override_fs("rust_home_mixer_cold_start_slot_max".to_string(), "1");
        results.override_fs(
            "rust_home_mixer_cold_start_follower_cap".to_string(),
            "1000",
        );
        results.override_fs(
            "rust_home_mixer_cold_start_max_post_age_secs".to_string(),
            "7200",
        );
        results.override_fs(
            "rust_home_mixer_enable_cold_start_thompson_sampling".to_string(),
            "false",
        );
        results.override_fs("rust_home_mixer_cold_start_beta_alpha0".to_string(), "0.75");
        results.override_fs("rust_home_mixer_cold_start_beta_beta0".to_string(), "49.25");
        results.override_fs("rust_home_mixer_cold_start_ts_top_k".to_string(), "5");
        results.override_fs(
            "rust_home_mixer_cold_start_impression_scale".to_string(),
            "1.0",
        );
        query.params = results.into();
        query
    }

    fn ts_query(viewer_treatment: bool, top_k: u32) -> ScoredPostsQuery {
        let mut query = codivert_query(!viewer_treatment, viewer_treatment);
        let mut results = query.params.0.expect("params set");
        results.override_fs(
            "rust_home_mixer_enable_cold_start_thompson_sampling".to_string(),
            "true",
        );
        results.override_fs(
            "rust_home_mixer_cold_start_ts_top_k".to_string(),
            &top_k.to_string(),
        );
        query.params = results.into();
        query
    }

    fn codivert_query(viewer_control: bool, viewer_treatment: bool) -> ScoredPostsQuery {
        let mut query = base_query();
        let mut results = query.params.0.expect("params set");
        results.override_fs(
            "rust_home_mixer_phoenix_moe_codivert_viewer_is_control".to_string(),
            if viewer_control { "true" } else { "false" },
        );
        results.override_fs(
            "rust_home_mixer_phoenix_moe_codivert_viewer_is_treatment".to_string(),
            if viewer_treatment { "true" } else { "false" },
        );
        query.params = results.into();
        query
    }

    fn query_with_max_post_age(viewer_treatment: bool, max_post_age_secs: u64) -> ScoredPostsQuery {
        let mut query = codivert_query(!viewer_treatment, viewer_treatment);
        let mut results = query.params.0.expect("params set");
        results.override_fs(
            "rust_home_mixer_cold_start_max_post_age_secs".to_string(),
            &max_post_age_secs.to_string(),
        );
        query.params = results.into();
        query
    }

    #[test]
    fn holdout_keeps_and_cold_starts_arm_gated_retrieval() {
        let author_cold_start = cold_start_with_arms(vec![], vec![]);
        let candidates = vec![
            cold_start_candidate(1, minutes(10), 1000),
            moe_candidate(2, minutes(20), 3),
        ];
        let result =
            author_cold_start.apply(&codivert_query(false, false), &candidates, &[40.0, 5.0]);
        assert_eq!(result, vec![40.0, 40.0]);
    }

    fn cold_retrieval_candidate(
        author_id: u64,
        age: Duration,
        view_count_on_home: u64,
    ) -> PostCandidate {
        PostCandidate {
            served_type: Some(pb::ServedType::ForYouPhoenixRetrievalCold),
            ..cold_start_candidate(author_id, age, view_count_on_home)
        }
    }

    #[test]
    fn control_viewer_lifts_cold_retrieval_from_control_corpus() {
        let author_cold_start = cold_start_with_arms(vec![], vec![2]);
        let candidates = vec![
            cold_start_candidate(1, minutes(10), 1000),
            cold_retrieval_candidate(2, minutes(20), 3),
        ];
        let result =
            author_cold_start.apply(&codivert_query(true, false), &candidates, &[40.0, 5.0]);
        assert_eq!(result, vec![40.0, 40.0]);
    }

    #[test]
    fn control_viewer_keeps_moe_and_cold_starts_control_corpus_only() {
        let author_cold_start = cold_start_with_arms(vec![2], vec![1]);
        let candidates = vec![
            cold_start_candidate(1, minutes(10), 3),
            cold_start_candidate(2, minutes(20), 3),
            cold_start_candidate(3, minutes(30), 3),
            moe_candidate(1, minutes(40), 1000),
        ];
        let result = author_cold_start.apply(
            &codivert_query(true, false),
            &candidates,
            &[40.0, 100.0, 90.0, 80.0],
        );
        assert_eq!(result[0], 100.0);
        assert_eq!(result[1], 100.0);
        assert_eq!(result[2], 90.0);
        assert_eq!(result[3], 80.0);
    }

    #[test]
    fn control_viewer_dedups_author_rules_eval_for_duplicate_authors() {
        let author_cold_start = cold_start_with_arms(vec![], vec![1]);
        let candidates = vec![
            cold_start_candidate(1, minutes(10), 3),
            cold_start_candidate(1, minutes(20), 3),
            cold_start_candidate(1, minutes(30), 3),
        ];
        let result = author_cold_start.apply(
            &codivert_query(true, false),
            &candidates,
            &[40.0, 100.0, 90.0],
        );
        assert_eq!(result, vec![40.0, 100.0, 90.0]);
    }

    #[test]
    fn treatment_viewer_cold_starts_treatment_authors_only() {
        let author_cold_start = cold_start_with_arms(vec![1, 2], vec![3]);
        let candidates = vec![
            moe_candidate(1, minutes(10), 3),
            cold_start_candidate(2, minutes(20), 3),
            cold_start_candidate(3, minutes(30), 3),
        ];
        let result = author_cold_start.apply(
            &codivert_query(false, true),
            &candidates,
            &[50.0, 80.0, 90.0],
        );
        assert_eq!(result[0], 50.0);
        assert_eq!(result[1], 90.0);
        assert_eq!(result[2], 90.0);
    }

    #[test]
    fn skips_post_older_than_max_post_age() {
        let author_cold_start = cold_start_with_arms(vec![1, 2], vec![]);
        let candidates = vec![
            moe_candidate(1, minutes(180), 3),
            moe_candidate(2, minutes(30), 1000),
        ];
        let result = author_cold_start.apply(
            &query_with_max_post_age(true, 7200),
            &candidates,
            &[10.0, 90.0],
        );
        assert_eq!(result, vec![10.0, 90.0]);
    }

    #[test]
    fn cold_start_respects_max_position_ratio() {
        let author_cold_start = cold_start_with_arms(vec![], vec![1, 2, 3, 4]);
        let candidates = vec![
            cold_start_candidate(1, minutes(10), 3),
            cold_start_candidate(2, minutes(20), 1000),
            cold_start_candidate(3, minutes(30), 1000),
            cold_start_candidate(4, minutes(40), 1000),
        ];

        let mut query = codivert_query(true, false);
        let mut results = query.params.0.expect("params set");
        results.override_fs(
            "rust_home_mixer_low_impressions_max_boost_position_ratio".to_string(),
            "0.5",
        );
        query.params = results.into();

        let result = author_cold_start.apply(&query, &candidates, &[10.0, 40.0, 30.0, 20.0]);
        assert_eq!(result, vec![10.0, 40.0, 30.0, 20.0]);
    }

    #[test]
    fn ts_top_k_zero_falls_back_to_argmax_score() {
        let author_cold_start = cold_start_with_arms(vec![1, 2], vec![]);
        let candidates = vec![
            moe_candidate_with_favs(1, minutes(10), 0, 0),
            moe_candidate_with_favs(2, minutes(20), 3, 0),
        ];
        let result = author_cold_start.apply(&ts_query(true, 0), &candidates, &[10.0, 90.0]);
        assert_eq!(result, vec![10.0, 90.0]);
    }

    #[test]
    fn topic_request_is_not_cold_started() {
        let author_cold_start = cold_start_with_arms(vec![1, 2], vec![]);
        let candidates = vec![
            moe_candidate(1, minutes(10), 1000),
            moe_candidate(2, minutes(20), 3),
        ];
        let scores = [40.0, 5.0];
        let topic_query = |topic_ids: Vec<i64>| ScoredPostsQuery {
            topic_ids,
            ..codivert_query(false, true)
        };

        assert_eq!(
            author_cold_start.apply(&topic_query(vec![]), &candidates, &scores),
            vec![40.0, 40.0]
        );
        assert_eq!(
            author_cold_start.apply(&topic_query(vec![42]), &candidates, &scores),
            vec![40.0, 5.0]
        );
    }

    const CODIVERT_EXPERIMENT: &str = "moe_codivert_viewer";

    const CODIVERT_YAML: &str = r#"
rust_home_mixer:
  description: "x"
  owner: "t@example.com"
  parameters:
    rust_home_mixer_phoenix_moe_codivert_viewer_is_control:
      type: boolean
      default: false
    rust_home_mixer_phoenix_moe_codivert_viewer_is_treatment:
      type: boolean
      default: false
    rust_home_mixer_enable_viewer_cold_start_boost:
      type: boolean
      default: true
  rules:
    - description: "co-divert viewer treatment"
      query: >
        [moe_codivert_viewer bucket_membership treatment]
      values:
        rust_home_mixer_phoenix_moe_codivert_viewer_is_treatment: true
        rust_home_mixer_phoenix_moe_codivert_viewer_is_control: false
        rust_home_mixer_enable_viewer_cold_start_boost: true
    - description: "co-divert viewer control"
      query: >
        [moe_codivert_viewer bucket_membership control]
      values:
        rust_home_mixer_phoenix_moe_codivert_viewer_is_treatment: false
        rust_home_mixer_phoenix_moe_codivert_viewer_is_control: true
        rust_home_mixer_enable_viewer_cold_start_boost: false
"#;

    fn codivert_viewer(arm: &str) -> (ScoredPostsQuery, Arc<SpyingBucketImpressor>) {
        let mut buckets = BucketMembership::new();
        buckets.add(ExperimentBucket::new(CODIVERT_EXPERIMENT, arm).with_version(1));
        let impressor = Arc::new(SpyingBucketImpressor::new());
        let fs = FeatureSwitches::with_options(
            xai_feature_switches::load_yaml_string(CODIVERT_YAML).unwrap(),
            Arc::new(MockExperimentBucketsChooser::with_buckets(buckets)),
            impressor.clone(),
            None,
            false,
        )
        .unwrap();

        let query = ScoredPostsQuery {
            params: fs
                .match_recipient(&RecipientBuilder::new().user_id(7).build())
                .into(),
            ..Default::default()
        };
        (query, impressor)
    }

    #[test]
    fn both_arms_log_the_same_codivert_impressions() {
        let author_cold_start = cold_start_with_arms(vec![2], vec![1]);
        let candidates = vec![
            cold_start_candidate(1, minutes(10), 3),
            moe_candidate(2, minutes(20), 3),
        ];

        let (control_query, control_impressor) = codivert_viewer("control");
        author_cold_start.apply(&control_query, &candidates, &[5.0, 40.0]);

        let (treatment_query, treatment_impressor) = codivert_viewer("treatment");
        author_cold_start.apply(&treatment_query, &candidates, &[5.0, 40.0]);

        assert_eq!(control_impressor.impression_count(CODIVERT_EXPERIMENT), 3);
        assert_eq!(treatment_impressor.impression_count(CODIVERT_EXPERIMENT), 3);
    }

    fn viewer_query(control: bool, treatment: bool, cold_start: bool) -> ScoredPostsQuery {
        let mut query = codivert_query(control, treatment);
        let mut results = query.params.0.expect("params set");
        results.override_fs(
            "rust_home_mixer_enable_viewer_cold_start_boost".to_string(),
            if cold_start { "true" } else { "false" },
        );
        query.params = results.into();
        query
    }

    #[test]
    fn both_viewer_arms_log_the_same_author_impressions() {
        let candidates = vec![
            cold_start_candidate(1, minutes(10), 3),
            moe_candidate(2, minutes(20), 3),
        ];
        let scores = [5.0, 40.0];

        let cases = [
            viewer_query(true, false, false),
            viewer_query(false, true, true),
        ];
        for query in cases {
            let impressor = Arc::new(SpyingBucketImpressor::new());
            let author_cold_start =
                cold_start_with_author_impressor(vec![2], vec![1], impressor.clone());
            author_cold_start.apply(&query, &candidates, &scores);
            assert_eq!(impressor.impression_count("moe_exp"), 2);
        }
    }

    #[test]
    fn slot_labels_split_by_surface_and_cache() {
        let query = |in_network_only, has_cached_posts| ScoredPostsQuery {
            in_network_only,
            has_cached_posts,
            ..Default::default()
        };
        assert_eq!(
            slot_labels(&query(false, false)),
            [("surface", "for_you"), ("cache", "non_cached")]
        );
        assert_eq!(
            slot_labels(&query(true, true)),
            [("surface", "ranked_following"), ("cache", "cached")]
        );
    }

    #[test]
    fn parse_tracked_ids_splits_and_skips_junk() {
        let ids = parse_tracked_ids("10, 20, x, 10");
        assert_eq!(ids, HashSet::from([10, 20]));
        assert!(parse_tracked_ids("").is_empty());
        assert!(parse_tracked_ids(" , , ").is_empty());
    }

    #[test]
    fn count_tracked_ids_matches_tweet_or_author() {
        let tracked = parse_tracked_ids("10,20");
        let candidates = vec![
            PostCandidate {
                author_id: 10,
                tweet_id: 1,
                served_type: Some(pb::ServedType::ForYouPhoenixRetrieval),
                ..Default::default()
            },
            PostCandidate {
                author_id: 10,
                tweet_id: 2,
                served_type: Some(pb::ServedType::ForYouPhoenixRetrievalMoe),
                ..Default::default()
            },
            PostCandidate {
                author_id: 99,
                tweet_id: 20,
                served_type: Some(pb::ServedType::ForYouInNetwork),
                ..Default::default()
            },
            PostCandidate {
                author_id: 30,
                tweet_id: 3,
                ..Default::default()
            },
        ];
        let counts = count_tracked_ids(&candidates, &tracked);
        assert_eq!(
            counts.get(&(1, pb::ServedType::ForYouPhoenixRetrieval as i32)),
            Some(&1)
        );
        assert_eq!(
            counts.get(&(2, pb::ServedType::ForYouPhoenixRetrievalMoe as i32)),
            Some(&1)
        );
        assert_eq!(
            counts.get(&(20, pb::ServedType::ForYouInNetwork as i32)),
            Some(&1)
        );
        assert_eq!(
            counts.get(&(10, pb::ServedType::ForYouPhoenixRetrieval as i32)),
            None
        );
        assert_eq!(counts.get(&(3, 0)), None);
    }

    #[test]
    fn pick_thompson_top_k_one_prefers_uncertain_over_peaked_zero() {
        let candidates = vec![
            cold_start_candidate_with_favs(1, minutes(10), 10_000, 0),
            cold_start_candidate_with_favs(2, minutes(20), 0, 0),
        ];
        let scores = [100.0, 10.0];
        let eligible = vec![0, 1];
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let picked = pick_thompson(
            &eligible,
            &candidates,
            &scores,
            0.75,
            49.25,
            1.0,
            1,
            &mut rng,
        );
        assert_eq!(picked, Some(1));
    }
}
