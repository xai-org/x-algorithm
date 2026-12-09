use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwapOption;
use governor::{DefaultDirectRateLimiter, Quota, RateLimiter};
use tokio::sync::Semaphore;
use tracing::warn;
use xai_feature_switches::FeatureSwitches;
use xai_visibility_filtering_proto as vf_pb;

use crate::metrics::{CacheTier, MhCheckClass, MhCheckSample};
use crate::remote::LookupResults;
use crate::source::tweet_timestamp_ms;

use super::cache::{DragonflySource, EntryRead, FillJob, FillLabels};
use super::envelope::{Envelope, Fill, ReadContext, labels_equal};

pub(crate) const RAMP_BUCKETS: u64 = 10_000;
const SHADOW_TASKS: usize = 64;
const SHADOW_DEADLINE: Duration = Duration::from_millis(100);
const MISMATCH_LOGS_PER_SEC: u32 = 20;
const MATCH_CHECK_ONE_IN: u64 = 20;
const MATCH_CHECK_SEED: u64 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RampSwitches {
            pub shadow_buckets: u64,
        pub serve_buckets: u64,
            pub replay_bucket: Option<u64>,
        pub shadow_mh_check_keys_per_sec: u32,
        pub shadow_fill_keys_per_sec: u32,
}

impl RampSwitches {
        pub fn from_feature_switches(feature_switches: &FeatureSwitches) -> Self {
        let value = super::read_u64_switches(feature_switches);
        let per_sec = |key, default| {
            value(key).map_or(default, |keys| u32::try_from(keys).unwrap_or(u32::MAX))
        };
        let default = Self::default();
        Self {
            shadow_buckets: value("rust_vf_safety_label_cache_shadow_buckets")
                .unwrap_or(default.shadow_buckets),
            serve_buckets: value("rust_vf_safety_label_cache_serve_buckets")
                .unwrap_or(default.serve_buckets),
            replay_bucket: value("rust_vf_safety_label_cache_replay_bucket"),
            shadow_mh_check_keys_per_sec: per_sec(
                "rust_vf_safety_label_cache_shadow_mh_check_keys_per_sec",
                default.shadow_mh_check_keys_per_sec,
            ),
            shadow_fill_keys_per_sec: per_sec(
                "rust_vf_safety_label_cache_shadow_fill_keys_per_sec",
                default.shadow_fill_keys_per_sec,
            ),
        }
    }

    pub(crate) fn serves(&self, tweet_id: u64) -> bool {
        ramp_bucket(tweet_id) < self.serve_buckets
    }

    fn shadows(&self, tweet_id: u64) -> bool {
        let bucket = ramp_bucket(tweet_id);
        bucket < self.shadow_buckets && bucket >= self.serve_buckets
    }

    fn replays(&self, tweet_id: u64) -> bool {
        self.replay_bucket == Some(ramp_bucket(tweet_id))
    }
}

fn ramp_bucket(tweet_id: u64) -> u64 {
    xxhash_rust::xxh64::xxh64(&tweet_id.to_le_bytes(), 0) % RAMP_BUCKETS
}

struct KeyBudget {
    keys_per_sec: NonZeroU32,
    limiter: DefaultDirectRateLimiter,
}

struct ShadowHit {
    tweet_id: u64,
    sample: MhCheckSample,
    entry: Envelope,
    answer: vf_pb::SafetyLabelMap,
}

pub(crate) struct ShadowComparator {
    mismatch_logs: DefaultDirectRateLimiter,
    mh_check_budget: ArcSwapOption<KeyBudget>,
    shadow_fill_budget: ArcSwapOption<KeyBudget>,
    mh_mismatch_logs: DefaultDirectRateLimiter,
    shadow_tasks: Arc<Semaphore>,
}

impl ShadowComparator {
    pub(crate) fn new() -> Arc<Self> {
        let per_second = |count| {
            RateLimiter::direct(Quota::per_second(
                NonZeroU32::new(count).unwrap_or(NonZeroU32::MIN),
            ))
        };
        Arc::new(Self {
            mismatch_logs: per_second(MISMATCH_LOGS_PER_SEC),
            mh_check_budget: ArcSwapOption::empty(),
            shadow_fill_budget: ArcSwapOption::empty(),
            mh_mismatch_logs: per_second(MISMATCH_LOGS_PER_SEC),
            shadow_tasks: Arc::new(Semaphore::new(SHADOW_TASKS)),
        })
    }

        pub(crate) fn maybe_shadow(
        self: &Arc<Self>,
        dragonfly: &Arc<DragonflySource>,
        unserved: &[u64],
        results: &LookupResults,
        context: ReadContext,
        switches: RampSwitches,
    ) {
        if switches.shadow_buckets <= switches.serve_buckets {
            return;
        }
        let mut shadowed: Vec<(u64, &vf_pb::SafetyLabelMap)> = unserved
            .iter()
            .filter(|&&id| switches.shadows(id))
            .filter_map(|&id| match results.get(&id) {
                Some(Ok(labels)) => Some((id, labels)),
                _ => None,
            })
            .collect();
        shadowed.sort_unstable_by_key(|&(id, _)| id);
        shadowed.dedup_by_key(|&mut (id, _)| id);
        if shadowed.is_empty() {
            return;
        }
        let Ok(permit) = Arc::clone(&self.shadow_tasks).try_acquire_owned() else {
            return dragonfly.metrics().shadow_shed(shadowed.len());
        };
        let answers: Vec<(u64, vf_pb::SafetyLabelMap)> = shadowed
            .into_iter()
            .map(|(id, labels)| (id, labels.clone()))
            .collect();
        let comparator = Arc::clone(self);
        let dragonfly = Arc::clone(dragonfly);
        tokio::spawn(async move {
            let _permit = permit;
            let deadline = tokio::time::Instant::now() + SHADOW_DEADLINE;
            let count = answers.len();
            let compared = comparator.compare(&dragonfly, answers, &context, &switches);
            match tokio::time::timeout_at(deadline, compared).await {
                Ok(hits) => {
                    comparator
                        .check_manhattan(&dragonfly, hits, context.now_ms, deadline)
                        .await;
                }
                Err(_) => dragonfly.metrics().shadow_shed(count),
            }
        });
    }

    async fn compare(
        &self,
        dragonfly: &DragonflySource,
        answers: Vec<(u64, vf_pb::SafetyLabelMap)>,
        context: &ReadContext,
        switches: &RampSwitches,
    ) -> Vec<ShadowHit> {
        let ids: Vec<u64> = answers.iter().map(|(id, _)| *id).collect();
        let reads = dragonfly
            .read(&ids, context, CacheTier::DragonflyShadow)
            .await;
        let budget = key_budget(&self.mh_check_budget, switches.shadow_mh_check_keys_per_sec);
        let fill_budget = key_budget(&self.shadow_fill_budget, switches.shadow_fill_keys_per_sec);
        let (mut matched, mut mismatched, mut failed) = (0, 0, 0);
        let mut would_read = 0;
        let mut fills = Vec::new();
        let mut hits = Vec::new();
        for ((tweet_id, read), (_, answer)) in reads.into_iter().zip(answers) {
            let job = match read {
                EntryRead::Hit { envelope, refresh } => {
                    let sample = if envelope.answers_at(&answer, Some(context.now_ms)) {
                        matched += 1;
                        MhCheckSample::Match
                    } else {
                        mismatched += 1;
                        if self.mismatch_logs.check().is_ok() {
                            log_mismatch(tweet_id, &envelope, &answer, context.now_ms);
                        }
                        MhCheckSample::Mismatch
                    };
                    if refresh.is_some() {
                        would_read += 1;
                    }
                    if budget.is_some() {
                        hits.push(ShadowHit {
                            tweet_id,
                            sample,
                            entry: envelope,
                            answer,
                        });
                    }
                    refresh
                }
                EntryRead::Miss => {
                    would_read += 1;
                    fill_budget
                        .as_ref()
                        .is_some_and(|budget| budget.limiter.check().is_ok())
                        .then(|| FillJob {
                            tweet_id,
                            fill: Fill::new(context.now_ms),
                            labels: FillLabels::Reread,
                        })
                }
                EntryRead::Failed => {
                    failed += 1;
                    None
                }
            };
            fills.extend(job);
        }
        dragonfly
            .metrics()
            .shadow_compared(matched, mismatched, failed, would_read);
        dragonfly.fill(fills);
        match budget {
            Some(budget) => sample_mh_checks(hits, || budget.limiter.check().is_ok()),
            None => Vec::new(),
        }
    }

    async fn check_manhattan(
        &self,
        dragonfly: &DragonflySource,
        hits: Vec<ShadowHit>,
        now_ms: u64,
        deadline: tokio::time::Instant,
    ) {
        if hits.is_empty() {
            return;
        }
        let ids: Vec<u64> = hits.iter().map(|hit| hit.tweet_id).collect();
        let read_at = tokio::time::Instant::now();
        let mut manhattan = if read_at >= deadline {
            Default::default()
        } else {
            tokio::time::timeout_at(deadline, dragonfly.manhattan().scan(&ids))
                .await
                .unwrap_or_default()
        };
        let mut counts: BTreeMap<(MhCheckClass, MhCheckSample, bool), usize> = BTreeMap::new();
        let mut repairs = Vec::new();
        for hit in hits {
            let scan = manhattan.remove(&hit.tweet_id).and_then(Result::ok);
            let labels = scan.as_ref().map(|scan| &scan.labels);
            let raw_class = mh_check_class_at(&hit.entry, &hit.answer, labels, None);
            *counts.entry((raw_class, hit.sample, false)).or_default() += 1;
            let class = mh_check_class_at(&hit.entry, &hit.answer, labels, Some(now_ms));
            *counts.entry((class, hit.sample, true)).or_default() += 1;
            if let Some(scan) = scan
                && matches!(
                    class,
                    MhCheckClass::DragonflyDiffers
                        | MhCheckClass::AllDiffer
                        | MhCheckClass::ManhattanDiffers
                )
            {
                if self.mh_mismatch_logs.check().is_ok() {
                    log_mh_mismatch(&hit, &scan.labels, class, now_ms);
                }
                repairs.push(FillJob {
                    tweet_id: hit.tweet_id,
                    fill: Fill::new(now_ms),
                    labels: FillLabels::Scanned {
                        items: scan.items,
                        read_at,
                    },
                });
            }
        }
        for ((class, sample, filtered), count) in counts {
            dragonfly
                .metrics()
                .shadow_mh_check_keys(class, sample, filtered, count);
        }
        dragonfly.fill(repairs);
    }
}

pub(crate) fn maybe_log_replay(
    ids: &[u64],
    now_ms: u64,
    switches: &RampSwitches,
    results: &LookupResults,
) {
    if switches.replay_bucket.is_none() {
        return;
    }
    let reads: Vec<(u64, &'static str)> = ids
        .iter()
        .filter(|&&id| switches.replays(id))
        .map(|&id| {
            let outcome = match results.get(&id) {
                Some(Ok(labels)) if labels.labels.is_empty() => "not_found",
                Some(Ok(_)) => "found",
                Some(Err(_)) | None => "failed",
            };
            (id, outcome)
        })
        .collect();
    if !reads.is_empty() {
        warn!(time_ms = now_ms, ?reads, "label cache replay reads");
    }
}

fn key_budget(slot: &ArcSwapOption<KeyBudget>, keys_per_sec: u32) -> Option<Arc<KeyBudget>> {
    let keys_per_sec = NonZeroU32::new(keys_per_sec)?;
    let mut current = slot.load_full();
    let mut candidate = None;
    loop {
        if current
            .as_ref()
            .is_some_and(|budget| budget.keys_per_sec == keys_per_sec)
        {
            return current;
        }
        let next = candidate.get_or_insert_with(|| {
            Arc::new(KeyBudget {
                keys_per_sec,
                limiter: RateLimiter::direct(Quota::per_second(keys_per_sec)),
            })
        });
        let prev = slot.compare_and_swap(&current, Some(Arc::clone(next)));
        if prev.as_deref().map(std::ptr::from_ref) == current.as_deref().map(std::ptr::from_ref) {
            return candidate;
        }
        current = prev.as_ref().map(Arc::clone);
    }
}

fn sample_mh_checks(hits: Vec<ShadowHit>, mut admit: impl FnMut() -> bool) -> Vec<ShadowHit> {
    let (mismatches, matches): (Vec<_>, Vec<_>) = hits
        .into_iter()
        .partition(|hit| hit.sample == MhCheckSample::Mismatch);
    mismatches
        .into_iter()
        .chain(
            matches
                .into_iter()
                .filter(|hit| in_match_check_slice(hit.tweet_id)),
        )
        .take_while(|_| admit())
        .collect()
}

fn in_match_check_slice(tweet_id: u64) -> bool {
    xxhash_rust::xxh64::xxh64(&tweet_id.to_le_bytes(), MATCH_CHECK_SEED)
        .is_multiple_of(MATCH_CHECK_ONE_IN)
}

fn mh_check_class_at(
    entry: &Envelope,
    answer: &vf_pb::SafetyLabelMap,
    manhattan: Option<&vf_pb::SafetyLabelMap>,
    live_at_ms: Option<u64>,
) -> MhCheckClass {
    let Some(manhattan) = manhattan else {
        return MhCheckClass::ManhattanFailed;
    };
    match (
        entry.answers_at(answer, live_at_ms),
        entry.answers_at(manhattan, live_at_ms),
        labels_equal(&answer.labels, &manhattan.labels, live_at_ms),
    ) {
        (true, true, _) => MhCheckClass::AllEqual,
        (false, true, _) => MhCheckClass::TwemcacheDiffers,
        (true, false, _) => MhCheckClass::ManhattanDiffers,
        (false, false, true) => MhCheckClass::DragonflyDiffers,
        (false, false, false) => MhCheckClass::AllDiffer,
    }
}

#[cfg(test)]
pub(crate) fn mh_check_class(
    entry: &Envelope,
    answer: &vf_pb::SafetyLabelMap,
    manhattan: Option<&vf_pb::SafetyLabelMap>,
) -> MhCheckClass {
    mh_check_class_at(entry, answer, manhattan, None)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum MismatchClass {
    Stale,
    Other,
}

#[derive(Debug, PartialEq)]
struct DifferingLabel {
    label_type: i32,
    entry_created_at_ms: Option<i64>,
    answer_created_at_ms: Option<i64>,
    entry_expires_at_ms: Option<i64>,
    answer_expires_at_ms: Option<i64>,
    entry_source: Option<String>,
    answer_source: Option<String>,
    fields: Vec<&'static str>,
}

#[derive(Debug, PartialEq)]
struct LabelDiff {
    only_entry: Vec<DifferingLabel>,
    only_answer: Vec<DifferingLabel>,
    changed: Vec<DifferingLabel>,
    class: MismatchClass,
}

impl LabelDiff {
    fn new(entry: &Envelope, answer: &vf_pb::SafetyLabelMap) -> Self {
        let entry_labels = entry.labels();
        let label_types: BTreeSet<i32> = entry_labels
            .keys()
            .chain(answer.labels.keys())
            .copied()
            .collect();
        let filled_at_ms = i64::try_from(entry.fill.filled_at_ms).unwrap_or(i64::MAX);
        let mut diff = Self {
            only_entry: Vec::new(),
            only_answer: Vec::new(),
            changed: Vec::new(),
            class: MismatchClass::Other,
        };
        for label_type in label_types {
            let in_entry = entry_labels.get(&label_type);
            let in_answer = answer.labels.get(&label_type);
            let side = match (in_entry, in_answer) {
                (Some(cached), Some(served)) if cached == served => continue,
                (Some(_), Some(_)) => &mut diff.changed,
                (Some(_), None) => &mut diff.only_entry,
                (None, _) => &mut diff.only_answer,
            };
            let answer_created_at_ms = in_answer.and_then(|label| label.created_at_msec);
            if answer_created_at_ms.is_some_and(|at| at > filled_at_ms) {
                diff.class = MismatchClass::Stale;
            }
            side.push(DifferingLabel {
                label_type,
                entry_created_at_ms: in_entry.and_then(|label| label.created_at_msec),
                answer_created_at_ms,
                entry_expires_at_ms: in_entry.and_then(|label| label.expires_at_msec),
                answer_expires_at_ms: in_answer.and_then(|label| label.expires_at_msec),
                entry_source: in_entry.and_then(source_tag),
                answer_source: in_answer.and_then(source_tag),
                fields: in_entry
                    .zip(in_answer)
                    .map_or_else(Vec::new, |(cached, served)| {
                        differing_fields(cached, served)
                    }),
            });
        }
        diff
    }
}

fn source_tag(label: &vf_pb::SafetyLabel) -> Option<String> {
    use vf_pb::safety_label::SafetyLabelSource;
    label
        .safety_label_source
        .as_ref()
        .map(|source| match source {
            SafetyLabelSource::BotmakerAction(a) => format!("botmaker:{}", a.rule_id),
            SafetyLabelSource::ToolAction(a) => format!("tool:{}", a.agent_tool),
            SafetyLabelSource::GrokAnnotationAction(a) => format!("grok:{}", a.source),
        })
}

fn differing_fields(a: &vf_pb::SafetyLabel, b: &vf_pb::SafetyLabel) -> Vec<&'static str> {
    [
        ("score", a.score != b.score),
        ("applicable_users", a.applicable_users != b.applicable_users),
        (
            "holdback_experiment",
            a.holdback_experiment != b.holdback_experiment,
        ),
        ("source", a.source != b.source),
        ("created_at_msec", a.created_at_msec != b.created_at_msec),
        ("expires_at_msec", a.expires_at_msec != b.expires_at_msec),
        (
            "applicable_countries",
            a.applicable_countries != b.applicable_countries,
        ),
        (
            "safety_label_source",
            a.safety_label_source != b.safety_label_source,
        ),
    ]
    .into_iter()
    .filter_map(|(field, differs)| differs.then_some(field))
    .collect()
}

fn log_mismatch(tweet_id: u64, entry: &Envelope, answer: &vf_pb::SafetyLabelMap, now_ms: u64) {
    let diff = LabelDiff::new(entry, answer);
    warn!(
        tweet_id,
        post_age_ms = now_ms.saturating_sub(tweet_timestamp_ms(tweet_id)),
        entry_age_ms = now_ms.saturating_sub(entry.fill.filled_at_ms),
        entry_step = entry.fill.step,
        entry_status = <&'static str>::from(&entry.status),
        class = <&'static str>::from(diff.class),
        only_entry = ?diff.only_entry,
        only_answer = ?diff.only_answer,
        changed = ?diff.changed,
        "label cache shadow mismatch"
    );
}

fn log_mh_mismatch(
    hit: &ShadowHit,
    manhattan: &vf_pb::SafetyLabelMap,
    mh_class: MhCheckClass,
    now_ms: u64,
) {
    let entry = &hit.entry;
    let diff = LabelDiff::new(entry, &hit.answer);
    let mh_diff = LabelDiff::new(entry, manhattan);
    warn!(
        tweet_id = hit.tweet_id,
        post_age_ms = now_ms.saturating_sub(tweet_timestamp_ms(hit.tweet_id)),
        entry_age_ms = now_ms.saturating_sub(entry.fill.filled_at_ms),
        entry_step = entry.fill.step,
        entry_status = <&'static str>::from(&entry.status),
        class = <&'static str>::from(diff.class),
        only_entry = ?diff.only_entry,
        only_answer = ?diff.only_answer,
        changed = ?diff.changed,
        mh_class = <&'static str>::from(mh_class),
        mh_only_entry = ?mh_diff.only_entry,
        only_manhattan = ?mh_diff.only_answer,
        mh_changed = ?mh_diff.changed,
        "label cache shadow manhattan mismatch"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;
    use xai_x_thrift::tweet_safety_label::SafetyLabelType;

    use crate::dragonfly::ServingMode;
    use crate::dragonfly::envelope::{LabelCachePolicy, Status};
    use crate::dragonfly::test_support::{
        BASE_MS, Built, World, build, empty, fill, found, label_created_at, label_map, labels,
        nsfa, spam, spam_expiring_at,
    };
    use crate::testing::settle;

    fn world_ramp(policy: LabelCachePolicy, ramp: RampSwitches) -> World {
        build(policy, ServingMode::Ramp(ramp), None, None).world
    }

    fn spam_from(source: vf_pb::safety_label::SafetyLabelSource) -> (i32, vf_pb::SafetyLabel) {
        let label = vf_pb::SafetyLabel {
            safety_label_source: Some(source),
            ..vf_pb::SafetyLabel::default()
        };
        (i32::from(SafetyLabelType::SPAM), label)
    }

    fn shadow_hit(tweet_id: u64, sample: MhCheckSample) -> ShadowHit {
        ShadowHit {
            tweet_id,
            sample,
            entry: found([]),
            answer: empty(),
        }
    }

    fn budget(keys: usize) -> impl FnMut() -> bool {
        let mut left = keys;
        move || {
            let admitted = left > 0;
            left = left.saturating_sub(1);
            admitted
        }
    }

    fn checked(hits: Vec<ShadowHit>, keys: usize) -> Vec<(u64, MhCheckSample)> {
        sample_mh_checks(hits, budget(keys))
            .into_iter()
            .map(|hit| (hit.tweet_id, hit.sample))
            .collect()
    }

    fn nsfa_and_spam_expiring_at(expires_at_ms: u64) -> Status {
        let mut labels = nsfa();
        labels.labels.extend([spam_expiring_at(0.5, expires_at_ms)]);
        Status::Found(labels)
    }

    fn with_decoder_gaps(mut labels: vf_pb::SafetyLabelMap) -> vf_pb::SafetyLabelMap {
        labels.labels.insert(
            i32::from(SafetyLabelType::DEPRECATED_LABEL_144),
            vf_pb::SafetyLabel::default(),
        );
        labels
    }

    #[test]
    fn a_label_the_answer_added_after_the_fill_is_stale() {
        let entry = found([label_created_at(
            SafetyLabelType::SPAM,
            0.5,
            Some(BASE_MS - 10),
        )]);
        let answer = label_map([
            label_created_at(SafetyLabelType::SPAM, 0.5, Some(BASE_MS - 10)),
            label_created_at(SafetyLabelType::ABUSIVE, 1.0, Some(BASE_MS + 5_000)),
        ]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(
            diff,
            LabelDiff {
                only_entry: vec![],
                only_answer: vec![DifferingLabel {
                    label_type: i32::from(SafetyLabelType::ABUSIVE),
                    entry_created_at_ms: None,
                    answer_created_at_ms: Some((BASE_MS + 5_000).cast_signed()),
                    entry_expires_at_ms: None,
                    answer_expires_at_ms: None,
                    entry_source: None,
                    answer_source: None,
                    fields: vec![],
                }],
                changed: vec![],
                class: MismatchClass::Stale,
            }
        );
    }

    #[test]
    fn a_label_the_answer_removed_is_other_even_when_the_entry_label_postdates_the_fill() {
        let entry = found([
            label_created_at(SafetyLabelType::SPAM, 0.5, Some(BASE_MS - 10)),
            label_created_at(SafetyLabelType::ABUSIVE, 1.0, Some(BASE_MS + 30_000)),
        ]);
        let answer = label_map([label_created_at(
            SafetyLabelType::SPAM,
            0.5,
            Some(BASE_MS - 10),
        )]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(
            diff,
            LabelDiff {
                only_entry: vec![DifferingLabel {
                    label_type: i32::from(SafetyLabelType::ABUSIVE),
                    entry_created_at_ms: Some((BASE_MS + 30_000).cast_signed()),
                    answer_created_at_ms: None,
                    entry_expires_at_ms: None,
                    answer_expires_at_ms: None,
                    entry_source: None,
                    answer_source: None,
                    fields: vec![],
                }],
                only_answer: vec![],
                changed: vec![],
                class: MismatchClass::Other,
            }
        );
    }

    #[test]
    fn a_label_on_both_sides_with_different_values_is_changed_with_both_timestamps_and_fields() {
        let entry = found([label_created_at(
            SafetyLabelType::SPAM,
            0.5,
            Some(BASE_MS - 10),
        )]);
        let answer = label_map([label_created_at(
            SafetyLabelType::SPAM,
            0.9,
            Some(BASE_MS + 20_000),
        )]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(
            diff,
            LabelDiff {
                only_entry: vec![],
                only_answer: vec![],
                changed: vec![DifferingLabel {
                    label_type: i32::from(SafetyLabelType::SPAM),
                    entry_created_at_ms: Some((BASE_MS - 10).cast_signed()),
                    answer_created_at_ms: Some((BASE_MS + 20_000).cast_signed()),
                    entry_expires_at_ms: None,
                    answer_expires_at_ms: None,
                    entry_source: None,
                    answer_source: None,
                    fields: vec!["score", "created_at_msec"],
                }],
                class: MismatchClass::Stale,
            }
        );
    }

    #[test]
    fn a_differing_label_carries_each_sides_expiry() {
        let entry = found([spam_expiring_at(0.5, BASE_MS + 1_000)]);
        let answer = label_map([spam_expiring_at(0.5, BASE_MS + 2_000)]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(
            diff.changed,
            vec![DifferingLabel {
                label_type: i32::from(SafetyLabelType::SPAM),
                entry_created_at_ms: None,
                answer_created_at_ms: None,
                entry_expires_at_ms: Some((BASE_MS + 1_000).cast_signed()),
                answer_expires_at_ms: Some((BASE_MS + 2_000).cast_signed()),
                entry_source: None,
                answer_source: None,
                fields: vec!["expires_at_msec"],
            }]
        );
    }

    #[test]
    fn a_changed_label_whose_source_arm_differs_shows_each_sides_source() {
        use vf_pb::safety_label::SafetyLabelSource;
        let entry = found([spam_from(SafetyLabelSource::BotmakerAction(
            vf_pb::BotmakerAction { rule_id: 7 },
        ))]);
        let answer = label_map([spam_from(SafetyLabelSource::GrokAnnotationAction(
            vf_pb::GrokAnnotationAction { source: 3 },
        ))]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(
            diff.changed,
            vec![DifferingLabel {
                label_type: i32::from(SafetyLabelType::SPAM),
                entry_created_at_ms: None,
                answer_created_at_ms: None,
                entry_expires_at_ms: None,
                answer_expires_at_ms: None,
                entry_source: Some("botmaker:7".to_owned()),
                answer_source: Some("grok:3".to_owned()),
                fields: vec!["safety_label_source"],
            }]
        );
    }

    #[test]
    fn a_tool_source_renders_without_its_actor_ldap() {
        let entry = found([spam_from(
            vf_pb::safety_label::SafetyLabelSource::ToolAction(vf_pb::ToolAction {
                agent_tool: 2,
                actor_ldap: "synthetic_actor".to_owned(),
            }),
        )]);

        let diff = LabelDiff::new(&entry, &label_map([]));

        assert_eq!(diff.only_entry[0].entry_source.as_deref(), Some("tool:2"));
        assert_eq!(diff.only_entry[0].answer_source, None);
        assert!(!format!("{diff:?}").contains("synthetic_actor"));
    }

    #[test]
    fn a_label_rewritten_with_its_created_at_kept_is_other_and_names_the_field() {
        let created = Some(BASE_MS - 10);
        let entry = found([label_created_at(SafetyLabelType::SPAM, 0.5, created)]);
        let answer = label_map([label_created_at(SafetyLabelType::SPAM, 0.9, created)]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(diff.class, MismatchClass::Other);
        assert_eq!(diff.changed[0].fields, vec!["score"]);
    }

    #[test]
    fn a_not_found_entry_lists_every_answer_label_and_one_without_a_timestamp_is_not_stale() {
        let entry = Envelope {
            fill: fill(BASE_MS, 0),
            status: Status::NotFound,
        };
        let answer = label_map([
            label_created_at(SafetyLabelType::SPAM, 0.5, None),
            label_created_at(SafetyLabelType::ABUSIVE, 1.0, Some(BASE_MS - 10)),
        ]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(
            diff,
            LabelDiff {
                only_entry: vec![],
                only_answer: vec![
                    DifferingLabel {
                        label_type: i32::from(SafetyLabelType::SPAM),
                        entry_created_at_ms: None,
                        answer_created_at_ms: None,
                        entry_expires_at_ms: None,
                        answer_expires_at_ms: None,
                        entry_source: None,
                        answer_source: None,
                        fields: vec![],
                    },
                    DifferingLabel {
                        label_type: i32::from(SafetyLabelType::ABUSIVE),
                        entry_created_at_ms: None,
                        answer_created_at_ms: Some((BASE_MS - 10).cast_signed()),
                        entry_expires_at_ms: None,
                        answer_expires_at_ms: None,
                        entry_source: None,
                        answer_source: None,
                        fields: vec![],
                    },
                ],
                changed: vec![],
                class: MismatchClass::Other,
            }
        );
    }

    #[test]
    fn labels_older_than_the_fill_on_the_answer_side_are_other() {
        let entry = found([label_created_at(
            SafetyLabelType::SPAM,
            0.5,
            Some(BASE_MS - 20),
        )]);
        let answer = label_map([
            label_created_at(SafetyLabelType::SPAM, 0.9, Some(BASE_MS - 10)),
            label_created_at(SafetyLabelType::ABUSIVE, 1.0, Some(BASE_MS)),
        ]);

        let diff = LabelDiff::new(&entry, &answer);

        assert_eq!(diff.class, MismatchClass::Other);
        assert_eq!(diff.changed.len(), 1);
        assert_eq!(diff.only_answer.len(), 1);
    }

    #[test]
    fn manhattan_classes_each_three_way_comparison_and_a_failed_read() {
        let entry = found([label_created_at(SafetyLabelType::SPAM, 0.5, None)]);
        let same = label_map([label_created_at(SafetyLabelType::SPAM, 0.5, None)]);
        let other = label_map([label_created_at(SafetyLabelType::SPAM, 0.9, None)]);
        let third = label_map([label_created_at(SafetyLabelType::ABUSIVE, 1.0, None)]);
        let class = |answer, manhattan| mh_check_class(&entry, answer, manhattan);

        assert_eq!(class(&same, Some(&same)), MhCheckClass::AllEqual);
        assert_eq!(class(&other, Some(&same)), MhCheckClass::TwemcacheDiffers);
        assert_eq!(class(&other, Some(&other)), MhCheckClass::DragonflyDiffers);
        assert_eq!(class(&other, Some(&third)), MhCheckClass::AllDiffer);
        assert_eq!(class(&same, Some(&other)), MhCheckClass::ManhattanDiffers);
        assert_eq!(class(&same, None), MhCheckClass::ManhattanFailed);

        let not_found = Envelope {
            fill: fill(BASE_MS, 0),
            status: Status::NotFound,
        };
        assert_eq!(
            mh_check_class(&not_found, &empty(), Some(&empty())),
            MhCheckClass::AllEqual
        );
    }

    #[test]
    fn a_match_check_slice_is_xxhash64_seed_1_of_the_ids_little_endian_bytes_mod_20() {
        let in_slice: Vec<u64> = (0..100).filter(|&id| in_match_check_slice(id)).collect();
        assert_eq!(in_slice, [30, 45, 98]);
    }

    #[test]
    fn manhattan_checks_spend_the_budget_on_mismatches_then_on_matches_in_the_slice() {
        use MhCheckSample::{Match, Mismatch};
        let hits = || {
            vec![
                shadow_hit(30, Match),
                shadow_hit(10, Match),
                shadow_hit(1, Mismatch),
                shadow_hit(45, Match),
                shadow_hit(2, Mismatch),
            ]
        };

        assert_eq!(checked(hits(), 0), []);
        assert_eq!(checked(hits(), 2), [(1, Mismatch), (2, Mismatch)]);
        assert_eq!(
            checked(hits(), 3),
            [(1, Mismatch), (2, Mismatch), (30, Match)]
        );
        assert_eq!(
            checked(hits(), 10),
            [(1, Mismatch), (2, Mismatch), (30, Match), (45, Match)]
        );
    }

    #[test]
    fn switches_read_rust_vf_and_keep_defaults_for_missing_or_negative_values() {
        let read = |yaml| {
            RampSwitches::from_feature_switches(&FeatureSwitches::load_string(yaml).unwrap())
        };
        assert_eq!(
            read("rust_vf:\n  parameters: {}\n"),
            RampSwitches::default()
        );
        assert_eq!(
            read(
                r#"
rust_vf:
  parameters:
    rust_vf_safety_label_cache_shadow_buckets: {type: integer, default: -1}
    rust_vf_safety_label_cache_serve_buckets: {type: integer, default: -1}
    rust_vf_safety_label_cache_replay_bucket: {type: integer, default: -1}
    rust_vf_safety_label_cache_shadow_mh_check_keys_per_sec: {type: integer, default: -1}
    rust_vf_safety_label_cache_shadow_fill_keys_per_sec: {type: integer, default: -1}
"#
            ),
            RampSwitches::default()
        );
        assert_eq!(
            read(
                r#"
rust_vf:
  parameters:
    rust_vf_safety_label_cache_shadow_buckets: {type: integer, default: 100}
    rust_vf_safety_label_cache_serve_buckets: {type: integer, default: 10}
    rust_vf_safety_label_cache_replay_bucket: {type: integer, default: 7}
    rust_vf_safety_label_cache_shadow_mh_check_keys_per_sec: {type: integer, default: 50}
    rust_vf_safety_label_cache_shadow_fill_keys_per_sec: {type: integer, default: 200}
"#
            ),
            RampSwitches {
                shadow_buckets: 100,
                serve_buckets: 10,
                replay_bucket: Some(7),
                shadow_mh_check_keys_per_sec: 50,
                shadow_fill_keys_per_sec: 200,
            }
        );
    }

    #[test]
    fn a_ramp_bucket_is_xxhash64_of_the_ids_little_endian_bytes_mod_10000() {
        assert_eq!(
            [0, 1, 42, 99_999_999_999_999].map(ramp_bucket),
            [1579, 1269, 5587, 9345]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn with_both_switches_at_zero_the_label_cache_is_neither_read_nor_written() {
        let w = build(
            LabelCachePolicy::default(),
            ServingMode::default(),
            None,
            None,
        )
        .world;
        w.twemcache.found.lock().unwrap().insert(1);
        w.manhattan.set_spam(2, 0.5);

        let answers = w.source.get(&[1, 2, 3], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), nsfa());
        assert_eq!(labels(&answers, 2), spam(0.5));
        assert_eq!(labels(&answers, 3), empty());
        assert_eq!(w.manhattan.calls().concat().len(), 2);
        assert_eq!(w.dragonfly.keys_read.load(Ordering::SeqCst), 0);
        assert!(w.dragonfly.entries.lock().unwrap().is_empty());

        w.source.set_label_cache_ramp(RampSwitches {
            serve_buckets: RAMP_BUCKETS,
            ..RampSwitches::default()
        });
        let served = w.source.get(&[2], None).await;
        settle().await;
        assert_eq!(labels(&served, 2), spam(0.5));
        assert_eq!(w.dragonfly.keys_read.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn every_post_mode_ignores_ramp_updates_and_never_creates_a_shadow_comparator() {
        let Built {
            world: w, shadow, ..
        } = build(
            LabelCachePolicy::default(),
            ServingMode::EveryPost,
            None,
            None,
        );
        assert!(shadow.is_none());
        w.source.set_label_cache_ramp(RampSwitches::default());
        w.manhattan.set_spam(1, 0.5);

        let answers = w.source.get(&[1], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), spam(0.5));
        assert_eq!(w.dragonfly.keys_read.load(Ordering::SeqCst), 1);
        assert_eq!(w.twemcache.keys_read.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn shadow_answers_as_before_and_fills_no_miss_without_a_fill_budget() {
        let w = world_ramp(
            LabelCachePolicy::default(),
            RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                ..RampSwitches::default()
            },
        );
        w.twemcache.found.lock().unwrap().insert(1);
        w.manhattan.set_spam(2, 0.5);

        let answers = w.source.get(&[1, 2], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), nsfa());
        assert_eq!(labels(&answers, 2), spam(0.5));
        assert_eq!(w.manhattan.calls(), vec![vec![2]]);
        assert!(w.dragonfly.entry(1).is_none());
        assert!(w.dragonfly.entry(2).is_none());
        assert_eq!(
            w.stats.count("vf_label_source_shadow_manhattan_keys", &[]),
            2
        );
    }

    #[tokio::test(start_paused = true)]
    async fn shadow_fills_misses_from_manhattan_within_its_budget_and_counts_mismatches() {
        let w = world_ramp(
            LabelCachePolicy::default(),
            RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                shadow_fill_keys_per_sec: 1,
                ..RampSwitches::default()
            },
        );
        w.twemcache.found.lock().unwrap().insert(1);
        w.manhattan.set_spam(1, 0.9);
        w.manhattan.set_spam(2, 0.5);
        let shadow = |result| {
            w.stats
                .count("vf_label_source_shadow_keys", &[("result", result)])
        };

        let answers = w.source.get(&[1, 2], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), nsfa());
        assert_eq!(labels(&answers, 2), spam(0.5));
        assert_eq!(w.manhattan.calls(), vec![vec![2], vec![1]]);
        assert_eq!(
            w.dragonfly.entry(1).unwrap().0,
            Envelope {
                fill: fill(BASE_MS, 0),
                status: Status::Found(spam(0.9)),
            }
        );
        assert!(w.dragonfly.entry(2).is_none(), "past the budget");
        assert_eq!(
            w.stats.count("vf_label_source_shadow_manhattan_keys", &[]),
            2
        );

        w.dragonfly
            .put(2, Status::Found(spam(0.5)), fill(BASE_MS, 2));
        w.source.get(&[1, 2], None).await;
        settle().await;
        assert_eq!(shadow("mismatch"), 1);
        assert_eq!(shadow("match"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn shadow_refreshes_and_refresh_cutoff_refills_reread_manhattan() {
        let w = world_ramp(
            LabelCachePolicy {
                refresh_cutoff_ms: BASE_MS - 70_000,
                ..LabelCachePolicy::default()
            },
            RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                ..RampSwitches::default()
            },
        );
        w.twemcache.found.lock().unwrap().extend([1, 2]);
        w.dragonfly
            .put(1, Status::Found(nsfa()), fill(BASE_MS - 60_000, 0));
        w.dragonfly
            .put(2, Status::Found(nsfa()), fill(BASE_MS - 70_001, 2));
        w.manhattan.set_spam(1, 0.9);
        w.manhattan.set_spam(2, 0.8);

        let answers = w.source.get(&[1, 2], None).await;
        settle().await;

        assert_eq!(labels(&answers, 1), nsfa());
        assert_eq!(w.manhattan.calls(), vec![vec![1, 2]]);
        assert_eq!(
            w.dragonfly.entry(1).unwrap().0,
            Envelope {
                fill: fill(BASE_MS - 60_000, 1),
                status: Status::Found(spam(0.9)),
            }
        );
        assert_eq!(
            w.dragonfly.entry(2).unwrap().0,
            Envelope {
                fill: fill(BASE_MS, 0),
                status: Status::Found(spam(0.8)),
            }
        );
        assert_eq!(
            w.stats.count("vf_label_source_shadow_manhattan_keys", &[]),
            2
        );
        for step in ["0", "2_plus"] {
            assert_eq!(
                w.stats.count(
                    "vf_label_source_cache_refresh_keys",
                    &[("step", step), ("status", "found"), ("result", "added")],
                ),
                1,
                "step {step}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_mismatch_the_manhattan_check_confirms_is_overwritten_with_manhattans_answer() {
        for (mh_check_keys_per_sec, repaired) in [(0, false), (10, true)] {
            let w = world_ramp(
                LabelCachePolicy::default(),
                RampSwitches {
                    shadow_buckets: RAMP_BUCKETS,
                    shadow_mh_check_keys_per_sec: mh_check_keys_per_sec,
                    ..RampSwitches::default()
                },
            );
            w.twemcache.found.lock().unwrap().insert(1);
            let stale = Envelope {
                fill: fill(BASE_MS - 5_000, 2),
                status: Status::NotFound,
            };
            w.dragonfly.put(1, stale.status.clone(), stale.fill);
            w.manhattan.set_spam(1, 0.9);

            w.source.get(&[1], None).await;
            settle().await;

            let repair = Envelope {
                fill: fill(BASE_MS, 0),
                status: Status::Found(spam(0.9)),
            };
            let expected = if repaired { repair } else { stale };
            assert_eq!(w.dragonfly.entry(1).unwrap().0, expected);
            assert_eq!(
                w.manhattan.calls().len(),
                usize::from(repaired),
                "only the check reads Manhattan"
            );
            assert_eq!(
                w.stats.count("vf_label_source_shadow_manhattan_keys", &[]),
                0,
                "serving would not have read Manhattan for it"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn with_a_manhattan_check_budget_shadow_rereads_a_mismatch_from_manhattan_and_classes_it()
    {
        let w = world_ramp(
            LabelCachePolicy::default(),
            RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                shadow_mh_check_keys_per_sec: 10,
                ..RampSwitches::default()
            },
        );
        w.manhattan.set_spam(2, 0.5);
        w.dragonfly.put(2, Status::NotFound, fill(BASE_MS, 2));

        let answers = w.source.get(&[2], None).await;
        settle().await;

        assert_eq!(labels(&answers, 2), spam(0.5));
        assert_eq!(
            w.manhattan.calls(),
            vec![vec![2]; 2],
            "the answer and the check"
        );
        for view in ["filtered", "raw"] {
            assert_eq!(
                w.stats.count(
                    "vf_label_source_shadow_manhattan_check_keys",
                    &[
                        ("class", "dragonfly_differs"),
                        ("sample", "mismatch"),
                        ("view", view)
                    ]
                ),
                1
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn shadow_drops_labels_expired_at_compare_time_so_only_a_live_difference_mismatches() {
        let w = world_ramp(
            LabelCachePolicy::default(),
            RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                ..RampSwitches::default()
            },
        );
        w.twemcache.found.lock().unwrap().extend([1, 2]);
        w.dragonfly
            .put(1, nsfa_and_spam_expiring_at(BASE_MS - 1), fill(BASE_MS, 2));
        w.dragonfly.put(
            2,
            nsfa_and_spam_expiring_at(BASE_MS + 60_000),
            fill(BASE_MS, 2),
        );
        let shadow = |result| {
            w.stats
                .count("vf_label_source_shadow_keys", &[("result", result)])
        };

        w.source.get(&[1, 2], None).await;
        settle().await;

        assert_eq!(shadow("match"), 1);
        assert_eq!(shadow("mismatch"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn shadow_compares_without_twemcaches_missing_types_but_with_every_field() {
        let (in_match_slice, differs, source_differs): (u64, u64, u64) = (30, 2, 3);
        let w = world_ramp(
            LabelCachePolicy::default(),
            RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                shadow_mh_check_keys_per_sec: 10,
                ..RampSwitches::default()
            },
        );
        for id in [in_match_slice, differs, source_differs] {
            w.manhattan.set_spam(id, 0.5);
        }
        let mut with_source = spam(0.5);
        for label in with_source.labels.values_mut() {
            label.safety_label_source =
                Some(vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                    vf_pb::BotmakerAction { rule_id: 7 },
                ));
        }
        w.dragonfly
            .put(source_differs, Status::Found(with_source), fill(BASE_MS, 2));
        w.dragonfly.put(
            in_match_slice,
            Status::Found(with_decoder_gaps(spam(0.5))),
            fill(BASE_MS, 2),
        );
        w.dragonfly.put(
            differs,
            Status::Found(with_decoder_gaps(spam(0.9))),
            fill(BASE_MS, 2),
        );
        let shadow = |result| {
            w.stats
                .count("vf_label_source_shadow_keys", &[("result", result)])
        };
        let mh_check = |class, sample, view| {
            w.stats.count(
                "vf_label_source_shadow_manhattan_check_keys",
                &[("class", class), ("sample", sample), ("view", view)],
            )
        };

        w.source
            .get(&[in_match_slice, differs, source_differs], None)
            .await;
        settle().await;

        assert_eq!(shadow("match"), 1);
        assert_eq!(shadow("mismatch"), 2, "a differing label source mismatches");
        for view in ["filtered", "raw"] {
            assert_eq!(
                mh_check("all_equal", "match", view),
                1,
                "a read drops the types twemcache skips"
            );
        }
        assert_eq!(mh_check("dragonfly_differs", "mismatch", "filtered"), 2);
        assert_eq!(mh_check("dragonfly_differs", "mismatch", "raw"), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_manhattan_check_classes_each_hit_with_expired_labels_dropped_and_raw() {
        let in_match_slice: u64 = 30;
        let w = world_ramp(
            LabelCachePolicy::default(),
            RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                shadow_mh_check_keys_per_sec: 10,
                ..RampSwitches::default()
            },
        );
        let mut entry = spam(0.5);
        entry.labels.insert(
            i32::from(SafetyLabelType::NSFA_HIGH_PRECISION),
            vf_pb::SafetyLabel {
                expires_at_msec: Some((BASE_MS - 1).cast_signed()),
                ..vf_pb::SafetyLabel::default()
            },
        );
        w.dragonfly
            .put(in_match_slice, Status::Found(entry), fill(BASE_MS, 2));
        w.manhattan.set_spam(in_match_slice, 0.5);
        let mh_check = |class, view| {
            w.stats.count(
                "vf_label_source_shadow_manhattan_check_keys",
                &[("class", class), ("sample", "match"), ("view", view)],
            )
        };

        w.source.get(&[in_match_slice], None).await;
        settle().await;

        assert_eq!(mh_check("all_equal", "filtered"), 1);
        assert_eq!(mh_check("dragonfly_differs", "raw"), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn shadow_counts_the_keys_it_could_not_read_as_would_be_manhattan_reads() {
        let Built {
            world: w, shadow, ..
        } = build(
            LabelCachePolicy::default(),
            ServingMode::Ramp(RampSwitches {
                shadow_buckets: RAMP_BUCKETS,
                ..RampSwitches::default()
            }),
            None,
            None,
        );
        let shadow = shadow.unwrap();
        let projected = || w.stats.count("vf_label_source_shadow_manhattan_keys", &[]);
        w.dragonfly.failing.store(true, Ordering::SeqCst);

        w.source.get(&[1, 2], None).await;
        settle().await;
        assert_eq!(projected(), 2, "failed reads");

        let _permits = Arc::clone(&shadow.shadow_tasks)
            .try_acquire_many_owned(SHADOW_TASKS as u32)
            .unwrap();
        w.source.get(&[3], None).await;
        assert_eq!(
            w.stats
                .count("vf_label_source_shadow_keys", &[("result", "shed")]),
            1
        );
        assert_eq!(projected(), 3, "shed reads");
    }

    #[test]
    fn serves_and_shadows_are_disjoint_for_every_ramp_configuration() {
        let edges = [0, 1, 500, 5_000, RAMP_BUCKETS - 1, RAMP_BUCKETS, u64::MAX];
        for serve_buckets in edges {
            for shadow_buckets in edges {
                let switches = RampSwitches {
                    serve_buckets,
                    shadow_buckets,
                    ..RampSwitches::default()
                };
                for id in 0..2_000u64 {
                    assert!(
                        !(switches.serves(id) && switches.shadows(id)),
                        "post {id} both served and shadowed for serve={serve_buckets} shadow={shadow_buckets}"
                    );
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn check_manhattan_skips_manhattan_when_deadline_has_already_passed() {
        let Built {
            world: w,
            label_cache,
            shadow,
            ..
        } = build(
            LabelCachePolicy::default(),
            ServingMode::Ramp(RampSwitches::default()),
            None,
            None,
        );
        let shadow = shadow.unwrap();
        let hits = vec![shadow_hit(1, MhCheckSample::Mismatch)];

        shadow
            .check_manhattan(&label_cache, hits, BASE_MS, tokio::time::Instant::now())
            .await;

        assert!(
            w.manhattan.calls().is_empty(),
            "expired shadow deadline must not send a Manhattan scan"
        );
        assert_eq!(
            w.stats.count(
                "vf_label_source_shadow_manhattan_check_keys",
                &[
                    ("class", "manhattan_failed"),
                    ("sample", "mismatch"),
                    ("view", "filtered"),
                ],
            ),
            1
        );
    }

    #[test]
    fn key_budget_shares_one_limiter_across_concurrent_initializations() {
        let threads = 16;
        let limit = 5u32;
        let slot = Arc::new(ArcSwapOption::<KeyBudget>::empty());
        let barrier = Arc::new(std::sync::Barrier::new(threads));

        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let slot = Arc::clone(&slot);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let budget = key_budget(&slot, limit).unwrap();
                    let ptr = Arc::as_ptr(&budget) as usize;
                    let mut admitted = 0usize;
                    while budget.limiter.check().is_ok() {
                        admitted += 1;
                    }
                    (ptr, admitted)
                })
            })
            .collect();

        let results: Vec<(usize, usize)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let distinct_ptrs: BTreeSet<usize> = results.iter().map(|&(ptr, _)| ptr).collect();
        let total_admitted: usize = results.iter().map(|&(_, n)| n).sum();

        assert_eq!(
            distinct_ptrs.len(),
            1,
            "concurrent callers created {} distinct rate limiters",
            distinct_ptrs.len()
        );
        assert_eq!(
            total_admitted, limit as usize,
            "concurrent burst admitted {total_admitted} keys for a {limit} keys/s budget"
        );
    }
}
