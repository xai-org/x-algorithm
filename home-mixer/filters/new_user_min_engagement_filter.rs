use crate::models::candidate::PostCandidate;
use crate::models::query::ScoredPostsQuery;
use crate::params::{
    EnableNewUserMinEngagementFilter, NewUserMinEngagementFilterConditions,
    NewUserMinEngagementFilterMaxAccountAgeSecs, NewUserMinEngagementFilterMaxScoringSeqLength,
    NewUserMinEngagementFilterMetric, NewUserMinEngagementFilterUseRatio,
    NewUserMinEngagementThreshold,
};
use std::time::Duration;
use xai_candidate_pipeline::component_library::utils::duration_since_creation_opt;
use xai_candidate_pipeline::filter::{Filter, FilterResult};
use xai_stats_receiver::global_stats_receiver;

const CONDITION_DROPS_METRIC: &str = "NewUserMinEngagementFilter.condition_drops";

pub struct NewUserMinEngagementFilter;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Metric {
    Fav,
    Reply,
    Repost,
    Quote,
    Engagement,
    View,
    Report,
    NotInterested,
}

impl Metric {
    fn parse_legacy(s: &str) -> Self {
        Self::parse(s).unwrap_or(Metric::Fav)
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "fav" => Some(Metric::Fav),
            "reply" => Some(Metric::Reply),
            "repost" => Some(Metric::Repost),
            "quote" => Some(Metric::Quote),
            "engagement" => Some(Metric::Engagement),
            "view" => Some(Metric::View),
            "report" => Some(Metric::Report),
            "not_interested" => Some(Metric::NotInterested),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Metric::Fav => "fav",
            Metric::Reply => "reply",
            Metric::Repost => "repost",
            Metric::Quote => "quote",
            Metric::Engagement => "engagement",
            Metric::View => "view",
            Metric::Report => "report",
            Metric::NotInterested => "not_interested",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Count,
    PerView,
    PerFav,
}

impl Mode {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "count" => Some(Mode::Count),
            "ratio" | "per_view" => Some(Mode::PerView),
            "per_fav" => Some(Mode::PerFav),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Mode::Count => "count",
            Mode::PerView => "per_view",
            Mode::PerFav => "per_fav",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompareOp {
    Ge,
    Gt,
    Le,
    Lt,
}

impl CompareOp {
    fn parse(s: &str) -> Option<Self> {
        match s {
            ">=" => Some(CompareOp::Ge),
            ">" => Some(CompareOp::Gt),
            "<=" => Some(CompareOp::Le),
            "<" => Some(CompareOp::Lt),
            _ => None,
        }
    }

    fn label(self) -> &'static str {
        match self {
            CompareOp::Ge => "ge",
            CompareOp::Gt => "gt",
            CompareOp::Le => "le",
            CompareOp::Lt => "lt",
        }
    }

    fn matches(self, value: f64, threshold: f64) -> bool {
        match self {
            CompareOp::Ge => value >= threshold,
            CompareOp::Gt => value > threshold,
            CompareOp::Le => value <= threshold,
            CompareOp::Lt => value < threshold,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Condition {
    metric: Metric,
    mode: Mode,
    op: CompareOp,
    threshold: f64,
}

impl Condition {
    fn parse(spec: &str) -> Option<Self> {
        let mut parts = spec.split(':');
        let metric = Metric::parse(parts.next()?.trim())?;
        let mode = Mode::parse(parts.next()?.trim())?;
        let op = CompareOp::parse(parts.next()?.trim())?;
        let threshold: f64 = parts.next()?.trim().parse().ok()?;
        if parts.next().is_some() || !threshold.is_finite() {
            return None;
        }
        Some(Self {
            metric,
            mode,
            op,
            threshold,
        })
    }
}

impl Filter<ScoredPostsQuery, PostCandidate> for NewUserMinEngagementFilter {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.params.get(EnableNewUserMinEngagementFilter)
            && within_account_age(query)
            && below_max_scoring_seq_length(query)
    }

    fn filter(
        &self,
        query: &ScoredPostsQuery,
        candidates: Vec<PostCandidate>,
    ) -> FilterResult<PostCandidate> {
        let conditions = resolve_conditions(query);
        if conditions.is_empty() {
            return FilterResult {
                kept: candidates,
                removed: Vec::new(),
            };
        }

        let mut drops = vec![0u64; conditions.len()];
        let result = FilterResult::partition(candidates, |c| {
            if c.in_network != Some(false) {
                return true;
            }
            let mut keep = true;
            for (cond, drop_count) in conditions.iter().zip(drops.iter_mut()) {
                if !satisfies_condition(c, *cond) {
                    *drop_count += 1;
                    keep = false;
                }
            }
            keep
        });
        emit_condition_drops(&conditions, &drops);
        result
    }
}

fn emit_condition_drops(conditions: &[Condition], drops: &[u64]) {
    let Some(receiver) = global_stats_receiver() else {
        return;
    };
    for (cond, &count) in conditions.iter().zip(drops) {
        if count > 0 {
            receiver.incr(
                CONDITION_DROPS_METRIC,
                &[
                    ("metric", cond.metric.label()),
                    ("mode", cond.mode.label()),
                    ("op", cond.op.label()),
                ],
                count,
            );
        }
    }
}

fn resolve_conditions(query: &ScoredPostsQuery) -> Vec<Condition> {
    let raw = query.params.get(NewUserMinEngagementFilterConditions);
    if !raw.is_empty() {
        return raw.iter().filter_map(|s| Condition::parse(s)).collect();
    }

    let metric = Metric::parse_legacy(&query.params.get(NewUserMinEngagementFilterMetric));
    let mode = if query.params.get(NewUserMinEngagementFilterUseRatio) {
        Mode::PerView
    } else {
        Mode::Count
    };
    let threshold = query.params.get(NewUserMinEngagementThreshold);
    if !threshold.is_finite() {
        return Vec::new();
    }
    vec![Condition {
        metric,
        mode,
        op: CompareOp::Ge,
        threshold,
    }]
}

fn satisfies_condition(candidate: &PostCandidate, cond: Condition) -> bool {
    let Some(numerator) = raw_metric_value(candidate, cond.metric) else {
        return true;
    };
    let value = match cond.mode {
        Mode::Count => numerator,
        Mode::PerView => {
            if cond.metric == Metric::View {
                numerator
            } else {
                let Some(views) = candidate.view_count else {
                    return true;
                };
                if views == 0 {
                    return false;
                }
                numerator / views as f64
            }
        }
        Mode::PerFav => {
            if cond.metric == Metric::Fav {
                numerator
            } else {
                let Some(favs) = candidate.fav_count else {
                    return true;
                };
                if favs <= 0 {
                    return false;
                }
                numerator / favs as f64
            }
        }
    };
    cond.op.matches(value, cond.threshold)
}

fn within_account_age(query: &ScoredPostsQuery) -> bool {
    let max_age_secs = query
        .params
        .get(NewUserMinEngagementFilterMaxAccountAgeSecs);
    duration_since_creation_opt(query.user_id)
        .map(|age| age < Duration::from_secs(max_age_secs))
        .unwrap_or(false)
}

fn below_max_scoring_seq_length(query: &ScoredPostsQuery) -> bool {
    let max_length = query
        .params
        .get(NewUserMinEngagementFilterMaxScoringSeqLength);
    max_length == 0 || scoring_sequence_length(query).is_none_or(|length| length < max_length)
}

fn scoring_sequence_length(query: &ScoredPostsQuery) -> Option<u64> {
    query
        .scoring_sequence
        .as_ref()?
        .metadata
        .as_ref()
        .map(|metadata| metadata.length)
}

fn raw_metric_value(candidate: &PostCandidate, metric: Metric) -> Option<f64> {
    match metric {
        Metric::Fav => Some(candidate.fav_count? as f64),
        Metric::Reply => Some(candidate.reply_count? as f64),
        Metric::Repost => Some(candidate.repost_count? as f64),
        Metric::Quote => Some(candidate.quote_count? as f64),
        Metric::Engagement => Some(engagement_sum(candidate)? as f64),
        Metric::View => Some(candidate.view_count? as f64),
        Metric::Report => Some(candidate.post_engagement_counts.as_deref()?.report_count as f64),
        Metric::NotInterested => Some(
            candidate
                .post_engagement_counts
                .as_deref()?
                .not_interested_count as f64,
        ),
    }
}

fn engagement_sum(candidate: &PostCandidate) -> Option<i64> {
    let fav = candidate.fav_count?;
    Some(
        fav + candidate.reply_count.unwrap_or(0)
            + candidate.repost_count.unwrap_or(0)
            + candidate.quote_count.unwrap_or(0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::candidate::PostEngagementCounts;
    use std::sync::Arc;

    const METRIC: &str = "rust_home_mixer_new_user_min_engagement_filter_metric";
    const USE_RATIO: &str = "rust_home_mixer_new_user_min_engagement_filter_use_ratio";
    const THRESHOLD: &str = "rust_home_mixer_new_user_min_engagement_threshold";
    const CONDITIONS: &str = "rust_home_mixer_new_user_min_engagement_filter_conditions";

    fn query_with_flags(flags: &[(&str, &str)]) -> ScoredPostsQuery {
        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        for (k, v) in flags {
            results.override_fs((*k).to_string(), v);
        }
        ScoredPostsQuery {
            params: results.into(),
            ..Default::default()
        }
    }

    fn oon(tweet_id: u64) -> PostCandidate {
        PostCandidate {
            tweet_id,
            in_network: Some(false),
            ..Default::default()
        }
    }

    fn kept_ids(query: &ScoredPostsQuery, candidates: Vec<PostCandidate>) -> Vec<u64> {
        NewUserMinEngagementFilter
            .filter(query, candidates)
            .kept
            .into_iter()
            .map(|c| c.tweet_id)
            .collect()
    }

    fn extended(report_count: u64, not_interested_count: u64) -> Option<Arc<PostEngagementCounts>> {
        Some(Arc::new(PostEngagementCounts {
            report_count,
            not_interested_count,
            ..Default::default()
        }))
    }

    #[test]
    fn multi_conditions_and_ratios() {
        let q = query_with_flags(&[(
            CONDITIONS,
            r#"["fav:per_view:>=:0.01","report:count:<=:0","not_interested:per_view:<=:0.005","reply:per_fav:<=:0.25"]"#,
        )]);
        let base = PostCandidate {
            fav_count: Some(20),
            reply_count: Some(5),
            view_count: Some(1000),
            post_engagement_counts: extended(0, 5),
            ..oon(1)
        };
        let candidates = vec![
            base.clone(),
            PostCandidate {
                tweet_id: 2,
                post_engagement_counts: extended(1, 5),
                ..base.clone()
            },
            PostCandidate {
                tweet_id: 3,
                post_engagement_counts: extended(0, 6),
                ..base.clone()
            },
            PostCandidate {
                tweet_id: 4,
                reply_count: Some(6),
                ..base.clone()
            },
            PostCandidate {
                tweet_id: 5,
                post_engagement_counts: None,
                ..base
            },
        ];
        assert_eq!(kept_ids(&q, candidates), vec![1, 5]);

        let zero_fav = query_with_flags(&[(CONDITIONS, r#"["reply:per_fav:<=:0.25"]"#)]);
        assert_eq!(
            kept_ids(
                &zero_fav,
                vec![
                    PostCandidate {
                        fav_count: Some(0),
                        reply_count: Some(0),
                        ..oon(1)
                    },
                    PostCandidate {
                        fav_count: None,
                        reply_count: Some(1),
                        ..oon(2)
                    },
                ]
            ),
            vec![2]
        );

        let zero_view = query_with_flags(&[(CONDITIONS, r#"["not_interested:per_view:<=:0.01"]"#)]);
        assert_eq!(
            kept_ids(
                &zero_view,
                vec![
                    PostCandidate {
                        view_count: Some(0),
                        post_engagement_counts: extended(0, 0),
                        ..oon(1)
                    },
                    PostCandidate {
                        view_count: None,
                        post_engagement_counts: extended(0, 1),
                        ..oon(2)
                    },
                ]
            ),
            vec![2]
        );
    }

    #[test]
    fn legacy_fallback_when_conditions_empty() {
        let q = query_with_flags(&[
            (METRIC, "fav"),
            (USE_RATIO, "true"),
            (THRESHOLD, "0.01"),
            (CONDITIONS, "[]"),
        ]);
        let candidates = vec![
            PostCandidate {
                fav_count: Some(10),
                view_count: Some(500),
                ..oon(1)
            },
            PostCandidate {
                fav_count: Some(2),
                view_count: Some(500),
                ..oon(2)
            },
            PostCandidate {
                fav_count: Some(0),
                view_count: Some(500),
                in_network: Some(true),
                ..oon(3)
            },
        ];
        assert_eq!(kept_ids(&q, candidates), vec![1, 3]);
    }
}
