use crate::hydration::{Hydration, Hydrator, QuoteEntry};
use crate::metrics::families::QUOTE_PASS_ENTRIES;
use crate::metrics::{self as ft_metrics, RequestMetrics};
use crate::models::{Decided, Evaluation, EvaluationKey, Placement, TweetId, Verdict};
use crate::post_evaluator::PostEvaluation;
use crate::rules::{QuoteEntries, RerenderReason, RuleId, SafetyLevel};
use crate::treatment;
use rustc_hash::FxHashMap;
use std::num::NonZeroU64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum PassOutcome {
    OuterWithheld,
    OuterAbsent,
    Unquoted,
    InnerUnresolved,
    FailedOpen,
    NotRerendered,
    Dropped(Rerendered),
    Passed,
}

impl PassOutcome {
    pub(crate) fn rendering(&self) -> QuoteRendering<'_> {
        match self {
            Self::OuterWithheld => QuoteRendering::Omitted,
            Self::Dropped(rerendered) => QuoteRendering::Rerendered(rerendered),
            Self::OuterAbsent
            | Self::Unquoted
            | Self::InnerUnresolved
            | Self::FailedOpen
            | Self::NotRerendered
            | Self::Passed => QuoteRendering::Served,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rerendered {
    pub(crate) by: RuleId,
    pub(crate) reason: RerenderReason,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum QuoteRendering<'a> {
        Served,
            Rerendered(&'a Rerendered),
        Omitted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QuotePass {
    pub(crate) outcome: PassOutcome,
    pub(crate) author_rule: Option<&'static str>,
}

fn is_unquoted(hydration: &Hydration, inner: TweetId, outer: TweetId) -> bool {
    if !hydration.planned().contains(Hydrator::Tweet) {
        return false;
    }
    let Some(quoted) = outer_quoted_tweet_id(hydration, outer) else {
        return false;
    };
    quoted.map(NonZeroU64::get) != Some(inner.0)
}

fn outer_quoted_tweet_id(hydration: &Hydration, outer: TweetId) -> Option<Option<NonZeroU64>> {
    let post = &hydration.tweet(outer)?.candidate()?.post;
    let carrier = match post.source_tweet_id {
        Some(source) => &hydration.tweet(TweetId(source))?.candidate()?.post,
        None => post,
    };
    Some(carrier.tweet_features.quoted_tweet_id)
}

pub(crate) fn apply_pass(
    level: SafetyLevel,
    hydration: &Hydration,
    outcomes: &mut [PostEvaluation],
    mut judge_author: impl FnMut(EvaluationKey, QuoteEntry) -> Evaluation,
    metrics: &RequestMetrics,
) {
    let outers: FxHashMap<TweetId, bool> = outcomes
        .iter()
        .filter(|outcome| outcome.placement == Placement::Standalone)
        .map(|outcome| (outcome.tweet_id, is_outer_shown(&outcome.evaluation)))
        .collect();
    let mut author_evals = Vec::new();
    for outcome in outcomes.iter_mut() {
        let Placement::InnerQuoted { outer } = outcome.placement else {
            continue;
        };
        let key = outcome.key();
        let unquoted = is_unquoted(hydration, outcome.tweet_id, outer);
        let author = (!unquoted).then(|| {
            judge_author(
                key,
                QuoteEntry {
                    inner: outcome.tweet_id,
                    outer,
                },
            )
        });
        let pass_outcome = pass(
            level,
            outers.get(&outer).copied(),
            unquoted,
            &outcome.evaluation,
            author.as_ref(),
        );
        let author = author.filter(|eval| !matches!(eval, Evaluation::NotFound(_)));
        let author_rule = author
            .as_ref()
            .and_then(|eval| treatment::decided_by(eval.verdict()));
        if matches!(pass_outcome, PassOutcome::Dropped(_) | PassOutcome::Passed)
            && let Some(author) = author
        {
            author_evals.push(author);
        }
        outcome.quote_pass = Some(QuotePass {
            outcome: pass_outcome,
            author_rule,
        });
    }
    record(metrics, outcomes, &author_evals);
}

fn is_outer_shown(evaluation: &Evaluation) -> bool {
    match evaluation {
        Evaluation::Complete {
            verdict: Verdict::Fosnr(_) | Verdict::Shown { .. },
            ..
        } => true,
        Evaluation::Complete {
            verdict: Verdict::Withheld(_),
            ..
        }
        | Evaluation::Partial { .. }
        | Evaluation::NotFound(_)
        | Evaluation::Deleted(_)
        | Evaluation::Failed(_) => false,
    }
}

fn pass(
    level: SafetyLevel,
    outer_shown: Option<bool>,
    unquoted: bool,
    inner: &Evaluation,
    author: Option<&Evaluation>,
) -> PassOutcome {
    match outer_shown {
        None => return PassOutcome::OuterAbsent,
        Some(true) => {}
        Some(false) => return PassOutcome::OuterWithheld,
    }
    if unquoted {
        return PassOutcome::Unquoted;
    }
    match (inner, author, judge(level, author)) {
        (
            Evaluation::NotFound(_) | Evaluation::Deleted(_),
            Some(Evaluation::Complete { .. } | Evaluation::Partial { .. } | Evaluation::Failed(_)),
            judged @ (PassOutcome::Dropped(_) | PassOutcome::FailedOpen),
        ) => judged,
        (Evaluation::NotFound(_) | Evaluation::Deleted(_) | Evaluation::Failed(_), _, _) => {
            PassOutcome::InnerUnresolved
        }
        (Evaluation::Complete { .. } | Evaluation::Partial { .. }, _, judged) => judged,
    }
}

fn judge(level: SafetyLevel, author: Option<&Evaluation>) -> PassOutcome {
    let Some(evaluation) = author else {
        return PassOutcome::FailedOpen;
    };
    match evaluation {
        Evaluation::Complete {
            verdict: Verdict::Withheld(Decided { id, .. }),
            ..
        } => rerender(level, *id).map_or(PassOutcome::NotRerendered, PassOutcome::Dropped),
        Evaluation::Complete {
            verdict: Verdict::Fosnr(_) | Verdict::Shown { .. },
            ..
        } => PassOutcome::Passed,
        Evaluation::Partial { .. }
        | Evaluation::NotFound(_)
        | Evaluation::Deleted(_)
        | Evaluation::Failed(_) => PassOutcome::FailedOpen,
    }
}

fn rerender(level: SafetyLevel, by: RuleId) -> Option<Rerendered> {
    let QuoteEntries::JudgedWithQuotePass { rerenders } = level.spec().quote_entries() else {
        return None;
    };
    let &(_, reason) = rerenders.iter().find(|(id, _)| *id == by)?;
    Some(Rerendered {
        by,
        reason: reason?,
    })
}

fn record(metrics: &RequestMetrics, outcomes: &[PostEvaluation], author_evals: &[Evaluation]) {
    let mut counts: FxHashMap<&'static str, u64> = FxHashMap::default();
    for pass in outcomes.iter().filter_map(|outcome| outcome.quote_pass) {
        *counts.entry((&pass.outcome).into()).or_default() += 1;
    }
    for (outcome, count) in counts {
        metrics.count(&QUOTE_PASS_ENTRIES, [outcome], count);
    }
    ft_metrics::record_verdicts(metrics, author_evals.iter().map(Evaluation::verdict));
}

#[cfg(test)]
mod tests;
