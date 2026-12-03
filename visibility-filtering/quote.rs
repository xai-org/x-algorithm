use crate::hydration::{Cause, Hydration, Hydrator, QuoteEntry, Unresolved};
use crate::metrics::families::QUOTE_PASS_ENTRIES;
use crate::metrics::{self as ft_metrics, RequestMetrics};
use crate::models::{Decided, Evaluation, EvaluationKey, Placement, TweetId, Verdict};
use crate::post_evaluator::{AuthorJudgement, PostEvaluation};
use crate::rules::{QuoteEntries, RerenderReason, RuleId, SafetyLevel};
use std::collections::HashMap;
use std::num::NonZeroU64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum QuotePassMode {
    Off,
    Shadow,
    Serve,
}

#[derive(Clone, Debug, PartialEq, strum::IntoStaticStr)]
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

#[derive(Clone, Debug, PartialEq)]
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

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct QuotePass {
    pub(crate) key: EvaluationKey,
    pub(crate) outcome: PassOutcome,
    pub(crate) author: Option<Evaluation>,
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

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Passes {
    Skipped,
    Ran(Vec<QuotePass>),
}

impl Passes {
    pub(crate) fn ran(&self) -> &[QuotePass] {
        match self {
            Self::Ran(passes) => passes,
            Self::Skipped => &[],
        }
    }
}

pub(crate) fn run_pass(
    level: SafetyLevel,
    mode: QuotePassMode,
    hydration: &Hydration,
    outcomes: &[PostEvaluation],
    judge_author: impl FnMut(EvaluationKey, QuoteEntry) -> AuthorJudgement,
    metrics: &RequestMetrics,
) -> Vec<QuotePass> {
    let passes = passes(level, hydration, outcomes, judge_author);
    record(metrics, mode, &passes);
    passes
}

fn passes(
    level: SafetyLevel,
    hydration: &Hydration,
    outcomes: &[PostEvaluation],
    mut judge_author: impl FnMut(EvaluationKey, QuoteEntry) -> AuthorJudgement,
) -> Vec<QuotePass> {
    let outers: HashMap<_, _> = outcomes
        .iter()
        .filter(|outcome| outcome.placement == Placement::Standalone)
        .map(|outcome| (outcome.tweet_id, &outcome.evaluation))
        .collect();
    outcomes
        .iter()
        .filter_map(|outcome| {
            let Placement::InnerQuoted { outer } = outcome.placement else {
                return None;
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
            Some(QuotePass {
                key,
                outcome: pass(
                    level,
                    outers.get(&outer).copied(),
                    unquoted,
                    &outcome.evaluation,
                    author.as_ref(),
                ),
                author: author.as_ref().and_then(AuthorJudgement::evaluation),
            })
        })
        .collect()
}

fn pass(
    level: SafetyLevel,
    outer: Option<&Evaluation>,
    unquoted: bool,
    inner: &Evaluation,
    author: Option<&AuthorJudgement>,
) -> PassOutcome {
    match outer {
        None => return PassOutcome::OuterAbsent,
        Some(Evaluation::Complete {
            verdict: Verdict::Fosnr(_) | Verdict::Shown { .. },
            ..
        }) => {}
        Some(
            Evaluation::Complete {
                verdict: Verdict::Withheld(_),
                ..
            }
            | Evaluation::Partial { .. }
            | Evaluation::NotFound(_)
            | Evaluation::Deleted(_)
            | Evaluation::Failed(_),
        ) => return PassOutcome::OuterWithheld,
    }
    if unquoted {
        return PassOutcome::Unquoted;
    }
    match (inner, author, judge(level, author)) {
        (
            Evaluation::NotFound(_) | Evaluation::Deleted(_),
            Some(
                AuthorJudgement::Judged(_)
                | AuthorJudgement::Unresolved(Unresolved {
                    cause: Cause::Failed,
                    ..
                }),
            ),
            judged @ (PassOutcome::Dropped(_) | PassOutcome::FailedOpen),
        ) => judged,
        (Evaluation::NotFound(_) | Evaluation::Deleted(_) | Evaluation::Failed(_), _, _) => {
            PassOutcome::InnerUnresolved
        }
        (Evaluation::Complete { .. } | Evaluation::Partial { .. }, _, judged) => judged,
    }
}

fn judge(level: SafetyLevel, author: Option<&AuthorJudgement>) -> PassOutcome {
    let Some(AuthorJudgement::Judged(evaluation)) = author else {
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
    Some(Rerendered { by, reason })
}

fn record(metrics: &RequestMetrics, mode: QuotePassMode, passes: &[QuotePass]) {
    let mut counts: HashMap<&'static str, u64> = HashMap::new();
    for pass in passes {
        *counts.entry((&pass.outcome).into()).or_default() += 1;
    }
    for (outcome, count) in counts {
        metrics.count(&QUOTE_PASS_ENTRIES, [outcome, mode.into()], count);
    }
    ft_metrics::record_verdicts(
        metrics,
        passes.iter().filter_map(|pass| match pass.outcome {
            PassOutcome::Dropped(_) | PassOutcome::Passed => {
                pass.author.as_ref().map(Evaluation::verdict)
            }
            PassOutcome::OuterWithheld
            | PassOutcome::OuterAbsent
            | PassOutcome::Unquoted
            | PassOutcome::InnerUnresolved
            | PassOutcome::FailedOpen
            | PassOutcome::NotRerendered => None,
        }),
    );
}

#[cfg(test)]
mod tests;
