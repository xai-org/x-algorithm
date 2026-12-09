use super::{PostEvaluator, PostObserver};
use crate::hydration::{
    Cause, HydratedUser, Hydration, HydrationRequest, Hydrators, Lookup, QuoteEntry,
};
use crate::metrics::RequestMetrics;
use crate::models::{AuthorId, Evaluation, EvaluationKey, RequestFacts};
use crate::rules::engine::Admitted;
use crate::rules::SafetyLevel;
use std::collections::HashMap;

pub(super) fn viewer_lookup_failed(hydration: &Hydration) -> bool {
    !hydration
        .viewer_failed()
        .intersection(Hydrators::VIEWER_GIZMODUCK)
        .is_empty()
}

pub(super) fn judge_quoted_author<O: PostObserver>(
    admitted: Option<&Admitted<'_>>,
    key: EvaluationKey,
    entry: QuoteEntry,
    observer: &mut O,
) -> Evaluation {
    match admitted.and_then(|admitted| admitted.quoted_author(entry)) {
        Some(Ok(author)) => match observer.judge_quote_author(key, &author) {
            Evaluation::Complete {
                verdict,
                fail_open_defaults,
            } if !author.user_candidate().failed.is_empty() => Evaluation::Partial {
                verdict,
                fail_open_defaults,
            },
            evaluation @ (Evaluation::Complete { .. }
            | Evaluation::Partial { .. }
            | Evaluation::NotFound(_)
            | Evaluation::Deleted(_)
            | Evaluation::Failed(_)) => evaluation,
        },
        Some(Err(reason)) => reason.evaluation(None),
        None => Evaluation::Failed(Lookup::Tweet),
    }
}

impl PostEvaluator {
    pub(super) async fn evaluate_users(
        &self,
        level: SafetyLevel,
        facts: &RequestFacts,
        users: Vec<AuthorId>,
        metrics: &RequestMetrics,
    ) -> HashMap<AuthorId, Option<Evaluation>> {
        if users.is_empty() {
            return HashMap::new();
        }
        let facts = facts.clone();
        let hydration = self
            .rule_engine
            .plan(level)
            .hydrate(
                &*self.sources,
                HydrationRequest::for_users(facts, users.clone(), &self.fallback_caches, metrics),
            )
            .await;
        let viewer_failed = viewer_lookup_failed(&hydration);
        let admitted = self.rule_engine.admit(level, &hydration);
        users
            .into_iter()
            .map(|id| {
                let result = match (&admitted, hydration.user(id)) {
                    _ if viewer_failed => None,
                    (_, Some(HydratedUser::Unresolved(Cause::NotFound))) => {
                        Some(Evaluation::NotFound(Lookup::Author))
                    }
                    (Some(admitted), _) => admitted.user(id).map(|user| user.evaluate()),
                    (None, _) => None,
                };
                (id, result)
            })
            .collect()
    }
}
