use crate::hydration::demand::{DemandClause, DemandLeaf, EdgeDemand, Expr};
use crate::hydration::{Hydrator, Hydrators, RequestRows};
use crate::rules::engine::Policy;
use crate::rules::rule_spec::rule::RuleCond;
use crate::rules::rule_spec::{PostLeaf, Predicate, UserLeaf};

const _: () = assert!(Hydrator::Follows.is_best_effort());

pub(super) fn compile_follows_demand(
    rows: RequestRows,
    policy: &Policy,
    quote_policy: Option<&Policy>,
) -> Option<EdgeDemand> {
    if rows != RequestRows::Posts {
        return None;
    }

    let mut clauses = Vec::new();
    collect_policy_clauses(policy, false, &mut clauses);
    if let Some(quote) = quote_policy {
        collect_policy_clauses(quote, true, &mut clauses);
    }
    if clauses.is_empty() {
        return None;
    }

    let (base_input, base_reads, base_label) = Hydrator::Follows.base_key_deps(RequestRows::Posts);
    let condition_reads = clauses
        .iter()
        .fold(Hydrators::empty(), |acc, clause| acc.union(clause.reads));
    let mut necessary = clauses
        .iter()
        .map(|clause| necessary_hydrators(&clause.relevant))
        .reduce(Hydrators::intersection)
        .unwrap_or_else(Hydrators::empty);
    if let Some(base) = base_input {
        necessary = necessary.with(base);
    }

    let input = necessary
        .iter()
        .filter(|&node| node.available_before_follows())
        .max_by_key(|&node| (node.input_at(RequestRows::Posts).is_some(), node as u8));

    Some(EdgeDemand::new(
        clauses,
        input,
        base_reads.union(condition_reads),
        condition_reads,
        base_label,
    ))
}

fn collect_policy_clauses(
    policy: &Policy,
    quote_inner_only: bool,
    clauses: &mut Vec<DemandClause>,
) {
    for rule in policy.rules() {
        if !rule.requirements().contains(Hydrator::Follows) {
            continue;
        }
        let conds = [rule.audience.condition(), rule.when];
        let relevant = match derivative_connective(&conds, false) {
            Some(Expr::Const(false)) => continue,
            Some(expr) => expr,
            None => {
                let when_true = substitute_all(&conds, true);
                let when_false = substitute_all(&conds, false);
                if !when_true.has_always_unknown() && when_true == when_false {
                    continue;
                }
                or_exprs([
                    and_exprs([when_true.clone(), not_expr(when_false.clone())]),
                    and_exprs([not_expr(when_true), when_false]),
                ])
            }
        };
        let reads = expr_reads(&relevant);
        let clause = DemandClause {
            quote_inner_only,
            relevant,
            reads,
        };
        if !clauses.contains(&clause) {
            clauses.push(clause);
        }
    }
}

#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "unmapped leaves conservatively compile to AlwaysUnknown and never skip a needed Follows lookup"
)]
fn lower_leaf(pred: Predicate) -> Option<DemandLeaf> {
    match pred {
        Predicate::User(UserLeaf::ViewerLoggedOut) => Some(DemandLeaf::ViewerLoggedOut),
        Predicate::User(UserLeaf::IsQuotedInnerTweet) => Some(DemandLeaf::IsQuotedInnerTweet),
        Predicate::User(UserLeaf::ClientHas(switch)) => Some(DemandLeaf::ClientHas(switch)),
        Predicate::User(UserLeaf::ViewerOptInSafeSearch) => Some(DemandLeaf::ViewerOptInSafeSearch),
        Predicate::User(UserLeaf::ViewerOptInHideBlockedAndMuted) => {
            Some(DemandLeaf::ViewerOptInHideBlockedAndMuted)
        }
        Predicate::User(UserLeaf::SearchQueryScopedToAuthor) => {
            Some(DemandLeaf::SearchQueryScopedToAuthor)
        }
        Predicate::User(UserLeaf::ViewerIsAuthor) => Some(DemandLeaf::ViewerIsAuthor),
        Predicate::User(UserLeaf::AuthorIsProtected) => Some(DemandLeaf::AuthorIsProtected),
        Predicate::User(UserLeaf::AuthorHasLabel(label)) => Some(DemandLeaf::AuthorHasLabel(label)),
        Predicate::User(UserLeaf::ViewerHasUqfEnabled) => Some(DemandLeaf::ViewerHasUqfEnabled),
        Predicate::User(UserLeaf::ViewerMentionFilterIsFollowing) => {
            Some(DemandLeaf::ViewerMentionFilterIsFollowing)
        }
        Predicate::User(UserLeaf::ViewerBlocksAuthor) => Some(DemandLeaf::ViewerBlocksAuthor),
        Predicate::User(UserLeaf::ViewerMutesAuthor) => Some(DemandLeaf::ViewerMutesAuthor),
        Predicate::Post(PostLeaf::TweetHasLabel(label)) => Some(DemandLeaf::TweetHasLabel(label)),
        Predicate::Post(PostLeaf::ViewerHasMatchingMutedKeyword) => {
            Some(DemandLeaf::TweetMayMatchNotificationMutedKeywordsFromAnyone)
        }
        Predicate::Post(PostLeaf::ViewerHasMatchingMutedKeywordExcludingFollowed) => {
            Some(DemandLeaf::TweetMayMatchNotificationMutedKeywordsExcludingFollowed)
        }
        Predicate::Post(PostLeaf::ViewerHasMatchingReplyMutedKeyword) => {
            Some(DemandLeaf::TweetMayMatchReplyMutedKeywordsFromAnyone)
        }
        Predicate::Post(PostLeaf::ViewerHasMatchingReplyMutedKeywordExcludingFollowed) => {
            Some(DemandLeaf::TweetMayMatchReplyMutedKeywordsExcludingFollowed)
        }
        _ => None,
    }
}

fn mentions_follows(cond: RuleCond) -> bool {
    match cond {
        RuleCond::Leaf(pred) => pred.requirements().contains(Hydrator::Follows),
        RuleCond::Not(child) => mentions_follows(*child),
        RuleCond::Named(named) => mentions_follows(named.condition),
        RuleCond::All(children) | RuleCond::Any(children) => {
            children.iter().copied().any(mentions_follows)
        }
    }
}

fn not_expr(expr: Expr) -> Expr {
    match expr {
        Expr::Const(b) => Expr::Const(!b),
        Expr::AlwaysUnknown => Expr::AlwaysUnknown,
        Expr::Not(inner) => *inner,
        other @ (Expr::Leaf(_) | Expr::All(_) | Expr::Any(_)) => Expr::Not(Box::new(other)),
    }
}

fn and_exprs(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    let mut items = Vec::new();
    for expr in exprs {
        match expr {
            Expr::Const(false) => return Expr::Const(false),
            Expr::Const(true) => {}
            Expr::All(nested) => items.extend(nested),
            other @ (Expr::AlwaysUnknown | Expr::Leaf(_) | Expr::Not(_) | Expr::Any(_)) => {
                items.push(other)
            }
        }
    }
    match <[Expr; 1]>::try_from(items) {
        Ok([only]) => only,
        Err(items) if items.is_empty() => Expr::Const(true),
        Err(items) => Expr::All(items.into_boxed_slice()),
    }
}

fn or_exprs(exprs: impl IntoIterator<Item = Expr>) -> Expr {
    let mut items = Vec::new();
    for expr in exprs {
        match expr {
            Expr::Const(true) => return Expr::Const(true),
            Expr::Const(false) => {}
            Expr::Any(nested) => items.extend(nested),
            other @ (Expr::AlwaysUnknown | Expr::Leaf(_) | Expr::Not(_) | Expr::All(_)) => {
                items.push(other)
            }
        }
    }
    match <[Expr; 1]>::try_from(items) {
        Ok([only]) => only,
        Err(items) if items.is_empty() => Expr::Const(false),
        Err(items) => Expr::Any(items.into_boxed_slice()),
    }
}

fn derivative(cond: RuleCond) -> Option<Expr> {
    if !mentions_follows(cond) {
        return Some(Expr::Const(false));
    }
    match cond {
        RuleCond::Leaf(_) => Some(Expr::Const(true)),
        RuleCond::Not(child) => derivative(*child),
        RuleCond::Named(named) => derivative(named.condition),
        RuleCond::All(children) => derivative_connective(children, false),
        RuleCond::Any(children) => derivative_connective(children, true),
    }
}

fn derivative_connective(children: &[RuleCond], negate_siblings: bool) -> Option<Expr> {
    let mut target = None;
    for &child in children {
        if mentions_follows(child) {
            if target.is_some() {
                return None;
            }
            target = Some(child);
        }
    }
    let target = match target {
        Some(child) => child,
        None => return Some(Expr::Const(false)),
    };
    let mut parts = Vec::with_capacity(children.len());
    for &child in children {
        if !mentions_follows(child) {
            let expr = substitute(child, false);
            parts.push(if negate_siblings {
                not_expr(expr)
            } else {
                expr
            });
        }
    }
    parts.push(derivative(target)?);
    Some(and_exprs(parts))
}

fn substitute_all(children: &[RuleCond], target_val: bool) -> Expr {
    and_exprs(children.iter().map(|&child| substitute(child, target_val)))
}

fn substitute(cond: RuleCond, target_val: bool) -> Expr {
    match cond {
        RuleCond::Leaf(pred) => {
            let reqs = pred.requirements();
            if reqs.contains(Hydrator::Follows) {
                Expr::Const(target_val)
            } else if reqs.iter().any(|node| !node.available_before_follows()) {
                Expr::AlwaysUnknown
            } else {
                lower_leaf(pred).map_or(Expr::AlwaysUnknown, Expr::Leaf)
            }
        }
        RuleCond::Not(child) => not_expr(substitute(*child, target_val)),
        RuleCond::All(children) => substitute_all(children, target_val),
        RuleCond::Any(children) => {
            or_exprs(children.iter().map(|&child| substitute(child, target_val)))
        }
        RuleCond::Named(named) => substitute(named.condition, target_val),
    }
}

fn expr_reads(expr: &Expr) -> Hydrators {
    match expr {
        Expr::Const(_) | Expr::AlwaysUnknown => Hydrators::empty(),
        Expr::Leaf(leaf) => leaf.requirements(),
        Expr::Not(inner) => expr_reads(inner),
        Expr::All(children) | Expr::Any(children) => {
            children.iter().fold(Hydrators::empty(), |acc, child| {
                acc.union(expr_reads(child))
            })
        }
    }
}

fn necessary_hydrators(expr: &Expr) -> Hydrators {
    match expr {
        Expr::Const(_) | Expr::AlwaysUnknown => Hydrators::empty(),
        Expr::Leaf(leaf) => leaf.requirements(),
        Expr::Not(inner) => necessary_hydrators(inner),
        Expr::All(children) => children.iter().fold(Hydrators::empty(), |acc, child| {
            acc.union(necessary_hydrators(child))
        }),
        Expr::Any(children) => children
            .iter()
            .map(necessary_hydrators)
            .reduce(Hydrators::intersection)
            .unwrap_or_else(Hydrators::empty),
    }
}

#[cfg(test)]
mod tests {
    use crate::rules::rule_spec::leaves::*;
    use crate::rules::rule_spec::rule::Audience::{Everyone, NonFollowers};
    use crate::rules::rule_spec::rule::{all, any, Rule};
    use crate::rules::rule_spec::{drop_post, DropAs, RuleId};
    use crate::rules::{RuleEngine, SafetyLevel};

    #[test]
    fn follows_demand_surfaces_always_unknown_and_handles_multiple_follows_occurrences() {
        let unmapped = Rule {
            id: RuleId::FilterAll,
            audience: NonFollowers,
            when: all![TweetCreatedAfter(0)],
            action: drop_post(DropAs::UnspecifiedReason),
        };
        let engine = RuleEngine::with_level_for_tests(
            SafetyLevel::TimelineHome,
            vec![("unmapped_follows", unmapped)],
        );
        let demand = engine
            .plan(SafetyLevel::TimelineHome)
            .follows_demand()
            .expect("rule reads Follows");
        assert!(demand.has_always_unknown());
        assert_eq!(demand.to_string(), "author:policy(always_unknown)");

        let multi_follows = Rule {
            id: RuleId::FilterAll,
            audience: Everyone,
            when: any![
                all![ViewerFollowsAuthor, AuthorIsProtected],
                all![!ViewerFollowsAuthor, ViewerMutesAuthor]
            ],
            action: drop_post(DropAs::UnspecifiedReason),
        };
        let engine = RuleEngine::with_level_for_tests(
            SafetyLevel::TimelineHome,
            vec![("multi_follows", multi_follows)],
        );
        let demand = engine
            .plan(SafetyLevel::TimelineHome)
            .follows_demand()
            .expect("rule reads Follows");
        assert!(!demand.has_always_unknown());
        assert_eq!(demand.to_string(), "author:policy(author_safety|mutes)");
    }

    #[test]
    fn multi_follows_rule_with_unmapped_branches_keeps_always_unknown_clause() {
        let unmapped_multi_follows = Rule {
            id: RuleId::FilterAll,
            audience: Everyone,
            when: any![
                all![ViewerFollowsAuthor, TweetCreatedAfter(100)],
                all![!ViewerFollowsAuthor, TweetCreatedAfter(200)]
            ],
            action: drop_post(DropAs::UnspecifiedReason),
        };
        let engine = RuleEngine::with_level_for_tests(
            SafetyLevel::TimelineHome,
            vec![("unmapped_multi_follows", unmapped_multi_follows)],
        );
        let demand = engine
            .plan(SafetyLevel::TimelineHome)
            .follows_demand()
            .expect("rule reads Follows and must not drop its AlwaysUnknown clause");
        assert!(demand.has_always_unknown());
        assert_eq!(demand.to_string(), "author:policy(always_unknown)");
    }
}
