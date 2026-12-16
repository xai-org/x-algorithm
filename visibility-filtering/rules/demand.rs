use crate::hydration::demand::{DemandClause, DemandLeaf, EdgeDemand, Expr};
use crate::hydration::{Hydrator, Hydrators, RequestRows};
use crate::rules::engine::PostPolicy;
use crate::rules::rule_spec::rule::{Rule, RuleCond};
use crate::rules::rule_spec::{PostLeaf, Predicate, UserLeaf};

const _: () = assert!(Hydrator::Follows.is_best_effort());

pub(super) fn compile_follows_demand(
    rows: RequestRows,
    policy: &PostPolicy,
    quote_policy: Option<&PostPolicy>,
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

    let (base_input, base_reads, base_label) = Hydrator::Follows.base_key_deps(rows);
    let condition_reads = clauses
        .iter()
        .fold(Hydrators::empty(), |acc, clause| acc.union(clause.reads));
    let mut necessary = clauses
        .iter()
        .map(clause_necessary_hydrators)
        .reduce(Hydrators::intersection)
        .unwrap_or_else(Hydrators::empty);
    if let Some(base) = base_input {
        necessary = necessary.with(base);
    }

    let input = necessary
        .iter()
        .filter(|&node| (node as u8) < (Hydrator::Follows as u8))
        .last();

    Some(EdgeDemand::new(
        clauses,
        input,
        base_reads.union(condition_reads),
        condition_reads,
        base_label,
    ))
}

fn collect_policy_clauses(
    policy: &PostPolicy,
    quote_inner_only: bool,
    clauses: &mut Vec<DemandClause>,
) {
    for rule in policy.user_rules() {
        push_rule_clause(rule, quote_inner_only, clauses);
    }
    for rule in policy.post_rules() {
        push_rule_clause(rule, quote_inner_only, clauses);
    }
}

fn push_rule_clause(rule: &Rule, quote_inner_only: bool, clauses: &mut Vec<DemandClause>) {
    if !rule.requirements().contains(Hydrator::Follows) {
        return;
    }
    let audience = rule.audience.condition();
    let when_true = substitute_all(&[audience, rule.when], true);
    let when_false = substitute_all(&[audience, rule.when], false);
    if when_true == when_false {
        return;
    }
    let reads = expr_reads(&when_true).union(expr_reads(&when_false));
    let clause = DemandClause {
        quote_inner_only,
        when_true,
        when_false,
        reads,
    };
    if !clauses.contains(&clause) {
        clauses.push(clause);
    }
}

#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "unmapped leaves conservatively compile to AlwaysUnknown and never skip a needed Follows lookup"
)]
fn lower_leaf(pred: Predicate) -> Option<DemandLeaf> {
    match pred {
        Predicate::User(UserLeaf::ViewerLoggedOut) => Some(DemandLeaf::ViewerLoggedOut),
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
        _ => None,
    }
}

fn substitute_all(children: &[RuleCond], target_val: bool) -> Expr {
    let mut items = Vec::new();
    for &child in children {
        match substitute(child, target_val) {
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

fn substitute(cond: RuleCond, target_val: bool) -> Expr {
    match cond {
        RuleCond::Leaf(pred) => {
            let reqs = pred.requirements();
            if reqs.contains(Hydrator::Follows) {
                Expr::Const(target_val)
            } else if reqs
                .iter()
                .any(|node| (node as u8) >= (Hydrator::Follows as u8))
            {
                Expr::AlwaysUnknown
            } else {
                lower_leaf(pred).map_or(Expr::AlwaysUnknown, Expr::Leaf)
            }
        }
        RuleCond::Not(child) => match substitute(*child, target_val) {
            Expr::Const(b) => Expr::Const(!b),
            Expr::AlwaysUnknown => Expr::AlwaysUnknown,
            Expr::Not(inner) => *inner,
            other @ (Expr::Leaf(_) | Expr::All(_) | Expr::Any(_)) => Expr::Not(Box::new(other)),
        },
        RuleCond::All(children) => substitute_all(children, target_val),
        RuleCond::Any(children) => {
            let mut items = Vec::new();
            for &child in children {
                match substitute(child, target_val) {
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

fn clause_necessary_hydrators(clause: &DemandClause) -> Hydrators {
    match (&clause.when_true, &clause.when_false) {
        (Expr::Const(false), expr) | (expr, Expr::Const(false)) => necessary_hydrators(expr),
        (a, b) => necessary_hydrators(a).intersection(necessary_hydrators(b)),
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
