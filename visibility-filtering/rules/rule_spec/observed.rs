use super::rule::{Rule, RuleCond};
use super::{truth_of, Truth};
use crate::rules::RuleContext;

#[inline]
fn evaluate(condition: RuleCond, context: &RuleContext<'_>) -> Truth {
    match condition {
        RuleCond::Leaf(leaf) => truth_of(leaf, context),
        RuleCond::All(children) => group(children, context, Truth::True, Truth::False, Truth::and),
        RuleCond::Any(children) => group(children, context, Truth::False, Truth::True, Truth::or),
        RuleCond::Not(child) => !evaluate(*child, context),
        RuleCond::Named(named) => evaluate(named.condition, context),
    }
}

#[inline]
fn group(
    children: &[RuleCond],
    context: &RuleContext<'_>,
    identity: Truth,
    absorbing: Truth,
    combine: fn(Truth, Truth) -> Truth,
) -> Truth {
    let mut truth = identity;
    for &child in children {
        let answer = match child {
            RuleCond::Leaf(leaf) => truth_of(leaf, context),
            RuleCond::Not(RuleCond::Leaf(leaf)) => !truth_of(*leaf, context),
            RuleCond::All(_) | RuleCond::Any(_) | RuleCond::Not(_) | RuleCond::Named(_) => {
                evaluate(child, context)
            }
        };
        if answer == absorbing {
            return answer;
        }
        truth = combine(truth, answer);
    }
    truth
}

#[inline]
pub(in crate::rules) fn evaluate_rule(rule: &Rule, context: &RuleContext<'_>) -> Truth {
    let audience = match rule.audience.condition() {
        RuleCond::All([]) => Truth::True,
        RuleCond::Leaf(leaf) => truth_of(leaf, context),
        RuleCond::Not(RuleCond::Leaf(leaf)) => !truth_of(*leaf, context),
        condition @ (RuleCond::All(_)
        | RuleCond::Any(_)
        | RuleCond::Not(_)
        | RuleCond::Named(_)) => evaluate(condition, context),
    };
    if audience == Truth::False {
        audience
    } else {
        audience.and(evaluate(rule.when, context))
    }
}
