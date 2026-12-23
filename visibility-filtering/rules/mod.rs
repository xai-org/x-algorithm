mod action_kind;
mod author_rules;
#[cfg(test)]
mod catalog;
mod context;
mod demand;
pub mod engine;
mod experiment;
#[cfg(test)]
pub(crate) mod fixtures;
#[cfg(test)]
mod golden_corpus;
mod levels;
mod rule_spec;
mod safety_level;
mod search_rules;
mod tweet_rules;

#[cfg(test)]
use crate::models::{Placement, PostCandidate, ViewerFeatures};
#[cfg(test)]
use crate::params::CountryLists;
pub(crate) use action_kind::ActionKind;
use context::RuleContext;
pub use engine::RuleEngine;
#[cfg(test)]
pub(crate) use experiment::Experiment;
pub(crate) use experiment::{ExperimentSet, RequestExperiments};
pub use rule_spec::Predicate;
pub(crate) use rule_spec::RuleId;
#[cfg(test)]
pub(crate) use rule_spec::laws::ACCEPTED_BEST_EFFORT_READS;
pub(crate) use safety_level::{
    Judged, LevelError, LevelSpec, QuoteEntries, RerenderReason, TweetypieVisibilityPolicy,
    WireLevel, judged_notification,
};
pub use safety_level::{Rpc, SafetyLevel};

#[cfg(test)]
pub(crate) fn test_context<'a>(
    viewer: &'a ViewerFeatures,
    candidate: &'a PostCandidate,
) -> RuleContext<'a> {
    placed_test_context(viewer, candidate, Placement::Standalone)
}

#[cfg(test)]
pub(crate) fn placed_test_context<'a>(
    viewer: &'a ViewerFeatures,
    candidate: &'a PostCandidate,
    placement: Placement,
) -> RuleContext<'a> {
    use std::sync::LazyLock;

    static COUNTRY_LISTS: LazyLock<CountryLists> = LazyLock::new(CountryLists::starting_at_default);
    RuleContext::for_post(
        viewer,
        candidate,
        placement,
        context::viewer_countries(viewer, &COUNTRY_LISTS),
    )
}
