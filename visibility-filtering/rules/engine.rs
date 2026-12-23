use crate::hydration::{
    Hydration, HydrationPlan, Hydrator, Hydrators, QuoteEntry, RequestRows, SafetyLabelQuery,
    Unresolved,
};
use crate::models::{
    AuthorId, Decided, Evaluation, LabelInterstitial, LimitedEngagement, MediaRestriction,
    NotificationKind, Placement, PostCandidate, RuleSwitchSet, TweetId, UserCandidate, Verdict,
    ViewerFeatures,
};
use crate::params::{CountryLists, ViewerCountryMatch};
use crate::rules::action_kind::{ActionKind, Defaults, Filled};
use crate::rules::context::viewer_countries;
use crate::rules::demand::compile_follows_demand;
use crate::rules::experiment::{Experiment, ExperimentSet};
#[cfg(test)]
use crate::rules::levels::{Gated, Listed};
use crate::rules::levels::{LevelRules, RuleGroups, RuleRow};
#[cfg(test)]
use crate::rules::rule_spec::ActionSpec;
use crate::rules::rule_spec::compiled::{self, FactMask, RuleGuard};
use crate::rules::rule_spec::observed;
use crate::rules::rule_spec::rule::{self, Rule};
use crate::rules::rule_spec::{Contribution, RuleAction, RuleId, Truth, rule_name};
use crate::rules::rule_spec::{PostLeaf, UserLeaf};
#[cfg(test)]
use crate::rules::safety_level::Judging;
use crate::rules::safety_level::QuoteEntries;
#[cfg(test)]
use crate::rules::tweet_rules::SPAM_DROP_UNDESIRABLE;
use crate::rules::{Predicate, RuleContext, SafetyLevel};
use std::cmp::Reverse;
use std::sync::Arc;
use strum::VariantArray;
use tracing::warn;

type Wired = (&'static str, Rule, Option<Experiment>);

const ACTIVE_WORDS: usize = 4;
const MAX_POLICY_RULES: usize = ACTIVE_WORDS * u64::BITS as usize;

#[derive(Clone, Copy, Default)]
struct ActiveRules([u64; ACTIVE_WORDS]);

impl ActiveRules {
    #[inline]
    fn set(&mut self, index: usize) {
        if let Some(slot) = self.0.get_mut(index / 64) {
            *slot |= 1u64 << (index % 64);
        }
    }

    #[inline]
    fn contains(self, index: usize) -> bool {
        self.0
            .get(index / 64)
            .is_some_and(|&word| (word & (1u64 << (index % 64))) != 0)
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.0 == [0; ACTIVE_WORDS]
    }

    #[inline]
    fn iter_set(self, len: usize) -> impl Iterator<Item = usize> {
        let word_count = len.div_ceil(64).min(ACTIVE_WORDS);
        let mut next_word = 0usize;
        let mut base = 0usize;
        let mut bits = 0u64;
        std::iter::from_fn(move || {
            while bits == 0 {
                if next_word >= word_count {
                    return None;
                }
                base = next_word * 64;
                bits = self.0.get(next_word).copied().unwrap_or(0);
                next_word += 1;
            }
            let bit = usize::try_from(bits.trailing_zeros()).ok()?;
            bits &= bits - 1;
            let index = base + bit;
            (index < len).then_some(index)
        })
    }
}

pub(super) struct Policy {
    rules: Vec<(Wired, RuleGuard)>,
    request_masks: Vec<FactMask>,
    candidate_masks: Vec<FactMask>,
    used_request_facts: u64,
    used_candidate_facts: u64,
    has_experiments: bool,
    user_only: bool,
    hydrators: Hydrators,
}

impl Policy {
    #[cfg(test)]
    pub(super) fn new(rules: Vec<(&'static str, Rule)>) -> Self {
        Self::gated(
            rules
                .into_iter()
                .map(|(name, rule)| (name, rule, None))
                .collect(),
        )
    }

                fn user(rules: Vec<Wired>) -> Self {
        let mut policy = Self::gated(rules);
        for ((name, rule, _), _) in &policy.rules {
            assert!(
                rule.is_user_only(),
                "{name} is wired in a user list but reads a post leaf or post-only action"
            );
        }
        policy.user_only = true;
        policy
    }

    #[expect(
        clippy::panic,
        reason = "invalid authored rules fail startup, before the service takes traffic"
    )]
    pub(super) fn gated(mut rules: Vec<Wired>) -> Self {
        if let Err(error) = rule::validate(rules.iter().map(|(_, rule, _)| rule)) {
            panic!("invalid rules: {error:?}");
        }
        rules.sort_by_key(|(_, rule, _)| Reverse(rule.action.kind().severity()));
        let mut runs: Vec<&'static str> = Vec::new();
        let mut run: Vec<&Rule> = Vec::new();
        for (name, rule, _) in &rules {
            if runs.last() != Some(name) {
                assert!(!runs.contains(name), "{name} is wired twice");
                runs.push(name);
                run.clear();
            }
            assert!(!run.contains(&rule), "{name} is wired twice");
            run.push(rule);
        }
        assert!(
            rules.len() <= MAX_POLICY_RULES,
            "policy has {} rules, exceeding ActiveRules capacity {MAX_POLICY_RULES}",
            rules.len()
        );
        let mut request_masks = Vec::with_capacity(rules.len());
        let mut candidate_masks = Vec::with_capacity(rules.len());
        let mut used_request_facts = 0u64;
        let mut used_candidate_facts = 0u64;
        let mut has_experiments = false;
        let mut hydrators = Hydrators::empty();
        let rules: Vec<(Wired, RuleGuard)> = rules
            .into_iter()
            .map(|wired| {
                let (req_mask, cand_mask, guard) = RuleGuard::compile(&wired.1);
                used_request_facts |= req_mask.mask;
                used_candidate_facts |= cand_mask.mask;
                has_experiments |= wired.2.is_some();
                hydrators = hydrators.union(guard.requirements);
                request_masks.push(req_mask);
                candidate_masks.push(cand_mask);
                (wired, guard)
            })
            .collect();
        Self {
            rules,
            request_masks,
            candidate_masks,
            used_request_facts,
            used_candidate_facts,
            has_experiments,
            user_only: false,
            hydrators,
        }
    }

    #[inline]
    fn active_rules(&self, request_facts: u64) -> ActiveRules {
        let mut active = ActiveRules::default();
        for (index, &req_mask) in self.request_masks.iter().enumerate() {
            if req_mask.matches(request_facts) {
                active.set(index);
            }
        }
        active
    }

    fn experiments(&self) -> ExperimentSet {
        self.rules
            .iter()
            .filter_map(|&((_, _, experiment), _)| experiment)
            .collect()
    }

    fn reads_no_other_viewer_labels(&self) -> bool {
        let mut read = Vec::new();
        for ((_, rule, _), _) in &self.rules {
            if rule.action.requirements().contains(Hydrator::ViewerLabels) {
                return false;
            }
            rule.leaves(&mut read);
        }
        read.into_iter()
            .filter(|leaf| leaf.requirements().contains(Hydrator::ViewerLabels))
            .all(|leaf| leaf == Predicate::Post(PostLeaf::ViewerAgeVerified))
    }

    fn viewer_labels_only_age_gate(&self) -> bool {
        self.hydrators.contains(Hydrator::ViewerLabels) && self.reads_no_other_viewer_labels()
    }

    fn reads_tweet_media_restrictions(&self) -> bool {
        let mut read = Vec::new();
        for rule in self.rules() {
            rule.leaves(&mut read);
        }
        read.into_iter()
            .any(|leaf| matches!(leaf, Predicate::Post(post) if post.reads_media_restrictions()))
    }

    pub(super) fn rules(&self) -> impl Iterator<Item = &Rule> {
        self.rules.iter().map(|((_, rule, _), _)| rule)
    }

    #[inline]
    fn fold_post(
        &self,
        viewer: &ViewerFeatures,
        candidate: &PostCandidate,
        placement: Placement,
        countries: ViewerCountryMatch,
        active: ActiveRules,
    ) -> Evaluation {
        let context = RuleContext::for_post(viewer, candidate, placement, countries);
        #[cfg(test)]
        let context = context.hydrated_by(self.hydrators);
        self.evaluate_with_active(&context, active)
    }

    #[cfg(test)]
    fn fold_post_uncompiled(
        &self,
        viewer: &ViewerFeatures,
        candidate: &PostCandidate,
        placement: Placement,
        countries: ViewerCountryMatch,
    ) -> Evaluation {
        let context = RuleContext::for_post(viewer, candidate, placement, countries)
            .hydrated_by(self.hydrators);
        self.evaluate_uncompiled(&context)
    }

    fn rule_switches(&self) -> RuleSwitchSet {
        let mut read = Vec::new();
        for ((_, rule, _), _) in &self.rules {
            rule.leaves(&mut read);
        }
        read.into_iter()
            .filter_map(|leaf| {
                if let Predicate::User(UserLeaf::RuleSwitchEnabled(switch)) = leaf {
                    Some(switch)
                } else {
                    None
                }
            })
            .fold(RuleSwitchSet::NONE, RuleSwitchSet::with)
    }

    fn reads_client_capability(&self) -> bool {
        if self.hydrators.contains(Hydrator::CommunityViewerRemoved) {
            return true;
        }
        let mut read = Vec::new();
        for ((_, rule, _), _) in &self.rules {
            rule.leaves(&mut read);
        }
        read.into_iter().any(|leaf| {
            matches!(
                leaf,
                Predicate::User(UserLeaf::ClientHas(_) | UserLeaf::ClientVerifyBlurSupportIs(_))
            )
        })
    }

    #[cfg(test)]
    fn rule_names(&self) -> Vec<&'static str> {
        let mut names: Vec<&'static str> = self.rules.iter().map(|&((name, ..), _)| name).collect();
        names.dedup();
        names
    }

    #[cfg(test)]
    pub(super) fn evaluate(&self, context: &RuleContext<'_>) -> Evaluation {
        let req_facts = compiled::request_facts(
            context.viewer_raw(),
            context.countries(),
            self.used_request_facts,
        );
        let active = self.active_rules(req_facts);
        self.evaluate_with_active(context, active)
    }

    #[inline]
    fn evaluate_with_active(&self, context: &RuleContext<'_>, active: ActiveRules) -> Evaluation {
        let candidate_facts = if active.is_empty() && context.failed().is_empty() {
            0
        } else {
            compiled::candidate_facts(
                context.viewer_id(),
                context.author_raw(),
                context.edges_raw(),
                context.quote(),
                context.post_raw(),
                context.placement(),
                self.used_candidate_facts,
            )
        };
        let folded = fold_from(self, context, active, candidate_facts, Folded::default());
        finish(folded, context.failed())
    }

    #[cfg(test)]
    pub(super) fn evaluate_uncompiled(&self, context: &RuleContext<'_>) -> Evaluation {
        let folded = fold_uncompiled(self, context, Folded::default());
        finish(folded, context.failed())
    }
}

#[derive(Default)]
pub(super) struct Folded {
    decision: Decision,
    terminal: Option<Verdict>,
}

impl Folded {
    #[inline(always)]
    fn apply(
        &mut self,
        context: &RuleContext<'_>,
        wired: &Wired,
        kind: ActionKind,
        truth: Truth,
        no_experiments: bool,
    ) {
        if truth == Truth::False {
            return;
        }
        let (by, rule, _) = wired;
        let contribution = (truth.resolves_true() && !kind.suppressed_by(self.decision.filled()))
            .then(|| rule.action.complete(context))
            .flatten();
        if no_experiments {
            if let Some(verdict) = self
                .decision
                .step(rule.id, by, kind, truth, contribution)
                .terminal
            {
                self.terminal = Some(verdict);
            }
        } else {
            self.step_gated(context, wired, kind, truth, contribution);
        }
    }

    #[inline]
    fn step_gated(
        &mut self,
        context: &RuleContext<'_>,
        &(by, ref rule, experiment): &Wired,
        kind: ActionKind,
        truth: Truth,
        contribution: Option<Contribution>,
    ) {
        let skipped =
            experiment.is_some_and(|experiment| !context.experiments().applies(experiment));
        let mut discarded = skipped.then(|| self.decision.clone());
        let outcome = discarded.as_mut().unwrap_or(&mut self.decision).step(
            rule.id,
            by,
            kind,
            truth,
            contribution,
        );
        if let Some(experiment) = experiment
            && outcome.changed
        {
            context.experiments().expose(experiment);
        }
        if !skipped && let Some(verdict) = outcome.terminal {
            self.terminal = Some(verdict);
        }
    }
}

#[inline]
fn fold_from(
    policy: &Policy,
    context: &RuleContext<'_>,
    active: ActiveRules,
    candidate_facts: u64,
    mut folded: Folded,
) -> Folded {
    let failed = context.failed();
    let no_experiments = !policy.has_experiments;
    let author = context.author_raw();
    let post = context.post_raw();
    if failed.is_empty() {
        for index in active.iter_set(policy.rules.len()) {
            if folded.terminal.is_some() {
                return folded;
            }
            let Some(&cand_mask) = policy.candidate_masks.get(index) else {
                break;
            };
            if !cand_mask.matches(candidate_facts) {
                continue;
            }
            let Some((wired, guard)) = policy.rules.get(index) else {
                break;
            };
            if guard.kind.suppressed_by(folded.decision.filled())
                || guard.rejects_labels(author, post)
            {
                continue;
            }
            let truth = if guard.exact {
                Truth::True
            } else {
                observed::evaluate_rule(&wired.1, context)
            };
            folded.apply(context, wired, guard.kind, truth, no_experiments);
        }
        return folded;
    }

    for (index, &cand_mask) in policy.candidate_masks.iter().enumerate() {
        if folded.terminal.is_some() {
            break;
        }
        let Some((wired, guard)) = policy.rules.get(index) else {
            break;
        };
        let inputs_ok = failed.intersection(guard.requirements).is_empty();
        if inputs_ok
            && (!active.contains(index)
                || !cand_mask.matches(candidate_facts)
                || guard.rejects_labels(author, post))
        {
            continue;
        }
        let truth = if guard.exact && inputs_ok {
            Truth::True
        } else {
            observed::evaluate_rule(&wired.1, context)
        };
        folded.apply(context, wired, guard.kind, truth, no_experiments);
    }
    folded
}

#[cfg(test)]
fn fold_uncompiled(policy: &Policy, context: &RuleContext<'_>, mut folded: Folded) -> Folded {
    for (wired, guard) in &policy.rules {
        if folded.terminal.is_some() {
            break;
        }
        let rule = &wired.1;
        let truth = observed::evaluate_rule(rule, context);
        let contribution = truth
            .resolves_true()
            .then(|| rule.action.complete(context))
            .flatten();
        folded.step_gated(context, wired, guard.kind, truth, contribution);
    }
    folded
}

#[inline]
fn finish(Folded { decision, terminal }: Folded, failed: Hydrators) -> Evaluation {
    let admitted = decision.defaults;
    let verdict = match terminal {
        Some(verdict) => verdict,
        None => decision.finish(),
    };
    let fail_open_defaults = admitted.relied_on_by(&verdict);
    debug_assert!(
        !failed.is_empty() || fail_open_defaults.is_empty(),
        "a verdict over no failed node relies on no default"
    );
    if failed.has_must_have() {
        Evaluation::Partial {
            verdict,
            fail_open_defaults,
        }
    } else {
        debug_assert!(
            !fail_open_defaults.has_must_have(),
            "a complete verdict relies only on best-effort defaults"
        );
        Evaluation::Complete {
            verdict,
            fail_open_defaults,
        }
    }
}

struct StepOutcome {
    terminal: Option<Verdict>,
    changed: bool,
}

#[derive(Clone, Default)]
struct Decision {
    label_interstitial: Option<Decided<LabelInterstitial>>,
    media: Option<Decided<MediaRestriction>>,
    engagement: Option<Decided<LimitedEngagement>>,
    defaults: Defaults,
}

impl Decision {
    fn filled(&self) -> Filled {
        Filled {
            label_interstitial: self.label_interstitial.is_some(),
            media: self.media.is_some(),
            engagement: self.engagement.is_some(),
        }
    }

    #[inline]
    fn step(
        &mut self,
        id: RuleId,
        by: &'static str,
        kind: ActionKind,
        truth: Truth,
        contribution: Option<Contribution>,
    ) -> StepOutcome {
        let filled = self.filled();
        let mut changed = false;
        if let Truth::Unknown { failed, .. } = truth
            && kind.admits_defaults(filled)
        {
            self.defaults.admit(kind.bucket(), failed);
            changed = !failed.is_empty();
        }
        if !truth.resolves_true() || kind.suppressed_by(filled) {
            return StepOutcome {
                terminal: None,
                changed,
            };
        }
        let terminal = match contribution {
            None => None,
            Some(Contribution::Withholding(value)) => {
                changed = true;
                Some(Verdict::Withheld(Decided { value, id, by }))
            }
            Some(Contribution::Notice(value)) => {
                changed = true;
                Some(Verdict::Fosnr(Decided { value, id, by }))
            }
            Some(Contribution::LabelInterstitial(value)) => {
                self.label_interstitial = Some(Decided { value, id, by });
                changed = true;
                None
            }
            Some(Contribution::Media(value)) => {
                self.media = Some(Decided { value, id, by });
                changed = true;
                None
            }
            Some(Contribution::Engagement(reason)) => {
                match &mut self.engagement {
                    None => {
                        self.engagement = Some(Decided {
                            value: LimitedEngagement::new(reason),
                            id,
                            by,
                        });
                        changed = true;
                    }
                    Some(limit) => {
                        changed |= limit.value.add(reason);
                    }
                }
                None
            }
        };
        StepOutcome { terminal, changed }
    }

    fn finish(self) -> Verdict {
        Verdict::Shown {
            label_interstitial: self.label_interstitial,
            media: self.media,
            engagement: self.engagement,
        }
    }
}

struct Level {
    policy: Policy,
    plan: HydrationPlan,
    reads_client_capability: bool,
    rule_switches: RuleSwitchSet,
    experiments: ExperimentSet,
    post_kinds: Option<PostKinds>,
    recipient_posts: Option<RecipientPosts>,
}

struct PostKinds {
    policies: Vec<(NotificationKind, Policy)>,
    plan: HydrationPlan,
}

pub(crate) struct RecipientPosts {
    pub(crate) plan: HydrationPlan,
    retweet_source: Policy,
    pub(crate) retweet_sources_plan: HydrationPlan,
}

pub(crate) fn compile_safety_label_queries<'a>(
    rules: impl IntoIterator<Item = &'a Rule>,
) -> (SafetyLabelQuery, SafetyLabelQuery) {
    let mut tweet_labels = Vec::new();
    let mut tweet_metadata_labels = Vec::new();
    let mut reacted_labels = Vec::new();
    let mut leaves = Vec::new();
    for rule in rules {
        leaves.clear();
        rule.leaves(&mut leaves);
        for leaf in &leaves {
            match *leaf {
                Predicate::Post(PostLeaf::TweetHasLabel(label)) => tweet_labels.push(label),
                Predicate::Post(PostLeaf::ReactedToPostHasLabel(label)) => {
                    reacted_labels.push(label);
                }
                Predicate::User(_) | Predicate::Post(_) => {}
            }
        }
        rule.action
            .safety_label_reads(&mut tweet_labels, &mut tweet_metadata_labels);
    }
    (
        SafetyLabelQuery::compile(tweet_labels, tweet_metadata_labels),
        SafetyLabelQuery::compile(reacted_labels, []),
    )
}

fn compile_policy_safety_label_queries<'a>(
    policies: impl IntoIterator<Item = &'a Policy>,
) -> (SafetyLabelQuery, SafetyLabelQuery) {
    compile_safety_label_queries(policies.into_iter().flat_map(Policy::rules))
}

impl Level {
    fn new(level: SafetyLevel, policy: Policy) -> Self {
        let demand = compile_follows_demand(level.spec().rows(), &policy, None);
        let (tweet_labels, reacted_labels) = compile_policy_safety_label_queries([&policy]);
        let plan = HydrationPlan::new_with_demand(level, policy.hydrators, demand)
            .with_viewer_labels_only_age_gate(policy.viewer_labels_only_age_gate())
            .with_safety_labels(tweet_labels, reacted_labels);
        Self {
            reads_client_capability: policy.reads_client_capability(),
            rule_switches: policy.rule_switches(),
            experiments: policy.experiments(),
            policy,
            plan,
            post_kinds: None,
            recipient_posts: None,
        }
    }
}

impl RecipientPosts {
    fn new(level: SafetyLevel, retweet_source: Policy) -> Self {
        let demand = compile_follows_demand(RequestRows::Posts, &retweet_source, None);
        let (tweet_labels, reacted_labels) = compile_policy_safety_label_queries([&retweet_source]);
        Self {
            plan: HydrationPlan::with_rows(
                level,
                RequestRows::Posts,
                Hydrators::of(Hydrator::PureCore),
            ),
            retweet_sources_plan: HydrationPlan::with_rows_and_demand(
                level,
                RequestRows::Posts,
                retweet_source.hydrators,
                demand,
            )
            .with_safety_labels(tweet_labels, reacted_labels),
            retweet_source,
        }
    }
}

impl PostKinds {
    fn new(
        level: SafetyLevel,
        kinds: impl Iterator<Item = (NotificationKind, RuleGroups)>,
        names: &mut Vec<(RuleId, RuleAction, &'static str)>,
    ) -> Self {
        let policies: Vec<(NotificationKind, Policy)> = kinds
            .map(|(kind, rules)| (kind, named_policy(names, LevelRules::Post(rules))))
            .collect();
        let hydrators = policies
            .iter()
            .fold(Hydrators::empty(), |hydrators, (_, policy)| {
                hydrators.union(policy.hydrators)
            });
        let (tweet_labels, reacted_labels) =
            compile_policy_safety_label_queries(policies.iter().map(|(_, policy)| policy));
        Self {
            plan: HydrationPlan::with_rows(level, RequestRows::ActorPosts, hydrators)
                .with_safety_labels(tweet_labels, reacted_labels),
            policies,
        }
    }
}

pub struct RuleEngine {
    country_lists: Arc<CountryLists>,
    levels: Vec<Level>,
}

#[expect(
    clippy::panic,
    reason = "invalid authored rules fail startup, before the service takes traffic"
)]
fn interned_name(
    names: &mut Vec<(RuleId, RuleAction, &'static str)>,
    id: RuleId,
    action: &RuleAction,
) -> &'static str {
    if let Some(&(_, _, name)) = names
        .iter()
        .find(|(other_id, other_action, _)| *other_id == id && other_action == action)
    {
        return name;
    }
    let name: &'static str = rule_name(id, action).leak();
    if let Some((other_id, other_action, _)) = names.iter().find(|&&(_, _, other)| other == name) {
        panic!("{other_id:?} {other_action:?} and {id:?} {action:?} derive {name}");
    }
    names.push((id, *action, name));
    name
}

fn plans_from_its_rows(plan: &HydrationPlan) -> bool {
    match plan.rows() {
        RequestRows::Posts | RequestRows::ActorPosts => !plan.keys_a_node_only_user_rows_give(),
        RequestRows::Users => plan.keys_only_user_rows_or_viewer(),
    }
}

fn named_policy(names: &mut Vec<(RuleId, RuleAction, &'static str)>, rules: LevelRules) -> Policy {
    let rows = named_rows(names, &rules.rows());
    match rules {
        LevelRules::UserOnly(_) => Policy::user(rows),
        LevelRules::Post(_) => Policy::gated(rows),
    }
}

fn named_rows(names: &mut Vec<(RuleId, RuleAction, &'static str)>, rows: &[RuleRow]) -> Vec<Wired> {
    rows.iter()
        .map(|row| {
            let name = interned_name(names, row.rule.id, &row.rule.action);
            (name, *row.rule, row.experiment)
        })
        .collect()
}

pub(crate) struct Admitted<'a> {
    level: AdmittedLevel<'a>,
    hydration: &'a Hydration,
}

#[derive(Clone, Copy)]
struct AdmittedLevel<'a> {
    policy: &'a Policy,
    viewer: &'a ViewerFeatures,
    countries: ViewerCountryMatch,
    active: ActiveRules,
}

impl<'a> Admitted<'a> {
    pub(crate) fn post(&self, tweet_id: TweetId, placement: Placement) -> Option<AdmittedPost<'a>> {
        let candidate = self.hydration.tweet(tweet_id)?.candidate()?;
        Some(AdmittedPost {
            level: self.level,
            candidate,
            placement,
        })
    }

    pub(crate) fn quoted_author(
        &self,
        entry: QuoteEntry,
    ) -> Option<Result<AdmittedUser<'a>, Unresolved>> {
        let placement = Placement::InnerQuoted { outer: entry.outer };
        Some(
            self.hydration
                .quoted_author(entry, self.level.policy.hydrators)?
                .map(|author| self.level.admit_user(author, placement)),
        )
    }

    pub(crate) fn user(&self, id: AuthorId) -> Option<AdmittedUser<'a>> {
        let user = self
            .hydration
            .user_candidate(id, self.level.policy.hydrators)?;
        Some(self.level.admit_user(user, Placement::Standalone))
    }
}

impl<'a> AdmittedLevel<'a> {
    fn new(policy: &'a Policy, viewer: &'a ViewerFeatures, countries: ViewerCountryMatch) -> Self {
        let req_facts = compiled::request_facts(viewer, countries, policy.used_request_facts);
        Self {
            policy,
            viewer,
            countries,
            active: policy.active_rules(req_facts),
        }
    }

    fn admit_user(self, user: UserCandidate, placement: Placement) -> AdmittedUser<'a> {
        debug_assert!(
            self.policy.user_only,
            "user evaluation requires a user-only policy"
        );
        AdmittedUser {
            level: self,
            user,
            placement,
        }
    }
}

pub(crate) struct AdmittedPost<'a> {
    level: AdmittedLevel<'a>,
    candidate: &'a PostCandidate,
    placement: Placement,
}

impl AdmittedPost<'_> {
    pub(crate) fn evaluate(&self) -> Evaluation {
        self.level.policy.fold_post(
            self.level.viewer,
            self.candidate,
            self.placement,
            self.level.countries,
            self.level.active,
        )
    }
}

pub(crate) struct AdmittedUser<'a> {
    level: AdmittedLevel<'a>,
    user: UserCandidate,
    placement: Placement,
}

impl AdmittedUser<'_> {
    pub(crate) fn user_candidate(&self) -> &UserCandidate {
        &self.user
    }

    pub(crate) fn evaluate(&self) -> Evaluation {
        self.level
            .policy
            .evaluate_with_active(&self.user_context(), self.level.active)
    }

    #[cfg(test)]
    pub(crate) fn evaluate_uncompiled(&self) -> Evaluation {
        self.level.policy.evaluate_uncompiled(&self.user_context())
    }

    fn user_context(&self) -> RuleContext<'_> {
        let AdmittedLevel {
            viewer, countries, ..
        } = self.level;
        let context = RuleContext::for_user(viewer, &self.user, self.placement, countries);
        #[cfg(test)]
        let context = context.hydrated_by(self.level.policy.hydrators);
        context
    }
}

impl RuleEngine {
    #[cfg(test)]
    pub(crate) fn for_tests() -> Self {
        Self::with_country_lists(Arc::new(CountryLists::starting_at_default()))
    }

    #[cfg(test)]
    pub(crate) fn for_tests_with_tweet_core() -> Self {
        Self::for_tests().with_tweet_for_visibility_core(true)
    }

                            pub fn with_country_lists(country_lists: Arc<CountryLists>) -> Self {
        let mut names = Vec::new();
        let mut levels: Vec<Level> = SafetyLevel::VARIANTS
            .iter()
            .map(|&level| {
                let policy = named_policy(&mut names, level.spec().rules());
                let mut entry = Level::new(level, policy);
                assert!(
                    plans_from_its_rows(&entry.plan),
                    "{level:?} plans keys its request rows cannot give"
                );
                let mut kinds = level.post_kinds().peekable();
                if kinds.peek().is_some() {
                    let post_kinds = PostKinds::new(level, kinds, &mut names);
                    assert!(
                        plans_from_its_rows(&post_kinds.plan),
                        "{level:?} plans keys its actor post rows cannot give"
                    );
                    entry.reads_client_capability |= post_kinds
                        .policies
                        .iter()
                        .any(|(_, policy)| policy.reads_client_capability());
                    entry.rule_switches = post_kinds
                        .policies
                        .iter()
                        .fold(entry.rule_switches, |switches, (_, policy)| {
                            switches.union(policy.rule_switches())
                        });
                    entry.experiments = post_kinds
                        .policies
                        .iter()
                        .fold(entry.experiments, |experiments, (_, policy)| {
                            experiments.union(policy.experiments())
                        });
                    entry.post_kinds = Some(post_kinds);
                }
                if let Some(rules) = level.retweet_source_rules() {
                    let policy = named_policy(&mut names, LevelRules::Post(rules));
                    entry.reads_client_capability |= policy.reads_client_capability();
                    entry.rule_switches = entry.rule_switches.union(policy.rule_switches());
                    entry.experiments = entry.experiments.union(policy.experiments());
                    let recipient_posts = RecipientPosts::new(level, policy);
                    assert!(
                        plans_from_its_rows(&recipient_posts.retweet_sources_plan),
                        "{level:?} plans keys its retweet sources cannot give"
                    );
                    entry.recipient_posts = Some(recipient_posts);
                }
                entry
            })
            .collect();
        let quote_updates: Vec<(usize, bool, RuleSwitchSet, HydrationPlan)> = levels
            .get(SafetyLevel::QuotedTweetRules as usize)
            .map(|quoted| {
                let quoted_only_age_gate = quoted.policy.reads_no_other_viewer_labels();
                SafetyLevel::VARIANTS
                    .iter()
                    .zip(&levels)
                    .enumerate()
                    .filter(|&(_, (&level, _))| {
                        matches!(
                            level.spec().quote_entries(),
                            QuoteEntries::JudgedWithQuotePass { .. }
                        )
                    })
                    .map(|(index, (&level, entry))| {
                        let only_age_gate = entry
                            .policy
                            .hydrators
                            .union(quoted.policy.hydrators)
                            .contains(Hydrator::ViewerLabels)
                            && entry.policy.reads_no_other_viewer_labels()
                            && quoted_only_age_gate;
                        let demand = compile_follows_demand(
                            level.spec().rows(),
                            &entry.policy,
                            Some(&quoted.policy),
                        );
                        let (tweet_labels, reacted_labels) =
                            compile_policy_safety_label_queries([&entry.policy, &quoted.policy]);
                        let plan = HydrationPlan::with_quote_pass(
                            level,
                            entry.policy.hydrators,
                            quoted.policy.hydrators,
                            demand,
                        )
                        .with_viewer_labels_only_age_gate(only_age_gate)
                        .with_safety_labels(tweet_labels, reacted_labels);
                        assert!(
                            plans_from_its_rows(&plan),
                            "{level:?} plans keys its request rows cannot give"
                        );
                        (
                            index,
                            quoted.reads_client_capability,
                            quoted.rule_switches,
                            plan,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        for (index, quoted_reads_client, quoted_switches, plan) in quote_updates {
            if let Some(entry) = levels.get_mut(index) {
                entry.reads_client_capability |= quoted_reads_client;
                entry.rule_switches = entry.rule_switches.union(quoted_switches);
                entry.plan = plan;
            }
        }
        Self {
            country_lists,
            levels,
        }
    }

    pub(crate) fn with_tweet_for_visibility_core(mut self, enabled: bool) -> Self {
        if !enabled {
            return self;
        }
        let quoted_reads_restrictions = self
            .levels
            .get(SafetyLevel::QuotedTweetRules as usize)
            .is_some_and(|quoted| quoted.policy.reads_tweet_media_restrictions());
        for (&level, entry) in SafetyLevel::VARIANTS.iter().zip(&mut self.levels) {
            let quote_reads = matches!(
                level.spec().quote_entries(),
                QuoteEntries::JudgedWithQuotePass { .. }
            ) && quoted_reads_restrictions;
            if !entry.policy.reads_tweet_media_restrictions() && !quote_reads {
                entry.plan.enable_tweet_core();
            }
            if let Some(post_kinds) = entry.post_kinds.as_mut().filter(|pk| {
                !pk.policies
                    .iter()
                    .any(|(_, p)| p.reads_tweet_media_restrictions())
            }) {
                post_kinds.plan.enable_tweet_core();
            }
            if let Some(recipient_posts) = entry
                .recipient_posts
                .as_mut()
                .filter(|rp| !rp.retweet_source.reads_tweet_media_restrictions())
            {
                recipient_posts.retweet_sources_plan.enable_tweet_core();
            }
        }
        self
    }

                    pub(crate) fn admit<'a>(
        &'a self,
        level: SafetyLevel,
        hydration: &'a Hydration,
    ) -> Option<Admitted<'a>> {
        self.admit_under(self.policy(level), level, hydration)
    }

            pub(crate) fn admit_post_kind<'a>(
        &'a self,
        level: SafetyLevel,
        kind: NotificationKind,
        hydration: &'a Hydration,
    ) -> Option<Admitted<'a>> {
        self.admit_under(self.post_kind(level, kind)?, level, hydration)
    }

    fn post_kind(&self, level: SafetyLevel, kind: NotificationKind) -> Option<&Policy> {
        let post_kinds = self.level(level).post_kinds.as_ref()?;
        post_kinds
            .policies
            .iter()
            .find_map(|(judged, policy)| (*judged == kind).then_some(policy))
    }

    fn admit_under<'a>(
        &'a self,
        policy: &'a Policy,
        level: SafetyLevel,
        hydration: &'a Hydration,
    ) -> Option<Admitted<'a>> {
        let missing = Self::unplanned_inputs(policy, hydration);
        if !missing.is_empty() {
            warn!(
                ?missing,
                ?level,
                "hydration not admitted by its level's policy; failing its candidates"
            );
            return None;
        }
        let viewer = hydration.viewer();
        let countries = viewer_countries(viewer, &self.country_lists);
        Some(Admitted {
            level: AdmittedLevel::new(policy, viewer, countries),
            hydration,
        })
    }

    fn unplanned_inputs(policy: &Policy, hydration: &Hydration) -> Hydrators {
        let required = match hydration.viewer().viewer.user_id() {
            Some(_) => policy.hydrators,
            None => policy.hydrators.without_viewer(),
        };
        required.difference(hydration.planned())
    }

    #[cfg(test)]
    fn admit_user<'a>(
        &'a self,
        policy: &'a Policy,
        viewer: &'a ViewerFeatures,
        user: UserCandidate,
        placement: Placement,
    ) -> AdmittedUser<'a> {
        let countries = viewer_countries(viewer, &self.country_lists);
        AdmittedLevel::new(policy, viewer, countries).admit_user(user, placement)
    }

    #[cfg(test)]
    pub(crate) fn evaluate_uncompiled(
        &self,
        level: SafetyLevel,
        viewer: &ViewerFeatures,
        candidate: &PostCandidate,
        placement: Placement,
    ) -> Evaluation {
        let countries = viewer_countries(viewer, &self.country_lists);
        self.policy(level)
            .fold_post_uncompiled(viewer, candidate, placement, countries)
    }

    #[cfg(test)]
    pub(crate) fn evaluate_user_uncompiled(
        &self,
        level: SafetyLevel,
        viewer: &ViewerFeatures,
        user: &UserCandidate,
        placement: Placement,
    ) -> Evaluation {
        self.admit_user(self.policy(level), viewer, user.clone(), placement)
            .evaluate_uncompiled()
    }

    #[cfg(test)]
    pub(crate) fn evaluate(
        &self,
        level: SafetyLevel,
        viewer: &ViewerFeatures,
        candidate: &PostCandidate,
        placement: Placement,
    ) -> Evaluation {
        self.fold(self.policy(level), viewer, candidate, placement)
    }

    #[cfg(test)]
    pub(super) fn evaluate_judged(
        &self,
        level: SafetyLevel,
        judging: Judging,
        viewer: &ViewerFeatures,
        candidate: &PostCandidate,
        placement: Placement,
    ) -> Evaluation {
        let policy = self.judged_policy(level, judging);
        self.fold(policy, viewer, candidate, placement)
    }

    #[cfg(test)]
    pub(super) fn evaluate_judged_uncompiled(
        &self,
        level: SafetyLevel,
        judging: Judging,
        viewer: &ViewerFeatures,
        candidate: &PostCandidate,
        placement: Placement,
    ) -> Evaluation {
        let countries = viewer_countries(viewer, &self.country_lists);
        self.judged_policy(level, judging)
            .fold_post_uncompiled(viewer, candidate, placement, countries)
    }

    #[cfg(test)]
    fn judged_policy(&self, level: SafetyLevel, judging: Judging) -> &Policy {
        match judging {
            Judging::Level => Some(self.policy(level)),
            Judging::PostKind(kind) => self.post_kind(level, kind),
            Judging::RetweetSource => self
                .recipient_posts(level)
                .map(|posts| &posts.retweet_source),
        }
        .unwrap_or_else(|| panic!("{level:?} judges no {judging:?}"))
    }

    #[cfg(test)]
    fn fold(
        &self,
        policy: &Policy,
        viewer: &ViewerFeatures,
        candidate: &PostCandidate,
        placement: Placement,
    ) -> Evaluation {
        let countries = viewer_countries(viewer, &self.country_lists);
        let req_facts = compiled::request_facts(viewer, countries, policy.used_request_facts);
        let active = policy.active_rules(req_facts);
        policy.fold_post(viewer, candidate, placement, countries, active)
    }

    #[cfg(test)]
    pub(crate) fn evaluate_user(
        &self,
        level: SafetyLevel,
        viewer: &ViewerFeatures,
        user: &UserCandidate,
        placement: Placement,
    ) -> Evaluation {
        self.admit_user(self.policy(level), viewer, user.clone(), placement)
            .evaluate()
    }

    fn level(&self, level: SafetyLevel) -> &Level {
        #[expect(
            clippy::indexing_slicing,
            reason = "`levels` maps `SafetyLevel::VARIANTS`, which is in declaration order"
        )]
        let entry = &self.levels[level as usize];
        debug_assert_eq!(entry.plan.level(), level);
        entry
    }

    fn policy(&self, level: SafetyLevel) -> &Policy {
        &self.level(level).policy
    }

    pub(crate) fn country_lists(&self) -> &CountryLists {
        &self.country_lists
    }

    pub(crate) fn plan(&self, level: SafetyLevel) -> &HydrationPlan {
        &self.level(level).plan
    }

        pub(crate) fn post_kinds_plan(&self, level: SafetyLevel) -> Option<&HydrationPlan> {
        Some(&self.level(level).post_kinds.as_ref()?.plan)
    }

            pub(crate) fn recipient_posts(&self, level: SafetyLevel) -> Option<&RecipientPosts> {
        self.level(level).recipient_posts.as_ref()
    }

            pub(crate) fn admit_retweet_sources<'a>(
        &'a self,
        posts: &'a RecipientPosts,
        hydration: &'a Hydration,
    ) -> Option<Admitted<'a>> {
        self.admit_under(&posts.retweet_source, posts.plan.level(), hydration)
    }

        pub(crate) fn reads_client_capability(&self, level: SafetyLevel) -> bool {
        self.level(level).reads_client_capability
    }

            pub(crate) fn rule_switches(&self, level: SafetyLevel) -> RuleSwitchSet {
        self.level(level).rule_switches
    }

            pub(crate) fn experiments(&self, level: SafetyLevel) -> ExperimentSet {
        self.level(level).experiments
    }

    #[cfg(test)]
    pub(crate) fn wired_rule_names(&self, level: SafetyLevel) -> Vec<&'static str> {
        self.policy(level).rule_names()
    }

    #[cfg(test)]
    pub(super) fn judged_rule_names(
        &self,
        level: SafetyLevel,
        judging: Judging,
    ) -> Vec<&'static str> {
        self.judged_policy(level, judging).rule_names()
    }
}

#[cfg(test)]
pub(super) struct WiredRule<'a> {
    pub(super) name: &'static str,
    pub(super) action: &'a ActionSpec,
    pub(super) when: rule::RuleCond,
    pub(super) experiment: Option<Experiment>,
}

#[cfg(test)]
pub(super) type FoldOrder<'a> = Vec<WiredRule<'a>>;

#[cfg(test)]
fn fold_order(policy: &Policy) -> FoldOrder<'_> {
    policy
        .rules
        .iter()
        .map(|&((name, ref rule, experiment), _)| WiredRule {
            name,
            action: &rule.action,
            when: rule.when,
            experiment,
        })
        .collect()
}

#[cfg(test)]
impl RuleEngine {
    pub(super) fn judged_fold_order(&self, level: SafetyLevel, judging: Judging) -> FoldOrder<'_> {
        fold_order(self.judged_policy(level, judging))
    }

    pub(super) fn with_level_for_tests(
        level: SafetyLevel,
        rules: Vec<(&'static str, Rule)>,
    ) -> Self {
        let mut engine = Self::for_tests();
        engine.levels[level as usize] = Level::new(level, Policy::new(rules));
        engine
    }

    pub(crate) fn with_test_launch_spam_for_tests(level: SafetyLevel) -> Self {
        static TEST_LAUNCH_SPAM: Gated = Gated {
            experiment: Experiment::TestLaunch,
            rule: &SPAM_DROP_UNDESIRABLE,
        };
        let mut names = Vec::new();
        let rows = [TEST_LAUNCH_SPAM.row()];
        let mut engine = Self::for_tests();
        engine.levels[level as usize] =
            Level::new(level, Policy::gated(named_rows(&mut names, &rows)));
        engine
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydration::Hydrator;
    use crate::models::Withholding;
    use crate::models::{
        AuthorFeatures, ClientCapability, ClientSwitch, DropReason, NsfwViewerDropReason,
        RequestFacts, SafetyLabelType, VerifyBlurSupport, ViewerAge, ViewerProfile,
    };
    use crate::rules::fixtures::{
        CandidateBuilder, VIEWER_ID, candidate, viewer, viewer_with_profile,
    };
    use crate::rules::rule_spec::truth_of;
    use crate::rules::test_context;

    #[test]
    fn refreshed_config_country_reaches_the_wired_rule() {
        let country_lists = Arc::new(CountryLists::starting_at_default());
        let rule_engine = RuleEngine::with_country_lists(Arc::clone(&country_lists));
        let candidate = candidate()
            .with_label(crate::models::SafetyLabelType::NSFW_HIGH_PRECISION)
            .with_media()
            .build();
        let viewer = ViewerFeatures {
            facts: RequestFacts::default().with_country("us"),
            ..viewer_with_profile(ViewerProfile {
                viewer_age: ViewerAge::NotStated,
                ..ViewerProfile::default()
            })
        };

        let verdict = rule_engine
            .evaluate(
                SafetyLevel::TimelineHome,
                &viewer,
                &candidate,
                Placement::Standalone,
            )
            .into_verdict();
        assert!(!matches!(verdict, Verdict::Withheld(_)));

        country_lists.refresh(
            &xai_feature_switches::FeatureSwitches::load_string(
                r#"
country_specific_nsfw_content_gating:
  parameters:
    country_specific_nsfw_content_gating_countries:
      type: array
      default:
      - "us"
"#,
            )
            .unwrap(),
        );
        let verdict = rule_engine
            .evaluate(
                SafetyLevel::TimelineHome,
                &viewer,
                &candidate,
                Placement::Standalone,
            )
            .into_verdict();
        assert!(matches!(
            verdict,
            Verdict::Withheld(Decided {
                value: Withholding::Drop(DropReason::NsfwViewer(
                    NsfwViewerDropReason::HasNoStatedAge
                )),
                id: RuleId::SensitiveViewerNoStatedAge,
                by: "sensitive_viewer_no_stated_age/drop",
            })
        ));
    }

    #[test]
    fn age_verification_tombstones_read_their_family_country_list() {
        let country_lists = Arc::new(CountryLists::starting_at_default());
        country_lists.refresh(
            &xai_feature_switches::FeatureSwitches::load_string(
                r#"
country_specific_nsfw_content_gating:
  parameters:
    country_specific_nsfw_content_gating_tombstone_countries:
      type: array
      default:
      - "us"
"#,
            )
            .unwrap(),
        );
        let rule_engine = RuleEngine::with_country_lists(country_lists);
        let viewer = ViewerFeatures {
            facts: RequestFacts::default()
                .with_country("us")
                .with_client(ClientCapability {
                    verify_blur_support: Some(VerifyBlurSupport::IosNeedsUpdate),
                    ..ClientCapability::DEFAULT
                        .with(ClientSwitch::ModernBlur)
                        .with(ClientSwitch::CommunityViewerRemovedLimits)
                        .with(ClientSwitch::GoreBlurIgnoresSettings)
                }),
            ..viewer(VIEWER_ID)
        };
        let nsfw_admin = AuthorFeatures {
            is_nsfw_admin: true,
            ..AuthorFeatures::default()
        };
        let withheld_by = |candidate: CandidateBuilder| match rule_engine
            .evaluate(
                SafetyLevel::TimelineHomeHydration,
                &viewer,
                &candidate.with_media().build(),
                Placement::Standalone,
            )
            .into_verdict()
        {
            Verdict::Withheld(Decided { by, .. }) => Some(by),
            Verdict::Fosnr(_) | Verdict::Shown { .. } => None,
        };
        let labeled = |label| candidate().with_label(label);
        assert_eq!(
            withheld_by(labeled(SafetyLabelType::NSFW_HIGH_PRECISION)),
            Some("nsfw_high_precision/tombstone/update_app_ios")
        );
        assert_eq!(
            withheld_by(labeled(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION)),
            Some("gore_and_violence_high_precision/tombstone/update_app_ios")
        );
        assert_eq!(
            withheld_by(candidate().with_author_features(nsfw_admin)),
            None
        );
        assert_eq!(withheld_by(labeled(SafetyLabelType::NSFW_CARD_IMAGE)), None);
    }

    #[test]
    fn each_level_plans_only_the_keys_its_request_rows_give() {
        use crate::hydration::RequestRows;
        let user_rows = |nodes| {
            HydrationPlan::with_rows(SafetyLevel::QuotedTweetRules, RequestRows::Users, nodes)
        };
        let user_and_viewer_keyed = Hydrators::of(Hydrator::ViewerSafety)
            .with(Hydrator::AuthorSafety)
            .with(Hydrator::Blocks);
        assert!(plans_from_its_rows(&user_rows(user_and_viewer_keyed)));
        for post_keyed in [
            Hydrator::Tweet,
            Hydrator::MuteRetweets,
            Hydrator::AuthorBlocksOuterAuthor,
        ] {
            let plan = user_rows(user_and_viewer_keyed.with(post_keyed));
            assert!(!plans_from_its_rows(&plan), "{post_keyed:?}");
        }
        let post_rows = |nodes| {
            HydrationPlan::with_rows(SafetyLevel::QuotedTweetRules, RequestRows::Posts, nodes)
        };
        assert!(plans_from_its_rows(&post_rows(user_and_viewer_keyed)));
        let actor_keyed = Hydrators::of(Hydrator::AuthorProfile)
            .with(Hydrator::AuthorConfirmedEmail)
            .with(Hydrator::AuthorVerifiedPhone);
        assert!(!plans_from_its_rows(&post_rows(
            user_and_viewer_keyed.with(Hydrator::AuthorProfile)
        )));
        assert!(plans_from_its_rows(&HydrationPlan::with_rows(
            SafetyLevel::NotificationsWriterV2,
            RequestRows::ActorPosts,
            user_and_viewer_keyed
                .union(actor_keyed)
                .with(Hydrator::Tweet),
        )));
    }

    #[test]
    #[should_panic(expected = "a rule reads Follows")]
    fn a_rule_reading_an_underived_hydrator_panics_in_tests() {
        let viewer = viewer(VIEWER_ID);
        let candidate = candidate().build();
        let context = test_context(&viewer, &candidate)
            .hydrated_by(Hydrators::all().without(Hydrator::Follows));
        truth_of(Predicate::User(UserLeaf::ViewerFollowsAuthor), &context);
    }

    mod engine {
        use super::super::*;
        use crate::hydration::Hydrator;
        use crate::models::Withholding;
        use crate::models::{
            DropReason, EdgeSet, LimitedEngagementReason, PostCandidate, RequestFacts,
            SafetyLabelType, TombstoneReason, ViewerFeatures,
        };
        use crate::rules::RequestExperiments;
        use crate::rules::fixtures::{VIEWER_ID, candidate, viewer};
        use crate::rules::rule_spec::leaves::*;
        use crate::rules::rule_spec::rule::Audience::Everyone;
        use crate::rules::rule_spec::rule::{NamedCond, RuleCond, all};
        use crate::rules::rule_spec::{
            ActionSpec, BlurReason, DropAs, ViewerInterstitialReason, blur, drop_post, limit,
            soft_intervention, viewer_interstitial,
        };
        use crate::rules::test_context;
        use xai_visibility_filtering::models::FilteredReason;
        use xai_x_thrift::action::AppealablePolicy;

        fn rule(when: RuleCond, action: ActionSpec) -> Rule {
            Rule {
                id: RuleId::FilterAll,
                audience: Everyone,
                when,
                action,
            }
        }

        fn always(name: &'static str, action: ActionSpec) -> (&'static str, Rule) {
            (name, rule(all![], action))
        }

        const NEVER: RuleCond = TweetCreatedAfter(u64::MAX).leaf();

        const DROP_SUSPENDED: ActionSpec = ActionSpec::Drop(DropAs::AuthorIsSuspended);
        const TOMBSTONE: ActionSpec = ActionSpec::Tombstone(TombstoneReason::LocalRegulations);
        const INTERSTITIAL_NSFW: ActionSpec = blur(BlurReason::Sensitive);
        const INTERSTITIAL_NUDITY: ActionSpec = blur(BlurReason::Nudity);

        fn context_inputs() -> (ViewerFeatures, PostCandidate) {
            (ViewerFeatures::default(), PostCandidate::default())
        }

        fn withheld(value: Withholding, by: &'static str) -> Verdict {
            Verdict::Withheld(Decided {
                value,
                id: RuleId::FilterAll,
                by,
            })
        }

        fn tombstone_first() -> Policy {
            Policy::new(vec![
                always("tombstone", TOMBSTONE),
                ("never", rule(NEVER, DROP_SUSPENDED)),
                always("drop", DROP_SUSPENDED),
                (
                    "after_drop",
                    rule(ViewerFollowsAuthor.leaf(), DROP_SUSPENDED),
                ),
            ])
        }

        #[test]
        fn the_most_severe_terminal_returns_before_later_rules() {
            let (viewer, candidate) = context_inputs();
            let context = test_context(&viewer, &candidate)
                .hydrated_by(Hydrators::all().without(Hydrator::Follows));

            assert_eq!(
                tombstone_first().evaluate(&context).into_verdict(),
                withheld(
                    Withholding::Drop(DropReason::Legacy(FilteredReason::AuthorIsSuspended)),
                    "drop"
                )
            );
        }

        #[test]
        #[should_panic(expected = "is wired twice")]
        fn an_identity_recurring_after_another_fails_construction() {
            Policy::new(vec![
                always("blur", INTERSTITIAL_NSFW),
                always("other_blur", INTERSTITIAL_NUDITY),
                always("blur", INTERSTITIAL_NSFW),
            ]);
        }

        #[test]
        #[should_panic(expected = "derive filter_all/interstitial")]
        fn two_identities_deriving_one_name_fail_construction() {
            let mut names = Vec::new();
            for reason in [
                ViewerInterstitialReason::ViewerBlocksAuthor,
                ViewerInterstitialReason::ViewerMutesAuthor,
            ] {
                let rule = rule(all![], viewer_interstitial(reason));
                interned_name(&mut names, rule.id, &rule.action);
            }
        }

        #[test]
        #[should_panic(expected = "is wired twice")]
        fn a_rule_repeated_within_its_run_fails_construction() {
            Policy::new(vec![
                always("blur", INTERSTITIAL_NSFW),
                always("blur", INTERSTITIAL_NSFW),
            ]);
        }

        fn follows_and_blocks_failed() -> (ViewerFeatures, PostCandidate) {
            let candidate = PostCandidate {
                failed: Hydrators::of(Hydrator::Follows).with(Hydrator::Blocks),
                ..Default::default()
            };
            (ViewerFeatures::default(), candidate)
        }

                const ARMS: [(Experiment, bool, bool); 4] = [
            (Experiment::TestLaunch, true, true),
            (Experiment::TestLaunch, false, false),
            (Experiment::TestHoldback, false, true),
            (Experiment::TestHoldback, true, false),
        ];

        fn in_arm(experiment: Experiment, on: bool) -> ViewerFeatures {
            let on = if on {
                ExperimentSet::NONE.with(experiment)
            } else {
                ExperimentSet::NONE
            };
            ViewerFeatures {
                facts: RequestFacts::default().with_experiments(RequestExperiments::resolved(on)),
                ..ViewerFeatures::default()
            }
        }

        #[test]
        fn a_policy_derives_its_rule_switches_and_reads_them_without_hydrators() {
            use crate::models::{RuleSwitch, RuleSwitchSet};

            const WHEN: RuleCond = all![UserLeaf::RuleSwitchEnabled(
                RuleSwitch::RegulatedGoodsGambling
            )];
            let policy = Policy::new(vec![("switched", rule(WHEN, DROP_SUSPENDED))]);
            assert_eq!(
                policy.rule_switches(),
                RuleSwitchSet::NONE.with(RuleSwitch::RegulatedGoodsGambling)
            );
            assert!(policy.hydrators.is_empty());

            let candidate = candidate().build();
            let with_switches = |switches| ViewerFeatures {
                facts: RequestFacts::default().with_rule_switches(switches),
                ..viewer(VIEWER_ID)
            };
            assert!(matches!(
                policy.evaluate(&test_context(
                    &with_switches(RuleSwitchSet::DEFAULT_ON),
                    &candidate
                )),
                Evaluation::Complete {
                    verdict: Verdict::Shown { .. },
                    ..
                }
            ));
            assert!(matches!(
                policy.evaluate(&test_context(
                    &with_switches(
                        RuleSwitchSet::DEFAULT_ON.with(RuleSwitch::RegulatedGoodsGambling)
                    ),
                    &candidate
                )),
                Evaluation::Complete {
                    verdict: Verdict::Withheld(_),
                    ..
                }
            ));
        }

        #[test]
        fn a_gated_row_folds_as_listed_in_the_arm_it_applies_to_and_as_absent_in_the_other() {
            let (_, candidate) = follows_and_blocks_failed();
            const WHENS: [RuleCond; 2] = [all![], ViewerFollowsAuthor.leaf()];
            for (index, when) in WHENS.into_iter().enumerate() {
                let listed = |experiment| {
                    Policy::gated(vec![
                        ("blur", rule(all![], INTERSTITIAL_NSFW), None),
                        ("gated", rule(when, DROP_SUSPENDED), experiment),
                    ])
                };
                for (experiment, on, applies) in ARMS {
                    let viewer = in_arm(experiment, on);
                    let context = test_context(&viewer, &candidate);
                    let expected = if applies {
                        listed(None)
                    } else {
                        Policy::new(vec![always("blur", INTERSTITIAL_NSFW)])
                    };
                    assert_eq!(
                        listed(Some(experiment)).evaluate(&context),
                        expected.evaluate(&context),
                        "when {index}, {experiment:?} on={on}"
                    );
                }
            }
        }

        #[test]
        fn a_request_is_exposed_in_either_arm_only_when_the_gated_row_would_change_its_result() {
            let (_, candidate) = follows_and_blocks_failed();
            let rows: [(RuleCond, ActionSpec, bool); 4] = [
                (all![], DROP_SUSPENDED, true),
                (NEVER, DROP_SUSPENDED, false),
                (ViewerFollowsAuthor.leaf(), DROP_SUSPENDED, true),
                (all![], INTERSTITIAL_NUDITY, false),
            ];
            for (index, (when, action, exposed)) in rows.into_iter().enumerate() {
                for (experiment, on, _) in ARMS {
                    let policy = Policy::gated(vec![
                        ("blur", rule(all![], INTERSTITIAL_NSFW), None),
                        ("gated", rule(when, action), Some(experiment)),
                    ]);
                    let case = format!("row {index}, {experiment:?} on={on}");
                    let served = in_arm(experiment, on);
                    let served_eval = policy.evaluate(&test_context(&served, &candidate));
                    assert_eq!(
                        served.facts.experiments().exposed().contains(experiment),
                        exposed,
                        "{case}"
                    );
                    let uncompiled = in_arm(experiment, on);
                    let uncompiled_eval =
                        policy.evaluate_uncompiled(&test_context(&uncompiled, &candidate));
                    assert_eq!(uncompiled_eval, served_eval, "{case}");
                    assert_eq!(
                        uncompiled
                            .facts
                            .experiments()
                            .exposed()
                            .contains(experiment),
                        exposed,
                        "{case}"
                    );
                }
            }

            let earlier_drop = rule(
                AuthorIsSuspended.leaf(),
                drop_post(DropAs::AuthorIsSuspended),
            );
            let gated_drop = rule(
                ViewerBlocksAuthor.leaf(),
                drop_post(DropAs::ViewerBlocksAuthor),
            );
            let gated_blur = rule(ViewerMutesAuthor.leaf(), blur(BlurReason::Sensitive));
            for experiment in [Experiment::TestLaunch, Experiment::TestHoldback] {
                let policy = Policy::gated(vec![
                    ("earlier_drop", earlier_drop, None),
                    ("gated_drop", gated_drop, Some(experiment)),
                    ("gated_blur", gated_blur, Some(experiment)),
                ]);
                for on in [ExperimentSet::NONE, ExperimentSet::NONE.with(experiment)] {
                    for suspended in [false, true] {
                        for blocks in [false, true] {
                            for mutes in [false, true] {
                                for failed in [
                                    Hydrators::empty(),
                                    Hydrators::of(Hydrator::Blocks),
                                    Hydrators::of(Hydrator::Mutes),
                                ] {
                                    let mut edges = EdgeSet::default();
                                    if blocks {
                                        edges = edges.with(Hydrator::Blocks);
                                    }
                                    if mutes {
                                        edges = edges.with(Hydrator::Mutes);
                                    }
                                    let mut candidate = self::candidate().build();
                                    candidate.author.features.is_suspended = suspended;
                                    candidate.edges = edges;
                                    candidate.failed = failed;
                                    let make_viewer = || ViewerFeatures {
                                        facts: RequestFacts::logged_in(VIEWER_ID)
                                            .with_experiments(RequestExperiments::resolved(on)),
                                        ..viewer(VIEWER_ID)
                                    };
                                    let served_viewer = make_viewer();
                                    let uncompiled_viewer = make_viewer();
                                    let served_ctx = test_context(&served_viewer, &candidate)
                                        .hydrated_by(policy.hydrators);
                                    let uncompiled_ctx =
                                        test_context(&uncompiled_viewer, &candidate)
                                            .hydrated_by(policy.hydrators);
                                    let served = policy.evaluate(&served_ctx);
                                    let uncompiled = policy.evaluate_uncompiled(&uncompiled_ctx);
                                    assert_eq!(
                                        uncompiled, served,
                                        "{experiment:?} {on:?} susp={suspended} blk={blocks} mute={mutes} failed={failed:?}"
                                    );
                                    assert_eq!(
                                        uncompiled_viewer.facts.experiments().exposed(),
                                        served_viewer.facts.experiments().exposed(),
                                        "exposure mismatch: {experiment:?} {on:?} susp={suspended} blk={blocks} mute={mutes} failed={failed:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn a_notice_relies_on_no_default_of_a_less_severe_limit() {
            let level = SafetyLevel::FilterAll;
            let rule_engine = RuleEngine::with_level_for_tests(
                level,
                vec![
                    (
                        "user_limit",
                        rule(
                            ViewerFollowsAuthor.leaf(),
                            limit(LimitedEngagementReason::ConversationControl),
                        ),
                    ),
                    (
                        "notice",
                        rule(
                            all![],
                            soft_intervention(
                                SafetyLabelType::FOSNR_ABUSE,
                                AppealablePolicy::ABUSE,
                                1,
                            ),
                        ),
                    ),
                ],
            );
            let follows = Hydrators::of(Hydrator::Follows);
            let mut candidate = candidate().build();
            candidate.failed = follows;
            let viewer = viewer(VIEWER_ID);
            let evaluation =
                rule_engine.evaluate(level, &viewer, &candidate, Placement::Standalone);
            assert_eq!(
                evaluation,
                rule_engine.evaluate_uncompiled(level, &viewer, &candidate, Placement::Standalone)
            );
            let Evaluation::Complete {
                verdict: Verdict::Fosnr(Decided { by: "notice", .. }),
                fail_open_defaults,
            } = evaluation
            else {
                panic!("the notice is the whole verdict: {evaluation:?}");
            };
            assert_eq!(fail_open_defaults, Hydrators::empty());
        }

        #[test]
        #[should_panic(expected = "invalid rules: ConflictingName(\"shared\")")]
        fn one_condition_name_defined_two_ways_fails_construction() {
            static FIRST_FOLLOWED: NamedCond = NamedCond {
                name: "shared",
                condition: ViewerFollowsAuthor.leaf(),
            };
            static SECOND_FOLLOWED: NamedCond = NamedCond {
                name: "shared",
                condition: ViewerFollowsAuthor.leaf(),
            };
            static SECOND_BLOCKED: NamedCond = NamedCond {
                name: "shared",
                condition: ViewerBlocksAuthor.leaf(),
            };
            let policy = |second: &'static NamedCond| {
                Policy::new(vec![
                    (
                        "first",
                        rule(
                            RuleCond::Named(&FIRST_FOLLOWED),
                            drop_post(DropAs::AuthorIsSuspended),
                        ),
                    ),
                    ("second", rule(RuleCond::Named(second), TOMBSTONE)),
                ])
            };
            policy(&SECOND_FOLLOWED);
            policy(&SECOND_BLOCKED);
        }
    }

    mod uniform {
        use super::super::*;
        use crate::clients::socialgraph_client::{EdgeQuery, Graph};
        use crate::hydration::fallback_cache::FallbackCaches;
        use crate::hydration::sources::{InMemorySources, Source};
        use crate::hydration::{HydrationRequest, Hydrator};
        use crate::metrics::{Endpoint, Metrics, RequestLevel};
        use crate::models::LimitedEngagementReason;
        use crate::models::{
            ClientCapability, RawCandidate, RequestFacts, RequestViewer, RetweetMerge,
            SafetyLabelType, TweetId,
        };
        use crate::rules::fixtures::{VIEWER_ID, allow, candidate, dropped, viewer};
        use crate::rules::rule_spec::leaves::*;
        use crate::rules::rule_spec::rule::{Audience, NamedCond, RuleCond, all, any};
        use crate::rules::rule_spec::{
            BlurReason, DropAs, appealable, blur, drop_post, limit, soft_intervention,
        };
        use crate::rules::test_context;
        use crate::rules::tweet_rules;
        use crate::scenario::{Scenario, raw};
        use Audience::{Everyone, NonAuthors};
        use xai_visibility_filtering::models::FilteredReason;
        use xai_x_thrift::action::AppealablePolicy;

        fn rule(audience: Audience, when: RuleCond, action: RuleAction) -> Rule {
            Rule {
                id: RuleId::FilterAll,
                audience,
                when,
                action,
            }
        }

        #[test]
        fn a_nested_not_evaluates_truths_and_fail_open_defaults() {
            static MUTED: NamedCond = NamedCond {
                name: "muted",
                condition: ViewerMutesAuthor.leaf(),
            };
            let nested = rule(
                NonAuthors,
                const {
                    RuleCond::Not(&any![
                        all![ViewerFollowsAuthor, ViewerBlocksAuthor],
                        RuleCond::Named(&MUTED)
                    ])
                },
                drop_post(DropAs::UnspecifiedReason),
            );
            let policy = Policy::new(vec![("nested", nested)]);
            let viewer = viewer(VIEWER_ID);
            let evaluate = |policy: &Policy, candidate: &PostCandidate| {
                let context = test_context(&viewer, candidate).hydrated_by(policy.hydrators);
                let served = policy.evaluate(&context);
                assert_eq!(served, policy.evaluate_uncompiled(&context));
                served
            };

            let followed = candidate()
                .with_edge(Hydrator::Follows)
                .with_edge(Hydrator::Blocks)
                .build();
            assert_eq!(evaluate(&policy, &followed), Evaluation::complete(allow()));

            let unfollowed = candidate().build();
            assert_eq!(
                evaluate(&policy, &unfollowed),
                Evaluation::complete(dropped(FilteredReason::UnspecifiedReason, "nested"))
            );

            let mut unknown = candidate().with_edge(Hydrator::Blocks).build();
            unknown.failed = Hydrators::of(Hydrator::Follows);
            assert_eq!(
                evaluate(&policy, &unknown),
                Evaluation::Complete {
                    verdict: dropped(FilteredReason::UnspecifiedReason, "nested"),
                    fail_open_defaults: unknown.failed,
                }
            );

            let double = rule(
                NonAuthors,
                const {
                    RuleCond::Not(&RuleCond::Not(&any![
                        all![ViewerMutesAuthor, ViewerBlocksAuthor],
                        ViewerFollowsAuthor
                    ]))
                },
                drop_post(DropAs::UnspecifiedReason),
            );
            let double = Policy::new(vec![("double", double)]);
            assert_eq!(
                evaluate(&double, &unknown),
                Evaluation::Complete {
                    verdict: allow(),
                    fail_open_defaults: unknown.failed,
                }
            );
        }

        #[tokio::test]
        async fn a_rule_input_adds_its_source_query_and_deleting_it_removes_the_query() {
            let run = |when: RuleCond, action: RuleAction| async move {
                let sources = InMemorySources::default().tweet(1, 10).authors(&[10]);
                let scenario = Scenario::new(sources, SafetyLevel::FilterAll).viewer(Some(50));
                let engine = RuleEngine::with_level_for_tests(
                    SafetyLevel::FilterAll,
                    vec![("rule", rule(Everyone, when, action))],
                );
                scenario.evaluate_with(engine, &[raw(1, None)]).await;
                scenario
            };
            let selects = |when: RuleCond| async move {
                run(when, drop_post(DropAs::UnspecifiedReason))
                    .await
                    .sources()
                    .selects()
            };
            let reads_labels = |action: RuleAction| async move {
                run(all![], action)
                    .await
                    .sources()
                    .calls()
                    .contains(&Source::SafetyLabels)
            };
            assert_eq!(
                selects(ViewerFollowsAuthor.leaf()).await,
                [vec![EdgeQuery::forward(Graph::Follows, vec![10])]]
            );
            assert_eq!(
                selects(const { any![ViewerFollowsAuthor, ViewerBlocksAuthor] }).await,
                [
                    vec![EdgeQuery::forward(Graph::Blocks, vec![10])],
                    vec![EdgeQuery::forward(Graph::Follows, vec![10])],
                ]
            );
            assert_eq!(selects(all![]).await, Vec::<Vec<EdgeQuery>>::new());
            assert!(
                reads_labels(soft_intervention(
                    SafetyLabelType::FOSNR_ABUSE,
                    AppealablePolicy::ABUSE,
                    1
                ))
                .await
            );
            assert!(!reads_labels(drop_post(DropAs::UnspecifiedReason)).await);
        }

        async fn hydrate(plan: &HydrationPlan) -> Hydration {
            let sources = InMemorySources::default().tweet(1, 10).authors(&[10]);
            let raw = vec![RawCandidate {
                tweet_id: TweetId(1),
                request_author_id: None,
            }];
            let caches = FallbackCaches::default();
            let metrics =
                Metrics::none().request(Endpoint::FilterTweets, RequestLevel::Named(plan.level()));
            let request = HydrationRequest::new(
                RequestFacts::new(
                    RequestViewer::new(Some(50), Some("us".into())),
                    ClientCapability::DEFAULT,
                ),
                raw,
                RetweetMerge::Unmerged,
                &caches,
                &metrics,
            );
            plan.hydrate(&sources, request).await
        }

        #[tokio::test]
        async fn admission_rejects_a_hydration_without_a_required_provider() {
            let rule_engine = RuleEngine::for_tests();
            let unplanned = hydrate(&HydrationPlan::new(
                SafetyLevel::TimelineHome,
                Hydrators::empty(),
            ))
            .await;
            assert!(
                unplanned
                    .tweet(TweetId(1))
                    .and_then(|tweet| tweet.candidate())
                    .is_some()
            );
            assert!(
                rule_engine
                    .admit(SafetyLevel::TimelineHome, &unplanned)
                    .is_none()
            );
            let missing = RuleEngine::unplanned_inputs(
                rule_engine.policy(SafetyLevel::TimelineHome),
                &unplanned,
            );
            assert!(
                missing.contains(Hydrator::Follows) && missing.contains(Hydrator::AuthorSafety),
                "{missing:?}"
            );

            let planned = hydrate(rule_engine.plan(SafetyLevel::TimelineHome)).await;
            assert!(
                rule_engine
                    .admit(SafetyLevel::TimelineHome, &planned)
                    .is_some()
            );

            let rules = vec![
                (
                    "terminal",
                    rule(Everyone, all![], drop_post(DropAs::UnspecifiedReason)),
                ),
                (
                    "later",
                    rule(
                        Everyone,
                        ViewerFollowsAuthor.leaf(),
                        drop_post(DropAs::AuthorIsProtected),
                    ),
                ),
            ];
            let rule_engine = RuleEngine::with_level_for_tests(SafetyLevel::FilterAll, rules);
            let unplanned = hydrate(&HydrationPlan::new(
                SafetyLevel::FilterAll,
                Hydrators::empty(),
            ))
            .await;
            assert!(
                rule_engine
                    .admit(SafetyLevel::FilterAll, &unplanned)
                    .is_none()
            );
            assert_eq!(
                RuleEngine::unplanned_inputs(
                    rule_engine.policy(SafetyLevel::FilterAll),
                    &unplanned
                ),
                Hydrators::of(Hydrator::Follows)
            );
            let planned = hydrate(rule_engine.plan(SafetyLevel::FilterAll)).await;
            assert!(
                rule_engine
                    .admit(SafetyLevel::FilterAll, &planned)
                    .is_some()
            );
        }

        #[test]
        fn serving_keeps_earlier_media_and_combines_distinct_engagement_reasons() {
            let always = |name, action| (name, rule(Everyone, all![], action));
            let nudity = blur(BlurReason::Nudity);
            let notice =
                soft_intervention(SafetyLabelType::FOSNR_ABUSE, AppealablePolicy::ABUSE, 1);
            let policy = Policy::new(vec![
                always("first", blur(BlurReason::Sensitive)),
                always("suppressed", nudity),
                always("notice", notice),
                always(
                    "filled",
                    limit(LimitedEngagementReason::ConversationControl),
                ),
                always("added", limit(LimitedEngagementReason::BlockedViewer)),
                always(
                    "duplicate",
                    limit(LimitedEngagementReason::ConversationControl),
                ),
            ]);
            let viewer = viewer(VIEWER_ID);
            let candidate = candidate().build();
            let context = test_context(&viewer, &candidate).hydrated_by(policy.hydrators);
            let served = policy.evaluate(&context);
            assert_eq!(served, policy.evaluate_uncompiled(&context));
            let Verdict::Shown {
                label_interstitial: None,
                media: Some(media),
                engagement: Some(engagement),
            } = served.into_verdict()
            else {
                panic!("the blur and the limits are shown without the notice");
            };
            assert_eq!((media.by, engagement.by), ("first", "filled"));
            assert_eq!(
                engagement.value.reasons().collect::<Vec<_>>(),
                [
                    LimitedEngagementReason::ConversationControl,
                    LimitedEngagementReason::BlockedViewer,
                ]
            );
        }

        #[test]
        fn serving_retains_only_the_defaults_each_opportunity_allows() {
            let viewer = viewer(VIEWER_ID);
            let mut unknown = candidate().build();
            unknown.failed = Hydrators::of(Hydrator::Follows);
            let follows = unknown.failed;
            let none = Hydrators::empty();
            let always = |name, action| (name, rule(Everyone, all![], action));
            let when_followed =
                |name, action| (name, rule(Everyone, ViewerFollowsAuthor.leaf(), action));
            let sensitive = || blur(BlurReason::Sensitive);
            let conversation = || limit(LimitedEngagementReason::ConversationControl);
            let notice =
                || soft_intervention(SafetyLabelType::FOSNR_ABUSE, AppealablePolicy::ABUSE, 1);
            let drop = || drop_post(DropAs::UnspecifiedReason);
            for (case, policy, retained) in [
                (
                    "a withholding before the decision",
                    Policy::new(vec![
                        when_followed("unknown", drop()),
                        always("decides", drop()),
                    ]),
                    follows,
                ),
                (
                    "an empty slot in a shown verdict",
                    Policy::new(vec![
                        when_followed("unknown", sensitive()),
                        always("limit", conversation()),
                    ]),
                    follows,
                ),
                (
                    "an empty slot under a notice",
                    Policy::new(vec![
                        when_followed("unknown", sensitive()),
                        always("notice", notice()),
                    ]),
                    follows,
                ),
                (
                    "a filled media slot",
                    Policy::new(vec![
                        always("blur", sensitive()),
                        when_followed("unknown", sensitive()),
                    ]),
                    none,
                ),
                (
                    "a filled media slot before a notice",
                    Policy::new(vec![
                        always("blur", sensitive()),
                        when_followed("unknown", notice()),
                    ]),
                    none,
                ),
                (
                    "a filled engagement slot",
                    Policy::new(vec![
                        always("limit", conversation()),
                        when_followed("unknown", conversation()),
                    ]),
                    none,
                ),
                (
                    "an empty slot listed ahead of a withholding",
                    Policy::new(vec![
                        when_followed("unknown", sensitive()),
                        always("decides", drop()),
                    ]),
                    none,
                ),
            ] {
                let context = test_context(&viewer, &unknown).hydrated_by(policy.hydrators);
                let served = policy.evaluate(&context);
                assert_eq!(served, policy.evaluate_uncompiled(&context), "{case}");
                assert_eq!(served.fail_open_defaults(), retained, "{case}");
            }
        }

        #[test]
        fn serving_keeps_absorbed_unknowns_out_of_the_defaults() {
            let viewer = viewer(VIEWER_ID);
            let mut unknown = candidate().build();
            unknown.failed = Hydrators::of(Hydrator::Follows);
            let policy = Policy::new(vec![
                (
                    "absorbed_by_false",
                    rule(
                        Everyone,
                        const { all![any![], ViewerFollowsAuthor] },
                        drop_post(DropAs::AuthorIsProtected),
                    ),
                ),
                (
                    "absorbed_by_true",
                    rule(
                        Everyone,
                        const { any![all![], ViewerFollowsAuthor] },
                        blur(BlurReason::Sensitive),
                    ),
                ),
            ]);
            let context = test_context(&viewer, &unknown).hydrated_by(policy.hydrators);
            let served = policy.evaluate(&context);
            assert_eq!(served, policy.evaluate_uncompiled(&context));
            assert_eq!(served.fail_open_defaults(), Hydrators::empty());

            let negated = Policy::new(vec![(
                "negated_unknown",
                rule(
                    Everyone,
                    const { RuleCond::Not(&ViewerFollowsAuthor.leaf()) },
                    drop_post(DropAs::AuthorIsSuspended),
                ),
            )]);
            let context = test_context(&viewer, &unknown).hydrated_by(negated.hydrators);
            let served = negated.evaluate(&context);
            assert_eq!(served, negated.evaluate_uncompiled(&context));
            assert_eq!(
                served,
                Evaluation::Complete {
                    verdict: dropped(FilteredReason::AuthorIsSuspended, "negated_unknown"),
                    fail_open_defaults: unknown.failed,
                }
            );
        }

        #[test]
        fn an_appeal_without_an_eligible_label_falls_through_to_the_next_rule() {
            let policy = Policy::new(vec![
                (
                    "appeal",
                    rule(
                        Everyone,
                        all![],
                        appealable(&tweet_rules::FOSNR_AUTHOR_VIOLATIONS),
                    ),
                ),
                (
                    "decides",
                    rule(Everyone, all![], drop_post(DropAs::UnspecifiedReason)),
                ),
            ]);
            let viewer = viewer(VIEWER_ID);
            let candidate = candidate().build();
            let context = test_context(&viewer, &candidate).hydrated_by(policy.hydrators);
            let expected =
                Evaluation::complete(dropped(FilteredReason::UnspecifiedReason, "decides"));
            assert_eq!(policy.evaluate(&context), expected);
            assert_eq!(policy.evaluate_uncompiled(&context), expected);
        }

        #[test]
        #[should_panic(expected = "invalid rules: Cycle")]
        fn a_cyclic_policy_fails_construction() {
            static CYCLE: RuleCond = RuleCond::Not(&CYCLE);
            Policy::new(vec![(
                "cyclic",
                rule(Everyone, CYCLE, drop_post(DropAs::UnspecifiedReason)),
            )]);
        }

        #[test]
        #[should_panic(expected = "wired in a user list but reads a post leaf or post-only action")]
        fn a_user_policy_rejects_a_post_leaf() {
            const WHEN: RuleCond = all![TweetIsRetweet];
            Policy::user(vec![(
                "bad_user_rule",
                rule(Everyone, WHEN, drop_post(DropAs::UnspecifiedReason)),
                None,
            )]);
        }

        #[test]
        #[should_panic(expected = "wired in a user list but reads a post leaf or post-only action")]
        fn a_user_policy_rejects_a_post_only_action() {
            use crate::rules::rule_spec::{LabelInterstitialSpec, label_interstitial};
            Policy::user(vec![(
                "bad_user_action",
                rule(
                    Everyone,
                    all![],
                    label_interstitial(LabelInterstitialSpec::EmergencyDynamic),
                ),
                None,
            )]);
        }

        #[test]
        #[should_panic(expected = "without declaring it in requirements()")]
        fn narrow_rejects_an_undeclared_hydrator_read() {
            let viewer = ViewerFeatures::default();
            let candidate = PostCandidate::default();
            let context = test_context(&viewer, &candidate).hydrated_by(Hydrators::all());
            let narrowed = context.narrow(Hydrators::empty());
            let _ = narrowed.post(Hydrator::Tweet);
        }
    }
}
