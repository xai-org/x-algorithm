use crate::clients::socialgraph_client::{EdgeDirection, Graph};
use crate::hydration::demand::EdgeDemand;
use crate::hydration::fetcher::FetcherId;
use crate::hydration::hydrator::{Edge, NodeSpec, Part, RequestRows};
use crate::hydration::inventory::{Stake, Tier};
use crate::hydration::relation::Relation;
use crate::hydration::sources::Source;
use crate::hydration::{BEST_EFFORT_HYDRATION_TIMEOUT, HYDRATION_TIMEOUT, Hydrator, Hydrators};
use crate::models::{SafetyLabelMap, SafetyLabelType};
use crate::rules::{Rpc, SafetyLevel};
use std::fmt;
use std::iter;
use std::time::Duration;
use strum::VariantArray;
use xai_core_entities::gizmoduck_client::QueryFields;
use xai_visibility_common::safety_label_wire::MAX_PRESENCE_LABEL_TYPES;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SafetyLabelQuery {
    label_types: Vec<i32>,
    metadata_trigger_mask: u64,
}

impl SafetyLabelQuery {
    #[cfg(test)]
    pub(crate) fn empty() -> &'static Self {
        static EMPTY: SafetyLabelQuery = SafetyLabelQuery {
            label_types: Vec::new(),
            metadata_trigger_mask: 0,
        };
        &EMPTY
    }

    pub(crate) fn compile(
        labels: impl IntoIterator<Item = SafetyLabelType>,
        metadata_labels: impl IntoIterator<Item = SafetyLabelType>,
    ) -> Self {
        let metadata: Vec<i32> = metadata_labels.into_iter().map(|lt| lt.0).collect();
        let mut label_types: Vec<i32> = labels
            .into_iter()
            .map(|lt| lt.0)
            .chain(metadata.iter().copied())
            .collect();
        label_types.sort_unstable();
        label_types.dedup();
        assert!(
            label_types.len() <= MAX_PRESENCE_LABEL_TYPES,
            "safety label plan requires {} labels, exceeding GetSafetyLabelPresence limit of {MAX_PRESENCE_LABEL_TYPES}",
            label_types.len()
        );
        let mut metadata_trigger_mask = 0u64;
        for (bit, &wire_id) in label_types.iter().enumerate() {
            if metadata.contains(&wire_id)
                && let Ok(shift) = u32::try_from(bit)
            {
                metadata_trigger_mask |= 1u64 << shift;
            }
        }
        Self {
            label_types,
            metadata_trigger_mask,
        }
    }

    pub(crate) fn label_types(&self) -> &[i32] {
        &self.label_types
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.label_types.is_empty()
    }

    #[inline]
    pub(crate) const fn needs_metadata(&self, mask: u64) -> bool {
        (mask & self.metadata_trigger_mask) != 0
    }

    #[inline]
    pub(crate) fn decode_presence(&self, mask: u64) -> SafetyLabelMap {
        SafetyLabelMap::from_mask(mask, &self.label_types)
    }

    #[cfg(test)]
    pub(crate) const fn metadata_trigger_mask(&self) -> u64 {
        self.metadata_trigger_mask
    }
}

pub(crate) struct HydrationPlan {
    level: SafetyLevel,
    rows: RequestRows,
    groups: Vec<Group>,
    edge_ceilings: Vec<(FetcherId, Edge, Duration)>,
    nodes: Hydrators,
    quote_only: Hydrators,
    logged_out_nodes: Hydrators,
    deciding_existence: Hydrators,
    viewer_labels_only_age_gate: bool,
    use_tweet_core: bool,
    follows_demand: Option<EdgeDemand>,
}

pub(super) struct Group {
    pub(super) position: usize,
    pub(super) fetcher: FetcherId,
    pub(super) input: Option<Hydrator>,
    pub(super) nodes: Hydrators,
    label: (&'static str, &'static str),
    ceiling: Duration,
    edges: Vec<(Edge, Graph, EdgeDirection, Hydrators)>,
    fields: Vec<QueryFields>,
    fields_without_labels: Vec<QueryFields>,
    safety_labels: SafetyLabelQuery,
    readers: Vec<usize>,
}

impl HydrationPlan {
    #[cfg(test)]
    pub(crate) fn new(level: SafetyLevel, hydrators: Hydrators) -> Self {
        Self::new_with_demand(level, hydrators, None)
    }

    pub(crate) fn new_with_demand(
        level: SafetyLevel,
        hydrators: Hydrators,
        follows_demand: Option<EdgeDemand>,
    ) -> Self {
        let rows = level.spec().rows();
        Self::build(
            level,
            rows,
            with_tweet_state(level, rows, hydrators),
            Hydrators::empty(),
            follows_demand,
        )
    }

    pub(crate) fn with_quote_pass(
        level: SafetyLevel,
        hydrators: Hydrators,
        quote_hydrators: Hydrators,
        follows_demand: Option<EdgeDemand>,
    ) -> Self {
        let rows = level.spec().rows();
        let level_closed = with_tweet_state(level, rows, hydrators).closed(rows);
        let quote_closed = quote_hydrators.closed(rows);
        let quote_only = quote_closed.difference(level_closed);
        Self::build(
            level,
            rows,
            level_closed.union(quote_closed),
            quote_only,
            follows_demand,
        )
    }

    pub(crate) fn with_rows(level: SafetyLevel, rows: RequestRows, hydrators: Hydrators) -> Self {
        Self::with_rows_and_demand(level, rows, hydrators, None)
    }

    pub(crate) fn with_rows_and_demand(
        level: SafetyLevel,
        rows: RequestRows,
        hydrators: Hydrators,
        follows_demand: Option<EdgeDemand>,
    ) -> Self {
        Self::build(level, rows, hydrators, Hydrators::empty(), follows_demand)
    }

    fn build(
        level: SafetyLevel,
        rows: RequestRows,
        hydrators: Hydrators,
        quote_only: Hydrators,
        follows_demand: Option<EdgeDemand>,
    ) -> Self {
        let nodes = hydrators.closed(rows);
        let demand_of = |node: Hydrator| {
            follows_demand
                .as_ref()
                .filter(|_| node == Hydrator::Follows)
        };
        let spec_of =
            |node: Hydrator| node_spec_with(node, rows, quote_only, demand_of(node).is_some());
        let mut groups: Vec<Group> = Vec::new();
        for node in nodes.iter() {
            let spec = spec_of(node);
            let input = demand_of(node).map_or_else(|| node.input_at(rows), EdgeDemand::input);
            match groups.iter_mut().find(|group| {
                group.fetcher == spec.fetcher()
                    && group.input == input
                    && group.label == spec.label()
            }) {
                Some(group) => {
                    group.nodes = group.nodes.with(node);
                }
                None => groups.push(Group {
                    position: groups.len(),
                    fetcher: spec.fetcher(),
                    input,
                    nodes: Hydrators::of(node),
                    label: spec.label(),
                    ceiling: BEST_EFFORT_HYDRATION_TIMEOUT,
                    edges: Vec::new(),
                    fields: Vec::new(),
                    fields_without_labels: Vec::new(),
                    safety_labels: SafetyLabelQuery::default(),
                    readers: Vec::new(),
                }),
            }
        }
        for group in &mut groups {
            let has_must_have = group
                .nodes
                .iter()
                .any(|node| spec_of(node).stake().tier() == Tier::MustHave);
            group.ceiling = if has_must_have {
                HYDRATION_TIMEOUT
            } else {
                BEST_EFFORT_HYDRATION_TIMEOUT
            };
        }
        let reads: Vec<Hydrators> = groups
            .iter()
            .map(|group| {
                group.nodes.iter().fold(Hydrators::empty(), |reads, node| {
                    let node_reads =
                        demand_of(node).map_or_else(|| node.reads_at(rows), EdgeDemand::reads);
                    reads.union(node_reads)
                })
            })
            .collect();
        let readers: Vec<Vec<usize>> = groups
            .iter()
            .map(|landed| {
                reads
                    .iter()
                    .enumerate()
                    .filter(|(_, reads)| !reads.intersection(landed.nodes).is_empty())
                    .map(|(position, _)| position)
                    .collect()
            })
            .collect();
        let mut edge_ceilings: Vec<(FetcherId, Edge, Duration)> = Vec::new();
        for group in &groups {
            for edge in group.nodes.iter().filter_map(Hydrator::edge) {
                let ceiling = group.ceiling();
                match edge_ceilings
                    .iter_mut()
                    .find(|(fetcher, read, _)| *fetcher == group.fetcher && *read == edge)
                {
                    Some((.., longest)) => *longest = (*longest).max(ceiling),
                    None => edge_ceilings.push((group.fetcher, edge, ceiling)),
                }
            }
        }
        for (group, readers) in groups.iter_mut().zip(readers) {
            group.edges = edges(group.nodes);
            group.fields = fields(group.nodes);
            group.fields_without_labels = group
                .fields
                .iter()
                .copied()
                .filter(|&field| field != QueryFields::LABELS)
                .collect();
            group.readers = readers;
        }
        Self {
            level,
            rows,
            groups,
            edge_ceilings,
            nodes,
            quote_only,
            logged_out_nodes: nodes.without_viewer(),
            deciding_existence: nodes
                .iter()
                .filter(|node| spec_of(*node).stake() == Stake::Exists)
                .fold(Hydrators::empty(), Hydrators::with),
            viewer_labels_only_age_gate: false,
            use_tweet_core: false,
            follows_demand,
        }
    }

    pub(crate) fn with_viewer_labels_only_age_gate(mut self, only_age_gate: bool) -> Self {
        self.viewer_labels_only_age_gate = only_age_gate;
        self
    }

    pub(crate) fn with_safety_labels(
        mut self,
        tweet: SafetyLabelQuery,
        reacted_to: SafetyLabelQuery,
    ) -> Self {
        let (mut tweet, mut reacted_to) = (Some(tweet), Some(reacted_to));
        for group in &mut self.groups {
            if group.nodes.contains(Hydrator::TweetSafetyLabels) {
                if let Some(query) = tweet.take() {
                    group.safety_labels = query;
                }
            } else if group.nodes.contains(Hydrator::ReactedToPostSafetyLabels)
                && let Some(query) = reacted_to.take()
            {
                group.safety_labels = query;
            }
        }
        self.assert_safety_labels_configured();
        self
    }

    pub(crate) fn unconfigured_safety_label_group(&self) -> Option<(&'static str, &'static str)> {
        self.groups
            .iter()
            .find(|group| {
                (group.nodes.contains(Hydrator::TweetSafetyLabels)
                    || group.nodes.contains(Hydrator::ReactedToPostSafetyLabels))
                    && group.safety_labels.is_empty()
            })
            .map(Group::label)
    }

    pub(crate) fn assert_safety_labels_configured(&self) {
        let missing = self.unconfigured_safety_label_group();
        assert!(
            missing.is_none(),
            "{:?} {:?} plans safety labels without a non-empty SafetyLabelQuery",
            self.level,
            missing
        );
    }

    pub(crate) fn enable_tweet_core(&mut self) {
        if !self.nodes.contains(Hydrator::Tweet) {
            return;
        }
        self.use_tweet_core = true;
        let spec = self.node_spec(Hydrator::Tweet);
        for group in &mut self.groups {
            if group.nodes.contains(Hydrator::Tweet) {
                group.fetcher = spec.fetcher();
                group.label = spec.label();
            }
        }
    }

    pub(super) fn viewer_labels_only_age_gate(&self) -> bool {
        self.viewer_labels_only_age_gate
    }

    pub(crate) fn level(&self) -> SafetyLevel {
        self.level
    }

    pub(crate) fn rows(&self) -> RequestRows {
        self.rows
    }

    pub(crate) fn keys_only_user_rows_or_viewer(&self) -> bool {
        self.nodes
            .iter()
            .all(|node| node.spec_at(self.rows).keys_user_rows())
    }

    pub(crate) fn keys_a_node_only_user_rows_give(&self) -> bool {
        self.nodes
            .iter()
            .any(|node| node.spec_at(self.rows).keys_only_user_rows())
    }

    pub(super) fn reads_viewer_profile(&self) -> bool {
        !self
            .nodes
            .intersection(Hydrators::VIEWER_GIZMODUCK)
            .is_empty()
    }

    pub(super) fn reads_viewer_safety(&self) -> bool {
        self.nodes.contains(Hydrator::ViewerSafety)
    }

    pub(super) fn reads_age_verification(&self) -> bool {
        self.nodes.intersection(Hydrators::VIEWER_AGE_VERIFICATION)
            == Hydrators::VIEWER_AGE_VERIFICATION
    }

    pub(crate) fn reads_tweet(&self) -> bool {
        self.nodes.contains(Hydrator::Tweet)
    }

    pub(crate) fn uses_tweet_core(&self) -> bool {
        self.use_tweet_core
    }

    #[cfg(test)]
    pub(crate) fn safety_label_query(&self, node: Hydrator) -> Option<&SafetyLabelQuery> {
        self.groups
            .iter()
            .find(|group| group.nodes.contains(node))
            .map(Group::safety_labels)
    }

    #[cfg(test)]
    pub(crate) fn best_effort_flock_graphs(&self) -> Vec<Graph> {
        let mut candidates = Vec::new();
        let mut must_have = Vec::new();
        for group in &self.groups {
            let group_is_best_effort = group
                .nodes
                .iter()
                .all(|node| self.node_spec(node).stake().tier() == Tier::BestEffort);
            for &(_, graph, _, _) in &group.edges {
                if group_is_best_effort {
                    if !candidates.contains(&graph) {
                        candidates.push(graph);
                    }
                } else if !must_have.contains(&graph) {
                    must_have.push(graph);
                }
            }
        }
        candidates.retain(|graph| !must_have.contains(graph));
        candidates
    }

    pub(super) fn callable(&self, viewer_id: Option<u64>) -> Hydrators {
        match viewer_id {
            Some(_) => self.nodes,
            None => self.logged_out_nodes,
        }
    }

    pub(super) fn deciding_existence(&self) -> Hydrators {
        self.deciding_existence
    }

    pub(super) fn quote_only(&self) -> Hydrators {
        self.quote_only
    }

    pub(super) fn demand(&self, node: Hydrator) -> Option<&EdgeDemand> {
        self.follows_demand
            .as_ref()
            .filter(|_| node == Hydrator::Follows)
    }

    #[cfg(test)]
    pub(crate) fn follows_demand(&self) -> Option<&EdgeDemand> {
        self.follows_demand.as_ref()
    }

    pub(super) fn node_spec(&self, node: Hydrator) -> NodeSpec {
        let mut spec = node_spec_with(
            node,
            self.rows,
            self.quote_only,
            self.demand(node).is_some(),
        );
        if self.use_tweet_core && node == Hydrator::Tweet {
            spec.part = Part::Column(Source::TesTweetForVisibilityCore);
            spec.call = "tweet_for_visibility_core";
        }
        spec
    }

    pub(super) fn node_input(&self, node: Hydrator) -> Option<Hydrator> {
        self.demand(node)
            .map_or_else(|| node.input_at(self.rows), EdgeDemand::input)
    }

    #[cfg(test)]
    fn node_reads(&self, node: Hydrator) -> Hydrators {
        self.demand(node)
            .map_or_else(|| node.reads_at(self.rows), EdgeDemand::reads)
    }

    pub(super) fn groups(&self) -> impl Iterator<Item = &Group> {
        self.groups.iter()
    }

    pub(super) fn inputless(&self) -> impl Iterator<Item = &Group> {
        self.groups.iter().filter(|group| group.input.is_none())
    }

    fn relations(&self) -> impl Iterator<Item = Relation> + '_ {
        Relation::VARIANTS.iter().copied().filter(|&relation| {
            if relation.is_judged() {
                (self.level.is_carried_by(Rpc::EvaluateTweets)
                    || self.level.is_carried_by(Rpc::FilterSearch))
                    && !self.nodes.intersection(relation.reads()).is_empty()
            } else {
                relation.is_read_by(self.nodes)
            }
        })
    }

    pub(super) fn readers<'p, 'g>(
        &'p self,
        landed: &'g Group,
    ) -> impl Iterator<Item = &'p Group> + use<'p, 'g> {
        landed
            .readers
            .iter()
            .filter_map(|&position| self.groups.get(position))
    }

    pub(super) fn call_deadline(
        &self,
        group: &Group,
        claimed_edges: impl Iterator<Item = Edge>,
    ) -> Duration {
        claimed_edges
            .filter_map(|edge| {
                self.edge_ceilings
                    .iter()
                    .find(|&&(fetcher, read, _)| fetcher == group.fetcher && read == edge)
                    .map(|&(.., ceiling)| ceiling)
            })
            .fold(group.ceiling(), Duration::max)
    }
}

impl Group {
    pub(super) fn ceiling(&self) -> Duration {
        self.ceiling
    }

    pub(super) fn label(&self) -> (&'static str, &'static str) {
        self.label
    }

    pub(super) fn fields(&self) -> &[QueryFields] {
        &self.fields
    }

    pub(super) fn fields_without_labels(&self) -> &[QueryFields] {
        &self.fields_without_labels
    }

    pub(super) fn safety_labels(&self) -> &SafetyLabelQuery {
        &self.safety_labels
    }

    pub(super) fn edges(&self) -> &[(Edge, Graph, EdgeDirection, Hydrators)] {
        &self.edges
    }
}

fn node_spec_with(
    node: Hydrator,
    rows: RequestRows,
    quote_only: Hydrators,
    has_demand: bool,
) -> NodeSpec {
    const FOLLOWS_ON_DEMAND: &str = "follows_on_demand";
    let mut spec = node.spec_for(rows, quote_only);
    if has_demand {
        spec.call = FOLLOWS_ON_DEMAND;
    }
    spec
}

fn with_tweet_state(level: SafetyLevel, rows: RequestRows, hydrators: Hydrators) -> Hydrators {
    let asks_tweet_state = level.is_carried_by(Rpc::EvaluateTweets)
        && hydrators.closed(rows).contains(Hydrator::Tweet);
    if asks_tweet_state {
        hydrators.with(Hydrator::TweetState)
    } else {
        hydrators
    }
}

fn fields(nodes: Hydrators) -> Vec<QueryFields> {
    let mut fields = Vec::new();
    for node in nodes.iter() {
        if let Part::Fields(_, node_fields) = node.spec().part {
            for field in node_fields {
                if !fields.contains(field) {
                    fields.push(*field);
                }
            }
        }
    }
    fields
}

fn edges(nodes: Hydrators) -> Vec<(Edge, Graph, EdgeDirection, Hydrators)> {
    let mut edges: Vec<(Edge, Graph, EdgeDirection, Hydrators)> = Vec::new();
    for node in nodes.iter() {
        let Some(edge) = node.edge() else {
            continue;
        };
        let Some((graph, direction)) = edge.flock() else {
            continue;
        };
        match edges.iter_mut().find(|(queried, ..)| *queried == edge) {
            Some((.., nodes)) => *nodes = nodes.with(node),
            None => edges.push((edge, graph, direction, Hydrators::of(node))),
        }
    }
    edges
}

fn direction_label(direction: EdgeDirection) -> &'static str {
    match direction {
        EdgeDirection::Forward => "fwd",
        EdgeDirection::Reverse => "rev",
    }
}

impl fmt::Display for HydrationPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows = match self.rows {
            RequestRows::ActorPosts => " actor post rows",
            RequestRows::Posts if self.level.spec().rows() != RequestRows::Posts => " post rows",
            RequestRows::Posts | RequestRows::Users => "",
        };
        writeln!(
            f,
            "{}{rows}: {} calls",
            <&str>::from(self.level),
            self.groups.len()
        )?;
        for group in &self.groups {
            let (backend, call) = group.label();
            let after = group.input.map_or("-", <&str>::from);
            let nodes: Vec<&str> = group.nodes.iter().map(<&str>::from).collect();
            write!(
                f,
                "{backend}/{call} after: {after} nodes: {}",
                nodes.join(",")
            )?;
            let fields = group.fields();
            if !fields.is_empty() {
                let fields: Vec<String> = fields.iter().map(|field| format!("{field:?}")).collect();
                write!(f, " fields: {}", fields.join("|"))?;
            }
            let safety_labels = group.safety_labels();
            if !safety_labels.label_types().is_empty() {
                let metadata_count = safety_labels.metadata_trigger_mask.count_ones();
                if metadata_count > 0 {
                    write!(
                        f,
                        " labels: {} (metadata: {metadata_count})",
                        safety_labels.label_types().len()
                    )?;
                } else {
                    write!(f, " labels: {}", safety_labels.label_types().len())?;
                }
            }
            for &(_, graph, direction, nodes) in group.edges() {
                let direction = direction_label(direction);
                let keys: Vec<String> = nodes
                    .iter()
                    .map(|node| {
                        self.demand(node).map_or_else(
                            || {
                                node.spec_for(self.rows, self.quote_only)
                                    .key_label
                                    .to_owned()
                            },
                            ToString::to_string,
                        )
                    })
                    .collect();
                write!(
                    f,
                    " {}-{direction}[{}]",
                    <&str>::from(graph),
                    keys.join(",")
                )?;
            }
            if group.nodes.iter().all(Hydrator::needs_viewer) {
                f.write_str(" (skipped logged out)")?;
            }
            if group.ceiling() != HYDRATION_TIMEOUT {
                write!(f, " timeout: {:?}", group.ceiling())?;
            }
            for &(edge, graph, direction, _) in group.edges() {
                let deadline = self.call_deadline(group, iter::once(edge));
                if deadline > group.ceiling() {
                    let graph: &str = graph.into();
                    write!(
                        f,
                        " call: {deadline:?} on {graph}-{}",
                        direction_label(direction)
                    )?;
                }
            }
            writeln!(f)?;
        }
        for relation in self.relations() {
            writeln!(f, "{relation}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Group, HydrationPlan, RequestRows};
    use crate::hydration::Hydrators;
    use crate::rules::{RuleEngine, SafetyLevel};
    use strum::VariantArray;

    fn level_plans(
        engine: &RuleEngine,
        level: SafetyLevel,
    ) -> impl Iterator<Item = &HydrationPlan> {
        std::iter::once(engine.plan(level))
            .chain(engine.post_kinds_plan(level))
            .chain(
                engine
                    .recipient_posts(level)
                    .into_iter()
                    .flat_map(|posts| [&posts.plan, &posts.retweet_sources_plan]),
            )
    }

    #[test]
    fn each_level_plans_these_calls() {
        let engine = RuleEngine::for_tests();
        let plans: String = SafetyLevel::VARIANTS
            .iter()
            .flat_map(|&level| level_plans(&engine, level))
            .map(ToString::to_string)
            .collect();
        crate::pinned::assert_pinned("tests/fixtures/plans.txt", &plans);
    }

    #[test]
    fn every_node_of_a_call_carries_the_calls_label() {
        for rows in [
            RequestRows::Posts,
            RequestRows::Users,
            RequestRows::ActorPosts,
        ] {
            let plan = HydrationPlan::with_rows(SafetyLevel::FilterAll, rows, Hydrators::all());
            for group in plan.groups() {
                for node in group.nodes.iter() {
                    assert_eq!(
                        node.spec_at(rows).label(),
                        group.label(),
                        "{rows:?} {node:?}"
                    );
                }
            }
        }
        let engine = RuleEngine::for_tests();
        for &level in SafetyLevel::VARIANTS {
            for plan in level_plans(&engine, level) {
                for group in plan.groups() {
                    for node in group.nodes.iter() {
                        assert_eq!(
                            plan.node_spec(node).label(),
                            group.label(),
                            "{level:?} {node:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn no_two_calls_of_a_level_share_a_label() {
        let engine = RuleEngine::for_tests();
        let mut shared = Vec::new();
        for &level in SafetyLevel::VARIANTS {
            for plan in level_plans(&engine, level) {
                let labels: Vec<(&str, &str)> = plan.groups().map(Group::label).collect();
                for (position, &label) in labels.iter().enumerate() {
                    if labels[..position].contains(&label) {
                        shared.push((level, label));
                    }
                }
            }
        }
        assert!(shared.is_empty(), "{shared:?}");
    }

    #[test]
    fn groups_of_one_fetcher_claim_each_others_keys_only_through_a_flock_edge() {
        let engine = RuleEngine::for_tests();
        for &level in SafetyLevel::VARIANTS {
            for plan in level_plans(&engine, level) {
                let groups: Vec<_> = plan.groups().collect();
                for (position, group) in groups.iter().enumerate() {
                    for other in groups.iter().skip(position + 1) {
                        if other.fetcher != group.fetcher {
                            continue;
                        }
                        let nodes = group.nodes.union(other.nodes);
                        assert!(
                            nodes
                                .iter()
                                .all(|node| node.edge().is_some_and(|edge| edge.flock().is_some())),
                            "{level:?} {:?}: two groups claim one fetcher's keys without Flock edge_ceilings",
                            group.fetcher
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn quote_only_nodes_are_best_effort_isolated_and_every_planned_reader_wakes_its_group() {
        use crate::hydration::fetcher::Owner;
        use crate::hydration::inventory::{Stake, Tier};
        use crate::hydration::relation::Relation;
        use crate::hydration::sources::Source;
        let engine = RuleEngine::for_tests();
        for &level in SafetyLevel::VARIANTS {
            for plan in level_plans(&engine, level) {
                for node in plan.quote_only.iter() {
                    let spec = node.spec_for(plan.rows, plan.quote_only);
                    assert_eq!(
                        spec.stake().tier(),
                        Tier::BestEffort,
                        "{level:?} quote_only {node:?} must not be must-have"
                    );
                    assert_ne!(
                        spec.stake(),
                        Stake::Exists,
                        "{level:?} quote_only {node:?} must not decide post existence"
                    );
                    if spec.source() == Source::Flock {
                        assert_eq!(
                            spec.fetcher().owner,
                            Owner::Related(Relation::QuoteOuter),
                            "{level:?} quote_only Flock {node:?} must stay isolated on QuoteOuter"
                        );
                    }
                }
                for group in plan.groups() {
                    let mut triggers = Hydrators::empty();
                    if let Some(input) = group.input {
                        triggers = triggers.with(input);
                    }
                    for node in group.nodes.iter() {
                        triggers = triggers.union(plan.node_reads(node));
                    }
                    for trigger in triggers.intersection(plan.nodes).iter() {
                        let source_group = plan
                            .groups()
                            .find(|candidate| candidate.nodes.contains(trigger))
                            .expect("every planned trigger belongs to a group");
                        assert!(
                            plan.readers(source_group)
                                .any(|reader| reader.position == group.position),
                            "{level:?}: landing {trigger:?} fails to wake {:?}",
                            group.label()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tweet_core_plan_keeps_group_labels_unique_and_aligned_with_node_specs() {
        let engine = RuleEngine::for_tests_with_tweet_core();
        for &level in SafetyLevel::VARIANTS {
            for plan in level_plans(&engine, level) {
                assert!(plan.reads_tweet() || !plan.uses_tweet_core(), "{level:?}");
                let labels: Vec<(&str, &str)> = plan.groups().map(Group::label).collect();
                for (position, group) in plan.groups().enumerate() {
                    assert!(!labels[..position].contains(&group.label()), "{level:?}");
                    for node in group.nodes.iter() {
                        assert_eq!(plan.node_spec(node).label(), group.label(), "{level:?}");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn safety_label_plans_require_non_empty_queries() {
        use super::SafetyLabelQuery;
        use crate::hydration::fallback_cache::FallbackCaches;
        use crate::hydration::sources::InMemorySources;
        use crate::hydration::{HydrationRequest, Hydrator};
        use crate::metrics::{Endpoint, Metrics, RequestLevel};
        use crate::models::{RequestFacts, RetweetMerge};
        use futures::FutureExt;
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::thread;

        fn assert_unconfigured<T>(result: thread::Result<T>) {
            let err = result.err().expect("expected safety label query panic");
            let message = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(
                message.contains("plans safety labels without a non-empty SafetyLabelQuery"),
                "unexpected panic message: {message}"
            );
        }

        let engine = RuleEngine::for_tests();
        for &level in SafetyLevel::VARIANTS {
            for plan in level_plans(&engine, level) {
                plan.assert_safety_labels_configured();
            }
        }

        for node in [
            Hydrator::TweetSafetyLabels,
            Hydrator::ReactedToPostSafetyLabels,
        ] {
            assert_unconfigured(catch_unwind(move || {
                HydrationPlan::new(SafetyLevel::TimelineHome, Hydrators::of(node))
                    .with_safety_labels(SafetyLabelQuery::default(), SafetyLabelQuery::default())
            }));
        }

        if cfg!(debug_assertions) {
            let plan = HydrationPlan::new(
                SafetyLevel::TimelineHome,
                Hydrators::of(Hydrator::TweetSafetyLabels),
            );
            let caches = FallbackCaches::default();
            let metrics = Metrics::none().request(
                Endpoint::FilterTweets,
                RequestLevel::Named(SafetyLevel::TimelineHome),
            );
            assert_unconfigured(
                AssertUnwindSafe(plan.hydrate(
                    &InMemorySources::default(),
                    HydrationRequest::new(
                        RequestFacts::default(),
                        Vec::new(),
                        RetweetMerge::Unmerged,
                        &caches,
                        &metrics,
                    ),
                ))
                .catch_unwind()
                .await,
            );
        }
    }
}
