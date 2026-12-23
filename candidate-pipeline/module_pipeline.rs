use crate::candidate_pipeline::{
    CandidatePipeline, PipelineCandidate, PipelineQuery, PipelineResult,
};
use crate::filter::Filter;
use crate::hydrator::Hydrator;
use crate::query_hydrator::QueryHydrator;
use crate::scorer::Scorer;
use crate::selector::{PassthroughSelector, Selector};
use crate::side_effect::SideEffect;
use crate::source::Source;
use std::sync::Arc;
use tonic::async_trait;

pub struct ModulePipeline<Q, C>
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    pub name: &'static str,
    pub sources: Vec<Box<dyn Source<Q, C>>>,
    pub hydrators: Vec<Box<dyn Hydrator<Q, C>>>,
    pub filters: Vec<Box<dyn Filter<Q, C>>>,
    pub post_selection_hydrators: Vec<Box<dyn Hydrator<Q, C>>>,
    pub post_selection_filters: Vec<Box<dyn Filter<Q, C>>>,
}

impl<Q, C> Default for ModulePipeline<Q, C>
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    fn default() -> Self {
        Self {
            name: "ModulePipeline",
            sources: Vec::new(),
            hydrators: Vec::new(),
            filters: Vec::new(),
            post_selection_hydrators: Vec::new(),
            post_selection_filters: Vec::new(),
        }
    }
}

#[async_trait]
impl<Q, C> CandidatePipeline<Q, C> for ModulePipeline<Q, C>
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    fn query_hydrators(&self) -> &[Box<dyn QueryHydrator<Q>>] {
        &[]
    }

    fn sources(&self) -> &[Box<dyn Source<Q, C>>] {
        &self.sources
    }

    fn hydrators(&self) -> &[Box<dyn Hydrator<Q, C>>] {
        &self.hydrators
    }

    fn filters(&self) -> &[Box<dyn Filter<Q, C>>] {
        &self.filters
    }

    fn scorers(&self) -> &[Box<dyn Scorer<Q, C>>] {
        &[]
    }

    fn selector(&self) -> &dyn Selector<Q, C> {
        &PassthroughSelector
    }

    fn post_selection_hydrators(&self) -> &[Box<dyn Hydrator<Q, C>>] {
        &self.post_selection_hydrators
    }

    fn post_selection_filters(&self) -> &[Box<dyn Filter<Q, C>>] {
        &self.post_selection_filters
    }

    fn side_effects(&self) -> Arc<Vec<Box<dyn SideEffect<Q, C>>>> {
        Arc::default()
    }

    fn result_size(&self) -> usize {
        usize::MAX
    }

    fn retain_retrieved_candidates(&self, _query: &Q) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        self.name
    }

    async fn execute_instrumented(&self, query: Q) -> PipelineResult<Q, C> {
        execute_with_stats(self, query).await
    }
}

#[xai_stats_macro::receive_stats(name = "ModulePipeline.execute", latency = Bucket500To2500)]
async fn execute_with_stats<Q, C>(pipeline: &ModulePipeline<Q, C>, query: Q) -> PipelineResult<Q, C>
where
    Q: PipelineQuery,
    C: PipelineCandidate,
{
    pipeline.execute_stages(query).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::FilterResult;
    use crate::hydrator::TwoPhaseHydrator;
    use xai_feature_switches::Params;

    #[derive(Clone, Default)]
    struct Query(Params);

    impl PipelineQuery for Query {
        fn params(&self) -> &Params {
            &self.0
        }

        fn decider(&self) -> Option<&xai_decider::Decider> {
            None
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    struct Candidate {
        id: u64,
        first: Option<u64>,
        second: Option<u64>,
    }

    struct Ids(Vec<u64>);

    #[async_trait]
    impl Source<Query, Candidate> for Ids {
        async fn source(&self, _query: &Query) -> Result<Vec<Candidate>, String> {
            Ok(self
                .0
                .iter()
                .map(|&id| Candidate {
                    id,
                    first: None,
                    second: None,
                })
                .collect())
        }
    }

    struct First;

    #[async_trait]
    impl TwoPhaseHydrator<Query, Candidate> for First {
        type Fetched = ();

        async fn fetch(&self, _query: &Query, _candidates: &[Candidate]) -> Result<(), String> {
            Ok(())
        }

        fn apply(&self, _query: &Query, candidates: &mut [Candidate], _: ()) {
            for candidate in candidates {
                candidate.first = Some(candidate.id * 10);
            }
        }

        fn merge(&self, _candidate: &mut Candidate, _hydrated: Candidate) {}
    }

    struct Second;

    #[async_trait]
    impl TwoPhaseHydrator<Query, Candidate> for Second {
        type Fetched = Vec<Option<u64>>;

        async fn fetch(
            &self,
            _query: &Query,
            candidates: &[Candidate],
        ) -> Result<Vec<Option<u64>>, String> {
            Ok(candidates
                .iter()
                .map(|candidate| candidate.first.map(|first| first + 1))
                .collect())
        }

        fn apply(&self, _query: &Query, candidates: &mut [Candidate], seconds: Vec<Option<u64>>) {
            for (candidate, second) in candidates.iter_mut().zip(seconds) {
                candidate.second = second;
            }
        }

        fn merge(&self, _candidate: &mut Candidate, _hydrated: Candidate) {}
    }

    struct DropId(u64);

    impl Filter<Query, Candidate> for DropId {
        fn filter(&self, _query: &Query, candidates: Vec<Candidate>) -> FilterResult<Candidate> {
            FilterResult::partition(candidates, |candidate| candidate.id != self.0)
        }
    }

    fn hydrated(id: u64) -> Candidate {
        Candidate {
            id,
            first: Some(id * 10),
            second: Some(id * 10 + 1),
        }
    }

    #[tokio::test]
    async fn it_returns_every_candidate_its_stages_keep_in_source_order_under_its_name() {
        let pipeline = ModulePipeline {
            name: "TestModulePipeline",
            sources: vec![Box::new(Ids(vec![3, 1, 4, 5, 9, 2, 6]))],
            hydrators: vec![Box::new(First)],
            filters: vec![Box::new(DropId(4))],
            post_selection_hydrators: vec![Box::new(Second)],
            post_selection_filters: vec![Box::new(DropId(9))],
        };

        let (result, trace) = pipeline.execute_traced(Query::default()).await;

        assert_eq!(
            result.selected_candidates,
            [
                hydrated(3),
                hydrated(1),
                hydrated(5),
                hydrated(2),
                hydrated(6)
            ]
        );
        assert!(result.retrieved_candidates.is_empty());
        assert_eq!(
            trace.map(|trace| trace.pipeline),
            Some("TestModulePipeline")
        );
    }
}
