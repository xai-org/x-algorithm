use super::{Backends, Expired, Input, SourceFetch, source, status_expired};
use crate::clients::hedge::is_retryable_status;
use crate::clients::socialgraph_client::{EdgeQuery, Graph};
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::hydrator::EdgeKey;
use rustc_hash::FxHashSet;
use tracing::warn;
#[cfg(test)]
use {
    super::InMemoryCall, crate::clients::socialgraph_client::EdgeDirection,
    std::collections::HashSet,
};

impl SourceFetch for source::Flock {
    const DECIDES_EXISTENCE: bool = false;
    type Key = EdgeKey;
    type Reply = Vec<RawHydrationBatch<bool>>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let queries = input.queries;
        let sets = backends
            .socialgraph_hedge
            .run_unary(input.label, is_retryable_status, status_expired, || {
                backends.socialgraph.select_edges(input.viewer_id, queries)
            })
            .await;
        if let Err(ref error) = sets
            && !status_expired(error)
        {
            let graphs: Vec<Graph> = queries.iter().map(|query| query.graph).collect();
            warn!(%error, ?graphs, "FlockDB select failed");
        }
        let edges = edge_batches(queries, sets.as_deref());
        select_result(sets.as_deref(), edges)
    }

    #[cfg(test)]
    type World = FlockWorld;

    #[cfg(test)]
    fn in_memory(world: &FlockWorld, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        world.select(input, call.fails())
    }
}

fn select_result(
    sets: Result<&[Option<FxHashSet<u64>>], &tonic::Status>,
    edges: Vec<RawHydrationBatch<bool>>,
) -> Result<Vec<RawHydrationBatch<bool>>, Expired> {
    match sets {
        Err(status) if status_expired(status) => Err(Expired),
        Ok(_) | Err(_) => Ok(edges),
    }
}

fn edge_batches(
    queries: &[EdgeQuery],
    sets: Result<&[Option<FxHashSet<u64>>], &tonic::Status>,
) -> Vec<RawHydrationBatch<bool>> {
    queries
        .iter()
        .enumerate()
        .map(|(position, query)| {
            let set = sets
                .as_ref()
                .map(|sets| sets.get(position).and_then(Option::as_ref));
            let answers = query.destination_ids.iter().map(|&destination| {
                let answer = match set {
                    Err(_) => Hydrated::Failed,
                    Ok(None) => Hydrated::Found(false),
                    Ok(Some(set)) => Hydrated::Found(set.contains(&destination)),
                };
                (destination, answer)
            });
            HydrationBatch::from_hydrated(answers.collect())
        })
        .collect()
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct FlockWorld {
    pub(crate) edges: HashSet<(Graph, u64, u64)>,
    pub(crate) failed_graphs: HashSet<Graph>,
    pub(crate) failed_edges: HashSet<(Graph, u64)>,
    pub(crate) missing_graphs: HashSet<Graph>,
}

#[cfg(test)]
impl FlockWorld {
    fn select(&self, input: &Input<'_>, fails: bool) -> Vec<RawHydrationBatch<bool>> {
        let queries = input.queries;
        let failed_graph = queries.iter().any(|query| {
            self.failed_graphs.contains(&query.graph)
                || query
                    .destination_ids
                    .iter()
                    .any(|&id| self.failed_edges.contains(&(query.graph, id)))
        });
        let answer = |query: &EdgeQuery| {
            let from = query.from.id(input.viewer_id)?;
            let holds = |&id: &u64| {
                let edge = match query.direction {
                    EdgeDirection::Forward => (query.graph, from, id),
                    EdgeDirection::Reverse => (query.graph, id, from),
                };
                self.edges.contains(&edge)
            };
            (!self.missing_graphs.contains(&query.graph)).then(|| {
                query
                    .destination_ids
                    .iter()
                    .copied()
                    .filter(holds)
                    .collect()
            })
        };
        let sets: Result<Vec<_>, _> = (!(fails || failed_graph))
            .then(|| queries.iter().map(answer).collect())
            .ok_or_else(|| tonic::Status::unavailable("select failed"));
        edge_batches(queries, sets.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::socialgraph_client::Graph;
    use crate::hydration::Hydrator;
    use crate::hydration::sources::InMemorySources;
    use crate::hydration::test_harness::{VIEWER, executor};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;
    use tonic::Status;

    #[test]
    fn a_select_past_its_forwarded_deadline_expires_and_another_error_fails_every_key() {
        let queries = [EdgeQuery::forward(Graph::Follows, vec![1, 2])];
        let client_timer = Status::from_error(Box::new(tonic::TimeoutExpired(())));
        for (status, expired) in [
            (client_timer, true),
            (Status::deadline_exceeded(""), true),
            (Status::unavailable(""), false),
        ] {
            let batches = edge_batches(&queries, Err(&status));
            let failed = Some(Hydrated::Failed);
            assert_eq!(
                [1, 2].map(|key| batches[0].hydrated(&key).cloned()),
                [failed.clone(), failed],
                "{status:?}"
            );
            let result = select_result(Err(&status), batches);
            assert_eq!(result.is_err(), expired, "{status:?}");
        }
    }

    #[tokio::test]
    async fn a_query_missing_from_the_select_answer_reads_no_edge_and_fails_no_candidate() {
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .authors(&[10])
            .edge(Graph::Blocks, VIEWER, 10)
            .edge(Graph::Mutes, VIEWER, 10)
            .miss_graph(Graph::Mutes);
        let hydrated = executor(sources, SafetyLevel::TimelineHome, Some(VIEWER))
            .hydrate(&[raw(1, None)])
            .await;
        assert_eq!(
            hydrated.candidates[0].edges,
            crate::models::EdgeSet::default().with(Hydrator::Blocks)
        );
        assert!(hydrated.failed_ids.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn socialgraph_hedges_slow_primary_retries_unavailable_and_records_metrics() {
        use crate::clients::hedge::HedgePolicy;
        use crate::clients::socialgraph_client::SocialgraphClient;
        use crate::hydration::fetcher::FetcherId;
        use crate::hydration::sources::{Fetches, SOCIALGRAPH_HEDGE_DELAY, Source};
        use crate::metrics::families::HEDGE_ATTEMPTS;
        use crate::metrics::{Metrics, RequestMetrics};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;
        use tokio::time::{Instant, sleep};

        type Reply = Result<Vec<Option<FxHashSet<u64>>>, Status>;

        struct ScriptedSocialgraph {
            calls: Arc<AtomicUsize>,
            attempts: Vec<(Duration, Reply)>,
        }

        #[tonic::async_trait]
        impl SocialgraphClient for ScriptedSocialgraph {
            async fn select_edges(&self, _: Option<u64>, _: &[EdgeQuery]) -> Reply {
                let idx = self.calls.fetch_add(1, Ordering::SeqCst);
                let (delay, reply) = &self.attempts[idx];
                sleep(*delay).await;
                reply.clone()
            }
        }

        let prod_with = |attempts: Vec<(Duration, Reply)>, hedge: HedgePolicy| {
            let calls = Arc::new(AtomicUsize::new(0));
            let client = Arc::new(ScriptedSocialgraph {
                calls: Arc::clone(&calls),
                attempts,
            });
            let mut prod = crate::hydration::sources::fake_backends::prod_sources();
            prod.backends.socialgraph = client;
            prod.backends.socialgraph_hedge = hedge;
            (prod, calls)
        };

        let queries = [EdgeQuery::forward(Graph::Blocks, vec![10])];
        let call_input = Input {
            keys: &[],
            viewer_id: Some(VIEWER),
            fields: &[],
            queries: &queries,
            community_posts: &[],
            safety_labels: crate::hydration::plan::SafetyLabelQuery::empty(),
            label: ("socialgraph", "blocks"),
            metrics: RequestMetrics::none(),
            fetcher: FetcherId::from(Source::Flock),
        };
        let found = || Ok(vec![Some(FxHashSet::from_iter([10]))]);
        let empty = || Ok(vec![Some(FxHashSet::default())]);

        let (metrics, recording) = Metrics::recording();
        let (prod, calls) = prod_with(
            vec![
                (Duration::from_millis(80), empty()),
                (Duration::from_millis(2), found()),
                (Duration::from_millis(80), empty()),
            ],
            HedgePolicy::funded_with(SOCIALGRAPH_HEDGE_DELAY, 1, Arc::new(metrics)),
        );
        let start = Instant::now();
        let batches = Fetches::<source::Flock>::fetch(&prod, &call_input)
            .await
            .unwrap();
        assert_eq!(
            start.elapsed(),
            SOCIALGRAPH_HEDGE_DELAY + Duration::from_millis(2)
        );
        assert_eq!(batches[0].hydrated(&10), Some(&Hydrated::Found(true)));

        let second_start = Instant::now();
        let batches = Fetches::<source::Flock>::fetch(&prod, &call_input)
            .await
            .unwrap();
        assert_eq!(second_start.elapsed(), Duration::from_millis(80));
        assert_eq!(batches[0].hydrated(&10), Some(&Hydrated::Found(false)));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            recording.take_rendered(&HEDGE_ATTEMPTS.family),
            [
                "vf_hedge_attempts{backend=socialgraph,call=blocks,outcome=fired} 1",
                "vf_hedge_attempts{backend=socialgraph,call=blocks,outcome=won} 1",
                "vf_hedge_attempts{backend=socialgraph,call=blocks,outcome=exhausted} 1",
            ]
        );

        let (prod, calls) = prod_with(
            vec![
                (
                    Duration::from_millis(2),
                    Err(Status::unavailable("restart")),
                ),
                (Duration::from_millis(1), found()),
            ],
            HedgePolicy::funded(SOCIALGRAPH_HEDGE_DELAY, 1),
        );
        let start = Instant::now();
        let batches = Fetches::<source::Flock>::fetch(&prod, &call_input)
            .await
            .unwrap();
        assert_eq!(start.elapsed(), Duration::from_millis(3));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(batches[0].hydrated(&10), Some(&Hydrated::Found(true)));

        for (status, expect_expired) in [
            (Status::invalid_argument("bad query"), false),
            (Status::deadline_exceeded("timeout"), true),
        ] {
            let (prod, calls) = prod_with(
                vec![(Duration::from_millis(2), Err(status))],
                HedgePolicy::funded(SOCIALGRAPH_HEDGE_DELAY, 1),
            );
            let result = Fetches::<source::Flock>::fetch(&prod, &call_input).await;
            assert_eq!(result.is_err(), expect_expired);
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        }
    }
}
