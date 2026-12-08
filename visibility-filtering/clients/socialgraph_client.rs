use anyhow::Context;
use std::collections::HashSet;
use std::pin::pin;
use std::time::Duration;
use tokio::time::sleep;
use tonic::async_trait;
use tonic::metadata::MetadataMap;
use tower::retry::budget::{Budget, TpsBudget};
use tracing::warn;
use xai_flock_client::{FlockClient, FlockClientConfig, FlockTlsConfig};
use xai_flock_proto::{
    EdgeState, LongList, Page, QueryTerm, Results, SelectOperation, SelectOperationType,
    SelectQuery, SelectRequest,
};
use xai_x_rpc::balanced_channel::LbPolicy;
use xai_x_rpc::retry::is_retryable_error;

const REVERSE_EDGE_CHUNK_SIZE: usize = 500;

const FLOCK_APERTURE_SIZE: usize = 12;
const HEDGE_DELAY: Duration = Duration::from_millis(20);
const HEDGE_BUDGET_TTL: Duration = Duration::from_secs(10);
const HEDGE_BUDGET_MIN_PER_SEC: u32 = 0;
const HEDGE_BUDGET_RATIO: f32 = 0.05;

fn hedge_budget() -> TpsBudget {
    TpsBudget::new(
        HEDGE_BUDGET_TTL,
        HEDGE_BUDGET_MIN_PER_SEC,
        HEDGE_BUDGET_RATIO,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::IntoStaticStr, strum::VariantArray)]
#[strum(serialize_all = "snake_case")]
pub enum Graph {
    Follows = 1,
    Blocks = 3,
    MuteRetweets = 10,
    Mutes = 23,
    SuperFollows = 55,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub enum EdgeDirection {
    Forward,
    Reverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeFrom {
    Viewer,
    User(u64),
}

impl EdgeFrom {
    pub fn id(self, viewer_id: Option<u64>) -> Option<u64> {
        match self {
            EdgeFrom::Viewer => viewer_id,
            EdgeFrom::User(id) => Some(id),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgeQuery {
    pub graph: Graph,
    pub direction: EdgeDirection,
    pub from: EdgeFrom,
    pub destination_ids: Vec<u64>,
}

#[cfg(test)]
impl EdgeQuery {
    pub fn forward(graph: Graph, destination_ids: Vec<u64>) -> Self {
        Self {
            graph,
            direction: EdgeDirection::Forward,
            from: EdgeFrom::Viewer,
            destination_ids,
        }
    }

    pub fn reverse(graph: Graph, destination_ids: Vec<u64>) -> Self {
        Self {
            graph,
            direction: EdgeDirection::Reverse,
            from: EdgeFrom::Viewer,
            destination_ids,
        }
    }
}

#[async_trait]
pub trait SocialgraphClient: Send + Sync {
    async fn select_edges(
        &self,
        viewer_id: Option<u64>,
        queries: &[EdgeQuery],
    ) -> Result<Vec<Option<HashSet<u64>>>, tonic::Status>;
}

fn decode_packed_ids(packed: &[u8]) -> impl Iterator<Item = u64> + '_ {
    let (chunks, _remainder) = packed.as_chunks::<8>();
    chunks
        .iter()
        .map(|&arr| i64::from_le_bytes(arr).cast_unsigned())
}

fn edge_membership_query(
    source_id: u64,
    graph: Graph,
    direction: EdgeDirection,
    destination_ids: &[u64],
) -> SelectQuery {
    SelectQuery {
        operations: vec![SelectOperation {
            operation_type: SelectOperationType::SimpleQuery as i32,
            term: Some(QueryTerm {
                source_id: source_id.cast_signed(),
                graph_id: graph as i32,
                is_forward: direction == EdgeDirection::Forward,
                destination_ids: Some(LongList {
                    ids: destination_ids.iter().map(|&id| id.cast_signed()).collect(),
                }),
                state_ids: vec![EdgeState::Positive as i32],
                size_hint: None,
                cursor_hint: None,
            }),
        }],
        page: Some(Page {
            count: i32::try_from(destination_ids.len()).unwrap_or(i32::MAX),
            cursor: -1,
        }),
    }
}

fn select_request(
    viewer_id: Option<u64>,
    queries: &[EdgeQuery],
) -> Result<(SelectRequest, Vec<usize>), tonic::Status> {
    let mut flock_queries = Vec::new();
    let mut counts = Vec::with_capacity(queries.len());
    for query in queries {
        let source_id = query
            .from
            .id(viewer_id)
            .ok_or_else(|| tonic::Status::invalid_argument("an edge query names no source"))?;
        let ids = &query.destination_ids;
        let chunk_size = match query.direction {
            EdgeDirection::Forward => ids.len().max(1),
            EdgeDirection::Reverse => REVERSE_EDGE_CHUNK_SIZE,
        };
        let before = flock_queries.len();
        flock_queries
            .extend(ids.chunks(chunk_size).map(|chunk| {
                edge_membership_query(source_id, query.graph, query.direction, chunk)
            }));
        counts.push(flock_queries.len() - before);
    }
    let request = SelectRequest {
        queries: flock_queries,
        ancestor_client_id: None,
        service_account: None,
        quota_name: None,
    };
    Ok((request, counts))
}

fn decode_edge_sets(counts: &[usize], results: Vec<Results>) -> Vec<Option<HashSet<u64>>> {
    let mut results = results.into_iter();
    counts
        .iter()
        .map(|&count| {
            let mut set = HashSet::new();
            let mut answered = 0;
            for chunk in results.by_ref().take(count) {
                answered += 1;
                set.extend(decode_packed_ids(&chunk.ids));
            }
            (answered == count).then_some(set)
        })
        .collect()
}

async fn run_hedged<T, F, Fut>(budget: &TpsBudget, mut call: F) -> Result<T, tonic::Status>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, tonic::Status>>,
{
    enum FirstFinished<T> {
        Primary(Result<T, tonic::Status>),
        Hedge(Result<T, tonic::Status>),
    }

    let result = {
        let mut primary = pin!(call());
        let mut timer = pin!(sleep(HEDGE_DELAY));

        let early = tokio::select! {
            biased;
            result = &mut primary => Some(result),
            () = &mut timer => None,
        };

        if let Some(result) = early {
            match result {
                Err(status) if is_retryable_error(&status) && budget.withdraw() => call().await,
                other => other,
            }
        } else if !budget.withdraw() {
            primary.await
        } else {
            let mut hedge = pin!(call());
            let first = tokio::select! {
                biased;
                result = &mut primary => FirstFinished::Primary(result),
                result = &mut hedge => FirstFinished::Hedge(result),
            };
            match first {
                FirstFinished::Primary(Ok(resp)) | FirstFinished::Hedge(Ok(resp)) => Ok(resp),
                FirstFinished::Primary(Err(_)) => hedge.await,
                FirstFinished::Hedge(Err(_)) => primary.await,
            }
        }
    };
    if result.is_ok() {
        budget.deposit();
    }
    result
}

pub struct ProdSocialgraphClient {
    flock_client: FlockClient,
    metadata: Option<MetadataMap>,
    hedge_budget: TpsBudget,
}

impl ProdSocialgraphClient {
    pub async fn new(
        datacenter: &str,
        ca_cert_path: &str,
        client_cert_path: &str,
        client_key_path: &str,
        deterministic_aperture: bool,
        metadata: Option<MetadataMap>,
    ) -> anyhow::Result<Self> {
        let wilyns = xai_wily::WilyNs::new(xai_wily::WilyConfig {
            zone: datacenter.to_string(),
            ..Default::default()
        })
        .context("Failed to create WilyNS for Flock")?;
        let config = FlockClientConfig {
            tls: Some(FlockTlsConfig::from_s2s(
                ca_cert_path,
                client_cert_path,
                client_key_path,
                datacenter,
            )),
            num_endpoints: usize::MAX,
            aperture_size: Some(FLOCK_APERTURE_SIZE),
            deterministic_aperture,
            lb_policy: Some(LbPolicy::penalized_peak_ewma()),
            ..Default::default()
        };
        let flock_client = FlockClient::with_config(wilyns, config).await?;
        Ok(Self {
            flock_client,
            metadata,
            hedge_budget: hedge_budget(),
        })
    }
}

#[async_trait]
impl SocialgraphClient for ProdSocialgraphClient {
    async fn select_edges(
        &self,
        viewer_id: Option<u64>,
        queries: &[EdgeQuery],
    ) -> Result<Vec<Option<HashSet<u64>>>, tonic::Status> {
        let (request, counts) = select_request(viewer_id, queries)?;
        let mut first_request = Some(request);
        let metadata = self.metadata.as_ref();
        let response = run_hedged(&self.hedge_budget, || {
            let body = first_request.take();
            let mut client = self.flock_client.inner().clone();
            async move {
                let body = match body {
                    Some(body) => body,
                    None => select_request(viewer_id, queries)?.0,
                };
                let mut request = tonic::Request::new(body);
                if let Some(metadata) = metadata {
                    *request.metadata_mut() = metadata.clone();
                }
                xai_x_rpc::apply_call_deadline(&mut request);
                client.select(request).await
            }
        })
        .await;
        match response {
            Ok(resp) => Ok(decode_edge_sets(&counts, resp.into_inner().results)),
            Err(e) => {
                let graphs: Vec<Graph> = queries.iter().map(|query| query.graph).collect();
                warn!(error = %e, ?graphs, "FlockDB select failed");
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::pending;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::time::{timeout, Instant};

    const DEPOSITS_PER_HEDGE: usize = (1.0 / HEDGE_BUDGET_RATIO) as usize;

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn funded_hedge_budget(tokens: usize) -> TpsBudget {
        let budget = hedge_budget();
        for _ in 0..(tokens * DEPOSITS_PER_HEDGE) {
            budget.deposit();
        }
        budget
    }

    fn pack(ids: &[i64]) -> Results {
        Results {
            ids: ids.iter().flat_map(|id| id.to_le_bytes()).collect(),
            next_cursor: 0,
            prev_cursor: 0,
        }
    }

    #[test]
    fn decode_packed_ids_decodes_little_endian_chunks_and_ignores_trailing_bytes() {
        let packed = [
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa,
            0x99, 0x88, 0x42, 0x24,
        ];
        assert_eq!(
            decode_packed_ids(&packed).collect::<Vec<_>>(),
            [0x0102_0304_0506_0708, 0x8899_aabb_ccdd_eeff]
        );
        assert_eq!(decode_packed_ids(&[]).next(), None);
    }

    #[test]
    fn select_request_sends_forward_queries_whole_and_reverse_queries_in_chunks() {
        let reverse_ids: Vec<u64> = (1..=REVERSE_EDGE_CHUNK_SIZE as u64 + 1).collect();
        let (request, counts) = select_request(
            Some(999),
            &[
                EdgeQuery::forward(Graph::Follows, reverse_ids.clone()),
                EdgeQuery::forward(Graph::Mutes, vec![]),
                EdgeQuery::reverse(Graph::Blocks, reverse_ids.clone()),
                EdgeQuery::reverse(Graph::Follows, vec![]),
            ],
        )
        .unwrap();
        assert_eq!(counts, vec![1, 0, 2, 0]);
        let terms: Vec<(i32, bool, Vec<i64>)> = request
            .queries
            .iter()
            .map(|query| {
                let term = query.operations[0].term.as_ref().unwrap();
                assert_eq!(term.source_id, 999);
                let ids = term.destination_ids.as_ref().unwrap().ids.clone();
                assert_eq!(query.page.unwrap().count, ids.len() as i32);
                (term.graph_id, term.is_forward, ids)
            })
            .collect();
        let ids: Vec<i64> = reverse_ids.iter().map(|&id| id.cast_signed()).collect();
        let (first, second) = ids.split_at(REVERSE_EDGE_CHUNK_SIZE);
        assert_eq!(
            terms,
            vec![
                (1, true, ids.clone()),
                (3, false, first.to_vec()),
                (3, false, second.to_vec()),
            ]
        );
    }

    #[test]
    fn a_sourced_query_sends_its_source_and_needs_no_viewer() {
        let sourced = |source_id, graph, destination_ids| EdgeQuery {
            from: EdgeFrom::User(source_id),
            ..EdgeQuery::forward(graph, destination_ids)
        };
        let (request, _) = select_request(
            None,
            &[
                sourced(20, Graph::Blocks, vec![30, 31]),
                sourced(30, Graph::Follows, vec![20]),
            ],
        )
        .unwrap();
        let terms: Vec<(i64, i32, Vec<i64>)> = request
            .queries
            .iter()
            .map(|query| {
                let term = query.operations[0].term.as_ref().unwrap();
                let ids = term.destination_ids.as_ref().unwrap().ids.clone();
                (term.source_id, term.graph_id, ids)
            })
            .collect();
        assert_eq!(terms, vec![(20, 3, vec![30, 31]), (30, 1, vec![20])]);
        let unsourced = select_request(None, &[EdgeQuery::forward(Graph::Follows, vec![20])]);
        assert_eq!(unsourced.unwrap_err().code(), tonic::Code::InvalidArgument);
    }

    #[test]
    fn decode_edge_sets_unions_each_querys_chunks_and_marks_missing_slots() {
        assert_eq!(
            decode_edge_sets(&[2, 0, 1], vec![pack(&[1]), pack(&[2]), pack(&[3])]),
            vec![
                Some(HashSet::from([1, 2])),
                Some(HashSet::new()),
                Some(HashSet::from([3]))
            ]
        );
        assert_eq!(
            decode_edge_sets(&[1, 2], vec![pack(&[4]), pack(&[5])]),
            vec![Some(HashSet::from([4])), None]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn fast_primary_issues_one_call_and_funds_budget() {
        let budget = hedge_budget();
        assert!(!budget.withdraw());

        let calls = Arc::new(AtomicUsize::new(0));
        for expected in 1..=DEPOSITS_PER_HEDGE {
            let calls_ref = Arc::clone(&calls);
            let value = run_hedged(&budget, || {
                let n = calls_ref.fetch_add(1, Ordering::SeqCst) + 1;
                async move {
                    sleep(Duration::from_millis(5)).await;
                    Ok(n)
                }
            })
            .await
            .unwrap();
            assert_eq!(value, expected);
        }

        assert_eq!(calls.load(Ordering::SeqCst), DEPOSITS_PER_HEDGE);
        assert!(budget.withdraw());
        assert!(!budget.withdraw());
    }

    #[tokio::test(start_paused = true)]
    async fn slow_primary_triggers_hedge_and_fast_hedge_wins_dropping_primary() {
        let budget = funded_hedge_budget(1);
        let calls = Arc::new(AtomicUsize::new(0));
        let primary_completed = Arc::new(AtomicBool::new(false));
        let primary_drop_count = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();

        let result = run_hedged(&budget, || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            let drop_count = Arc::clone(&primary_drop_count);
            let completed_flag = Arc::clone(&primary_completed);
            async move {
                if attempt == 0 {
                    let _guard = DropCounter(drop_count);
                    sleep(Duration::from_millis(100)).await;
                    completed_flag.store(true, Ordering::SeqCst);
                    Ok("primary")
                } else {
                    sleep(Duration::from_millis(5)).await;
                    Ok("hedge")
                }
            }
        })
        .await;

        assert_eq!(result.unwrap(), "hedge");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(start.elapsed(), HEDGE_DELAY + Duration::from_millis(5));
        assert_eq!(primary_drop_count.load(Ordering::SeqCst), 1);
        assert!(!primary_completed.load(Ordering::SeqCst));
    }

    #[tokio::test(start_paused = true)]
    async fn exhausted_budget_suppresses_hedge() {
        let budget = hedge_budget();
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();

        let result = run_hedged(&budget, || {
            let calls_ref = Arc::clone(&calls);
            calls_ref.fetch_add(1, Ordering::SeqCst);
            async {
                sleep(Duration::from_millis(50)).await;
                Ok("primary")
            }
        })
        .await;

        assert_eq!(result.unwrap(), "primary");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(start.elapsed(), Duration::from_millis(50));
    }

    #[tokio::test(start_paused = true)]
    async fn early_retryable_error_retries_immediately_and_succeeds() {
        let budget = funded_hedge_budget(1);
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();

        let result = run_hedged(&budget, || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(5)).await;
                    Err(tonic::Status::unavailable("connection reset"))
                } else {
                    sleep(Duration::from_millis(3)).await;
                    Ok("retry")
                }
            }
        })
        .await;

        assert_eq!(result.unwrap(), "retry");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(start.elapsed(), Duration::from_millis(8));
    }

    #[tokio::test(start_paused = true)]
    async fn late_failure_waits_for_remaining_in_flight_attempt() {
        let budget = funded_hedge_budget(3);
        let calls = Arc::new(AtomicUsize::new(0));
        let start = Instant::now();

        let result = run_hedged(&budget, || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(25)).await;
                    Err(tonic::Status::unavailable("primary failed"))
                } else {
                    sleep(Duration::from_millis(15)).await;
                    Ok("hedge")
                }
            }
        })
        .await;

        assert_eq!(result.unwrap(), "hedge");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(start.elapsed(), HEDGE_DELAY + Duration::from_millis(15));

        let calls = Arc::new(AtomicUsize::new(0));
        let result = run_hedged(&budget, || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(35)).await;
                    Ok("primary")
                } else {
                    sleep(Duration::from_millis(5)).await;
                    Err(tonic::Status::unavailable("hedge failed"))
                }
            }
        })
        .await;

        assert_eq!(result.unwrap(), "primary");
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        let calls = Arc::new(AtomicUsize::new(0));
        let err = run_hedged(&budget, || {
            let attempt = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if attempt == 0 {
                    sleep(Duration::from_millis(25)).await;
                    Err::<(), _>(tonic::Status::unavailable("primary failed"))
                } else {
                    sleep(Duration::from_millis(15)).await;
                    Err(tonic::Status::internal("hedge also failed"))
                }
            }
        })
        .await
        .unwrap_err();

        assert_eq!(err.code(), tonic::Code::Internal);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn early_deadline_and_cancel_errors_do_not_retry() {
        let non_retryable = [
            tonic::Status::deadline_exceeded("deadline"),
            tonic::Status::cancelled("cancelled"),
            tonic::Status::from_error(Box::new(tonic::TimeoutExpired(()))),
        ];

        for status in non_retryable {
            let budget = funded_hedge_budget(1);
            let calls = Arc::new(AtomicUsize::new(0));
            let expected_code = status.code();
            let mut status = Some(status);
            let err = run_hedged(&budget, || {
                calls.fetch_add(1, Ordering::SeqCst);
                let err = status
                    .take()
                    .unwrap_or_else(|| tonic::Status::internal("unexpected retry"));
                async move {
                    sleep(Duration::from_millis(5)).await;
                    Err::<(), _>(err)
                }
            })
            .await
            .unwrap_err();

            assert_eq!(calls.load(Ordering::SeqCst), 1);
            assert_eq!(err.code(), expected_code);
            assert!(budget.withdraw());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn cancelling_outer_future_drops_both_in_flight_attempts() {
        let budget = funded_hedge_budget(1);
        let calls = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));

        let result = timeout(
            HEDGE_DELAY + Duration::from_millis(5),
            run_hedged(&budget, || {
                calls.fetch_add(1, Ordering::SeqCst);
                let dropped_ref = Arc::clone(&dropped);
                async move {
                    let _guard = DropCounter(dropped_ref);
                    pending::<Result<(), tonic::Status>>().await
                }
            }),
        )
        .await;

        assert!(result.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(dropped.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn late_failure_under_with_budget_never_outlives_caller_deadline() {
        use xai_x_rpc::WithBudget;
        for primary_fails_first in [true, false] {
            let budget = funded_hedge_budget(1);
            let calls = Arc::new(AtomicUsize::new(0));
            let dropped = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            let result = run_hedged(&budget, || {
                let attempt = calls.fetch_add(1, Ordering::SeqCst);
                let dropped_ref = Arc::clone(&dropped);
                async move {
                    let _guard = DropCounter(dropped_ref);
                    if (attempt == 0) == primary_fails_first {
                        let delay = if attempt == 0 { 25 } else { 5 };
                        sleep(Duration::from_millis(delay)).await;
                        Err::<(), _>(tonic::Status::unavailable("boom"))
                    } else {
                        pending::<Result<(), tonic::Status>>().await
                    }
                }
            })
            .with_budget(Duration::from_millis(40))
            .await;

            assert!(result.is_err(), "primary_fails_first={primary_fails_first}");
            assert_eq!(start.elapsed(), Duration::from_millis(40));
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            assert_eq!(dropped.load(Ordering::SeqCst), 2);
        }
    }
}
