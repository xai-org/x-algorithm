use crate::clients::hedge::{
    HedgeBatch, HedgeLabel, HedgePolicy, NotFoundPolicy, error_expired, status_expired,
};
use crate::clients::sls_client::SlsSafetyLabelsClient;
use crate::clients::socialgraph_client::{EdgeQuery, SocialgraphClient};
use crate::clients::wingman_client::WingmanClient;
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::decode::author::{AuthorFallbackCache, AuthorNotFound};
use crate::hydration::decode::tweet::TweetFallbackCache;
use crate::hydration::execute::{InFlight, Timed, send};
use crate::hydration::fetcher::{Fetcher, FetcherId, Fetchers};
use crate::hydration::hydrator::{Edge, EdgeKey};
use crate::hydration::inventory::Answer;
use crate::hydration::plan::SafetyLabelQuery;
use crate::hydration::store::{CallRequest, FetcherKey, Store};
use crate::metrics::RequestMetrics;
use futures::future::{BoxFuture, join_all};
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::hash::{BuildHasher, Hash};
use std::sync::Arc;
use std::time::Duration;
use strum::VariantArray;
use tonic::metadata::{MetadataMap, MetadataValue};
use xai_core_entities::gizmoduck_client::{GizmoduckClient, QueryFields};
use xai_core_entities::tweet_entity_service_client::TESClient;
use xai_strato::StratoGrpc;

mod gizmoduck;
mod safety_labels;
mod socialgraph;
mod strato;
mod tes;
mod wingman;

pub(crate) use strato::{CommunityPost, STRATOSERVER_MAX_BATCH_SIZE};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Expired;

pub(crate) trait SourceFetch: 'static {
        const DECIDES_EXISTENCE: bool;

    type Key: Copy + Eq + Hash;
    type Reply: Batches;

    fn fetch<'c>(
        backends: &'c Backends,
        input: &'c Input<'c>,
    ) -> impl Future<Output = Result<Self::Reply, Expired>> + Send + 'c;

        fn fall_back(_: &CallContext<'_>, _: &Input<'_>, reply: Self::Reply) -> Self::Reply {
        reply
    }

        fn count(_: &CallContext<'_>, _: &Input<'_>, reply: Self::Reply) -> Self::Reply {
        reply
    }

    #[cfg(test)]
    type World: Default + Send + Sync;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply;
}

pub(crate) trait Batches: AsRef<[RawHydrationBatch<Self::Value>]> + Send {
    type Value;

    fn timed_out(failed: RawHydrationBatch<Self::Value>, queries: usize) -> Self;
}

impl<V: Send> Batches for RawHydrationBatch<V> {
    type Value = V;

    fn timed_out(failed: Self, _: usize) -> Self {
        failed
    }
}

impl<V: Clone + Send> Batches for Vec<RawHydrationBatch<V>> {
    type Value = V;

    fn timed_out(failed: RawHydrationBatch<V>, queries: usize) -> Self {
        vec![failed; queries]
    }
}

pub(crate) struct Input<'c> {
    pub(crate) keys: &'c [u64],
    pub(crate) viewer_id: Option<u64>,
    pub(crate) fields: &'c [QueryFields],
    pub(crate) queries: &'c [EdgeQuery],
    pub(crate) community_posts: &'c [CommunityPost],
    pub(crate) safety_labels: &'c SafetyLabelQuery,
    pub(crate) label: (&'static str, &'static str),
    pub(crate) metrics: &'c RequestMetrics,
    #[cfg(test)]
    pub(crate) fetcher: FetcherId,
}

pub(crate) struct CallContext<'p> {
    pub(crate) metrics: &'p RequestMetrics,
    pub(crate) tweet_cache: Option<&'p TweetFallbackCache>,
    pub(crate) author_cache: Option<&'p AuthorFallbackCache>,
    pub(crate) author_not_found: AuthorNotFound,
}

pub(crate) trait Fetches<F: SourceFetch>: Send + Sync {
    fn fetch<'c>(&'c self, input: &'c Input<'c>) -> BoxFuture<'c, Result<F::Reply, Expired>>;
}

pub(super) type Value<F> = <<F as SourceFetch>::Reply as Batches>::Value;

pub(super) trait Registered: SourceFetch {
    const SOURCE: Source;
    const EDGE: Option<Edge> = Edge::answered_from_the_viewer_by(Self::SOURCE);

    fn fetchers(all: &SourceFetchers) -> &Fetchers<Value<Self>, Self::Key>;
    fn fetchers_mut(all: &mut SourceFetchers) -> &mut Fetchers<Value<Self>, Self::Key>;
}

#[cfg(test)]
pub(crate) trait Held: SourceFetch {
    fn world(worlds: &Worlds) -> &Self::World;
    fn world_mut(worlds: &mut Worlds) -> &mut Self::World;
}

macro_rules! sources {
    ($($source:ident => $backend:literal,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, VariantArray)]
        pub(crate) enum Source {
            $($source,)*
        }

        pub(crate) mod source {
            $(pub(crate) struct $source;)*
        }

        impl Source {
            pub(super) const fn decides_existence(self) -> bool {
                match self {
                    $(Source::$source => <source::$source as SourceFetch>::DECIDES_EXISTENCE,)*
                }
            }

            pub(super) const fn backend_label(self) -> &'static str {
                match self {
                    $(Source::$source => $backend,)*
                }
            }

            pub(super) fn send<'p>(
                self,
                call: CallRequest<'p>,
                sources: &'p dyn Sources,
                context: CallContext<'p>,
                timed: Timed<'p>,
            ) -> InFlight<'p> {
                match self {
                    $(Source::$source => send::<source::$source, dyn Sources>(
                        call, sources, context, timed, Reply::$source,
                    ),)*
                }
            }
        }

        pub(crate) trait Sources: Send + Sync $(+ Fetches<source::$source>)* {}

        impl<T: Send + Sync $(+ Fetches<source::$source>)*> Sources for T {}

        #[derive(Default)]
        #[expect(non_snake_case, reason = "each field is named for its Source variant")]
        pub(super) struct SourceFetchers {
            $($source: Fetchers<Value<source::$source>, <source::$source as SourceFetch>::Key>,)*
        }

        impl SourceFetchers {
            pub(super) fn answer(&self, id: FetcherId, key: u64) -> Option<Answer> {
                match id.source {
                    $(Source::$source => FetcherKey::answer(self.$source.of(id.owner), key),)*
                }
            }

            pub(super) fn claim(&mut self, id: FetcherId, keys: Vec<u64>) -> Vec<u64> {
                match id.source {
                    $(Source::$source => FetcherKey::claim(self.$source.of_mut(id.owner), keys),)*
                }
            }

            pub(super) fn edges(&self, id: FetcherId) -> Option<&Fetcher<bool, EdgeKey>> {
                match id.source {
                    $(Source::$source => FetcherKey::edges(self.$source.of(id.owner)),)*
                }
            }

            pub(super) fn edges_mut(&mut self, id: FetcherId) -> Option<&mut Fetcher<bool, EdgeKey>> {
                match id.source {
                    $(Source::$source => FetcherKey::edges_mut(self.$source.of_mut(id.owner)),)*
                }
            }
        }

        pub(super) enum Reply {
            $($source(<source::$source as SourceFetch>::Reply),)*
        }

        impl Reply {
            pub(super) fn land(self, store: &mut Store<'_>, call: &CallRequest<'_>) {
                match self {
                    $(Reply::$source(reply) => store.land_reply::<source::$source>(call, reply),)*
                }
            }
        }

        $(
            impl Registered for source::$source {
                const SOURCE: Source = Source::$source;

                fn fetchers(all: &SourceFetchers) -> &Fetchers<Value<Self>, Self::Key> {
                    &all.$source
                }

                fn fetchers_mut(all: &mut SourceFetchers) -> &mut Fetchers<Value<Self>, Self::Key> {
                    &mut all.$source
                }
            }
        )*

        #[cfg(test)]
        #[derive(Default)]
        #[expect(non_snake_case, reason = "each field is named for its Source variant")]
        pub(crate) struct Worlds {
            $($source: <source::$source as SourceFetch>::World,)*
        }

        $(
            #[cfg(test)]
            impl Held for source::$source {
                fn world(worlds: &Worlds) -> &Self::World {
                    &worlds.$source
                }

                fn world_mut(worlds: &mut Worlds) -> &mut Self::World {
                    &mut worlds.$source
                }
            }
        )*
    };
}

sources! {
    TesPureCoreData => "tes",
    TesTweetForVisibility => "tes",
    TesTweetForVisibilityCore => "tes",
    TesConversationControl => "tes",
    TesQuotedTweet => "tes",
    TesTweetState => "tes",
    SafetyLabels => "safety_labels",
    GizmoduckViewer => "gizmoduck",
    GizmoduckAuthor => "gizmoduck",
    Flock => "socialgraph",
    ViewerCountry => "about_this_account",
    Wingman => "wingman",
    CommunityModeration => "communities",
    CommunityModerator => "communities",
    CommunityViewerRemoved => "communities",
    ArticleLifecycle => "articles",
    ArticleMedia => "articles",
    TrustedFriends => "trusted_friends",
    UserLocation => "geoduck",
    GizmoduckActor => "gizmoduck",
    ActorEmails => "notifinfra",
    ActorPhones => "notifinfra",
}

pub(crate) const CONVERSATION_CONTROL_HEDGE_DELAY: Duration = Duration::from_millis(10);
pub(crate) const TWEET_FOR_VISIBILITY_HEDGE_DELAY: Duration = Duration::from_millis(35);
pub(crate) const TWEET_FOR_VISIBILITY_CORE_HEDGE_DELAY: Duration = Duration::from_millis(20);
pub(crate) const GIZMODUCK_VIEWER_HEDGE_DELAY: Duration = Duration::from_millis(12);
pub(crate) const GIZMODUCK_USERS_HEDGE_DELAY: Duration = Duration::from_millis(20);
pub(crate) const SOCIALGRAPH_HEDGE_DELAY: Duration = Duration::from_millis(8);
pub(crate) const STRATO_HEDGE_DELAY: Duration = Duration::from_millis(10);

pub(crate) struct Backends {
    pub(crate) tes: Arc<dyn TESClient + Send + Sync>,
    pub(crate) tes_strato: Arc<StratoGrpc>,
    pub(crate) conversation_control_hedge: HedgePolicy,
    pub(crate) tweet_for_visibility_hedge: HedgePolicy,
    pub(crate) tweet_for_visibility_core_hedge: HedgePolicy,
    pub(crate) gizmoduck: Arc<dyn GizmoduckClient + Send + Sync>,
    pub(crate) gizmoduck_viewer_hedge: HedgePolicy,
    pub(crate) gizmoduck_users_hedge: HedgePolicy,
    pub(crate) socialgraph: Arc<dyn SocialgraphClient + Send + Sync>,
    pub(crate) socialgraph_hedge: HedgePolicy,
    pub(crate) strato: StratoGrpc,
    pub(crate) stratoserver_hedge: HedgePolicy,
    pub(crate) wingman: Arc<dyn WingmanClient>,
    pub(crate) safety_labels: SlsSafetyLabelsClient,
}

pub(crate) struct ProdSources {
    backends: Backends,
}

impl ProdSources {
    pub(crate) fn new(backends: Backends) -> Self {
        Self { backends }
    }
}

impl<F: SourceFetch> Fetches<F> for ProdSources {
    fn fetch<'c>(&'c self, input: &'c Input<'c>) -> BoxFuture<'c, Result<F::Reply, Expired>> {
        Box::pin(F::fetch(&self.backends, input))
    }
}

const TEST_USERS_DTAB: &str = "/s/gizmoduck/test-users-permanent=>/s/gizmoduck/gizmoduck";

pub fn test_users_metadata() -> MetadataMap {
    let mut metadata = MetadataMap::new();
    metadata.insert("dtab-local", MetadataValue::from_static(TEST_USERS_DTAB));
    metadata
}

fn held_by(keys: &[u64], holders: Option<&HashSet<u64>>) -> RawHydrationBatch<bool> {
    HydrationBatch::from_hydrated(
        keys.iter()
            .map(|&key| {
                let held = holders.map_or(Hydrated::Failed, |holders| {
                    Hydrated::Found(holders.contains(&key))
                });
                (key, held)
            })
            .collect(),
    )
}

fn one_viewer_batch<V, E>(viewer_id: u64, answer: Result<Option<V>, E>) -> RawHydrationBatch<V> {
    HydrationBatch::from_hydrated(FxHashMap::from_iter([(viewer_id, Hydrated::from(answer))]))
}

fn all_expired<T>(expected: usize, results: &[anyhow::Result<T>]) -> bool {
    expected > 0
        && results.len() == expected
        && results
            .iter()
            .all(|result| result.as_ref().is_err_and(error_expired))
}

fn all_map_expired<K: Eq + Hash, T, S: std::hash::BuildHasher>(
    keys: impl IntoIterator<Item = K>,
    results: &std::collections::HashMap<K, anyhow::Result<T>, S>,
) -> bool {
    let mut keys = keys.into_iter();
    let Some(first) = keys.next() else {
        return false;
    };
    let is_expired = |key| {
        results
            .get(&key)
            .is_some_and(|result| result.as_ref().is_err_and(error_expired))
    };
    is_expired(first) && keys.all(is_expired)
}

struct BatchAttempt<V> {
    batch: RawHydrationBatch<V>,
    all_expired: bool,
}

impl<V> BatchAttempt<V> {
    fn into_result(self) -> Result<RawHydrationBatch<V>, Expired> {
        if self.all_expired {
            Err(Expired)
        } else {
            Ok(self.batch)
        }
    }

    fn from_results<S: BuildHasher>(
        keys: impl IntoIterator<Item = u64> + Clone,
        results: HashMap<u64, anyhow::Result<Option<V>>, S>,
    ) -> Self {
        let all_expired = all_map_expired(keys.clone(), &results);
        Self {
            batch: HydrationBatch::from_results(keys, results),
            all_expired,
        }
    }
}

impl<V> HedgeBatch<u64> for BatchAttempt<V> {
    fn is_complete(&self, keys: &[u64], not_found: NotFoundPolicy) -> bool {
        self.batch.is_complete(keys, not_found)
    }

    fn has_any_ok(&self) -> bool {
        self.batch.has_any_ok()
    }

    fn merge(self, second: Self) -> (Self, bool) {
        let (batch, rescued) = self.batch.merge(second.batch);
        (
            Self {
                batch,
                all_expired: self.all_expired && second.all_expired,
            },
            rescued,
        )
    }
}

async fn run_chunks<'a, I, V, Fut>(
    items: &'a [I],
    chunk_size: usize,
    run_chunk: impl Fn(&'a [I]) -> Fut,
) -> Result<RawHydrationBatch<V>, Expired>
where
    Fut: Future<Output = BatchAttempt<V>>,
{
    if items.is_empty() {
        return Ok(HydrationBatch::default());
    }
    if items.len() <= chunk_size {
        return run_chunk(items).await.into_result();
    }
    let attempts = join_all(items.chunks(chunk_size).map(run_chunk)).await;
    if attempts.iter().all(|attempt| attempt.all_expired) {
        return Err(Expired);
    }
    let mut results = FxHashMap::with_capacity_and_hasher(items.len(), Default::default());
    for attempt in attempts {
        for (key, hydrated) in attempt.batch.into_hydrated() {
            results.entry(key).or_insert(hydrated);
        }
    }
    Ok(HydrationBatch::from_hydrated(results))
}

async fn hedge_chunks<'a, V, Fut>(
    hedge: &HedgePolicy,
    label: HedgeLabel,
    keys: &'a [u64],
    chunk_size: usize,
    not_found: NotFoundPolicy,
    call: impl Fn(&'a [u64]) -> Fut,
) -> Result<RawHydrationBatch<V>, Expired>
where
    Fut: Future<Output = BatchAttempt<V>>,
{
    run_chunks(keys, chunk_size, |chunk| {
        let call = &call;
        hedge.run_batch(label, chunk, not_found, move || call(chunk))
    })
    .await
}

#[cfg(test)]
mod expiry_tests {
    use super::*;
    use crate::clients::hedge::{HedgeOutcome, RecordingHedgeMetrics};
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::time::{Instant, sleep};
    use tonic::Status;

    #[test]
    fn error_and_batch_expiry_classification() {
        let deadline = || anyhow::Error::new(Status::deadline_exceeded("budget exhausted"));
        let client_timer =
            || anyhow::Error::new(Status::from_error(Box::new(tonic::TimeoutExpired(()))));
        let unavailable = || anyhow::Error::new(Status::unavailable("backend down"));

        assert!(error_expired(&deadline()));
        assert!(error_expired(&client_timer()));
        assert!(!error_expired(&unavailable()));

        let empty: [anyhow::Result<()>; 0] = [];
        assert!(!all_expired(0, &empty));
        assert!(!all_expired(2, &[Err::<(), _>(deadline())]));
        assert!(!all_expired(2, &[Ok(()), Err(deadline())]));
        assert!(!all_expired(
            2,
            &[Err::<(), _>(deadline()), Err(unavailable())]
        ));
        assert!(all_expired(
            2,
            &[Err::<(), _>(deadline()), Err(client_timer())]
        ));

        let partial_map = HashMap::from([(1u64, Err::<(), _>(deadline()))]);
        assert!(!all_map_expired([1u64, 2u64], &partial_map));
        assert!(all_map_expired([1u64], &partial_map));
        assert!(!all_map_expired(std::iter::empty::<u64>(), &partial_map));
    }

    #[tokio::test(start_paused = true)]
    async fn hedge_chunks_hedges_independently_fast_paths_single_chunk_and_classifies_expiry() {
        let delay = Duration::from_millis(20);
        let label = ("tes", "chunk_test");
        fn chunk_batch(
            chunk: &[u64],
            mut make: impl FnMut(u64) -> Hydrated<u64>,
        ) -> RawHydrationBatch<u64> {
            HydrationBatch::from_hydrated(chunk.iter().map(|&k| (k, make(k))).collect())
        }

        let recorded = Mutex::new(Vec::<Vec<u64>>::new());
        let chunk2_attempts = AtomicUsize::new(0);
        let metrics = Arc::new(RecordingHedgeMetrics::default());
        let policy = HedgePolicy::funded_with(delay, 1, Arc::clone(&metrics) as _);
        let start = Instant::now();
        let out = hedge_chunks(
            &policy,
            label,
            &[1, 2, 3, 4],
            2,
            NotFoundPolicy::Complete,
            |chunk| {
                recorded.lock().unwrap().push(chunk.to_vec());
                let is_chunk2 = chunk.first() == Some(&3);
                let attempt = if is_chunk2 {
                    chunk2_attempts.fetch_add(1, Ordering::SeqCst)
                } else {
                    0
                };
                async move {
                    let ms = if !is_chunk2 || attempt > 0 { 5 } else { 100 };
                    sleep(Duration::from_millis(ms)).await;
                    BatchAttempt {
                        batch: chunk_batch(chunk, |k| {
                            Hydrated::Found(k * 10 + u64::try_from(attempt).unwrap())
                        }),
                        all_expired: false,
                    }
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(start.elapsed(), delay + Duration::from_millis(5));
        assert_eq!(
            [1, 2, 3, 4].map(|k| out.hydrated(&k).cloned()),
            [
                Some(Hydrated::Found(10)),
                Some(Hydrated::Found(20)),
                Some(Hydrated::Found(31)),
                Some(Hydrated::Found(41)),
            ]
        );
        let calls = recorded.into_inner().unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls.iter().filter(|c| **c == [1, 2]).count(), 1);
        assert_eq!(calls.iter().filter(|c| **c == [3, 4]).count(), 2);
        assert_eq!(
            metrics.take(),
            [(label, HedgeOutcome::Fired), (label, HedgeOutcome::Won)]
        );

        for (slow, expected_calls, expected_ms) in [(false, 1usize, 5u64), (true, 2, 25)] {
            let attempts = AtomicUsize::new(0);
            let policy = HedgePolicy::funded(delay, 1);
            let start = Instant::now();
            let out = hedge_chunks(
                &policy,
                label,
                &[1u64, 2],
                2,
                NotFoundPolicy::Complete,
                |chunk| {
                    let attempt = attempts.fetch_add(1, Ordering::SeqCst);
                    async move {
                        let ms = if slow && attempt == 0 { 100 } else { 5 };
                        sleep(Duration::from_millis(ms)).await;
                        BatchAttempt {
                            batch: chunk_batch(chunk, Hydrated::Found),
                            all_expired: false,
                        }
                    }
                },
            )
            .await
            .unwrap();
            assert_eq!(start.elapsed(), Duration::from_millis(expected_ms));
            assert_eq!(attempts.load(Ordering::SeqCst), expected_calls);
            assert_eq!(
                [1, 2].map(|k| out.hydrated(&k).cloned()),
                [Some(Hydrated::Found(1)), Some(Hydrated::Found(2))]
            );
        }

        let unfunded = HedgePolicy::unfunded(delay);
        let partial = hedge_chunks(
            &unfunded,
            label,
            &[1, 2, 3, 4],
            2,
            NotFoundPolicy::Complete,
            |chunk| async move {
                let expired = chunk.first() == Some(&3);
                BatchAttempt {
                    batch: chunk_batch(chunk, |k| {
                        if expired {
                            Hydrated::Failed
                        } else {
                            Hydrated::Found(k)
                        }
                    }),
                    all_expired: expired,
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(
            [1, 2, 3, 4].map(|k| partial.hydrated(&k).cloned()),
            [
                Some(Hydrated::Found(1)),
                Some(Hydrated::Found(2)),
                Some(Hydrated::Failed),
                Some(Hydrated::Failed),
            ]
        );

        let all_exp = hedge_chunks(
            &unfunded,
            label,
            &[1, 2, 3, 4],
            2,
            NotFoundPolicy::Complete,
            |chunk| async move {
                BatchAttempt {
                    batch: chunk_batch(chunk, |_| Hydrated::Failed),
                    all_expired: true,
                }
            },
        )
        .await;
        assert_eq!(all_exp.err(), Some(Expired));
    }
}

#[cfg(test)]
pub(crate) use in_memory::{Fault, InMemoryCall, InMemorySources, control, found_user, suspended};

#[cfg(test)]
mod fake_backends;

#[cfg(test)]
mod in_memory;
