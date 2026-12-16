use crate::clients::hedge::{HedgeBatch, HedgeBudget};
use crate::clients::socialgraph_client::{EdgeQuery, SocialgraphClient};
use crate::clients::wingman_client::WingmanClient;
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::community_source::{CommunityPost, CommunitySource};
use crate::hydration::decode::author::{AuthorFallbackCache, AuthorNotFound};
use crate::hydration::decode::tweet::TweetFallbackCache;
use crate::hydration::execute::{send, InFlight, Timed};
use crate::hydration::fetcher::{Fetcher, FetcherId, Fetchers};
use crate::hydration::hydrator::{Edge, EdgeKey};
use crate::hydration::inventory::Answer;
use crate::hydration::store::{CallRequest, FetcherKey, Store};
use crate::hydration::tweet_source::TweetSource;
use crate::metrics::RequestMetrics;
use futures::future::BoxFuture;
use rustc_hash::FxHashMap;
use std::collections::HashSet;
use std::future::Future;
use std::hash::Hash;
use std::iter;
use std::sync::Arc;
use strum::VariantArray;
use tonic::metadata::{MetadataMap, MetadataValue};
use xai_core_entities::gizmoduck_client::{GizmoduckClient, QueryFields};
use xai_core_entities::tweet_entity_service_client::TESClient;
use xai_safety_label_source::SafetyLabelSource;
use xai_strato::StratoGrpc;

mod gizmoduck;
mod safety_labels;
mod socialgraph;
mod strato;
mod tes;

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

    fn count_missing(_: &CallContext<'_>, reply: Self::Reply) -> Self::Reply {
        reply
    }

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

    fn ran_out(&self) -> bool {
        false
    }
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
    #[cfg(test)]
    pub(crate) fetcher: FetcherId,
}

pub(crate) struct CallContext<'p> {
    pub(crate) metrics: &'p RequestMetrics,
    pub(crate) label: (&'static str, &'static str),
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

pub(crate) struct Backends {
    pub(crate) tes: Arc<dyn TESClient + Send + Sync>,
    pub(crate) conversation_control_hedge: HedgeBudget,
    pub(crate) tweet_for_visibility_hedge: HedgeBudget,
    pub(crate) tweets: TweetSource,
    pub(crate) gizmoduck: Arc<dyn GizmoduckClient + Send + Sync>,
    pub(crate) gizmoduck_viewer_hedge: HedgeBudget,
    pub(crate) gizmoduck_users_hedge: HedgeBudget,
    pub(crate) socialgraph: Arc<dyn SocialgraphClient + Send + Sync>,
    pub(crate) strato: StratoGrpc,
    pub(crate) wingman: Arc<dyn WingmanClient>,
    pub(crate) safety_labels: Arc<SafetyLabelSource>,
    pub(crate) communities: CommunitySource,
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

fn status_expired(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::DeadlineExceeded
        || iter::successors(std::error::Error::source(status), |err| err.source())
            .any(|err| err.is::<tonic::TimeoutExpired>())
}

fn error_expired(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.is::<tonic::TimeoutExpired>()
            || cause
                .downcast_ref::<tonic::Status>()
                .is_some_and(|status| status.code() == tonic::Code::DeadlineExceeded)
    })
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

struct BatchAttempt<B> {
    batch: B,
    all_expired: bool,
}

impl<B> BatchAttempt<B> {
    fn into_result(self) -> Result<B, Expired> {
        if self.all_expired {
            Err(Expired)
        } else {
            Ok(self.batch)
        }
    }
}

impl<K, B: HedgeBatch<K>> HedgeBatch<K> for BatchAttempt<B> {
    fn is_complete(&self, keys: &[K]) -> bool {
        self.batch.is_complete(keys)
    }

    fn has_any_ok(&self) -> bool {
        self.batch.has_any_ok()
    }

    fn merge(self, second: Self) -> Self {
        Self {
            batch: self.batch.merge(second.batch),
            all_expired: self.all_expired && second.all_expired,
        }
    }
}

#[cfg(test)]
mod expiry_tests {
    use super::*;
    use std::collections::HashMap;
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
}

#[cfg(test)]
pub(crate) use in_memory::{control, found_user, suspended, Fault, InMemoryCall, InMemorySources};

#[cfg(test)]
mod fake_backends;

#[cfg(test)]
mod in_memory;
