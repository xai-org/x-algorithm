use crate::hydration::AuthorNotFound;
use crate::hydration::batch::{HydrationBatch, RawHydrationBatch};
use crate::hydration::fallback_cache::{Column, FallbackCache, FallbackCaches};
use crate::hydration::fetcher::Owner;
use crate::hydration::metrics::{
    record_keyed_hydrator_request, record_pure_core_cache, record_request_country,
};
use crate::hydration::sources::{
    Batches, CallContext, Expired, Fetches, Reply, SourceFetch, Sources,
};
use crate::hydration::store::{CallRequest, Store};
use crate::hydration::{Hydration, HydrationPlan, HydrationRequest, Hydrator, Hydrators};
use crate::metrics::families::{
    AGE_UNVERIFIED_REQUESTS, HYDRATOR_EXPANDED_BATCHES, HYDRATOR_EXPANDED_KEYS,
    HYDRATOR_LATENCY_MS, REQUESTS_BY_VIEWER_STATE,
};
use crate::metrics::{Metrics, RequestLevel, RequestMetrics};
use crate::models::{Viewer, ViewerAge};
use crate::params::{CountryList, CountryLists};
use futures::stream::{FuturesUnordered, StreamExt};
use rustc_hash::FxHashMap;
use std::future::Future;
use std::mem;
use std::pin::Pin;
use std::time::{Duration, Instant};
use xai_x_rpc::WithBudget;

#[derive(Debug, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum NoViewerState {
    LoggedOut,
    NotFound,
    Failed,
}

#[derive(Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
enum UnverifiedAge {
    Adult,
    NotStated,
}

const AGE_VERIFICATION_LISTS: [CountryList; 2] =
    [CountryList::AgeVerification, CountryList::Tombstone];

fn default_age_verification_country(code: &str) -> Option<&'static str> {
    AGE_VERIFICATION_LISTS
        .into_iter()
        .find_map(|list| list.names_by_default(code))
}

fn age_verification_prompted(
    viewer: &Viewer,
    request_country: Option<&str>,
) -> Option<(&'static str, UnverifiedAge)> {
    let Viewer::LoggedIn {
        profile,
        has_age_verified_18_label,
        ..
    } = viewer
    else {
        return None;
    };
    if *has_age_verified_18_label || profile.has_idv_premium {
        return None;
    }
    let age = match profile.viewer_age {
        ViewerAge::Known(_) if profile.is_underage() => return None,
        ViewerAge::Known(_) => UnverifiedAge::Adult,
        ViewerAge::NotStated => UnverifiedAge::NotStated,
        ViewerAge::Unknown => return None,
    };
    let country = default_age_verification_country(request_country?)?;
    Some((country, age))
}

fn record_age_verification_prompted(
    metrics: &Metrics,
    plan: &HydrationPlan,
    hydration: &Hydration,
) {
    let answered = hydration
        .viewer_failed
        .intersection(Hydrators::VIEWER_AGE_VERIFICATION)
        .is_empty();
    if plan.reads_age_verification()
        && answered
        && let Some((country, age)) = age_verification_prompted(
            &hydration.viewer.viewer,
            hydration.viewer.facts.request_country(),
        )
    {
        metrics.count(&AGE_UNVERIFIED_REQUESTS, [country, age.into()], 1);
    }
}

fn record_viewer(metrics: &RequestMetrics, plan: &HydrationPlan, hydration: &Hydration) {
    record_age_verification_prompted(metrics.plain(), plan, hydration);
    if !plan.reads_viewer_profile() {
        return;
    }
    record_request_country(metrics.plain(), hydration.viewer.facts.request_country());
    if !plan.reads_viewer_safety() {
        return;
    }
    let state = match &hydration.viewer.viewer {
        Viewer::LoggedOut => NoViewerState::LoggedOut.into(),
        Viewer::LoggedIn { .. } if hydration.viewer_failed.contains(Hydrator::ViewerSafety) => {
            NoViewerState::Failed.into()
        }
        Viewer::LoggedIn { .. } => hydration
            .viewer_state
            .map_or(NoViewerState::NotFound.into(), <&str>::from),
    };
    metrics.count(&REQUESTS_BY_VIEWER_STATE, [state], 1);
}

pub(super) type InFlight<'p> = Pin<Box<dyn Future<Output = (CallRequest<'p>, Reply)> + Send + 'p>>;

pub(super) struct Timed<'p> {
    metrics: &'p RequestMetrics,
    backend: &'static str,
    call: &'static str,
    call_deadline: Duration,
    candidate_count_by_claimed_key: FxHashMap<u64, usize>,
}

impl Timed<'_> {
    async fn run<B: Batches>(
        &self,
        call: impl Future<Output = Result<B, Expired>>,
        queries: usize,
    ) -> B {
        let start = Instant::now();
        let answer = call
            .with_budget(self.call_deadline)
            .await
            .unwrap_or(Err(Expired));
        record_keyed_hydrator_request(
            self.metrics,
            self.backend,
            self.call,
            &self.candidate_count_by_claimed_key,
            answer.as_ref(),
            start.elapsed().as_secs_f64() * 1000.0,
        );
        answer.unwrap_or_else(|Expired| {
            let claimed = self.candidate_count_by_claimed_key.keys().copied();
            B::timed_out(HydrationBatch::failed(claimed), queries)
        })
    }
}

pub(super) fn send<'p, F: SourceFetch, S: Fetches<F> + ?Sized>(
    call: CallRequest<'p>,
    sources: &'p S,
    context: CallContext<'p>,
    timed: Timed<'p>,
    reply: fn(F::Reply) -> Reply,
) -> InFlight<'p> {
    Box::pin(async move {
        let input = call.input(context.metrics);
        let fetched = timed.run(sources.fetch(&input), call.queries().len()).await;
        let fetched = F::count(&context, &input, F::fall_back(&context, &input, fetched));
        (call, reply(fetched))
    })
}

fn needs_age_verification_country(
    request_country: Option<&str>,
    country_lists: Option<&CountryLists>,
) -> bool {
    let Some(code) = request_country else {
        return false;
    };
    default_age_verification_country(code).is_some()
        || country_lists.is_some_and(|lists| {
            AGE_VERIFICATION_LISTS
                .into_iter()
                .any(|list| lists.contains(list, code))
        })
}

impl HydrationPlan {
    pub(crate) async fn hydrate(
        &self,
        sources: &dyn Sources,
        request: HydrationRequest<'_>,
    ) -> Hydration {
        debug_assert!(
            matches!(request.metrics.level(), RequestLevel::Named(level) if level == self.level()),
            "{:?} hydrates under another request's metrics",
            self.level()
        );
        let started = Instant::now();
        let skip_viewer_labels = self.viewer_labels_only_age_gate()
            && !needs_age_verification_country(
                request.facts.request_country(),
                request.country_lists,
            );
        let mut store = Store::new(
            self,
            request.facts,
            &request.raw_candidates,
            request.retweet_merge,
        )
        .with_skip_viewer_labels(skip_viewer_labels)
        .with_quotes(request.quotes)
        .with_users(&request.users);
        let mut running: FuturesUnordered<InFlight<'_>> = FuturesUnordered::new();
        let (mut core_landed, mut tweets_landed) = (None, None);
        let pure_core_cache = request
            .fallback_caches
            .tweets
            .as_ref()
            .filter(|_| request.fallback_caches.pure_core_read_through && self.reads_tweet());
        let initial_seed = pure_core_cache.and_then(|tweet_cache| {
            let (seeded, all_hit) = store.seed_initial_pure_core_from_cache(tweet_cache)?;
            if all_hit {
                core_landed = Some(Duration::ZERO);
            }
            Some((seeded, all_hit))
        });
        let mut extra_hits = 0usize;
        let mut extra_misses = 0usize;
        loop {
            while let Some(call) = store.next_call() {
                running.push(self.send(call, sources, request.fallback_caches, request.metrics));
            }
            let Some((call, reply)) = running.next().await else {
                break;
            };
            let group = call.group;
            if call.is_first && group.nodes.contains(Hydrator::PureCore) {
                core_landed = Some(started.elapsed());
            }
            if call.is_first && group.nodes.contains(Hydrator::Tweet) {
                tweets_landed = Some(started.elapsed());
            }
            if store.land(&call, reply)
                && let Some(tweet_cache) = pure_core_cache
                && group.nodes.contains(Hydrator::PureCore)
            {
                let extra = store.seed_pure_core_from_cache(tweet_cache);
                extra_hits += extra.hits;
                extra_misses += extra.misses;
            }
        }
        let metrics = request.metrics;
        if let Some((seeded, all_hit)) = initial_seed {
            record_pure_core_cache(
                metrics,
                seeded.hits,
                seeded.misses,
                all_hit,
                seeded.hits + extra_hits,
                seeded.misses + extra_misses,
            );
        }
        if let Some(tes_joined) = core_landed.max(tweets_landed) {
            metrics.plain().observe(
                &HYDRATOR_LATENCY_MS,
                ["tes", "join"],
                tes_joined.as_secs_f64() * 1000.0,
            );
        }
        let hydration = store.assemble(metrics);
        record_viewer(metrics, self, &hydration);
        hydration
    }

    fn send<'p>(
        &self,
        mut call: CallRequest<'p>,
        sources: &'p dyn Sources,
        fallback_caches: &'p FallbackCaches,
        metrics: &'p RequestMetrics,
    ) -> InFlight<'p> {
        let call_deadline = self.call_deadline(call.group, call.claimed_edges());
        let plain = metrics.plain();
        let group = call.group;
        let (backend, call_name) = group.label();
        if !call.is_first {
            let keys = call.key_count as u64;
            plain.count(&HYDRATOR_EXPANDED_BATCHES, [backend, call_name], 1);
            plain.count(&HYDRATOR_EXPANDED_KEYS, [backend, call_name], keys);
        }
        let timed = Timed {
            metrics,
            backend,
            call: call_name,
            call_deadline,
            candidate_count_by_claimed_key: mem::take(&mut call.candidate_count_by_claimed_key),
        };
        let is_request = group.fetcher.owner == Owner::Request;
        let context = CallContext {
            metrics,
            tweet_cache: fallback_caches.tweets.as_ref(),
            author_cache: fallback_caches.authors.as_ref().filter(|_| is_request),
            author_not_found: if is_request {
                self.level().spec().author_not_found()
            } else {
                AuthorNotFound::Unresolves
            },
        };
        group.fetcher.source.send(call, sources, context, timed)
    }
}

pub(super) fn fall_back<C: Column>(
    metrics: &Metrics,
    cache: Option<&FallbackCache<C::Entry>>,
    batch: RawHydrationBatch<C::Value>,
) -> RawHydrationBatch<C::Value> {
    match cache {
        Some(cache) => cache.resolve_hydration_batch::<C>(metrics, batch),
        None => batch,
    }
}

#[cfg(test)]
mod tests;
