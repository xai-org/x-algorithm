use super::{
    all_map_expired, error_expired, one_viewer_batch, source, Backends, BatchAttempt, CallContext,
    Expired, Input, SourceFetch,
};
use crate::clients::gizmoduck_client::{get_users, get_viewer};
use crate::clients::hedge::{HedgeBatch, HedgeBudget};
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::decode::author::{
    decoded_actor, decoded_author, AuthorSafetyColumn, AuthorWithLabelsColumn, DecodedActor,
    DecodedAuthor,
};
use crate::hydration::decode::viewer::{decode_viewer, DecodedViewer};
use crate::hydration::execute::fall_back;
use rustc_hash::FxHashMap;
use std::time::Duration;
use tracing::warn;
use xai_core_entities::entities::{GizmoduckUserResult, UserResponseState};
use xai_core_entities::gizmoduck_client::{GizmoduckClient, QueryFields};
#[cfg(test)]
use {super::InMemoryCall, std::collections::HashMap, xai_core_entities::entities::GizmoduckUser};

const GIZMODUCK_HEDGE_DELAY: Duration = Duration::from_millis(20);

struct ViewerAttempt {
    hydrated: Hydrated<DecodedViewer>,
    error: Option<anyhow::Error>,
}

impl ViewerAttempt {
    fn is_expired(&self) -> bool {
        self.error.as_ref().is_some_and(error_expired)
    }
}

impl HedgeBatch<u64> for ViewerAttempt {
    fn is_complete(&self, _: &[u64]) -> bool {
        matches!(self.hydrated, Hydrated::Found(_))
    }

    fn has_any_ok(&self) -> bool {
        matches!(
            self.hydrated,
            Hydrated::Found(_) | Hydrated::NotFound | Hydrated::Partial(_)
        )
    }

    fn merge(self, second: Self) -> Self {
        let rank_self = self.hydrated.hedge_rank();
        let rank_second = second.hydrated.hedge_rank();
        if rank_second > rank_self
            || (rank_second == rank_self && self.is_expired() && !second.is_expired())
        {
            second
        } else {
            self
        }
    }
}

fn decoded_viewer(
    result: Option<GizmoduckUserResult>,
    fields: &[QueryFields],
) -> Hydrated<DecodedViewer> {
    let Some(result) = result else {
        return Hydrated::NotFound;
    };
    match result.response_state {
        Some(UserResponseState::Failed | UserResponseState::Filtered) => Hydrated::Failed,
        None | Some(UserResponseState::Partial) => {
            Hydrated::Partial(decode_viewer(result.user.as_ref(), fields))
        }
        Some(UserResponseState::NotFound) => Hydrated::NotFound,
        Some(_) => match result.user.as_ref() {
            Some(user) => Hydrated::Found(decode_viewer(Some(user), fields)),
            None => Hydrated::NotFound,
        },
    }
}

async fn fetch_viewer(
    gizmoduck: &(dyn GizmoduckClient + Send + Sync),
    budget: &HedgeBudget,
    viewer_id: u64,
    fields: &[QueryFields],
) -> Result<RawHydrationBatch<DecodedViewer>, Expired> {
    let attempt = budget
        .run_batch(GIZMODUCK_HEDGE_DELAY, &[viewer_id], || async {
            match get_viewer(gizmoduck, viewer_id, fields).await {
                Ok(result) => ViewerAttempt {
                    hydrated: decoded_viewer(result, fields),
                    error: None,
                },
                Err(error) => ViewerAttempt {
                    hydrated: Hydrated::Failed,
                    error: Some(error),
                },
            }
        })
        .await;
    if attempt.is_expired() {
        return Err(Expired);
    }
    let viewer = match attempt.hydrated {
        Hydrated::Found(viewer) | Hydrated::Partial(viewer) => Ok(Some(viewer)),
        Hydrated::NotFound => Ok(Some(DecodedViewer::default())),
        Hydrated::Failed | Hydrated::Unanswered => {
            if let Some(error) = attempt.error {
                warn!(%error, "Gizmoduck viewer lookup failed; failing open");
            }
            Err(())
        }
    };
    Ok(one_viewer_batch(viewer_id, viewer))
}

async fn fetch_users<T: Send>(
    gizmoduck: &(dyn GizmoduckClient + Send + Sync),
    budget: &HedgeBudget,
    keys: &[u64],
    fields: &[QueryFields],
    decode: fn(Hydrated<GizmoduckUserResult>) -> Hydrated<T>,
) -> Result<RawHydrationBatch<T>, Expired> {
    budget
        .run_batch(GIZMODUCK_HEDGE_DELAY, keys, || async {
            let mut users = get_users(gizmoduck, keys, fields).await;
            let all_expired = all_map_expired(keys.iter().map(|&key| key.cast_signed()), &users);
            let mut results = FxHashMap::with_capacity_and_hasher(keys.len(), Default::default());
            for &key in keys {
                results.entry(key).or_insert_with(|| {
                    users
                        .remove(&key.cast_signed())
                        .map_or(Hydrated::Unanswered, |user| decode(user.into()))
                });
            }
            BatchAttempt {
                batch: HydrationBatch::from_hydrated(results),
                all_expired,
            }
        })
        .await
        .into_result()
}

impl SourceFetch for source::GizmoduckViewer {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<DecodedViewer>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        fetch_viewer(
            &*backends.gizmoduck,
            &backends.gizmoduck_viewer_hedge,
            viewer_id,
            input.fields,
        )
        .await
    }

    #[cfg(test)]
    type World = HashMap<u64, GizmoduckUser>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed_with(input.viewer_id.as_slice(), |viewer_id| {
            Some(decode_viewer(world.get(&viewer_id), input.fields))
        })
    }
}

impl SourceFetch for source::GizmoduckAuthor {
    const DECIDES_EXISTENCE: bool = true;
    type Key = u64;
    type Reply = RawHydrationBatch<DecodedAuthor>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        fetch_users(
            &*backends.gizmoduck,
            &backends.gizmoduck_users_hedge,
            input.keys,
            input.fields,
            decoded_author,
        )
        .await
    }

    fn fall_back(
        context: &CallContext<'_>,
        input: &Input<'_>,
        authors: Self::Reply,
    ) -> Self::Reply {
        let authors = if input.fields.contains(&QueryFields::LABELS) {
            fall_back::<AuthorWithLabelsColumn>(
                context.metrics.plain(),
                context.author_cache,
                authors,
            )
        } else {
            fall_back::<AuthorSafetyColumn>(context.metrics.plain(), context.author_cache, authors)
        };
        context.author_not_found.read(authors)
    }

    #[cfg(test)]
    type World = HashMap<u64, GizmoduckUserResult>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        users(world, input, call).map_hydrated(decoded_author)
    }
}

impl SourceFetch for source::GizmoduckActor {
    const DECIDES_EXISTENCE: bool = true;
    type Key = u64;
    type Reply = RawHydrationBatch<DecodedActor>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        fetch_users(
            &*backends.gizmoduck,
            &backends.gizmoduck_users_hedge,
            input.keys,
            input.fields,
            decoded_actor,
        )
        .await
    }

    #[cfg(test)]
    type World = HashMap<u64, GizmoduckUserResult>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        users(world, input, call).map_hydrated(decoded_actor)
    }
}

#[cfg(test)]
fn users(
    world: &HashMap<u64, GizmoduckUserResult>,
    input: &Input<'_>,
    call: &InMemoryCall<'_>,
) -> RawHydrationBatch<GizmoduckUserResult> {
    let users = call.keyed(input.keys, world);
    if call.answers_partial() {
        users.map(|user| GizmoduckUserResult {
            response_state: Some(UserResponseState::Partial),
            ..user
        })
    } else {
        users
    }
}

#[cfg(test)]
mod tests {
    use crate::clients::socialgraph_client::Graph;
    use crate::hydration::decode::author::fallback_cache;
    use crate::hydration::execute::tests::{call_labels, executor, VIEWER};
    use crate::hydration::fallback_cache::FallbackCaches;
    use crate::hydration::sources::{suspended, Fault, InMemorySources, Source};
    use crate::hydration::HydrationRequest;
    use crate::hydration::{
        Cause, HydrationPlan, Hydrator, Hydrators, Lookup, Relation, Unresolved,
    };
    use crate::metrics::families::HYDRATOR_LATENCY_MS;
    use crate::metrics::{Endpoint, Metrics, RequestLevel};
    use crate::models::{AuthorId, RequestFacts, RetweetMerge};
    use crate::rules::SafetyLevel;
    use crate::scenario::{protected_user, raw, reaction_to};
    use xai_core_entities::gizmoduck_client::QueryFields;

    #[tokio::test]
    async fn a_reacted_to_author_lookup_neither_reads_nor_writes_the_author_fallback_cache() {
        let sources = InMemorySources::default()
            .tweet(1, 70)
            .tweet(2, 10)
            .tweet_features(2, reaction_to(7, 70))
            .tweet(3, 10)
            .tweet_features(3, reaction_to(8, 71))
            .tweet(4, 71)
            .authors(&[10])
            .user(70, protected_user(70))
            .user(71, protected_user(71));
        let caches = FallbackCaches {
            tweets: None,
            authors: Some(fallback_cache(8)),
            ..FallbackCaches::default()
        };
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged)
            .fallback_caches(caches);
        let first = scenario.hydrate(&[raw(1, None), raw(3, None)]).await;
        assert!(first.candidates[1].post.reacted_to_author_is_protected);

        let sources = scenario.sources();
        sources.break_source(Source::GizmoduckAuthor, Fault::Fails);
        sources.break_source((Relation::ReactedTo, Source::GizmoduckAuthor), Fault::Fails);
        let second = scenario
            .hydrate(&[raw(1, None), raw(2, None), raw(4, None)])
            .await;
        assert!(second.candidates[0].author.features.is_protected);
        assert!(!second.candidates[1].post.reacted_to_author_is_protected);
        assert_eq!(
            second.failed_nodes,
            [
                Ok(Hydrators::empty()),
                Ok(Hydrators::of(Hydrator::ReactedToAuthorSafety)),
                Err(Unresolved {
                    lookup: Lookup::Author,
                    cause: Cause::Failed,
                }),
            ]
        );
    }

    #[tokio::test]
    async fn user_rows_ask_the_actor_source_by_user_without_pure_core_and_ask_a_repeated_user_once()
    {
        use crate::hydration::{HydratedUser, RequestRows};
        let sources = InMemorySources::default()
            .user(10, suspended())
            .authors(&[20])
            .edge(Graph::Blocks, VIEWER, 20)
            .fail_key(Source::GizmoduckActor, 30);
        let plan = HydrationPlan::with_rows(
            SafetyLevel::QuotedTweetRules,
            RequestRows::Users,
            Hydrators::of(Hydrator::AuthorSafety).with(Hydrator::Blocks),
        );
        let caches = FallbackCaches::default();
        let users = [10, 20, 10, 30].map(AuthorId).to_vec();
        let (metrics, recording) = Metrics::recording();
        let hydration = plan
            .hydrate(
                &sources,
                HydrationRequest::for_users(
                    RequestFacts::logged_in(VIEWER),
                    users,
                    &caches,
                    &metrics.request(
                        Endpoint::EvaluateTweets,
                        RequestLevel::Named(SafetyLevel::QuotedTweetRules),
                    ),
                ),
            )
            .await;
        assert_eq!(call_labels(&sources), ["Flock blocks", "GizmoduckActor"]);
        let latencies = recording.take(&HYDRATOR_LATENCY_MS.family);
        assert!(
            !latencies.is_empty()
                && latencies
                    .iter()
                    .all(|sample| sample.label("call") != Some("join")),
            "a hydration that calls no TES records its calls' latency and no join"
        );
        assert_eq!(sources.keys(Source::GizmoduckActor), [vec![10, 20, 30]]);
        assert!(matches!(
            hydration.user(AuthorId(10)),
            Some(HydratedUser::Resolved { user, edges, failed })
                if user.features.is_suspended && !edges.contains(Hydrator::Blocks) && failed.is_empty()
        ));
        assert!(matches!(
            hydration.user(AuthorId(20)),
            Some(HydratedUser::Resolved { edges, failed, .. })
                if edges.contains(Hydrator::Blocks) && failed.is_empty()
        ));
        assert!(matches!(
            hydration.user(AuthorId(30)),
            Some(HydratedUser::Unresolved(Cause::Failed))
        ));
    }

    #[tokio::test]
    async fn gizmoduck_calls_ask_only_for_the_fields_the_level_reads() {
        use crate::metrics::families::REQUESTS_BY_VIEWER_STATE;
        use xai_core_entities::entities::{GizmoduckUser, Safety};
        use QueryFields::{ACCOUNT, EXTENDED_PROFILE, LABELS, MUTE_SETTINGS, SAFETY};

        for (level, country, viewer_fields, author_fields, records_viewer_state) in [
            (
                SafetyLevel::TimelineHome,
                "US",
                vec![ACCOUNT, EXTENDED_PROFILE],
                vec![SAFETY],
                false,
            ),
            (
                SafetyLevel::TimelineHomeRecommendations,
                "US",
                vec![ACCOUNT, EXTENDED_PROFILE],
                vec![SAFETY, LABELS],
                false,
            ),
            (
                SafetyLevel::TimelineHomeHydration,
                "US",
                vec![ACCOUNT, EXTENDED_PROFILE, SAFETY],
                vec![SAFETY],
                true,
            ),
            (
                SafetyLevel::TimelineHomeHydration,
                "GB",
                vec![ACCOUNT, EXTENDED_PROFILE, SAFETY, LABELS],
                vec![SAFETY],
                true,
            ),
        ] {
            let (metrics, recording) = Metrics::recording();
            let sources = InMemorySources::default().tweet(1, 10).viewer(
                VIEWER,
                GizmoduckUser {
                    safety: Safety {
                        suspended: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            let scenario = executor(sources, level, Some(VIEWER))
                .country(country)
                .metrics(metrics);
            let sources = scenario.sources();
            scenario.hydrate(&[raw(1, None)]).await;
            assert_eq!(
                sources.fields(Source::GizmoduckViewer),
                [viewer_fields],
                "{level:?} {country}"
            );
            assert_eq!(
                sources.fields(Source::GizmoduckAuthor),
                [author_fields],
                "{level:?} {country}"
            );
            let states: Vec<Option<String>> = recording
                .take(&REQUESTS_BY_VIEWER_STATE.family)
                .into_iter()
                .map(|sample| sample.label("state").map(str::to_owned))
                .collect();
            let expected_states = if records_viewer_state {
                vec![Some("suspended".to_owned())]
            } else {
                vec![]
            };
            assert_eq!(states, expected_states, "{level:?}");
        }

        let sources = InMemorySources::default().authors(&[10]);
        let caches = FallbackCaches::default();
        let metrics = Metrics::none().request(
            Endpoint::FilterNotifications,
            RequestLevel::Named(SafetyLevel::NotificationsFollow),
        );
        crate::rules::RuleEngine::for_tests()
            .plan(SafetyLevel::NotificationsFollow)
            .hydrate(
                &sources,
                HydrationRequest::for_users(
                    RequestFacts::logged_in(VIEWER),
                    vec![AuthorId(10)],
                    &caches,
                    &metrics,
                ),
            )
            .await;
        assert_eq!(
            sources.fields(Source::GizmoduckViewer),
            [vec![ACCOUNT, SAFETY, LABELS, MUTE_SETTINGS]]
        );
    }

    #[tokio::test]
    async fn viewer_labels_follow_live_country_lists_and_omit_when_country_is_absent() {
        use crate::params::CountryLists;
        use crate::rules::RuleEngine;
        use crate::scenario::Scenario;
        use std::sync::Arc;
        use QueryFields::{ACCOUNT, EXTENDED_PROFILE, LABELS, SAFETY};

        let absent_country_sources = InMemorySources::default().tweet(1, 10);
        let scenario = Scenario::new(absent_country_sources, SafetyLevel::TimelineHomeHydration)
            .viewer(Some(VIEWER));
        let sources = scenario.sources();
        scenario.hydrate(&[raw(1, None)]).await;
        assert_eq!(
            sources.fields(Source::GizmoduckViewer),
            [vec![ACCOUNT, EXTENDED_PROFILE, SAFETY]]
        );

        let country_lists = Arc::new(CountryLists::starting_at_default());
        country_lists.refresh(
            &xai_feature_switches::FeatureSwitches::load_string(
                r#"
country_specific_nsfw_content_gating:
  parameters:
    country_specific_nsfw_content_gating_age_verification_countries:
      type: array
      default:
      - "US"
"#,
            )
            .unwrap(),
        );
        let live_sources = InMemorySources::default().tweet(1, 10).authors(&[10]);
        let scenario = executor(
            live_sources,
            SafetyLevel::TimelineHomeHydration,
            Some(VIEWER),
        )
        .country("US");
        let sources = scenario.sources();
        scenario
            .evaluate_with(
                RuleEngine::with_country_lists(country_lists),
                &[raw(1, None)],
            )
            .await;
        assert_eq!(
            sources.fields(Source::GizmoduckViewer),
            [vec![ACCOUNT, EXTENDED_PROFILE, SAFETY, LABELS]]
        );
    }

    #[tokio::test]
    async fn safety_only_author_cache_writes_never_poison_label_reading_levels() {
        use crate::models::AuthorLabel;
        use xai_core_entities::entities::{
            GizmoduckUser, GizmoduckUserResult, Label, Labels, Safety, UserResponseState,
        };
        use xai_x_thrift::user_labels::LabelValue;

        let labeled = |is_suspended| GizmoduckUserResult {
            user: Some(GizmoduckUser {
                user_id: 10,
                safety: Safety {
                    suspended: is_suspended,
                    ..Default::default()
                },
                labels: Labels {
                    labels: vec![Label {
                        label_value: LabelValue::SPAM_HIGH_RECALL.0,
                        created_at_msec: 0,
                    }],
                },
                ..Default::default()
            }),
            response_state: Some(UserResponseState::Found),
        };
        let engine = crate::rules::RuleEngine::for_tests();
        let caches = FallbackCaches {
            tweets: None,
            authors: Some(fallback_cache(8)),
            ..FallbackCaches::default()
        };
        async fn hydrate(
            engine: &crate::rules::RuleEngine,
            caches: &FallbackCaches,
            level: SafetyLevel,
            sources: &InMemorySources,
        ) -> crate::hydration::Hydration {
            let plan = engine.plan(level);
            let metrics =
                Metrics::none().request(Endpoint::FilterTweets, RequestLevel::Named(level));
            plan.hydrate(
                sources,
                HydrationRequest::new(
                    RequestFacts::default(),
                    vec![raw(1, None)],
                    RetweetMerge::Unmerged,
                    caches,
                    &metrics,
                ),
            )
            .await
        }

        let live = InMemorySources::default()
            .tweet(1, 10)
            .user(10, labeled(false));
        let _ = hydrate(&engine, &caches, SafetyLevel::TimelineHome, &live).await;

        let broken = InMemorySources::default()
            .tweet(1, 10)
            .fault(Source::GizmoduckAuthor, Fault::Fails);
        let recs_miss = hydrate(
            &engine,
            &caches,
            SafetyLevel::TimelineHomeRecommendations,
            &broken,
        )
        .await;
        assert!(matches!(
            recs_miss.tweet(crate::models::TweetId(1)),
            Some(crate::hydration::HydratedTweet::Unresolved {
                reason: Unresolved {
                    lookup: Lookup::Author,
                    cause: Cause::Failed,
                },
                ..
            })
        ));
        let home_hit = hydrate(&engine, &caches, SafetyLevel::TimelineHome, &broken).await;
        assert!(home_hit
            .tweet(crate::models::TweetId(1))
            .and_then(|t| t.candidate())
            .is_some());

        let _ = hydrate(
            &engine,
            &caches,
            SafetyLevel::TimelineHomeRecommendations,
            &live,
        )
        .await;

        let home_suspended = InMemorySources::default()
            .tweet(1, 10)
            .user(10, labeled(true));
        let _ = hydrate(&engine, &caches, SafetyLevel::TimelineHome, &home_suspended).await;

        let recs_hit = hydrate(
            &engine,
            &caches,
            SafetyLevel::TimelineHomeRecommendations,
            &broken,
        )
        .await;
        let candidate = recs_hit
            .tweet(crate::models::TweetId(1))
            .and_then(|t| t.candidate())
            .expect("cached author with labels");
        assert!(candidate.author.features.is_suspended);
        assert!(candidate
            .author
            .labels
            .has_label(AuthorLabel::SpamHighRecall));
    }

    mod hedging {
        use super::super::{fetch_users, fetch_viewer, GIZMODUCK_HEDGE_DELAY};
        use crate::clients::hedge::HedgeBudget;
        use crate::hydration::batch::Hydrated;
        use crate::hydration::decode::author::{decoded_actor, decoded_author};
        use crate::hydration::execute::tests::VIEWER;
        use std::collections::HashMap;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;
        use tokio::time::{sleep, Instant};
        use tonic::async_trait;
        use xai_core_entities::entities::{
            GizmoduckAccount, GizmoduckUser, GizmoduckUserResult, PCFLabel, Safety,
            UserResponseState,
        };
        use xai_core_entities::gizmoduck_client::{
            GizmoduckClient, LookupContext, QueryFields, UserFields, ViewerData,
        };

        type Users = HashMap<i64, anyhow::Result<Option<GizmoduckUserResult>>>;

        struct DropCounter(Arc<AtomicUsize>);

        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        fn user_result(
            user_id: u64,
            state: UserResponseState,
            suspended: bool,
            nsfw_view: bool,
        ) -> GizmoduckUserResult {
            GizmoduckUserResult {
                user: Some(GizmoduckUser {
                    user_id,
                    account: GizmoduckAccount {
                        nsfw_view,
                        ..Default::default()
                    },
                    safety: Safety {
                        suspended,
                        ..Default::default()
                    },
                    ..Default::default()
                }),
                response_state: Some(state),
            }
        }

        struct ScriptedAttempt {
            delay: Duration,
            users: Vec<(u64, GizmoduckUserResult)>,
        }

        struct ScriptedGizmoduck {
            calls: Arc<AtomicUsize>,
            primary_dropped: Arc<AtomicUsize>,
            primary_completed: Arc<AtomicBool>,
            attempts: Vec<ScriptedAttempt>,
        }

        impl ScriptedGizmoduck {
            fn new(attempts: Vec<ScriptedAttempt>) -> Self {
                Self {
                    calls: Arc::new(AtomicUsize::new(0)),
                    primary_dropped: Arc::new(AtomicUsize::new(0)),
                    primary_completed: Arc::new(AtomicBool::new(false)),
                    attempts,
                }
            }
        }

        #[async_trait]
        impl GizmoduckClient for ScriptedGizmoduck {
            async fn get_users_with_context(
                &self,
                _: Vec<i64>,
                _: Option<LookupContext>,
                _: &[QueryFields],
            ) -> Users {
                let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
                let scripted = &self.attempts[attempt.min(self.attempts.len() - 1)];
                let _guard = (attempt == 0).then(|| DropCounter(Arc::clone(&self.primary_dropped)));
                sleep(scripted.delay).await;
                if attempt == 0 {
                    self.primary_completed.store(true, Ordering::SeqCst);
                }
                scripted
                    .users
                    .iter()
                    .map(|(id, res)| (id.cast_signed(), Ok(Some(res.clone()))))
                    .collect()
            }

            async fn get_users(&self, _: Vec<i64>) -> Users {
                unreachable!()
            }

            async fn get_users_with_perspective(&self, _: i64, _: Vec<i64>) -> Users {
                unreachable!()
            }

            async fn get_viewer_roles(&self, _: u64) -> anyhow::Result<Vec<String>> {
                unreachable!()
            }

            async fn get_viewer_data(&self, _: u64) -> anyhow::Result<ViewerData> {
                unreachable!()
            }

            async fn get_viewer_data_with_fields(
                &self,
                _: u64,
                _: &[QueryFields],
            ) -> anyhow::Result<ViewerData> {
                unreachable!()
            }

            async fn get_pcf_labels(&self, _: Vec<i64>) -> HashMap<i64, anyhow::Result<PCFLabel>> {
                unreachable!()
            }

            async fn get_profile_description_languages(
                &self,
                _: Vec<i64>,
            ) -> HashMap<i64, anyhow::Result<Option<String>>> {
                unreachable!()
            }

            async fn get_user_fields(
                &self,
                _: Vec<i64>,
            ) -> HashMap<i64, anyhow::Result<UserFields>> {
                unreachable!()
            }

            async fn get_by_screen_name(
                &self,
                _: &str,
            ) -> anyhow::Result<Option<GizmoduckUserResult>> {
                unreachable!()
            }
        }

        #[tokio::test(start_paused = true)]
        async fn viewer_hedges_after_delay_cancels_slow_primary_and_returns_hedge() {
            let budget = HedgeBudget::funded(1);
            let client = ScriptedGizmoduck::new(vec![
                ScriptedAttempt {
                    delay: Duration::from_millis(100),
                    users: vec![(
                        VIEWER,
                        user_result(VIEWER, UserResponseState::Found, false, false),
                    )],
                },
                ScriptedAttempt {
                    delay: Duration::from_millis(5),
                    users: vec![(
                        VIEWER,
                        user_result(VIEWER, UserResponseState::Found, false, true),
                    )],
                },
            ]);
            let start = Instant::now();

            let batch = fetch_viewer(&client, &budget, VIEWER, &[QueryFields::ACCOUNT])
                .await
                .unwrap();

            assert_eq!(client.calls.load(Ordering::SeqCst), 2);
            assert_eq!(
                start.elapsed(),
                GIZMODUCK_HEDGE_DELAY + Duration::from_millis(5)
            );
            assert_eq!(client.primary_dropped.load(Ordering::SeqCst), 1);
            assert!(!client.primary_completed.load(Ordering::SeqCst));
            let decoded = batch
                .hydrated(&VIEWER)
                .and_then(Hydrated::value)
                .expect("viewer must be found");
            assert!(decoded.profile.allows_sensitive_media);
        }

        #[tokio::test(start_paused = true)]
        async fn viewer_partial_or_missing_state_waits_for_found_hedge_and_never_funds_budget() {
            for state in [Some(UserResponseState::Partial), None] {
                let mut degraded = user_result(VIEWER, UserResponseState::Found, false, false);
                degraded.response_state = state;

                let unfunded = HedgeBudget::new();
                let degraded_only = ScriptedGizmoduck::new(vec![ScriptedAttempt {
                    delay: Duration::from_millis(5),
                    users: vec![(VIEWER, degraded.clone())],
                }]);
                for _ in 0..25 {
                    let batch =
                        fetch_viewer(&degraded_only, &unfunded, VIEWER, &[QueryFields::ACCOUNT])
                            .await
                            .unwrap();
                    assert!(
                        batch.hydrated(&VIEWER).and_then(Hydrated::value).is_some(),
                        "unrescued {state:?} viewer still decodes"
                    );
                }
                let slow = ScriptedGizmoduck::new(vec![ScriptedAttempt {
                    delay: Duration::from_millis(50),
                    users: vec![(
                        VIEWER,
                        user_result(VIEWER, UserResponseState::Found, false, true),
                    )],
                }]);
                fetch_viewer(&slow, &unfunded, VIEWER, &[QueryFields::ACCOUNT])
                    .await
                    .unwrap();
                assert_eq!(
                    slow.calls.load(Ordering::SeqCst),
                    1,
                    "{state:?} viewer must never fund the hedge budget"
                );

                let budget = HedgeBudget::funded(1);
                let client = ScriptedGizmoduck::new(vec![
                    ScriptedAttempt {
                        delay: Duration::from_millis(25),
                        users: vec![(VIEWER, degraded)],
                    },
                    ScriptedAttempt {
                        delay: Duration::from_millis(15),
                        users: vec![(
                            VIEWER,
                            user_result(VIEWER, UserResponseState::Found, false, true),
                        )],
                    },
                ]);
                let start = Instant::now();
                let batch = fetch_viewer(&client, &budget, VIEWER, &[QueryFields::ACCOUNT])
                    .await
                    .unwrap();
                assert_eq!(client.calls.load(Ordering::SeqCst), 2);
                assert_eq!(
                    start.elapsed(),
                    GIZMODUCK_HEDGE_DELAY + Duration::from_millis(15),
                    "{state:?} primary must not cancel the in-flight hedge"
                );
                let decoded = batch
                    .hydrated(&VIEWER)
                    .and_then(Hydrated::value)
                    .expect("viewer must be found");
                assert!(
                    decoded.profile.allows_sensitive_media,
                    "complete Found hedge must replace {state:?} primary"
                );
            }
        }

        #[tokio::test(start_paused = true)]
        async fn author_and_actor_treat_incomplete_states_as_incomplete_and_merge_found() {
            for state in [
                UserResponseState::Failed,
                UserResponseState::Filtered,
                UserResponseState::Partial,
            ] {
                let unfunded = HedgeBudget::new();
                let incomplete_only = ScriptedGizmoduck::new(vec![ScriptedAttempt {
                    delay: Duration::from_millis(5),
                    users: vec![(10, user_result(10, state, false, false))],
                }]);
                for _ in 0..25 {
                    let batch = fetch_users(
                        &incomplete_only,
                        &unfunded,
                        &[10],
                        &[QueryFields::SAFETY],
                        decoded_author,
                    )
                    .await
                    .unwrap();
                    assert!(
                        !batch.hydrated(&10).is_some_and(Hydrated::is_complete),
                        "{state:?} must not be treated as complete"
                    );
                }
                let slow = ScriptedGizmoduck::new(vec![ScriptedAttempt {
                    delay: Duration::from_millis(50),
                    users: vec![(10, user_result(10, UserResponseState::Found, true, false))],
                }]);
                fetch_users(
                    &slow,
                    &unfunded,
                    &[10],
                    &[QueryFields::SAFETY],
                    decoded_author,
                )
                .await
                .unwrap();
                assert_eq!(
                    slow.calls.load(Ordering::SeqCst),
                    1,
                    "{state:?} must never fund the hedge budget"
                );

                let budget = HedgeBudget::funded(2);
                let build_client = || {
                    ScriptedGizmoduck::new(vec![
                        ScriptedAttempt {
                            delay: Duration::from_millis(25),
                            users: vec![
                                (10, user_result(10, state, false, false)),
                                (20, user_result(20, UserResponseState::Found, true, false)),
                            ],
                        },
                        ScriptedAttempt {
                            delay: Duration::from_millis(15),
                            users: vec![
                                (10, user_result(10, UserResponseState::Found, true, false)),
                                (20, user_result(20, state, false, false)),
                            ],
                        },
                    ])
                };

                let author_client = build_client();
                let start = Instant::now();
                let authors = fetch_users(
                    &author_client,
                    &budget,
                    &[10, 20],
                    &[QueryFields::SAFETY],
                    decoded_author,
                )
                .await
                .unwrap();
                assert_eq!(author_client.calls.load(Ordering::SeqCst), 2);
                assert_eq!(
                    start.elapsed(),
                    GIZMODUCK_HEDGE_DELAY + Duration::from_millis(15),
                    "author hedge must not be cancelled by {state:?}"
                );
                for id in [10, 20] {
                    assert!(
                        matches!(
                            authors.hydrated(&id),
                            Some(Hydrated::Found(author)) if author.features.is_suspended
                        ),
                        "author {id} should merge Found over {state:?}: {:?}",
                        authors.hydrated(&id)
                    );
                }

                let actor_client = build_client();
                let start = Instant::now();
                let actors = fetch_users(
                    &actor_client,
                    &budget,
                    &[10, 20],
                    &[QueryFields::SAFETY],
                    decoded_actor,
                )
                .await
                .unwrap();
                assert_eq!(actor_client.calls.load(Ordering::SeqCst), 2);
                assert_eq!(
                    start.elapsed(),
                    GIZMODUCK_HEDGE_DELAY + Duration::from_millis(15),
                    "actor hedge must not be cancelled by {state:?}"
                );
                for id in [10, 20] {
                    assert!(
                        matches!(
                            actors.hydrated(&id),
                            Some(Hydrated::Found(actor)) if actor.author.features.is_suspended
                        ),
                        "actor {id} should merge Found over {state:?}: {:?}",
                        actors.hydrated(&id)
                    );
                }
            }
        }

        #[tokio::test(start_paused = true)]
        async fn not_found_waits_for_in_flight_attempt_and_yields_to_partial_or_found() {
            for (primary_delay, primary_state, hedge_delay, hedge_state, expect_found) in [
                (
                    25,
                    UserResponseState::NotFound,
                    15,
                    UserResponseState::Partial,
                    false,
                ),
                (
                    25,
                    UserResponseState::NotFound,
                    15,
                    UserResponseState::Found,
                    true,
                ),
                (
                    25,
                    UserResponseState::Partial,
                    15,
                    UserResponseState::NotFound,
                    false,
                ),
                (
                    35,
                    UserResponseState::Found,
                    5,
                    UserResponseState::NotFound,
                    true,
                ),
            ] {
                let budget = HedgeBudget::funded(1);
                let client = ScriptedGizmoduck::new(vec![
                    ScriptedAttempt {
                        delay: Duration::from_millis(primary_delay),
                        users: vec![(
                            10,
                            user_result(
                                10,
                                primary_state,
                                primary_state != UserResponseState::NotFound,
                                false,
                            ),
                        )],
                    },
                    ScriptedAttempt {
                        delay: Duration::from_millis(hedge_delay),
                        users: vec![(
                            10,
                            user_result(
                                10,
                                hedge_state,
                                hedge_state != UserResponseState::NotFound,
                                false,
                            ),
                        )],
                    },
                ]);
                let start = Instant::now();
                let authors = fetch_users(
                    &client,
                    &budget,
                    &[10],
                    &[QueryFields::SAFETY],
                    decoded_author,
                )
                .await
                .unwrap();
                assert_eq!(client.calls.load(Ordering::SeqCst), 2);
                assert_eq!(
                    start.elapsed(),
                    Duration::from_millis(35),
                    "NotFound must wait for the other attempt ({primary_state:?} vs {hedge_state:?})"
                );
                let ok = if expect_found {
                    matches!(
                        authors.hydrated(&10),
                        Some(Hydrated::Found(author)) if author.features.is_suspended
                    )
                } else {
                    matches!(
                        authors.hydrated(&10),
                        Some(Hydrated::Partial(author)) if author.features.is_suspended
                    )
                };
                assert!(
                    ok,
                    "safety-bearing reply must beat NotFound ({primary_state:?} vs {hedge_state:?}): {:?}",
                    authors.hydrated(&10)
                );
            }

            let budget = HedgeBudget::funded(1);
            let both_not_found = ScriptedGizmoduck::new(vec![
                ScriptedAttempt {
                    delay: Duration::from_millis(25),
                    users: vec![(
                        10,
                        user_result(10, UserResponseState::NotFound, false, false),
                    )],
                },
                ScriptedAttempt {
                    delay: Duration::from_millis(15),
                    users: vec![(
                        10,
                        user_result(10, UserResponseState::NotFound, false, false),
                    )],
                },
            ]);
            let start = Instant::now();
            let agreed = fetch_users(
                &both_not_found,
                &budget,
                &[10],
                &[QueryFields::SAFETY],
                decoded_author,
            )
            .await
            .unwrap();
            assert_eq!(both_not_found.calls.load(Ordering::SeqCst), 2);
            assert_eq!(
                start.elapsed(),
                GIZMODUCK_HEDGE_DELAY + Duration::from_millis(15)
            );
            assert_eq!(agreed.hydrated(&10), Some(&Hydrated::NotFound));
        }

        #[tokio::test(start_paused = true)]
        async fn exhausted_budget_falls_back_to_single_primary_attempt() {
            let budget = HedgeBudget::new();

            let viewer_client = ScriptedGizmoduck::new(vec![ScriptedAttempt {
                delay: Duration::from_millis(50),
                users: vec![(
                    VIEWER,
                    user_result(VIEWER, UserResponseState::Found, false, true),
                )],
            }]);
            let start = Instant::now();
            let viewer = fetch_viewer(&viewer_client, &budget, VIEWER, &[QueryFields::ACCOUNT])
                .await
                .unwrap();
            assert_eq!(viewer_client.calls.load(Ordering::SeqCst), 1);
            assert_eq!(start.elapsed(), Duration::from_millis(50));
            assert!(viewer
                .hydrated(&VIEWER)
                .and_then(Hydrated::value)
                .is_some_and(|v| v.profile.allows_sensitive_media));

            let author_client = ScriptedGizmoduck::new(vec![ScriptedAttempt {
                delay: Duration::from_millis(50),
                users: vec![(10, user_result(10, UserResponseState::Found, true, false))],
            }]);
            let start = Instant::now();
            let authors = fetch_users(
                &author_client,
                &budget,
                &[10],
                &[QueryFields::SAFETY],
                decoded_author,
            )
            .await
            .unwrap();
            assert_eq!(author_client.calls.load(Ordering::SeqCst), 1);
            assert_eq!(start.elapsed(), Duration::from_millis(50));
            assert!(
                matches!(
                    authors.hydrated(&10),
                    Some(Hydrated::Found(author)) if author.features.is_suspended
                ),
                "author should return primary Found when budget is exhausted"
            );
        }

        #[test]
        fn viewer_attempt_merge_requires_both_failed_attempts_to_expire() {
            use super::super::{DecodedViewer, ViewerAttempt};
            use crate::clients::hedge::HedgeBatch;
            use tonic::Status;

            let failed = |status| ViewerAttempt {
                hydrated: Hydrated::Failed,
                error: Some(anyhow::Error::new(status)),
            };
            let expired = || failed(Status::deadline_exceeded("deadline"));
            let unavailable = || failed(Status::unavailable("down"));

            assert!(expired().merge(expired()).is_expired());
            assert!(!expired().merge(unavailable()).is_expired());
            assert!(!unavailable().merge(expired()).is_expired());
            let found = ViewerAttempt {
                hydrated: Hydrated::Found(DecodedViewer::default()),
                error: None,
            };
            let merged = expired().merge(found);
            assert!(!merged.is_expired());
            assert!(matches!(merged.hydrated, Hydrated::Found(_)));
        }
    }
}
