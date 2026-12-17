use super::{
    all_map_expired, error_expired, held_by, one_viewer_batch, source, status_expired, Backends,
    BatchAttempt, CallContext, Expired, Input, SourceFetch,
};
use crate::clients::{
    about_this_account_client, article_client, trusted_friends_client, user_devices_client,
    user_location_client,
};
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::execute::ViewerCountry;
use crate::hydration::hydrator::EdgeKey;
use crate::hydration::metrics::record_viewer_country;
use crate::models::{ArticleLifecycle, CommunityModeration};
use std::sync::Arc;
use std::time::Duration;
use tracing::warn;
use wingman_client::Exists;
use xai_x_rpc::retry::is_retryable_error;
#[cfg(test)]
use {
    super::InMemoryCall,
    crate::hydration::hydrator::UserPair,
    std::collections::{HashMap, HashSet},
};

const STRATO_HEDGE_DELAY: Duration = Duration::from_millis(10);

fn expire_or_warn<T>(result: anyhow::Result<T>, context: &str) -> Result<Option<T>, Expired> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error_expired(&error) => Err(Expired),
        Err(error) => {
            warn!(%error, "{context} lookup failed");
            Ok(None)
        }
    }
}

impl SourceFetch for source::ViewerCountry {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<Arc<str>>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        let country = backends
            .stratoserver_hedge
            .run_unary(
                STRATO_HEDGE_DELAY,
                input.metrics,
                input.label,
                |error: &anyhow::Error| is_retryable_error(error.as_ref()),
                error_expired,
                || about_this_account_client::tfe_top_country(&backends.strato, viewer_id),
            )
            .await;
        let country = expire_or_warn(country, "tfe_top_country")?;
        Ok(one_viewer_batch(
            viewer_id,
            country.ok_or(()).map(|c| c.map(Arc::from)),
        ))
    }

    fn count(context: &CallContext<'_>, input: &Input<'_>, country: Self::Reply) -> Self::Reply {
        let result = match input
            .viewer_id
            .and_then(|viewer_id| country.hydrated(&viewer_id))
        {
            Some(Hydrated::Found(_)) => ViewerCountry::Found,
            Some(Hydrated::NotFound) => ViewerCountry::NoRow,
            _ => ViewerCountry::Failed,
        };
        record_viewer_country(context.metrics, result.into());
        country
    }

    #[cfg(test)]
    type World = HashMap<u64, Arc<str>>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.viewer_id.as_slice(), world)
    }
}

impl SourceFetch for source::ArticleLifecycle {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<ArticleLifecycle>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let rows = backends
            .stratoserver_hedge
            .run_batch(
                STRATO_HEDGE_DELAY,
                input.metrics,
                input.label,
                input.keys,
                || async {
                    let rows = article_client::lifecycles(&backends.strato, input.keys).await;
                    let all_expired = all_map_expired(input.keys.iter().copied(), &rows);
                    BatchAttempt {
                        batch: rows,
                        all_expired,
                    }
                },
            )
            .await
            .into_result()?;
        Ok(HydrationBatch::from_results_with(
            input.keys.iter().copied(),
            rows,
            |row| decoded_lifecycle(&row.into()),
        ))
    }

    #[cfg(test)]
    type World = HashMap<u64, ArticleLifecycle>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world)
    }
}

impl SourceFetch for source::ArticleMedia {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let rows = article_client::media(&backends.strato, input.viewer_id, input.keys).await;
        if all_map_expired(input.keys.iter().copied(), &rows) {
            return Err(Expired);
        }
        Ok(HydrationBatch::from_results(
            input.keys.iter().copied(),
            rows,
        ))
    }

    #[cfg(test)]
    type World = HashMap<u64, bool>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.keys, world)
    }
}

fn decode_lifecycle(value: i32) -> Option<ArticleLifecycle> {
    match value {
        1 => Some(ArticleLifecycle::Published),
        2 => Some(ArticleLifecycle::SoftDeleted),
        3 => Some(ArticleLifecycle::Draft),
        _ => None,
    }
}

fn decoded_lifecycle(row: &Hydrated<i32>) -> Hydrated<ArticleLifecycle> {
    match *row {
        Hydrated::Found(value) => decode_lifecycle(value).map_or(Hydrated::Failed, Hydrated::Found),
        Hydrated::Partial(value) => {
            decode_lifecycle(value).map_or(Hydrated::Failed, Hydrated::Partial)
        }
        Hydrated::NotFound => Hydrated::NotFound,
        Hydrated::Failed => Hydrated::Failed,
        Hydrated::Unanswered => Hydrated::Unanswered,
    }
}

impl SourceFetch for source::CommunityModeration {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<CommunityModeration>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let posts = input.community_posts;
        let tweet_ids: Vec<u64> = posts.iter().map(|post| post.tweet_id).collect();
        let moderations = backends
            .stratoserver_hedge
            .run_batch(
                STRATO_HEDGE_DELAY,
                input.metrics,
                input.label,
                &tweet_ids,
                || async {
                    let moderations = backends.communities.moderations(posts).await;
                    let all_expired = all_map_expired(tweet_ids.iter().copied(), &moderations);
                    BatchAttempt {
                        batch: moderations,
                        all_expired,
                    }
                },
            )
            .await
            .into_result()?;
        Ok(HydrationBatch::from_results(tweet_ids, moderations))
    }

    #[cfg(test)]
    type World = HashMap<u64, CommunityModeration>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        let tweet_ids: Vec<u64> = input
            .community_posts
            .iter()
            .map(|post| post.tweet_id)
            .collect();
        call.keyed_with(&tweet_ids, |tweet_id| {
            Some(world.get(&tweet_id).copied().unwrap_or_default())
        })
    }
}

impl SourceFetch for source::CommunityModerator {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        let moderators = backends.communities.moderators(viewer_id, input.keys).await;
        if all_map_expired(input.keys.iter().copied(), &moderators) {
            return Err(Expired);
        }
        Ok(HydrationBatch::from_results(
            input.keys.iter().copied(),
            moderators,
        ))
    }

    #[cfg(test)]
    type World = HashSet<u64>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.held_in(input.keys, world)
    }
}

impl SourceFetch for source::CommunityViewerRemoved {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        let removals = backends
            .stratoserver_hedge
            .run_batch(
                STRATO_HEDGE_DELAY,
                input.metrics,
                input.label,
                input.keys,
                || async {
                    let removals = backends
                        .communities
                        .viewer_removals(viewer_id, input.keys)
                        .await;
                    let all_expired = all_map_expired(input.keys.iter().copied(), &removals);
                    BatchAttempt {
                        batch: removals,
                        all_expired,
                    }
                },
            )
            .await
            .into_result()?;
        Ok(HydrationBatch::from_results(
            input.keys.iter().copied(),
            removals,
        ))
    }

    #[cfg(test)]
    type World = HashSet<u64>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.held_in(input.keys, world)
    }
}

impl SourceFetch for source::UserLocation {
    const DECIDES_EXISTENCE: bool = false;
    type Key = EdgeKey;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        let places = expire_or_warn(
            user_location_client::places(&backends.strato, viewer_id).await,
            "Geoduck userLocation",
        )?;
        Ok(HydrationBatch::from_hydrated(
            input
                .keys
                .iter()
                .map(|&place| {
                    let outside = places.as_ref().map_or(Hydrated::Failed, |places| {
                        Hydrated::Found(!places.contains(&place))
                    });
                    (place, outside)
                })
                .collect(),
        ))
    }

    #[cfg(test)]
    type World = HashSet<u64>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed_with(input.keys, |place| Some(!world.contains(&place)))
    }
}

impl SourceFetch for source::ActorEmails {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let confirmed = expire_or_warn(
            user_devices_client::confirmed_emails(&backends.strato, input.keys).await,
            "confirmed email",
        )?;
        Ok(held_by(input.keys, confirmed.as_ref()))
    }

    #[cfg(test)]
    type World = HashSet<u64>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.held_in(input.keys, world)
    }
}

impl SourceFetch for source::ActorPhones {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let verified = expire_or_warn(
            user_devices_client::verified_phones(&backends.strato, input.keys).await,
            "verified phone",
        )?;
        Ok(held_by(input.keys, verified.as_ref()))
    }

    #[cfg(test)]
    type World = HashSet<u64>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.held_in(input.keys, world)
    }
}

impl SourceFetch for source::TrustedFriends {
    const DECIDES_EXISTENCE: bool = false;
    type Key = EdgeKey;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        let answers = trusted_friends_client::batch_is_member_or_owner(
            &backends.strato,
            viewer_id,
            input.keys,
        )
        .await;
        if all_map_expired(input.keys.iter().copied(), &answers) {
            return Err(Expired);
        }
        Ok(HydrationBatch::from_results_with(
            input.keys.iter().copied(),
            answers,
            |answer| Hydrated::from(answer.map(Some)),
        ))
    }

    #[cfg(test)]
    type World = HashSet<UserPair>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.viewer_edges(input, world)
    }
}

impl SourceFetch for source::Wingman {
    const DECIDES_EXISTENCE: bool = false;
    type Key = EdgeKey;
    type Reply = RawHydrationBatch<bool>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        let answers = match backends
            .wingman
            .batch_exists_intersect(viewer_id, input.keys)
            .await
        {
            Ok(answers) => answers,
            Err(status) if status_expired(&status) => return Err(Expired),
            Err(status) => {
                warn!(
                    reason = wingman_wire::reason::of(&status).label(),
                    "Wingman exists_intersect failed"
                );
                return Ok(HydrationBatch::failed(input.keys.iter().copied()));
            }
        };
        Ok(HydrationBatch::from_results_with(
            input.keys.iter().copied(),
            answers,
            |answer| match answer {
                Exists::Found => Hydrated::Found(true),
                Exists::NotFound => Hydrated::Found(false),
                Exists::Incomplete | Exists::ItemError => Hydrated::Failed,
            },
        ))
    }

    #[cfg(test)]
    type World = HashSet<UserPair>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.viewer_edges(input, world)
    }
}

#[cfg(test)]
mod tests {
    use super::decode_lifecycle;
    use crate::clients::socialgraph_client::Graph;
    use crate::hydration::community_source::CommunityPost;
    use crate::hydration::execute::tests::{article_tweet, executor, HIDDEN, VIEWER};
    use crate::hydration::sources::{control, found_user, Fault, InMemorySources, Source};
    use crate::hydration::{Hydrator, Hydrators};
    use crate::models::{
        ArticleLifecycle, ClientCapability, CommunityModeration, Evaluation, MediaFeature,
        NsfwViewerDropReason, TweetFeatures,
    };
    use crate::rules::fixtures::{allow, nsfw_viewer_dropped};
    use crate::rules::SafetyLevel;
    use crate::scenario::{raw, InRequestOrder};
    use xai_core_entities::entities::{ConversationControlArm, ExtendedProfile, GizmoduckUser};

    #[test]
    fn decodes_each_lifecycle_and_rejects_any_other() {
        assert_eq!(decode_lifecycle(1), Some(ArticleLifecycle::Published));
        assert_eq!(decode_lifecycle(2), Some(ArticleLifecycle::SoftDeleted));
        assert_eq!(decode_lifecycle(3), Some(ArticleLifecycle::Draft));
        assert_eq!(decode_lifecycle(4), None);
    }

    #[tokio::test]
    async fn one_country_lookup_reaches_every_co_tweet_that_needs_it() {
        use ConversationControlArm::Co;
        let raw = [raw(1, None), raw(2, None)];
        let world = |countries: &[&str]| {
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 10)
                .authors(&[10])
                .control(1, control(Co, 30, countries))
                .control(2, control(Co, 30, countries))
                .country(VIEWER, "us")
        };
        let country = |hydrated: &InRequestOrder| {
            hydrated
                .candidates
                .iter()
                .map(|c| {
                    c.post
                        .conversation_control
                        .as_ref()
                        .and_then(|features| features.viewer_country.as_deref())
                        .map(str::to_owned)
                })
                .collect::<Vec<_>>()
        };

        let listed = world(&["us"]);
        let scenario = executor(listed, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        let listed = scenario.sources();
        let hydrated = scenario.hydrate(&raw).await;
        assert_eq!(listed.keys(Source::ViewerCountry), [vec![VIEWER]]);
        assert_eq!(
            country(&hydrated),
            [Some("us".to_owned()), Some("us".to_owned())]
        );

        for (sources, viewer_id) in [(world(&[]), Some(VIEWER)), (world(&["us"]), None)] {
            let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, viewer_id);
            let sources = scenario.sources();
            let hydrated = scenario.hydrate(&raw).await;
            assert!(sources.keys(Source::ViewerCountry).is_empty());
            assert_eq!(country(&hydrated), [None, None]);
        }
    }

    #[tokio::test]
    async fn each_article_column_asks_each_distinct_article_once() {
        use crate::models::NsfwFeature;
        use ArticleLifecycle::{Draft, Published};
        let nsfw_article = |id| TweetFeatures {
            nsfw: NsfwFeature {
                user: true,
                admin: false,
            },
            ..article_tweet(id)
        };
        let raw = [raw(1, None), raw(2, None), raw(3, None), raw(4, None)];
        for viewer_id in [Some(VIEWER), None] {
            let sources = InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 10)
                .tweet(3, 10)
                .tweet(4, 10)
                .authors(&[10])
                .tweet_features(1, nsfw_article(70))
                .tweet_features(2, nsfw_article(70))
                .tweet_features(3, nsfw_article(80))
                .lifecycle(70, Draft)
                .lifecycle(80, Published);
            let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, viewer_id);
            let sources = scenario.sources();
            let hydrated = scenario.hydrate(&raw).await;
            for source in [Source::ArticleLifecycle, Source::ArticleMedia] {
                assert_eq!(
                    sources.keys(source),
                    [vec![70, 80]],
                    "{viewer_id:?} {source:?}"
                );
            }
            assert_eq!(sources.viewers(Source::ArticleMedia), [viewer_id]);
            assert_eq!(
                hydrated
                    .candidates
                    .iter()
                    .map(|c| c.post.article_lifecycle)
                    .collect::<Vec<_>>(),
                [Some(Draft), Some(Draft), Some(Published), None],
                "{viewer_id:?}"
            );
        }
    }

    #[tokio::test]
    async fn sfw_article_post_skips_article_media_while_keeping_lifecycle() {
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .authors(&[10])
            .tweet_features(1, article_tweet(70))
            .lifecycle(70, ArticleLifecycle::Published)
            .article_media(70, true);
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        let sources = scenario.sources();
        let hydrated = scenario.hydrate(&[raw(1, None)]).await;
        assert_eq!(sources.keys(Source::ArticleLifecycle), [vec![70]]);
        assert!(sources.keys(Source::ArticleMedia).is_empty());
        assert!(hydrated.failed_ids.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn joined_retweet_source_fetches_article_media_when_pure_core_lands_last_and_author_is_already_hydrated(
    ) {
        use crate::hydration::BEST_EFFORT_HYDRATION_TIMEOUT;
        use crate::models::RetweetMerge;

        let mut author = found_user(10);
        author.user.as_mut().unwrap().safety.nsfw_user = true;
        let underage_viewer = GizmoduckUser {
            user_id: VIEWER,
            extended_profile: Some(ExtendedProfile {
                age_in_years: Some(17),
                ..Default::default()
            }),
            ..Default::default()
        };
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .retweet(2, 20, 3, None)
            .tweet(3, 10)
            .user(10, author)
            .authors(&[20])
            .viewer(VIEWER, underage_viewer)
            .tweet_features(3, article_tweet(70))
            .lifecycle(70, ArticleLifecycle::Published)
            .article_media(70, true)
            .key_latency(
                Source::TesPureCoreData,
                3,
                BEST_EFFORT_HYDRATION_TIMEOUT / 10,
            );
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged);
        let sources = scenario.sources();
        let evaluations = scenario
            .evaluate(&[raw(1, None), raw(2, None)])
            .await
            .evaluations();
        assert_eq!(sources.keys(Source::ArticleMedia), [vec![70]]);
        assert_eq!(
            evaluations,
            [
                Evaluation::complete(allow()),
                Evaluation::complete(nsfw_viewer_dropped(
                    NsfwViewerDropReason::IsUnderage,
                    "sensitive_viewer_underage/drop",
                )),
            ]
        );
    }

    #[tokio::test]
    async fn article_post_with_tweet_media_skips_article_media_while_keeping_lifecycle() {
        let mut author = found_user(10);
        author.user.as_mut().unwrap().safety.nsfw_user = true;
        let with_media = TweetFeatures {
            media: MediaFeature {
                has_media: true,
                ..Default::default()
            },
            ..article_tweet(70)
        };
        let underage_viewer = || GizmoduckUser {
            user_id: VIEWER,
            extended_profile: Some(ExtendedProfile {
                age_in_years: Some(17),
                ..Default::default()
            }),
            ..Default::default()
        };
        let dropped = nsfw_viewer_dropped(
            NsfwViewerDropReason::IsUnderage,
            "sensitive_viewer_underage/drop",
        );

        let all_with_media = InMemorySources::default()
            .tweet(1, 10)
            .user(10, author.clone())
            .viewer(VIEWER, underage_viewer())
            .tweet_features(1, with_media.clone())
            .lifecycle(70, ArticleLifecycle::Published);
        let scenario = executor(
            all_with_media,
            SafetyLevel::TimelineHomeHydration,
            Some(VIEWER),
        );
        let sources = scenario.sources();
        let evaluations = scenario.evaluate(&[raw(1, None)]).await.evaluations();
        assert_eq!(sources.keys(Source::ArticleLifecycle), [vec![70]]);
        assert!(sources.keys(Source::ArticleMedia).is_empty());
        assert_eq!(evaluations, [Evaluation::complete(dropped.clone())]);

        let mixed = InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 10)
            .user(10, author)
            .viewer(VIEWER, underage_viewer())
            .tweet_features(1, with_media)
            .tweet_features(2, article_tweet(80))
            .lifecycle(70, ArticleLifecycle::Published)
            .lifecycle(80, ArticleLifecycle::Published)
            .article_media(80, false);
        let scenario = executor(mixed, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        let sources = scenario.sources();
        let evaluations = scenario
            .evaluate(&[raw(1, None), raw(2, None)])
            .await
            .evaluations();
        assert_eq!(sources.keys(Source::ArticleLifecycle), [vec![70, 80]]);
        assert_eq!(sources.keys(Source::ArticleMedia), [vec![80]]);
        assert_eq!(
            evaluations,
            [Evaluation::complete(dropped), Evaluation::complete(allow())]
        );
    }

    #[tokio::test]
    async fn a_failed_article_media_call_reads_as_no_media_and_leaves_the_post_complete() {
        let mut author = found_user(10);
        author.user.as_mut().unwrap().safety.nsfw_user = true;
        let world = InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 10)
            .tweet(3, 10)
            .tweet(4, 10)
            .user(10, author)
            .viewer(
                VIEWER,
                GizmoduckUser {
                    user_id: VIEWER,
                    extended_profile: Some(ExtendedProfile {
                        age_in_years: Some(17),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .tweet_features(1, article_tweet(70))
            .tweet_features(2, article_tweet(70))
            .tweet_features(3, article_tweet(80))
            .lifecycle(70, ArticleLifecycle::Published)
            .lifecycle(80, ArticleLifecycle::Published)
            .article_media(70, true)
            .fail_key(Source::ArticleMedia, 70);
        let scenario = executor(world, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        let hydrated = scenario
            .hydrate(&[raw(1, None), raw(2, None), raw(3, None), raw(4, None)])
            .await;
        assert_eq!(
            hydrated.failed_nodes,
            [
                Ok(Hydrators::empty()),
                Ok(Hydrators::empty()),
                Ok(Hydrators::empty()),
                Ok(Hydrators::empty()),
            ],
        );
        let evaluations = scenario
            .evaluate(&[raw(1, None), raw(2, None)])
            .await
            .evaluations();
        let expected = Evaluation::complete(allow());
        assert_eq!(evaluations, [expected.clone(), expected]);
    }

    #[tokio::test]
    async fn a_repeated_post_is_looked_up_for_its_first_occurrences_author() {
        let posts = 1..=25;
        let world = posts.clone().fold(InMemorySources::default(), |world, id| {
            world.tweet(id, 10).community_post(id, 500)
        });
        let raw: Vec<_> = posts
            .clone()
            .rev()
            .map(|id| raw(id, Some(100 + id)))
            .chain(posts.clone().map(|id| raw(id, Some(200 + id))))
            .collect();
        let scenario = executor(world, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        scenario.hydrate(&raw).await;
        let first_authors: Vec<CommunityPost> = posts
            .map(|tweet_id| CommunityPost {
                tweet_id,
                author_id: 100 + tweet_id,
                community_id: 500,
            })
            .collect();
        assert_eq!(scenario.sources().community_posts(), first_authors);
    }

    #[tokio::test]
    async fn only_others_community_posts_are_looked_up_and_only_moderated_ones_ask_the_viewer() {
        let world = || {
            InMemorySources::default()
                .tweet(1, 10)
                .community_post(1, 500)
                .community_moderation(1, HIDDEN)
                .tweet(2, 10)
                .community_post(2, 501)
                .tweet(3, 10)
                .tweet(4, VIEWER)
                .community_post(4, 500)
                .community_moderation(4, HIDDEN)
                .authors(&[10, VIEWER])
                .moderator_of(500)
        };
        let post = |tweet_id, author_id, community_id| CommunityPost {
            tweet_id,
            author_id,
            community_id,
        };
        let raw = [raw(1, None), raw(2, None), raw(3, None), raw(4, None)];
        let level = SafetyLevel::TimelineHomeHydration;

        let logged_in = world();
        let scenario = executor(logged_in, level, Some(VIEWER));
        let logged_in = scenario.sources();
        let hydrated = scenario.hydrate(&raw).await;
        assert_eq!(
            logged_in.community_posts(),
            [post(1, 10, 500), post(2, 10, 501)]
        );
        assert_eq!(logged_in.keys(Source::CommunityModerator), [vec![500]]);
        assert_eq!(
            hydrated
                .candidates
                .iter()
                .map(|c| (
                    c.post.community_moderation,
                    c.post.viewer_is_community_moderator
                ))
                .collect::<Vec<_>>(),
            [
                (HIDDEN, Some(true)),
                (CommunityModeration::default(), None),
                (CommunityModeration::default(), None),
                (CommunityModeration::default(), None),
            ]
        );

        let logged_out = world();
        let scenario = executor(logged_out, level, None);
        let logged_out = scenario.sources();
        scenario.hydrate(&raw).await;
        assert_eq!(
            logged_out.keys(Source::CommunityModeration),
            [vec![1, 2, 4]]
        );
        assert!(logged_out.keys(Source::CommunityModerator).is_empty());

        let failing = world().fault(Source::CommunityModerator, Fault::Fails);
        let hydrated = executor(failing, level, Some(VIEWER)).hydrate(&raw).await;
        assert_eq!(
            hydrated.candidates[0].post.viewer_is_community_moderator,
            None
        );
    }

    #[tokio::test]
    async fn every_community_post_asks_once_per_community_whether_the_viewer_was_removed() {
        let world = || {
            InMemorySources::default()
                .tweet(1, 10)
                .community_post(1, 500)
                .tweet(2, 10)
                .community_post(2, 501)
                .tweet(3, 10)
                .tweet(4, VIEWER)
                .community_post(4, 500)
                .authors(&[10, VIEWER])
                .removed_from(500)
        };
        let level = SafetyLevel::TimelineHomeHydration;
        let raw = [raw(1, None), raw(2, None), raw(3, None), raw(4, None)];
        let removed = |hydrated: &InRequestOrder| -> Vec<bool> {
            hydrated
                .candidates
                .iter()
                .map(|c| c.post.viewer_is_removed_from_community)
                .collect()
        };

        let logged_in = world();
        let scenario = executor(logged_in, level, Some(VIEWER));
        let logged_in = scenario.sources();
        let hydrated = scenario.hydrate(&raw).await;
        assert_eq!(
            logged_in.keys(Source::CommunityViewerRemoved),
            [vec![500, 501]]
        );
        assert_eq!(removed(&hydrated), [true, false, false, true]);
        assert!(hydrated.failed_ids.is_empty());

        let logged_out = world();
        let scenario = executor(logged_out, level, None);
        let logged_out = scenario.sources();
        let hydrated = scenario.hydrate(&raw).await;
        assert!(logged_out.keys(Source::CommunityViewerRemoved).is_empty());
        assert_eq!(removed(&hydrated), [false; 4]);

        let failing = world().fault(Source::CommunityViewerRemoved, Fault::Fails);
        let hydrated = executor(failing, level, Some(VIEWER)).hydrate(&raw).await;
        assert_eq!(removed(&hydrated), [false; 4]);
        assert_eq!(
            hydrated.failed_nodes,
            [
                Ok(Hydrators::of(Hydrator::CommunityViewerRemoved)),
                Ok(Hydrators::of(Hydrator::CommunityViewerRemoved)),
                Ok(Hydrators::empty()),
                Ok(Hydrators::of(Hydrator::CommunityViewerRemoved)),
            ]
        );

        let without_limits =
            executor(world(), level, Some(VIEWER)).client(ClientCapability::default());
        let hydrated = without_limits.hydrate(&raw).await;
        let removed_keys = without_limits
            .sources()
            .keys(Source::CommunityViewerRemoved);
        assert!(removed_keys.is_empty());
        assert_eq!(removed(&hydrated), [false; 4]);
    }

    #[tokio::test]
    async fn wingman_asks_once_for_my_network_roots_the_followed_by_edge_answered_no() {
        use ConversationControlArm::{Community, MyNetwork};
        let world = || {
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 10)
                .tweet(3, 10)
                .tweet(4, 10)
                .tweet(5, 10)
                .tweet(6, 10)
                .authors(&[10])
                .control(1, control(Community, 30, &[]))
                .control(2, control(MyNetwork, 30, &[]))
                .control(3, control(MyNetwork, 60, &[]))
                .control(4, control(MyNetwork, 60, &[]))
                .control(5, control(MyNetwork, 70, &[]))
                .control(6, control(Community, 80, &[]))
                .edge(Graph::Follows, 30, VIEWER)
                .second_degree_path(60, VIEWER)
        };
        let raw = [1, 2, 3, 4, 5, 6].map(|id| raw(id, None));
        let second_degree = |hydrated: &InRequestOrder| {
            hydrated
                .candidates
                .iter()
                .map(|c| c.edges.contains(Hydrator::RootFollowsViewerSecondDegree))
                .collect::<Vec<_>>()
        };
        let level = SafetyLevel::TimelineHomeHydration;

        let healthy = world();
        let scenario = executor(healthy, level, Some(VIEWER));
        let healthy = scenario.sources();
        let hydrated = scenario.hydrate(&raw).await;
        assert_eq!(healthy.keys(Source::Wingman), [vec![60, 70]]);
        assert_eq!(
            second_degree(&hydrated),
            [false, false, true, true, false, false]
        );
        assert!(hydrated.failed_ids.is_empty());

        let failed = world().fault(Source::Wingman, Fault::Fails);
        let hydrated = executor(failed, level, Some(VIEWER)).hydrate(&raw).await;
        assert_eq!(second_degree(&hydrated), [false; 6]);
        assert!(hydrated.failed_ids.is_empty());

        for (sources, viewer_id, raw) in [
            (world().fail_graph(Graph::Follows), Some(VIEWER), &raw[..]),
            (world(), None, &raw[..]),
            (world(), Some(VIEWER), &raw[..2]),
        ] {
            let scenario = executor(sources, level, viewer_id);
            let sources = scenario.sources();
            let hydrated = scenario.hydrate(raw).await;
            assert!(sources.keys(Source::Wingman).is_empty());
            assert_eq!(second_degree(&hydrated), vec![false; raw.len()]);
        }
    }
}
