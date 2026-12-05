use super::{source, Backends, Expired, Input, SourceFetch};
use crate::clients::article_client;
use crate::hydration::batch::{Hydrated, HydrationBatch, RawHydrationBatch};
use crate::hydration::decode::article::decode_lifecycle;
use crate::models::ArticleLifecycle;
#[cfg(test)]
use {super::InMemoryCall, std::collections::HashMap};

impl SourceFetch for source::ArticleLifecycle {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<ArticleLifecycle>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let rows = article_client::lifecycles(&backends.strato, input.keys).await;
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

#[cfg(test)]
mod tests {
    use crate::hydration::execute::tests::{article_tweet, executor, VIEWER};
    use crate::hydration::sources::{found_user, InMemorySources, Source};
    use crate::hydration::Hydrators;
    use crate::models::{
        ArticleLifecycle, Evaluation, MediaFeature, NsfwViewerDropReason, TweetFeatures,
    };
    use crate::rules::fixtures::{allow, nsfw_viewer_dropped};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;
    use xai_core_entities::entities::{ExtendedProfile, GizmoduckUser};

    #[tokio::test]
    async fn each_article_column_asks_each_distinct_article_once() {
        use ArticleLifecycle::{Draft, Published};
        let raw = [raw(1, None), raw(2, None), raw(3, None), raw(4, None)];
        for viewer_id in [Some(VIEWER), None] {
            let sources = InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 10)
                .tweet(3, 10)
                .tweet(4, 10)
                .authors(&[10])
                .tweet_features(1, article_tweet(70))
                .tweet_features(2, article_tweet(70))
                .tweet_features(3, article_tweet(80))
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
}
