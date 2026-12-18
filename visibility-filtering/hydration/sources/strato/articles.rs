use crate::clients::strato;
use crate::hydration::batch::{HydrationBatch, RawHydrationBatch};
#[cfg(test)]
use crate::hydration::sources::InMemoryCall;
use crate::hydration::sources::{
    all_map_expired, source, Backends, BatchAttempt, Expired, Input, SourceFetch,
};
use crate::models::ArticleLifecycle;
use crate::thrift_read::read_fields;
use std::collections::HashMap;
use std::iter;
use thrift::protocol::{TInputProtocol, TSerializable, TType};
use xai_strato::strato_thrift::{
    strato_decode, MValProtocol, StratoRead, StratoResult, AUTHORIZATION_ERROR,
};
use xai_strato::StratoGrpc;
use xai_x_thrift::api_media::ApiMediaKey;

const LIFECYCLE_COLUMN: &str = "article/fields/lifecycleState.ArticleEntity";
const MEDIA_ENTITIES_COLUMN: &str = "article/fields/mediaEntities.ArticleEntity";
const COVER_MEDIA_COLUMN: &str = "article/fields/coverMedia.ArticleEntity";

impl SourceFetch for source::ArticleLifecycle {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<ArticleLifecycle>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let rows = backends
            .stratoserver_hedge
            .run_batch(input.label, input.keys, || async {
                let rows = lifecycles(&backends.strato, input.keys).await;
                let all_expired = all_map_expired(input.keys.iter().copied(), &rows);
                BatchAttempt {
                    batch: rows,
                    all_expired,
                }
            })
            .await
            .into_result()?;
        Ok(HydrationBatch::from_results(
            input.keys.iter().copied(),
            rows,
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
        let rows = media(&backends.strato, input.viewer_id, input.keys).await;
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

async fn lifecycles(
    grpc: &StratoGrpc,
    article_ids: &[u64],
) -> HashMap<u64, anyhow::Result<Option<ArticleLifecycle>>> {
    let keys = article_ids.iter().map(|id| {
        (
            LIFECYCLE_COLUMN,
            xai_strato::encode(&(id.cast_signed(), ())),
        )
    });
    let replies = strato::fetch_each(grpc, keys, None).await;
    article_ids
        .iter()
        .copied()
        .zip(
            replies
                .into_iter()
                .map(|reply| decode_lifecycle_row(&reply?)),
        )
        .collect()
}

async fn media(
    grpc: &StratoGrpc,
    viewer_id: Option<u64>,
    article_ids: &[u64],
) -> HashMap<u64, anyhow::Result<Option<bool>>> {
    let keys = article_ids.iter().flat_map(|&id| {
        let key = xai_strato::encode(&(id.cast_signed(), ()));
        [
            (MEDIA_ENTITIES_COLUMN, key.clone()),
            (COVER_MEDIA_COLUMN, key),
        ]
    });
    let mut replies = strato::fetch_each(grpc, keys, viewer_id).await.into_iter();
    let combined = iter::from_fn(|| {
        let body = replies
            .next()?
            .and_then(|bytes| decode_media_entities(&bytes));
        let cover = replies.next()?.and_then(|bytes| decode_cover_media(&bytes));
        Some(combine_media(body, cover))
    });
    article_ids.iter().copied().zip(combined).collect()
}

fn combine_media(
    body: anyhow::Result<Option<bool>>,
    cover: anyhow::Result<bool>,
) -> anyhow::Result<Option<bool>> {
    match (body, cover) {
        (Ok(Some(true)), _) | (_, Ok(true)) => Ok(Some(true)),
        (Err(error), _) | (_, Err(error)) => Err(error),
        (Ok(Some(false)), Ok(false)) => Ok(Some(false)),
        (Ok(None), Ok(false)) => Ok(None),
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

fn decode_lifecycle_row(bytes: &[u8]) -> anyhow::Result<Option<ArticleLifecycle>> {
    let Some(state) = strato::row(strato_decode::<ArticleLifecycleState>(bytes)?)? else {
        return Ok(None);
    };
    let lifecycle = decode_lifecycle(state.lifecycle)
        .ok_or_else(|| anyhow::anyhow!("unknown ArticleLifecycle {}", state.lifecycle))?;
    Ok(Some(lifecycle))
}

fn decode_media_entities(bytes: &[u8]) -> anyhow::Result<Option<bool>> {
    Ok(decode_unless_refused::<MediaEntitiesPresence>(bytes)?.map(|presence| presence.0))
}

fn decode_cover_media(bytes: &[u8]) -> anyhow::Result<bool> {
    Ok(decode_unless_refused::<ApiMediaKey>(bytes)?.is_some())
}

fn decode_unless_refused<T: StratoRead>(bytes: &[u8]) -> anyhow::Result<Option<T>> {
    let result = strato_decode::<T>(bytes)?;
    if matches!(
        result,
        StratoResult::Err {
            code: AUTHORIZATION_ERROR,
            ..
        }
    ) {
        return Ok(None);
    }
    strato::row(result)
}

struct MediaEntitiesPresence(bool);

impl StratoRead for MediaEntitiesPresence {
    fn read(proto: &mut MValProtocol<'_>) -> thrift::Result<Self> {
        let set = proto.read_set_begin()?;
        if set.element_type != TType::Struct || set.size < 0 {
            return Err(thrift::new_protocol_error(
                thrift::ProtocolErrorKind::InvalidData,
                "article media entities is not a set of ApiMediaKey",
            ));
        }
        for _ in 0..set.size {
            ApiMediaKey::read_from_in_protocol(proto)?;
        }
        proto.read_set_end()?;
        Ok(Self(set.size > 0))
    }
}

struct ArticleLifecycleState {
    lifecycle: i32,
}

const LIFECYCLE: i16 = 1;

impl StratoRead for ArticleLifecycleState {
    fn read(i_prot: &mut MValProtocol<'_>) -> thrift::Result<Self> {
        let mut lifecycle = None;
        read_fields(i_prot, |i_prot, field| {
            if field.id != Some(LIFECYCLE) || field.field_type != TType::I32 {
                return Ok(false);
            }
            lifecycle = Some(i_prot.read_i32()?);
            Ok(true)
        })?;
        let Some(lifecycle) = lifecycle else {
            return Err(thrift::new_protocol_error(
                thrift::ProtocolErrorKind::InvalidData,
                "ArticleLifecycleState has no lifecycle",
            ));
        };
        Ok(Self { lifecycle })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::strato::answer::Thrift::{Struct, I32, I64};
    use crate::hydration::sources::{found_user, InMemorySources, Source};
    use crate::hydration::test_harness::{article_tweet, executor, VIEWER};
    use crate::hydration::Hydrators;
    use crate::models::{
        Evaluation, MediaFeature, NsfwFeature, NsfwViewerDropReason, TweetFeatures,
    };
    use crate::rules::fixtures::{allow, nsfw_viewer_dropped};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;
    use std::io::Cursor;
    use xai_core_entities::entities::{ExtendedProfile, GizmoduckUser};

    #[test]
    fn media_presence_reads_sets_and_keys_without_retaining_their_payloads() {
        use crate::clients::strato::answer::{found, no_row, Thrift};
        use Thrift::Set;
        let key = || Struct(vec![(1, Struct(vec![(1, I64(7)), (2, I64(0))]))]);
        assert_eq!(
            decode_media_entities(&found(Set(TType::Struct, vec![key(), key()]))).unwrap(),
            Some(true)
        );
        assert_eq!(
            decode_media_entities(&found(Set(TType::Struct, vec![]))).unwrap(),
            Some(false)
        );
        assert_eq!(decode_media_entities(&no_row()).unwrap(), None);
        assert!(decode_cover_media(&found(key())).unwrap());
        assert!(!decode_cover_media(&no_row()).unwrap());
        assert!(decode_cover_media(&found(Struct(vec![(4, Struct(vec![]))]))).unwrap());
    }

    #[test]
    fn media_errors_and_malformed_keys_are_not_missing_rows() {
        use crate::clients::strato::answer::{found, strato_error, Thrift};
        use Thrift::Set;
        for bytes in [
            strato_error(5, "failed fetch"),
            strato_error(400, "Missing ArticleMetadata for 1"),
            vec![0],
        ] {
            assert!(decode_media_entities(&bytes).is_err());
            assert!(decode_cover_media(&bytes).is_err());
        }
        for fields in [
            vec![],
            vec![(99, Struct(vec![]))],
            vec![(1, Struct(vec![])), (2, Struct(vec![]))],
        ] {
            assert!(decode_cover_media(&found(Struct(fields))).is_err());
        }
        assert!(decode_media_entities(&found(Set(TType::Struct, vec![Struct(vec![])]))).is_err());
        assert!(decode_media_entities(&found(Set(TType::I64, vec![I64(7)]))).is_err());
        let mut truncated = found(Set(
            TType::Struct,
            vec![Struct(vec![(1, Struct(vec![(1, I64(7)), (2, I64(0))]))])],
        ));
        truncated.truncate(25);
        assert!(decode_media_entities(&truncated).is_err());
    }

    #[test]
    fn an_article_the_viewer_may_not_read_has_no_media() {
        use crate::clients::strato::answer::strato_error;
        for reason in [
            "Only subscribers have access",
            "Only article author has access",
        ] {
            let bytes = strato_error(202, reason);
            assert_eq!(decode_media_entities(&bytes).unwrap(), None);
            assert!(!decode_cover_media(&bytes).unwrap());
        }
    }

    fn decode_row(lifecycle: Option<i32>) -> thrift::Result<i32> {
        let lifecycle = lifecycle.map(|lifecycle| (LIFECYCLE, I32(lifecycle)));
        let fields = lifecycle.into_iter().chain([(2, I64(1_790_813_967))]);
        let bytes = Struct(fields.collect()).bytes();
        let mut i_prot = MValProtocol::new(Cursor::new(&bytes[..]), false);
        ArticleLifecycleState::read(&mut i_prot).map(|state| state.lifecycle)
    }

    #[test]
    fn reads_the_lifecycle_field_and_rejects_a_row_without_one() {
        assert_eq!(decode_row(Some(4)).unwrap(), 4);
        assert!(decode_row(None).is_err());
    }

    #[test]
    fn decodes_each_lifecycle_and_rejects_any_other() {
        assert_eq!(decode_lifecycle(1), Some(ArticleLifecycle::Published));
        assert_eq!(decode_lifecycle(2), Some(ArticleLifecycle::SoftDeleted));
        assert_eq!(decode_lifecycle(3), Some(ArticleLifecycle::Draft));
        assert_eq!(decode_lifecycle(4), None);
    }

    #[tokio::test]
    async fn each_article_column_asks_each_distinct_article_once() {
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
}
