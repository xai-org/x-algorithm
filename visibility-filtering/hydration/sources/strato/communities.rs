use crate::clients::strato::{self, decode_only, EncodeOnlyCodec, ThriftWriter, ToThrift};
use crate::hydration::batch::{HydrationBatch, RawHydrationBatch};
use crate::hydration::sources::{
    all_map_expired, source, Backends, BatchAttempt, Expired, Input, SourceFetch,
};
use crate::models::CommunityModeration;
use crate::thrift_read::read_fields;
use anyhow::{anyhow, Result};
use std::collections::HashMap;
use thrift::protocol::{TFieldIdentifier, TInputProtocol, TOutputProtocol, TSerializable, TType};
use xai_strato::{encode, Bytes, StratoGrpc};
#[cfg(test)]
use {crate::hydration::sources::InMemoryCall, std::collections::HashSet};

const TWEET_MODERATION: &str = "communities/moderationState.TweetCommunityRelationship";
const AUTHOR_MODERATION: &str = "communities/moderationState.UserCommunityRelationship";
const VISIBILITY_FEATURES: &str = "communities/visibility/visibilityFeatures.Community";
const IS_REMOVED: &str = "communities/isRemoved.Community";

const HIDDEN: i16 = 2;
const REMOVED: i16 = 2;
const V1: i16 = 1;
const VIEWER_IS_COMMUNITY_MODERATOR: i16 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CommunityPost {
    pub(crate) tweet_id: u64,
    pub(crate) author_id: u64,
    pub(crate) community_id: u64,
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
            .run_batch(input.label, &tweet_ids, || async {
                let moderations = moderations(&backends.strato, posts).await;
                let all_expired = all_map_expired(tweet_ids.iter().copied(), &moderations);
                BatchAttempt {
                    batch: moderations,
                    all_expired,
                }
            })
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
        let moderators = moderators(&backends.strato, viewer_id, input.keys).await;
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
            .run_batch(input.label, input.keys, || async {
                let removals = viewer_removals(&backends.strato, viewer_id, input.keys).await;
                let all_expired = all_map_expired(input.keys.iter().copied(), &removals);
                BatchAttempt {
                    batch: removals,
                    all_expired,
                }
            })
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

async fn moderations(
    grpc: &StratoGrpc,
    posts: &[CommunityPost],
) -> HashMap<u64, Result<Option<CommunityModeration>>> {
    let keys = posts.iter().flat_map(|post| {
        let relationship = UserCommunityRelationshipId {
            user_id: post.author_id,
            community_id: post.community_id,
        };
        [
            (TWEET_MODERATION, encode(&(post.tweet_id, ()))),
            (
                AUTHOR_MODERATION,
                encode(&(EncodeOnlyCodec(relationship), ())),
            ),
        ]
    });
    let mut replies = strato::fetch_each(grpc, keys, None).await.into_iter();
    posts
        .iter()
        .map(|post| {
            let is_hidden = read(replies.next(), |arm: UnionArm| arm.0 == Some(HIDDEN));
            let is_author_removed = read(replies.next(), |arm: UnionArm| arm.0 == Some(REMOVED));
            let moderation = is_hidden.and_then(|is_hidden| {
                Ok(Some(CommunityModeration {
                    is_hidden,
                    is_author_removed: is_author_removed?,
                }))
            });
            (post.tweet_id, moderation)
        })
        .collect()
}

async fn moderators(
    grpc: &StratoGrpc,
    viewer_id: u64,
    community_ids: &[u64],
) -> HashMap<u64, Result<Option<bool>>> {
    fetch_as_viewer(
        grpc,
        VISIBILITY_FEATURES,
        viewer_id,
        community_ids,
        |features: ViewerIsModerator| features.0,
    )
    .await
}

async fn viewer_removals(
    grpc: &StratoGrpc,
    viewer_id: u64,
    community_ids: &[u64],
) -> HashMap<u64, Result<Option<bool>>> {
    fetch_as_viewer(
        grpc,
        IS_REMOVED,
        viewer_id,
        community_ids,
        |removed: IsRemoved| removed.0,
    )
    .await
}

async fn fetch_as_viewer<T: TSerializable>(
    grpc: &StratoGrpc,
    column: &str,
    viewer_id: u64,
    community_ids: &[u64],
    holds: impl Fn(T) -> bool,
) -> HashMap<u64, Result<Option<bool>>> {
    let keys = community_ids
        .iter()
        .map(|&community_id| (column, encode(&(community_id, ()))));
    let mut replies = strato::fetch_each(grpc, keys, Some(viewer_id))
        .await
        .into_iter();
    community_ids
        .iter()
        .map(|&community_id| (community_id, read(replies.next(), &holds).map(Some)))
        .collect()
}

fn read<T: TSerializable>(
    reply: Option<Result<Bytes>>,
    holds: impl FnOnce(T) -> bool,
) -> Result<bool> {
    let bytes = reply.ok_or_else(|| anyhow!("Strato answered fewer calls than it was sent"))??;
    Ok(strato::decode::<T>(&bytes)?.is_some_and(holds))
}

struct UserCommunityRelationshipId {
    user_id: u64,
    community_id: u64,
}

impl ToThrift for UserCommunityRelationshipId {
    fn write(&self, proto: &mut dyn TOutputProtocol) {
        ThriftWriter::write_struct(proto, |w| {
            w.i64(1, self.user_id.cast_signed());
            w.i64(2, self.community_id.cast_signed());
        });
    }
}

struct UnionArm(Option<i16>);

impl TSerializable for UnionArm {
    fn read_from_in_protocol(proto: &mut dyn TInputProtocol) -> thrift::Result<Self> {
        let mut arm = None;
        read_fields(proto, |_, field| {
            arm = arm.or(field.id);
            Ok(false)
        })?;
        Ok(Self(arm))
    }

    fn write_to_out_protocol(&self, _proto: &mut dyn TOutputProtocol) -> thrift::Result<()> {
        Err(decode_only("UnionArm"))
    }
}

struct ViewerIsModerator(bool);

impl TSerializable for ViewerIsModerator {
    fn read_from_in_protocol(proto: &mut dyn TInputProtocol) -> thrift::Result<Self> {
        let mut is_moderator = false;
        read_fields(proto, |proto, field| {
            if !is(field, V1, TType::Struct) {
                return Ok(false);
            }
            read_fields(proto, |proto, field| {
                if !is(field, VIEWER_IS_COMMUNITY_MODERATOR, TType::Bool) {
                    return Ok(false);
                }
                is_moderator = proto.read_bool()?;
                Ok(true)
            })?;
            Ok(true)
        })?;
        Ok(Self(is_moderator))
    }

    fn write_to_out_protocol(&self, _proto: &mut dyn TOutputProtocol) -> thrift::Result<()> {
        Err(decode_only("ViewerIsModerator"))
    }
}

struct IsRemoved(bool);

impl TSerializable for IsRemoved {
    fn read_from_in_protocol(proto: &mut dyn TInputProtocol) -> thrift::Result<Self> {
        Ok(Self(proto.read_bool()?))
    }

    fn write_to_out_protocol(&self, _proto: &mut dyn TOutputProtocol) -> thrift::Result<()> {
        Err(decode_only("IsRemoved"))
    }
}

fn is(field: &TFieldIdentifier, id: i16, field_type: TType) -> bool {
    field.id == Some(id) && field.field_type == field_type
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::strato::answer::Thrift::{Bool, Struct, I32};
    use crate::clients::strato::answer::{found, no_row, strato_error};
    use crate::hydration::sources::{Fault, InMemorySources, Source};
    use crate::hydration::test_harness::{executor, HIDDEN as HIDDEN_MODERATION, VIEWER};
    use crate::hydration::{Hydrator, Hydrators};
    use crate::models::ClientCapability;
    use crate::rules::SafetyLevel;
    use crate::scenario::{raw, InRequestOrder};
    use thrift::protocol::TBinaryOutputProtocol;

    fn answered(bytes: Vec<u8>) -> Option<Result<Bytes>> {
        Some(Ok(Bytes::from(bytes)))
    }

    #[test]
    fn a_moderation_state_reads_its_union_arm_and_an_error_answer_fails() {
        let hidden = |arm: UnionArm| arm.0 == Some(HIDDEN);
        let state = |arm| answered(found(Struct(vec![(arm, Struct(vec![]))])));
        let rows = [
            (state(2), Some(true)),
            (state(1), Some(false)),
            (answered(no_row()), Some(false)),
            (answered(strato_error(5, "denied")), None),
            (Some(Err(anyhow!("Strato error (code 5): denied"))), None),
            (Some(Ok(Bytes::from_static(&[0xFF]))), None),
            (None, None),
        ];
        for (reply, expected) in rows {
            assert_eq!(read(reply, hidden).ok(), expected);
        }
    }

    #[test]
    fn the_moderator_flag_is_read_from_the_v1_arm() {
        for flag in [true, false] {
            let v1 = Struct(vec![(1, I32(1)), (4, Bool(flag))]);
            let features = answered(found(Struct(vec![(1, v1)])));
            let is_moderator = read(features, |features: ViewerIsModerator| features.0);
            assert_eq!(is_moderator.ok(), Some(flag));
        }
    }

    #[test]
    fn the_removal_flag_is_the_column_bool_and_no_row_is_not_removed() {
        for (reply, expected) in [
            (answered(found(Bool(true))), Some(true)),
            (answered(found(Bool(false))), Some(false)),
            (answered(no_row()), Some(false)),
            (answered(strato_error(5, "denied")), None),
        ] {
            let is_removed = read(reply, |removed: IsRemoved| removed.0);
            assert_eq!(is_removed.ok(), expected);
        }
    }

    #[test]
    fn the_author_moderation_key_writes_its_thrift_field_ids() {
        let key = UserCommunityRelationshipId {
            user_id: 1_500_000_000_000_000_000,
            community_id: 7,
        };
        let mut bytes = Vec::new();
        key.write(&mut TBinaryOutputProtocol::new(&mut bytes, true));
        assert_eq!(
            bytes,
            [
                &[0x0A, 0x00, 0x01][..],
                &1_500_000_000_000_000_000_i64.to_be_bytes(),
                &[0x0A, 0x00, 0x02],
                &7_i64.to_be_bytes(),
                &[0x00],
            ]
            .concat()
        );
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
                .community_moderation(1, HIDDEN_MODERATION)
                .tweet(2, 10)
                .community_post(2, 501)
                .tweet(3, 10)
                .tweet(4, VIEWER)
                .community_post(4, 500)
                .community_moderation(4, HIDDEN_MODERATION)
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
                (HIDDEN_MODERATION, Some(true)),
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
}
