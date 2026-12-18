use crate::clients::strato;
use crate::hydration::fallback_cache::{Column, FallbackCache};
use crate::models::{
    AuthorId, Deletion, MediaFeature, NsfwFeature, PostText, PureCore, ReactionContext, ReplyTo,
    TweetFeatures, TweetId,
};
use crate::thrift_read::{read_fields, skip_elements, string_range, SKIP_DEPTH};
use anyhow::{anyhow, bail, Result};
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;
use thrift::protocol::{TInputProtocol, TType};
use xai_core_entities::entities::{
    ExclusiveTweetControl, PureCoreData, TakedownReason, TrustedFriendsControl,
};
use xai_strato::strato_thrift::{strato_decode, MValProtocol, StratoRead};
use xai_strato::{Bytes, MValCodec};

#[derive(Clone, Default)]
pub(crate) struct CachedTweet {
    pure_core: Option<PureCore>,
    row: Option<CachedTweetRow>,
}

pub(crate) type TweetFallbackCache = FallbackCache<CachedTweet>;

pub(crate) fn tweet_fallback_cache(capacity: usize) -> TweetFallbackCache {
    FallbackCache::new("tweet", capacity)
}

pub(crate) struct PureCoreColumn;

impl Column for PureCoreColumn {
    type Entry = CachedTweet;
    type Value = PureCore;
    type Stored = PureCore;
    const NAME: &'static str = "pure_core";

    fn store(value: &PureCore) -> PureCore {
        *value
    }
    fn read(entry: &CachedTweet) -> Option<PureCore> {
        entry.pure_core
    }
    fn write(entry: &mut CachedTweet, stored: PureCore) -> Option<PureCore> {
        entry.pure_core.replace(stored)
    }
    fn clear(entry: &mut CachedTweet) -> Option<PureCore> {
        entry.pure_core.take()
    }
    fn holds(entry: &CachedTweet) -> bool {
        entry.pure_core.is_some()
    }
    fn others_hold(entry: &CachedTweet) -> bool {
        entry.row.is_some()
    }
}

pub(crate) struct TweetRow<const FULL: bool>;

pub(crate) type TweetRowColumn = TweetRow<true>;
pub(crate) type TweetCoreRowColumn = TweetRow<false>;

impl<const FULL: bool> Column for TweetRow<FULL> {
    type Entry = CachedTweet;
    type Value = TweetFeatures;
    type Stored = CachedTweetRow;
    const NAME: &'static str = "tweet_row";
    const EVICTS_ENTRY_ON_NOT_FOUND: bool = true;

    fn store(value: &TweetFeatures) -> CachedTweetRow {
        CachedTweetRow::new(value, FULL)
    }
    fn read(entry: &CachedTweet) -> Option<TweetFeatures> {
        entry
            .row
            .as_ref()
            .filter(|row| !FULL || row.has_media_restrictions)
            .map(|row| row.features(FULL))
    }
    fn write(entry: &mut CachedTweet, mut stored: CachedTweetRow) -> Option<CachedTweetRow> {
        if let Some(previous) = entry.row.as_ref().filter(|_| !FULL) {
            stored.preserve_media_restrictions(previous);
        }
        entry
            .row
            .replace(stored)
            .filter(|row| !FULL || row.has_media_restrictions)
    }
    fn clear(entry: &mut CachedTweet) -> Option<CachedTweetRow> {
        entry
            .row
            .take()
            .filter(|row| !FULL || row.has_media_restrictions)
    }
    fn holds(entry: &CachedTweet) -> bool {
        entry
            .row
            .as_ref()
            .is_some_and(|row| !FULL || row.has_media_restrictions)
    }
    fn others_hold(entry: &CachedTweet) -> bool {
        entry.pure_core.is_some()
    }
}

#[derive(Clone)]
pub(crate) struct CachedTweetRow {
    has_media_restrictions: bool,
    has_media: bool,
    has_uploaded_media: bool,
    has_dmca_media: bool,
    nsfw_user: bool,
    nsfw_admin: bool,
    is_nullcast: bool,
    is_trusted_friends_tweet: bool,
    trusted_friends_list_id: u64,
    community_id: Option<NonZeroU64>,
    latest_edit_tweet_id: Option<NonZeroU64>,
    exclusive_conversation_author_id: Option<NonZeroU64>,
    article_id: Option<NonZeroU64>,
    quoted_tweet_id: Option<NonZeroU64>,
    sparse: Option<Arc<Sparse>>,
}

const _: () = assert!(size_of::<CachedTweetRow>() == 64);

#[derive(Clone, Default)]
struct Sparse {
    geo_allow_list: Vec<String>,
    geo_deny_list: Vec<String>,
    takedown_reasons: Vec<TakedownReason>,
    narrowcast_place_id: Option<u64>,
    reaction_context: Option<ReactionContext>,
}

impl CachedTweetRow {
    fn new(tweet: &TweetFeatures, has_media_restrictions: bool) -> Self {
        let TweetFeatures {
            text: _,
            media:
                MediaFeature {
                    has_media,
                    has_uploaded_media,
                    has_dmca_media,
                    geo_allow_list,
                    geo_deny_list,
                },
            takedown_reasons,
            nsfw: NsfwFeature { user, admin },
            is_nullcast,
            community_id,
            trusted_friends_list_id,
            latest_edit_tweet_id,
            exclusive_conversation_author_id,
            article_id,
            narrowcast_place_id,
            reaction_context,
            quoted_tweet_id,
        } = tweet;
        let (geo_allow_list, geo_deny_list) = if has_media_restrictions {
            (geo_allow_list.as_slice(), geo_deny_list.as_slice())
        } else {
            (&[][..], &[][..])
        };
        let is_sparse = !(geo_allow_list.is_empty()
            && geo_deny_list.is_empty()
            && takedown_reasons.is_empty()
            && narrowcast_place_id.is_none()
            && reaction_context.is_none());
        Self {
            has_media_restrictions,
            has_media: *has_media,
            has_uploaded_media: *has_uploaded_media,
            has_dmca_media: has_media_restrictions && *has_dmca_media,
            nsfw_user: *user,
            nsfw_admin: *admin,
            is_nullcast: *is_nullcast,
            is_trusted_friends_tweet: trusted_friends_list_id.is_some(),
            trusted_friends_list_id: trusted_friends_list_id.unwrap_or_default(),
            community_id: *community_id,
            latest_edit_tweet_id: latest_edit_tweet_id.map(stored_id),
            exclusive_conversation_author_id: exclusive_conversation_author_id.map(stored_id),
            article_id: *article_id,
            quoted_tweet_id: *quoted_tweet_id,
            sparse: is_sparse.then(|| {
                Arc::new(Sparse {
                    geo_allow_list: geo_allow_list.to_vec(),
                    geo_deny_list: geo_deny_list.to_vec(),
                    takedown_reasons: takedown_reasons.clone(),
                    narrowcast_place_id: *narrowcast_place_id,
                    reaction_context: *reaction_context,
                })
            }),
        }
    }

    fn preserve_media_restrictions(&mut self, previous: &Self) {
        if !previous.has_media_restrictions {
            return;
        }
        self.has_media_restrictions = true;
        self.has_dmca_media = previous.has_dmca_media;
        let Some(prev) = previous
            .sparse
            .as_ref()
            .filter(|s| !s.geo_allow_list.is_empty() || !s.geo_deny_list.is_empty())
        else {
            return;
        };
        let sparse = Arc::make_mut(self.sparse.get_or_insert_with(Default::default));
        sparse.geo_allow_list = prev.geo_allow_list.clone();
        sparse.geo_deny_list = prev.geo_deny_list.clone();
    }

    fn features(&self, include_media_restrictions: bool) -> TweetFeatures {
        let (
            geo_allow_list,
            geo_deny_list,
            takedown_reasons,
            narrowcast_place_id,
            reaction_context,
        ) = match self.sparse.as_deref() {
            Some(sparse) => (
                if include_media_restrictions {
                    sparse.geo_allow_list.clone()
                } else {
                    Vec::new()
                },
                if include_media_restrictions {
                    sparse.geo_deny_list.clone()
                } else {
                    Vec::new()
                },
                sparse.takedown_reasons.clone(),
                sparse.narrowcast_place_id,
                sparse.reaction_context,
            ),
            None => (Vec::new(), Vec::new(), Vec::new(), None, None),
        };
        TweetFeatures {
            text: PostText::default(),
            media: MediaFeature {
                has_media: self.has_media,
                has_uploaded_media: self.has_uploaded_media,
                has_dmca_media: include_media_restrictions && self.has_dmca_media,
                geo_allow_list,
                geo_deny_list,
            },
            takedown_reasons,
            nsfw: NsfwFeature {
                user: self.nsfw_user,
                admin: self.nsfw_admin,
            },
            is_nullcast: self.is_nullcast,
            community_id: self.community_id,
            trusted_friends_list_id: self
                .is_trusted_friends_tweet
                .then_some(self.trusted_friends_list_id),
            latest_edit_tweet_id: self.latest_edit_tweet_id.map(read_id),
            exclusive_conversation_author_id: self.exclusive_conversation_author_id.map(read_id),
            article_id: self.article_id,
            narrowcast_place_id,
            reaction_context,
            quoted_tweet_id: self.quoted_tweet_id,
        }
    }
}

fn stored_id(id: u64) -> NonZeroU64 {
    NonZeroU64::new(id).unwrap_or(NonZeroU64::MAX)
}

fn read_id(id: NonZeroU64) -> u64 {
    if id == NonZeroU64::MAX {
        0
    } else {
        id.get()
    }
}

pub(crate) fn pure_core(core: &PureCoreData) -> PureCore {
    PureCore {
        author_id: AuthorId(core.author_id),
        source_tweet_id: core.source_tweet_id.map(TweetId),
        source_author_id: core.source_user_id.filter(|&id| id != 0).map(AuthorId),
        reply_to: reply_to(core),
    }
}

fn reply_to(core: &PureCoreData) -> Option<ReplyTo> {
    let conversation_id = TweetId(core.conversation_id?);
    let parent_id = TweetId(core.in_reply_to_tweet_id?);
    if parent_id != conversation_id {
        return Some(ReplyTo::Nested {
            conversation_id,
            parent_id,
        });
    }
    Some(ReplyTo::Root {
        conversation_id,
        root_author_id: AuthorId(core.in_reply_to_user_id?),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum TweetState {
    Found,
    NotFound,
    Deleted,
    BounceDeleted,
}

impl TweetState {
    pub(crate) fn deletion(self) -> Option<Deletion> {
        match self {
            Self::Deleted => Some(Deletion::Deleted),
            Self::BounceDeleted => Some(Deletion::BounceDeleted),
            Self::Found | Self::NotFound => None,
        }
    }
}

struct StatusState(i32);

impl StratoRead for StatusState {
    fn read(proto: &mut MValProtocol<'_>) -> thrift::Result<Self> {
        proto.read_i32().map(Self)
    }
}

pub(crate) fn decode_tweet_state(bytes: &Bytes) -> Result<Option<TweetState>> {
    let Some(StatusState(state)) = strato::row(strato_decode(bytes)?)? else {
        return Ok(None);
    };
    Ok(Some(match state {
        0 => TweetState::Found,
        1 => TweetState::NotFound,
        14 => TweetState::Deleted,
        15 => TweetState::BounceDeleted,
        other => bail!("unexpected StatusState {other}"),
    }))
}

pub(crate) fn decode_tweet(bytes: &Bytes) -> Result<Option<TweetFeatures>> {
    let result = std::panic::catch_unwind(|| strato_decode::<Tweet>(bytes))
        .map_err(|_| anyhow!("MVal decoder panicked"))?
        .map_err(|e| anyhow!("MVal decode error: {e}"))?;
    let Some(tweet) = strato::row(result)? else {
        return Ok(None);
    };
    tweet
        .project(bytes)
        .map(Some)
        .ok_or_else(|| anyhow!("tweet value without coreData"))
}

#[derive(Default)]
struct Tweet {
    core_data: Option<CoreData>,
    media: MediaFeature,
    takedown_reasons: Vec<TakedownReason>,
    community_id: Option<NonZeroU64>,
    exclusive_tweet_control: Option<ExclusiveTweetControl>,
    trusted_friends_list_id: Option<u64>,
    latest_edit_tweet_id: Option<u64>,
    has_media_refs: bool,
    has_media_keys: bool,
    has_card_reference: bool,
    article_id: Option<NonZeroU64>,
    narrowcast_place_id: Option<u64>,
    reaction_context: Option<ReactionContext>,
    quoted_tweet_id: Option<NonZeroU64>,
}

#[derive(Default)]
struct CoreData {
    text: Range<usize>,
    nsfw_user: bool,
    nsfw_admin: bool,
    nullcast: bool,
}

#[derive(Default)]
struct Media {
    has_media_key: bool,
    restrictions: Option<MediaRestrictions>,
}

#[derive(Default)]
struct MediaRestrictions {
    is_dmca: bool,
    geo_allow_list: Vec<String>,
    geo_deny_list: Vec<String>,
}

impl Tweet {
    fn project(self, bytes: &Bytes) -> Option<TweetFeatures> {
        let core_data = self.core_data?;
        let text = if core_data.text.end <= bytes.len() {
            PostText::new(bytes.slice(core_data.text))
        } else {
            PostText::default()
        };
        Some(TweetFeatures {
            text,
            is_nullcast: core_data.nullcast,
            nsfw: NsfwFeature {
                user: core_data.nsfw_user,
                admin: core_data.nsfw_admin,
            },
            takedown_reasons: self.takedown_reasons,
            media: MediaFeature {
                has_media: self.has_media_refs || self.has_card_reference,
                has_uploaded_media: self.has_media_keys,
                ..self.media
            },
            community_id: self.community_id,
            trusted_friends_list_id: self.trusted_friends_list_id,
            latest_edit_tweet_id: self.latest_edit_tweet_id,
            exclusive_conversation_author_id: self
                .exclusive_tweet_control
                .map(|control| control.conversation_author_id),
            article_id: self.article_id,
            narrowcast_place_id: self.narrowcast_place_id,
            reaction_context: self.reaction_context,
            quoted_tweet_id: self.quoted_tweet_id,
        })
    }
}

fn read_edit_control_latest_id(proto: &mut MValProtocol<'_>) -> thrift::Result<Option<u64>> {
    let mut latest = None;
    read_fields(proto, |proto, field| {
        match (field.id, field.field_type) {
            (Some(1), TType::Struct) => latest = read_edit_control_initial_latest_id(proto)?,
            (Some(2), TType::Struct) => {
                latest = None;
                read_fields(proto, |proto, field| {
                    if field.id == Some(2) && field.field_type == TType::Struct {
                        latest = read_edit_control_initial_latest_id(proto)?;
                        return Ok(true);
                    }
                    Ok(false)
                })?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(latest)
}

fn read_edit_control_initial_latest_id(
    proto: &mut MValProtocol<'_>,
) -> thrift::Result<Option<u64>> {
    let mut latest = None;
    read_fields(proto, |proto, field| {
        if field.id != Some(1) || field.field_type != TType::List {
            return Ok(false);
        }
        latest = None;
        let list = proto.read_list_begin()?;
        if list.size > 0 && list.element_type == TType::I64 {
            if list.size > 1 {
                skip_elements(proto, &[TType::I64], list.size - 1, SKIP_DEPTH)?;
            }
            latest = Some(proto.read_i64()?.cast_unsigned());
        } else {
            skip_elements(proto, &[list.element_type], list.size, SKIP_DEPTH)?;
        }
        proto.read_list_end()?;
        Ok(true)
    })?;
    Ok(latest)
}

fn fold_media(feature: &mut MediaFeature, entity: Media) {
    let Some(restrictions) = entity.restrictions.filter(|_| entity.has_media_key) else {
        return;
    };
    feature.has_dmca_media |= restrictions.is_dmca;
    feature.geo_allow_list.extend(restrictions.geo_allow_list);
    feature.geo_deny_list.extend(restrictions.geo_deny_list);
}

impl StratoRead for Tweet {
    fn read(proto: &mut MValProtocol<'_>) -> thrift::Result<Self> {
        let mut tweet = Tweet::default();
        read_fields(proto, |proto, field| {
            match field.id {
                Some(2) => tweet.core_data = Some(read_core_data(proto)?),
                Some(7) => {
                    let list = proto.read_list_begin()?;
                    let mut media = MediaFeature::default();
                    for _ in 0..list.size {
                        fold_media(&mut media, read_media(proto)?);
                    }
                    proto.read_list_end()?;
                    tweet.media = media;
                }
                Some(11) if field.field_type == TType::Struct => {
                    tweet.quoted_tweet_id = read_quoted_tweet_id(proto)?;
                }
                Some(30) => tweet.takedown_reasons = Vec::<TakedownReason>::from_thrift(proto),
                Some(118) => {
                    tweet.has_card_reference = true;
                    return Ok(false);
                }
                Some(125) => tweet.community_id = read_first_community_id(proto)?,
                Some(155) => {
                    tweet.exclusive_tweet_control = Some(ExclusiveTweetControl::from_thrift(proto));
                }
                Some(156) => {
                    tweet.trusted_friends_list_id =
                        Some(TrustedFriendsControl::from_thrift(proto).trusted_friends_list_id);
                }
                Some(157) if field.field_type == TType::Struct => {
                    tweet.latest_edit_tweet_id = read_edit_control_latest_id(proto)?;
                }
                Some(162) => tweet.has_media_refs = skip_list_non_empty(proto)?,
                Some(170) => {
                    tweet.article_id = read_id_field(proto, |proto| {
                        Ok(NonZeroU64::new(proto.read_i64()?.cast_unsigned()))
                    })?;
                }
                Some(172) => {
                    tweet.narrowcast_place_id = read_id_field(proto, |proto| {
                        Ok(u64::from_str_radix(&proto.read_string()?, 16).ok())
                    })?;
                }
                Some(178) if field.field_type == TType::Struct => {
                    tweet.reaction_context = read_reaction_context(proto)?;
                }
                Some(32766) => tweet.has_media_keys = skip_list_non_empty(proto)?,
                _ => return Ok(false),
            }
            Ok(true)
        })?;
        Ok(tweet)
    }
}

fn read_core_data(proto: &mut MValProtocol<'_>) -> thrift::Result<CoreData> {
    let mut core_data = CoreData::default();
    read_fields(proto, |proto, field| {
        match field.id {
            Some(2) => core_data.text = string_range(proto)?,
            Some(9) => core_data.nsfw_user = proto.read_bool()?,
            Some(10) => core_data.nsfw_admin = proto.read_bool()?,
            Some(11) => core_data.nullcast = proto.read_bool()?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(core_data)
}

fn read_media(proto: &mut MValProtocol<'_>) -> thrift::Result<Media> {
    let mut media = Media::default();
    read_fields(proto, |proto, field| {
        match field.id {
            Some(21) => {
                media.has_media_key = true;
                return Ok(false);
            }
            Some(22) => media.restrictions = read_additional_metadata_restrictions(proto)?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(media)
}

fn read_additional_metadata_restrictions(
    proto: &mut MValProtocol<'_>,
) -> thrift::Result<Option<MediaRestrictions>> {
    let mut restrictions = None;
    read_fields(proto, |proto, field| {
        if field.id != Some(12) {
            return Ok(false);
        }
        restrictions = Some(read_restrictions(proto)?);
        Ok(true)
    })?;
    Ok(restrictions)
}

fn read_restrictions(proto: &mut MValProtocol<'_>) -> thrift::Result<MediaRestrictions> {
    let mut restrictions = MediaRestrictions::default();
    read_fields(proto, |proto, field| {
        match field.id {
            Some(1) => restrictions.is_dmca = proto.read_bool()?,
            Some(3) => {
                (restrictions.geo_allow_list, restrictions.geo_deny_list) =
                    read_geo_restrictions(proto)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(restrictions)
}

fn read_geo_restrictions(
    proto: &mut MValProtocol<'_>,
) -> thrift::Result<(Vec<String>, Vec<String>)> {
    let (mut allow, mut deny) = (Vec::new(), Vec::new());
    read_fields(proto, |proto, field| {
        match field.id {
            Some(1) => allow = read_string_list(proto)?,
            Some(2) => deny = read_string_list(proto)?,
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok((allow, deny))
}

fn read_string_list(proto: &mut MValProtocol<'_>) -> thrift::Result<Vec<String>> {
    let list = proto.read_list_begin()?;
    let mut strings = Vec::with_capacity(thrift::protocol::prealloc_size(list.size));
    for _ in 0..list.size {
        strings.push(proto.read_string()?);
    }
    proto.read_list_end()?;
    Ok(strings)
}

fn skip_list_non_empty(proto: &mut MValProtocol<'_>) -> thrift::Result<bool> {
    let list = proto.read_list_begin()?;
    skip_elements(proto, &[list.element_type], list.size, SKIP_DEPTH)?;
    proto.read_list_end()?;
    Ok(list.size > 0)
}

fn read_first_community_id(proto: &mut MValProtocol<'_>) -> thrift::Result<Option<NonZeroU64>> {
    let mut first = None;
    read_fields(proto, |proto, field| {
        if field.id != Some(1) {
            return Ok(false);
        }
        let list = proto.read_list_begin()?;
        if list.size > 0 {
            first = NonZeroU64::new(proto.read_i64()?.cast_unsigned());
            skip_elements(proto, &[list.element_type], list.size - 1, SKIP_DEPTH)?;
        }
        proto.read_list_end()?;
        Ok(true)
    })?;
    Ok(first)
}

fn read_reaction_context(proto: &mut MValProtocol<'_>) -> thrift::Result<Option<ReactionContext>> {
    let (mut post, mut user) = (None, None);
    read_fields(proto, |proto, field| {
        match (field.id, field.field_type) {
            (Some(1), TType::I64) => post = Some(proto.read_i64()?.cast_unsigned()),
            (Some(2), TType::I64) => user = Some(proto.read_i64()?.cast_unsigned()),
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(post
        .zip(user)
        .map(|(reacted_to_post_id, reacted_to_user_id)| ReactionContext {
            reacted_to_post_id,
            reacted_to_user_id,
        }))
}

fn read_quoted_tweet_id(proto: &mut MValProtocol<'_>) -> thrift::Result<Option<NonZeroU64>> {
    let mut id = None;
    read_fields(proto, |proto, field| {
        match (field.id, field.field_type) {
            (Some(1), TType::I64) => id = NonZeroU64::new(proto.read_i64()?.cast_unsigned()),
            _ => return Ok(false),
        }
        Ok(true)
    })?;
    Ok(id)
}

fn read_id_field<T>(
    proto: &mut MValProtocol<'_>,
    read: impl Fn(&mut MValProtocol<'_>) -> thrift::Result<Option<T>>,
) -> thrift::Result<Option<T>> {
    let mut id = None;
    read_fields(proto, |proto, field| {
        if field.id != Some(1) {
            return Ok(false);
        }
        id = read(proto)?;
        Ok(true)
    })?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::strato::answer::Thrift::{self, Bool, List, Str, Struct, I64};
    use crate::clients::strato::answer::{found, no_row};
    use crate::hydration::batch::{Hydrated, HydrationBatch};
    use crate::metrics::Metrics;
    use crate::proptest::check_prop;
    use crate::proptest::codecs::GeneratedTweetWire;
    use rustc_hash::FxHashMap;
    use thrift::protocol::TType;
    use xai_core_entities::entities::MediaEntity;
    use xai_x_thrift::media_common::MediaKey;
    use xai_x_thrift::media_entity::ColorValue;
    use xai_x_thrift::media_information::{
        AdditionalMetadata, AltText, CalibrationBucket, ClassInfo, ClassificationInfo,
        ContentIdInfo, DomainRestrictions, GeoRestrictions, Restrictions,
    };

    const TWEET_ID: i64 = 10;
    const AUTHOR_ID: i64 = 7001;
    const CONVERSATION_AUTHOR_ID: i64 = 7003;
    const REACTED_TO_POST_ID: i64 = 9003;
    const REACTED_TO_USER_ID: i64 = 7004;
    const QUOTED_TWEET_ID: i64 = 9004;

    #[test]
    fn a_share_without_its_user_id_leaves_the_source_author_unknown() {
        for source_user_id in [Some(0), None] {
            let core = PureCoreData {
                author_id: 10,
                source_tweet_id: Some(5),
                source_user_id,
                ..Default::default()
            };
            assert_eq!(pure_core(&core).source_author_id, None);
        }
    }

    #[test]
    fn a_direct_reply_names_its_root_author_and_a_nested_one_its_parent() {
        let root = Some(ReplyTo::Root {
            conversation_id: TweetId(100),
            root_author_id: AuthorId(30),
        });
        let nested = Some(ReplyTo::Nested {
            conversation_id: TweetId(100),
            parent_id: TweetId(101),
        });
        for (ids, expected) in [
            ((Some(100), Some(100), Some(30)), root),
            ((Some(100), Some(100), None), None),
            ((Some(100), Some(101), Some(30)), nested),
            ((Some(100), Some(101), None), nested),
            ((None, Some(101), Some(30)), None),
            ((Some(100), None, Some(30)), None),
        ] {
            let (conversation_id, in_reply_to_tweet_id, in_reply_to_user_id) = ids;
            let core = PureCoreData {
                author_id: 10,
                conversation_id,
                in_reply_to_tweet_id,
                in_reply_to_user_id,
                ..Default::default()
            };
            assert_eq!(pure_core(&core).reply_to, expected, "{ids:?}");
        }
    }

    #[test]
    fn cached_row_round_trips_arbitrary_tweet_features() {
        check_prop(
            "cached_row_round_trips_arbitrary_tweet_features",
            300,
            GeneratedTweetWire::generate,
            |wire| {
                let expected = TweetFeatures {
                    text: PostText::default(),
                    ..wire.features.clone()
                };
                let direct = CachedTweetRow::new(&wire.features, true).features(true);
                if direct != expected {
                    return Err(format!(
                        "CachedTweetRow::new mismatch:\n  got:      {direct:?}\n  expected: {expected:?}"
                    ));
                }
                let cache = tweet_fallback_cache(1);
                cache.resolve_hydration_batch::<TweetRowColumn>(
                    &Metrics::none(),
                    HydrationBatch::from_hydrated(FxHashMap::from_iter([(
                        1,
                        Hydrated::Found(wire.features.clone()),
                    )])),
                );
                let cached = cache
                    .get::<TweetRowColumn>(1)
                    .ok_or_else(|| "TweetRowColumn did not cache features".to_owned())?;
                if cached != expected {
                    return Err(format!(
                        "TweetRowColumn cache mismatch:\n  cached:   {cached:?}\n  expected: {expected:?}"
                    ));
                }
                Ok(())
            },
        );
    }

    #[test]
    fn tweet_core_row_cache_isolates_and_preserves_media_restrictions_and_evicts_on_not_found() {
        use crate::metrics::families::FALLBACK_CACHE_RESIDENT_KEYS;

        fn put<C: Column<Entry = CachedTweet>>(
            cache: &TweetFallbackCache,
            metrics: &Metrics,
            value: Hydrated<C::Value>,
        ) {
            let batch = HydrationBatch::from_hydrated(FxHashMap::from_iter([(1, value)]));
            cache.resolve_hydration_batch::<C>(metrics, batch);
        }

        let cache = tweet_fallback_cache(8);
        let restricted = MediaFeature {
            has_dmca_media: true,
            geo_allow_list: vec!["us".to_owned()],
            geo_deny_list: vec!["de".to_owned()],
            ..Default::default()
        };
        let mut core = TweetFeatures::default();
        core.nsfw.user = true;
        core.latest_edit_tweet_id = Some(10);
        let core_with_injected_restrictions = TweetFeatures {
            media: restricted.clone(),
            ..core.clone()
        };
        put::<TweetCoreRowColumn>(
            &cache,
            &Metrics::none(),
            Hydrated::Found(core_with_injected_restrictions),
        );
        assert_eq!(cache.get::<TweetCoreRowColumn>(1), Some(core.clone()));
        assert_eq!(cache.get::<TweetRowColumn>(1), None);

        let full = TweetFeatures {
            media: restricted.clone(),
            takedown_reasons: vec![TakedownReason::Dmca],
            latest_edit_tweet_id: Some(11),
            ..Default::default()
        };
        let (metrics, recording) = Metrics::recording();
        put::<TweetRowColumn>(&cache, &metrics, Hydrated::Found(full));
        assert!(recording
            .take(&FALLBACK_CACHE_RESIDENT_KEYS.family)
            .iter()
            .any(|s| s.label("result") == Some("absent") && s.value == 1.0));

        let mut update = core;
        update.narrowcast_place_id = Some(99);
        update.latest_edit_tweet_id = Some(12);
        put::<TweetCoreRowColumn>(&cache, &Metrics::none(), Hydrated::Found(update.clone()));
        assert_eq!(cache.get::<TweetCoreRowColumn>(1), Some(update.clone()));
        assert_eq!(
            cache.get::<TweetRowColumn>(1),
            Some(TweetFeatures {
                media: restricted,
                ..update
            })
        );

        let pure = PureCore {
            author_id: AuthorId(77),
            source_tweet_id: None,
            source_author_id: None,
            reply_to: None,
        };
        put::<PureCoreColumn>(&cache, &Metrics::none(), Hydrated::Found(pure));
        put::<TweetCoreRowColumn>(&cache, &Metrics::none(), Hydrated::NotFound);
        assert!(cache.get::<PureCoreColumn>(1).is_none());
        assert_eq!(cache.get::<TweetRowColumn>(1), None);
        assert_eq!(cache.get::<TweetCoreRowColumn>(1), None);
    }

    fn exclusive_conversation() -> (i16, Thrift) {
        (155, Struct(vec![(1, I64(CONVERSATION_AUTHOR_ID))]))
    }

    #[test]
    fn a_tweet_state_decodes_from_its_status_state_value() {
        use TweetState::{BounceDeleted, Deleted, Found, NotFound};
        for (value, state) in [
            (0, Found),
            (1, NotFound),
            (14, Deleted),
            (15, BounceDeleted),
        ] {
            let decoded = decode_tweet_state(&Bytes::from(found(Thrift::I32(value)))).unwrap();
            assert_eq!(decoded, Some(state), "{value}");
        }
        assert_eq!(decode_tweet_state(&Bytes::from(no_row())).unwrap(), None);
        let failed = 4;
        assert!(decode_tweet_state(&Bytes::from(found(Thrift::I32(failed)))).is_err());
    }

    fn encode_tweet(core_data: Vec<(i16, Thrift)>, rest: Vec<(i16, Thrift)>) -> Vec<u8> {
        let core_data = [(1, I64(AUTHOR_ID))].into_iter().chain(core_data);
        let tweet = [(1, I64(TWEET_ID)), (2, Struct(core_data.collect()))]
            .into_iter()
            .chain(rest);
        found(Struct(tweet.collect()))
    }

    fn non_empty_list(non_empty: bool) -> Thrift {
        List(
            TType::Struct,
            non_empty.then(|| Struct(vec![])).into_iter().collect(),
        )
    }

    fn media_fixture(
        has_refs: bool,
        has_card: bool,
        keys: Option<bool>,
        entities: &[MediaEntity],
    ) -> Vec<u8> {
        let entities = entities.iter().cloned().map(Thrift::generated);
        let fields = [(7, List(TType::Struct, entities.collect()))]
            .into_iter()
            .chain(has_card.then(|| (118, Struct(vec![]))))
            .chain([(162, non_empty_list(has_refs))])
            .chain(keys.map(|non_empty| (32766, non_empty_list(non_empty))));
        encode_tweet(vec![], fields.collect())
    }

    fn decode_fixture(bytes: &[u8]) -> TweetFeatures {
        decode_tweet(&Bytes::copy_from_slice(bytes))
            .unwrap()
            .unwrap()
    }

    #[test]
    fn a_quoted_tweet_with_id_0_or_another_wire_type_is_no_quote() {
        for (name, quoted) in [
            ("id 0", Struct(vec![(1, I64(0)), (2, I64(AUTHOR_ID))])),
            ("missing id", Struct(vec![(2, I64(AUTHOR_ID))])),
            ("an i64 quoted_tweet", I64(QUOTED_TWEET_ID)),
            ("a string tweet_id", Struct(vec![(1, Str("9004".into()))])),
        ] {
            let bytes = encode_tweet(vec![], vec![(11, quoted), (32766, non_empty_list(true))]);
            let features = decode_fixture(&bytes);
            assert_eq!(features.quoted_tweet_id, None, "{name}");
            assert!(
                features.media.has_uploaded_media,
                "{name}: the field after quoted_tweet did not decode"
            );
        }
    }

    #[test]
    fn a_reaction_context_missing_either_id_or_of_another_wire_type_is_no_reaction() {
        let post = || (1, I64(REACTED_TO_POST_ID));
        let user = || (2, I64(REACTED_TO_USER_ID));
        for (name, context) in [
            ("post only", Struct(vec![post()])),
            ("user only", Struct(vec![user()])),
            ("neither", Struct(vec![])),
            ("an i64 context", I64(REACTED_TO_POST_ID)),
            ("a string context", Str("reaction".into())),
            (
                "a list context",
                List(TType::Struct, vec![Struct(vec![post(), user()])]),
            ),
            (
                "a string post id",
                Struct(vec![(1, Str("7".into())), user()]),
            ),
            (
                "a struct user id",
                Struct(vec![post(), (2, Struct(vec![user()]))]),
            ),
        ] {
            let bytes = encode_tweet(vec![], vec![(178, context), (32766, non_empty_list(true))]);

            let features = decode_fixture(&bytes);
            assert_eq!(features.reaction_context, None, "{name}");
            assert!(
                features.media.has_uploaded_media,
                "{name}: the field after the reaction context did not decode"
            );
        }
    }

    #[test]
    fn plain_tweet_decodes_default_features() {
        let bytes = encode_tweet(vec![], vec![]);

        assert_eq!(decode_fixture(&bytes), TweetFeatures::default());
    }

    #[test]
    fn media_fields_vf_does_not_read_are_skipped() {
        let classified = MediaEntity {
            url: Some("https://t.co/x".to_string()),
            dominant_color_grid: Some(vec![ColorValue::default(); 3]),
            media_key: Some(MediaKey::default()),
            additional_metadata: Some(AdditionalMetadata {
                alt_text: Some(AltText {
                    text: Some("a cat".to_string()),
                }),
                classifications: Some(ClassificationInfo {
                    probabilities: Some(vec![ClassInfo {
                        label: Some("nsfw".to_string()),
                        calibration_buckets: Some(vec![CalibrationBucket::default(); 2]),
                        model_version: Some("v7".to_string()),
                        ..Default::default()
                    }]),
                    predictions: Some(vec![ClassInfo::default()]),
                }),
                restrictions: Some(Restrictions {
                    is_dmca: Some(true),
                    domain_restrictions: Some(DomainRestrictions {
                        whitelist: Some(vec!["x.com".to_string()]),
                    }),
                    geo_restrictions: Some(GeoRestrictions {
                        whitelisted_country_codes: Some(vec!["us".to_string()]),
                        blacklisted_country_codes: Some(vec!["de".to_string()]),
                    }),
                    content_id_info: Some(ContentIdInfo {
                        copyright_holder_name: Some("holder".to_string()),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let unknown = || {
            let element = Struct(vec![(2, Str("x".into()))]);
            (900, Struct(vec![(1, List(TType::Struct, vec![element]))]))
        };
        let deny = (2, List(TType::String, vec![Str("fr".into())]));
        let restrictions = Struct(vec![unknown(), (3, Struct(vec![unknown(), deny]))]);
        let metadata = Struct(vec![unknown(), (12, restrictions)]);
        let unread = Struct(vec![
            unknown(),
            (22, metadata),
            (21, Struct(vec![(2, I64(1))])),
        ]);
        let keyed = |additional_metadata| {
            Thrift::generated(MediaEntity {
                media_key: Some(MediaKey::default()),
                additional_metadata,
                ..Default::default()
            })
        };
        let entities = vec![
            Thrift::generated(classified),
            unread,
            keyed(None),
            keyed(Some(AdditionalMetadata::default())),
            keyed(Some(AdditionalMetadata {
                restrictions: Some(Restrictions::default()),
                ..Default::default()
            })),
        ];
        let bytes = encode_tweet(
            vec![],
            vec![(7, List(TType::Struct, entities)), exclusive_conversation()],
        );

        let features = decode_fixture(&bytes);
        assert_eq!(
            features.media,
            MediaFeature {
                has_dmca_media: true,
                geo_allow_list: vec!["us".to_string()],
                geo_deny_list: vec!["de".to_string(), "fr".to_string()],
                ..Default::default()
            }
        );
        assert_eq!(
            features.exclusive_conversation_author_id,
            Some(CONVERSATION_AUTHOR_ID.cast_unsigned())
        );
    }

    #[test]
    fn media_presence_comes_from_refs_or_card_reference_and_uploads_from_own_media_keys() {
        for (name, bytes, has_media, has_uploaded_media) in [
            (
                "own media keys",
                media_fixture(true, false, Some(true), &[]),
                true,
                true,
            ),
            (
                "empty media keys",
                media_fixture(true, false, Some(false), &[]),
                true,
                false,
            ),
            (
                "no media keys field",
                media_fixture(true, false, None, &[]),
                true,
                false,
            ),
            ("card", media_fixture(false, true, None, &[]), true, false),
            (
                "entities only",
                media_fixture(false, false, None, &[MediaEntity::default()]),
                false,
                false,
            ),
            (
                "coreData.hasMedia only",
                encode_tweet(vec![(15, Bool(true))], vec![]),
                false,
                false,
            ),
        ] {
            let media = decode_fixture(&bytes).media;
            assert_eq!(
                (media.has_media, media.has_uploaded_media),
                (has_media, has_uploaded_media),
                "{name}"
            );
        }
    }

    #[test]
    fn community_id_is_the_first_of_the_community_id_list() {
        for (community_ids, expected) in [
            (vec![500, 600], NonZeroU64::new(500)),
            (
                vec![1_500_000_000_000_000_000],
                NonZeroU64::new(1_500_000_000_000_000_000),
            ),
            (vec![], None),
        ] {
            let ids = community_ids.iter().map(|&id| I64(id)).collect();
            let communities = Struct(vec![(1, List(TType::I64, ids)), (2, Str("channel".into()))]);
            let bytes = encode_tweet(vec![], vec![(125, communities), exclusive_conversation()]);

            let features = decode_fixture(&bytes);
            assert_eq!(features.community_id, expected, "{community_ids:?}");
            assert_eq!(
                features.exclusive_conversation_author_id,
                Some(CONVERSATION_AUTHOR_ID.cast_unsigned()),
                "{community_ids:?}: the field after communities did not decode"
            );
        }
    }

    #[test]
    fn a_panicking_sub_reader_is_an_error_not_a_panic() {
        let bytes = encode_tweet(vec![], vec![exclusive_conversation()]);
        let end = bytes
            .windows(8)
            .position(|window| window == CONVERSATION_AUTHOR_ID.to_be_bytes())
            .unwrap()
            + 4;

        let error = decode_tweet(&Bytes::copy_from_slice(&bytes[..end])).unwrap_err();
        assert_eq!(error.to_string(), "MVal decoder panicked");
    }

    #[test]
    fn a_text_that_is_not_utf8_decodes_and_reads_lossily() {
        let mut bytes = encode_tweet(vec![(2, Str("a spoiler ~~".into()))], vec![]);
        let at = bytes.windows(2).position(|pair| pair == b"~~").unwrap();
        bytes[at..at + 2].copy_from_slice(&[0xc3, 0x28]);

        assert_eq!(decode_fixture(&bytes).text.lossy(), "a spoiler \u{fffd}(");
    }

    #[test]
    fn an_absent_value_is_missing_and_a_value_without_core_data_is_an_error() {
        assert!(decode_tweet(&Bytes::from(no_row())).unwrap().is_none());

        let without_core_data = found(Struct(vec![(1, I64(TWEET_ID))]));
        let error = decode_tweet(&Bytes::from(without_core_data)).unwrap_err();
        assert_eq!(error.to_string(), "tweet value without coreData");
    }

    fn recorded(name: &str) -> Vec<u8> {
        let path = format!("tests/fixtures/tweet_for_visibility/{name}.hex");
        let hex = std::fs::read_to_string(crate::pinned::crate_path(&path)).unwrap();
        hex.trim()
            .as_bytes()
            .chunks(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect()
    }

    #[test]
    fn recorded_answers_decode_the_features_rules_read() {
        const STALE_EDIT: u64 = 1001;
        const CREATOR_EXCLUSIVE_IMAGE: u64 = 1003;
        const NSFW_ADMIN_IMAGE: u64 = 1004;
        const NSFW_USER_IMAGE: u64 = 1005;
        const LEGACY_MEDIA_POST: u64 = 1006;
        const EXCLUSIVE: u64 = 1007;
        const NSFW_ADMIN_TEXT: u64 = 1008;
        const LINK_CARD: u64 = 1009;
        const EXCLUSIVE_AUTHOR: u64 = 7002;
        let uploaded = || MediaFeature {
            has_media: true,
            has_uploaded_media: true,
            ..Default::default()
        };
        let nsfw = |user, admin| NsfwFeature { user, admin };
        let rows = [
            ("stale_original", STALE_EDIT, TweetFeatures::default()),
            ("stale_edit", STALE_EDIT, TweetFeatures::default()),
            (
                "creator_exclusive_image",
                CREATOR_EXCLUSIVE_IMAGE,
                TweetFeatures {
                    media: uploaded(),
                    exclusive_conversation_author_id: Some(EXCLUSIVE_AUTHOR),
                    ..Default::default()
                },
            ),
            (
                "nsfw_admin_image",
                NSFW_ADMIN_IMAGE,
                TweetFeatures {
                    media: uploaded(),
                    nsfw: nsfw(false, true),
                    ..Default::default()
                },
            ),
            (
                "nsfw_user_image",
                NSFW_USER_IMAGE,
                TweetFeatures {
                    media: uploaded(),
                    nsfw: nsfw(true, false),
                    ..Default::default()
                },
            ),
            (
                "legacy_media_post",
                LEGACY_MEDIA_POST,
                TweetFeatures {
                    media: uploaded(),
                    ..Default::default()
                },
            ),
            (
                "exclusive",
                EXCLUSIVE,
                TweetFeatures {
                    exclusive_conversation_author_id: Some(EXCLUSIVE_AUTHOR),
                    ..Default::default()
                },
            ),
            (
                "nsfw_admin_text",
                NSFW_ADMIN_TEXT,
                TweetFeatures {
                    nsfw: nsfw(false, true),
                    ..Default::default()
                },
            ),
            ("link_card", LINK_CARD, TweetFeatures::default()),
        ];
        for (name, latest_edit, expected) in rows {
            let mut features = decode_fixture(&recorded(name));
            assert_eq!(features.latest_edit_tweet_id, Some(latest_edit), "{name}");
            features.latest_edit_tweet_id = None;
            assert!(
                !std::mem::take(&mut features.text).lossy().is_empty(),
                "{name}"
            );
            assert_eq!(features, expected, "{name}");
        }
        assert_eq!(
            decode_tweet(&Bytes::from(recorded("deleted"))).unwrap(),
            None
        );
    }

    #[test]
    fn edit_control_direct_decoding_matches_from_thrift_and_handles_malformed() {
        use xai_core_entities::entities::EditControl;

        let initial = |ids: &[i64]| {
            Struct(vec![
                (1, List(TType::I64, ids.iter().copied().map(I64).collect())),
                (2, I64(1_729_000_000_000)),
                (3, I64(4)),
                (4, Bool(true)),
            ])
        };
        let reference_latest = |control: &Thrift| {
            let raw = control.bytes();
            let mut proto = MValProtocol::new(std::io::Cursor::new(raw.as_slice()), false);
            let decoded = EditControl::from_thrift(&mut proto);
            let initial = match &decoded {
                EditControl::Initial(initial) => initial,
                EditControl::Edit(edit) => edit.edit_control_initial.as_ref()?,
            };
            initial.edit_tweet_ids.last().copied()
        };

        for (name, control, expected) in [
            (
                "initial chain",
                Struct(vec![(1, initial(&[10, 20, 30]))]),
                Some(30),
            ),
            ("initial empty", Struct(vec![(1, initial(&[]))]), None),
            (
                "edit with initial chain",
                Struct(vec![(
                    2,
                    Struct(vec![(1, I64(10)), (2, initial(&[10, 25]))]),
                )]),
                Some(25),
            ),
            (
                "edit without initial",
                Struct(vec![(2, Struct(vec![(1, I64(10))]))]),
                None,
            ),
            (
                "initial overwritten by edit without initial",
                Struct(vec![
                    (1, initial(&[10, 20])),
                    (2, Struct(vec![(1, I64(10))])),
                ]),
                None,
            ),
            (
                "initial overwritten by edit with initial",
                Struct(vec![
                    (1, initial(&[10, 20])),
                    (2, Struct(vec![(1, I64(10)), (2, initial(&[10, 40]))])),
                ]),
                Some(40),
            ),
            (
                "duplicate list overwritten by empty list",
                Struct(vec![(
                    1,
                    Struct(vec![
                        (1, List(TType::I64, vec![I64(10), I64(20)])),
                        (1, List(TType::I64, vec![])),
                    ]),
                )]),
                None,
            ),
            (
                "duplicate nested initial in edit overwritten by empty initial",
                Struct(vec![(
                    2,
                    Struct(vec![
                        (1, I64(10)),
                        (2, initial(&[10, 20])),
                        (2, initial(&[])),
                    ]),
                )]),
                None,
            ),
        ] {
            assert_eq!(reference_latest(&control), expected, "reference {name}");
            let bytes = encode_tweet(vec![], vec![(157, control), (32766, non_empty_list(true))]);
            let features = decode_fixture(&bytes);
            assert_eq!(features.latest_edit_tweet_id, expected, "{name}");
            assert!(
                features.media.has_uploaded_media,
                "{name}: the field after edit_control did not decode"
            );
        }

        for (name, control) in [
            ("i64 edit_control", I64(42)),
            ("non-struct initial arm", Struct(vec![(1, I64(42))])),
            ("non-struct edit arm", Struct(vec![(2, Str("bad".into()))])),
            (
                "non-i64 edit_tweet_ids list",
                Struct(vec![(
                    1,
                    Struct(vec![(1, List(TType::String, vec![Str("10".into())]))]),
                )]),
            ),
            (
                "valid list overwritten by non-i64 list",
                Struct(vec![(
                    1,
                    Struct(vec![
                        (1, List(TType::I64, vec![I64(10), I64(20)])),
                        (1, List(TType::String, vec![Str("bad".into())])),
                    ]),
                )]),
            ),
        ] {
            let bytes = encode_tweet(vec![], vec![(157, control), (32766, non_empty_list(true))]);
            let features = decode_fixture(&bytes);
            assert_eq!(features.latest_edit_tweet_id, None, "{name}");
            assert!(
                features.media.has_uploaded_media,
                "{name}: the field after edit_control did not decode"
            );
        }
    }

    #[test]
    fn geo_restrictions_huge_list_header_fails_without_huge_preallocation() {
        let mut bytes = vec![
            0x0c, 0x00, 0x04, 0x0c, 0x09, 0xfc, 0x0c, 0x00, 0x76, 0x0c, 0x69, 0x14,
        ];
        bytes.extend_from_slice(&[
            0x0c, 0x00, 0x02, 0x0a, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 1, 0x00,
        ]);
        bytes.extend_from_slice(&[0x0f, 0x00, 0x07, 0x0c, 0, 0, 0, 1]);
        bytes.extend_from_slice(&[0x0c, 0x00, 21, 0x00]);
        bytes.extend_from_slice(&[
            0x0c, 0x00, 22, 0x0c, 0x00, 12, 0x0c, 0x00, 3, 0x0f, 0x00, 1, 0x02, 0x05, 0xf5, 0xe1,
            0x00,
        ]);
        assert!(decode_tweet(&Bytes::from(bytes)).is_err());
    }
}
