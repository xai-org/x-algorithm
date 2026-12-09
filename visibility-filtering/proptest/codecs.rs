use super::{check_prop, shrink_bytes, shrink_vec, Rng, Shrink};
use crate::clients::strato::answer::{found, no_row, strato_error, Thrift};
use crate::hydration::tweet_source::{decode_tweet, decode_tweet_state};
use crate::models::{MediaFeature, NsfwFeature, PostText, ReactionContext, TweetFeatures};
use crate::thrift_read::tests::assert_skips_like_thrift;
use std::num::NonZeroU64;
use thrift::protocol::TType;
use xai_core_entities::entities::{MediaEntity, TakedownReason};
use xai_strato::Bytes;
use xai_x_thrift::media_common::MediaKey;
use xai_x_thrift::media_information::{AdditionalMetadata, GeoRestrictions, Restrictions};

#[derive(Clone, Debug)]
struct BytesInput(Vec<u8>);

impl Shrink for BytesInput {
    fn shrink(&self) -> Vec<Self> {
        shrink_bytes(&self.0).into_iter().map(Self).collect()
    }
}

#[derive(Clone, Debug)]
struct SkipCase {
    field_type: TType,
    bytes: Vec<u8>,
}

impl Shrink for SkipCase {
    fn shrink(&self) -> Vec<Self> {
        shrink_bytes(&self.bytes)
            .into_iter()
            .map(|bytes| Self {
                field_type: self.field_type,
                bytes,
            })
            .collect()
    }
}

fn gen_thrift_tree(rng: &mut Rng, depth: usize) -> Thrift {
    let max_kind = if depth == 0 { 5 } else { 9 };
    match rng.next_usize(max_kind) {
        0 => Thrift::Bool(rng.bool()),
        1 => Thrift::I32(rng.next_u64() as i32),
        2 => Thrift::I64(rng.i64_edge()),
        3 => Thrift::Str(rng.string(12)),
        4 => Thrift::Struct(vec![]),
        5 => {
            let n = rng.next_usize(5);
            let fields = (0..n)
                .map(|i| ((i as i16) + 1, gen_thrift_tree(rng, depth - 1)))
                .collect();
            Thrift::Struct(fields)
        }
        6 => {
            let n = rng.next_usize(4);
            let elem = *rng.choose(&[
                TType::Bool,
                TType::I32,
                TType::I64,
                TType::String,
                TType::Struct,
            ]);
            let items = (0..n)
                .map(|_| match elem {
                    TType::Bool => Thrift::Bool(rng.bool()),
                    TType::I32 => Thrift::I32(rng.next_u64() as i32),
                    TType::I64 => Thrift::I64(rng.i64_edge()),
                    TType::String => Thrift::Str(rng.string(6)),
                    TType::Stop
                    | TType::Void
                    | TType::I08
                    | TType::Double
                    | TType::I16
                    | TType::Utf7
                    | TType::Struct
                    | TType::Map
                    | TType::Set
                    | TType::List
                    | TType::Uuid => Thrift::Struct(vec![(1, Thrift::I64(rng.i64_edge()))]),
                })
                .collect();
            Thrift::List(elem, items)
        }
        7 => {
            let n = rng.next_usize(4);
            let items = (0..n).map(|_| Thrift::I64(rng.i64_edge())).collect();
            Thrift::Set(TType::I64, items)
        }
        _ => {
            let n = rng.next_usize(3);
            let entries = (0..n)
                .map(|_| {
                    (
                        Thrift::Str(rng.string(4)),
                        Thrift::I32(rng.next_u64() as i32),
                    )
                })
                .collect();
            Thrift::Map(TType::String, TType::I32, entries)
        }
    }
}

#[test]
fn thrift_read_skip_matches_binary_protocol_on_random_trees_and_corrupt_bytes() {
    let field_types = [
        TType::Stop,
        TType::Void,
        TType::Bool,
        TType::I08,
        TType::Double,
        TType::I16,
        TType::I32,
        TType::I64,
        TType::String,
        TType::Struct,
        TType::Map,
        TType::Set,
        TType::List,
        TType::Uuid,
    ];
    check_prop(
        "thrift_read_skip_matches_binary_protocol_on_random_trees_and_corrupt_bytes",
        500,
        |rng| {
            if rng.weighted(1, 3) {
                return SkipCase {
                    field_type: *rng.choose(&field_types),
                    bytes: rng.bytes(128),
                };
            }
            let tree = Thrift::Struct(vec![
                (1, gen_thrift_tree(rng, 4)),
                (2, gen_thrift_tree(rng, 3)),
            ]);
            let mut bytes = tree.bytes();
            match rng.next_usize(4) {
                0 => {}
                1 if !bytes.is_empty() => {
                    let cut = rng.next_usize(bytes.len());
                    bytes.truncate(cut);
                }
                2 if !bytes.is_empty() => {
                    let at = rng.next_usize(bytes.len());
                    bytes[at] = rng.next_u64() as u8;
                }
                _ => {
                    let depth = rng.range_usize(61, 67);
                    bytes = [[0x0c, 0, 1].repeat(depth), vec![0; depth + 1]].concat();
                }
            }
            SkipCase {
                field_type: TType::Struct,
                bytes,
            }
        },
        |case| {
            assert_skips_like_thrift(&case.bytes, case.field_type);
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
pub(crate) struct GeneratedTweetWire {
    pub(crate) features: TweetFeatures,
    has_media_refs: bool,
    has_card_ref: bool,
    media_entities: Vec<(bool, bool, Vec<String>, Vec<String>)>,
    edit_chain: Option<(bool, Vec<u64>)>,
    extra_community_ids: Vec<u64>,
    article_id_raw: Option<u64>,
    narrowcast_raw: Option<String>,
    unknown_prefix_fields: bool,
    field_order_seed: u64,
}

impl GeneratedTweetWire {
    pub(crate) fn generate(rng: &mut Rng) -> Self {
        let pos_id = |rng: &mut Rng| -> u64 {
            match rng.next_usize(5) {
                0 => 0,
                1 => 1,
                2 => i64::MAX as u64,
                _ => (rng.next_u64() & 0x7fff_ffff_ffff_ffff).max(1),
            }
        };
        let has_media_refs = rng.bool();
        let has_card_ref = rng.bool();
        let has_uploaded_media = rng.bool();
        let n_media = rng.next_usize(4);
        let mut media_entities = Vec::with_capacity(n_media);
        let mut has_dmca_media = false;
        let mut geo_allow_list = Vec::new();
        let mut geo_deny_list = Vec::new();
        for _ in 0..n_media {
            let has_key = rng.bool();
            let dmca = rng.bool();
            let allow: Vec<String> = (0..rng.next_usize(3))
                .map(|_| (*rng.choose(&["us", "ca", "gb"])).to_owned())
                .collect();
            let deny: Vec<String> = (0..rng.next_usize(3))
                .map(|_| (*rng.choose(&["de", "fr", "jp"])).to_owned())
                .collect();
            if has_key {
                has_dmca_media |= dmca;
                geo_allow_list.extend(allow.clone());
                geo_deny_list.extend(deny.clone());
            }
            media_entities.push((has_key, dmca, allow, deny));
        }

        let n_takedowns = rng.next_usize(4);
        let takedown_reasons: Vec<TakedownReason> = (0..n_takedowns)
            .map(|_| {
                let country_code = (*rng.choose(&["us", "de", "fr", "jp", "xx"])).to_owned();
                match rng.next_usize(4) {
                    0 => TakedownReason::Dmca,
                    1 => TakedownReason::LegalRequest { country_code },
                    2 => TakedownReason::BystanderReport { country_code },
                    _ => TakedownReason::UnspecifiedReason { country_code },
                }
            })
            .collect();
        let community_id_raw = rng.bool().then(|| pos_id(rng));
        let community_id = community_id_raw.and_then(NonZeroU64::new);
        let extra_community_ids = if community_id_raw.is_some() && rng.bool() {
            vec![pos_id(rng)]
        } else {
            Vec::new()
        };
        let trusted_friends_list_id = rng.bool().then(|| pos_id(rng));
        let edit_chain = rng.bool().then(|| {
            let n = rng.next_usize(4);
            let ids: Vec<u64> = (0..n).map(|_| pos_id(rng)).collect();
            (rng.bool(), ids)
        });
        let latest_edit_tweet_id = edit_chain.as_ref().and_then(|(_, ids)| ids.last().copied());
        let exclusive_conversation_author_id = rng.bool().then(|| pos_id(rng));
        let article_id_raw = rng.bool().then(|| pos_id(rng));
        let article_id = article_id_raw.and_then(NonZeroU64::new);
        let (narrowcast_raw, narrowcast_place_id) = match rng.next_usize(4) {
            0 => (None, None),
            1 => (Some("not_hex_id".to_owned()), None),
            2 => (
                Some("a000000000000001".to_owned()),
                Some(0xa000_0000_0000_0001),
            ),
            _ => {
                let id = rng.next_u64();
                (Some(format!("{id:x}")), Some(id))
            }
        };
        let reaction_context = rng.bool().then(|| ReactionContext {
            reacted_to_post_id: pos_id(rng),
            reacted_to_user_id: pos_id(rng),
        });
        let quoted_tweet_id = rng.bool().then(|| pos_id(rng)).and_then(NonZeroU64::new);
        let text = rng.string(20);

        let features = TweetFeatures {
            text: PostText::from(text.as_str()),
            media: MediaFeature {
                has_media: has_media_refs || has_card_ref,
                has_uploaded_media,
                has_dmca_media,
                geo_allow_list,
                geo_deny_list,
            },
            takedown_reasons,
            nsfw: NsfwFeature {
                user: rng.bool(),
                admin: rng.bool(),
            },
            is_nullcast: rng.bool(),
            community_id,
            trusted_friends_list_id,
            latest_edit_tweet_id,
            exclusive_conversation_author_id,
            article_id,
            narrowcast_place_id,
            reaction_context,
            quoted_tweet_id,
        };
        Self {
            features,
            has_media_refs,
            has_card_ref,
            media_entities,
            edit_chain,
            extra_community_ids,
            article_id_raw,
            narrowcast_raw,
            unknown_prefix_fields: rng.bool(),
            field_order_seed: rng.next_u64(),
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut order_rng = Rng::new(self.field_order_seed);
        let mut core_fields = vec![
            (1, Thrift::I64(7001)),
            (2, Thrift::Str(self.features.text.lossy().into_owned())),
            (9, Thrift::Bool(self.features.nsfw.user)),
            (10, Thrift::Bool(self.features.nsfw.admin)),
            (11, Thrift::Bool(self.features.is_nullcast)),
        ];
        if self.unknown_prefix_fields {
            core_fields.push((99, Thrift::Str("skipped_core_field".to_owned())));
        }
        order_rng.shuffle(&mut core_fields);

        let mut fields = vec![(1, Thrift::I64(10)), (2, Thrift::Struct(core_fields))];
        if self.unknown_prefix_fields {
            fields.push((
                106,
                Thrift::Struct(vec![(
                    1,
                    Thrift::List(TType::I64, vec![Thrift::I64(1), Thrift::I64(2)]),
                )]),
            ));
        }
        if !self.media_entities.is_empty() {
            let entities = self
                .media_entities
                .iter()
                .map(|(has_key, dmca, allow, deny)| {
                    Thrift::generated(MediaEntity {
                        media_key: has_key.then(MediaKey::default),
                        additional_metadata: Some(AdditionalMetadata {
                            restrictions: Some(Restrictions {
                                is_dmca: Some(*dmca),
                                geo_restrictions: Some(GeoRestrictions {
                                    whitelisted_country_codes: Some(allow.clone()),
                                    blacklisted_country_codes: Some(deny.clone()),
                                }),
                                ..Default::default()
                            }),
                            ..Default::default()
                        }),
                        ..Default::default()
                    })
                })
                .collect();
            fields.push((7, Thrift::List(TType::Struct, entities)));
        }
        if let Some(qid) = self.features.quoted_tweet_id {
            fields.push((
                11,
                Thrift::Struct(vec![
                    (1, Thrift::I64(qid.get().cast_signed())),
                    (2, Thrift::I64(42)),
                ]),
            ));
        }
        if !self.features.takedown_reasons.is_empty() {
            let encoded_reasons = self
                .features
                .takedown_reasons
                .iter()
                .map(|reason| match reason {
                    TakedownReason::LegalRequest { country_code } => Thrift::Struct(vec![(
                        1,
                        Thrift::Struct(vec![(1, Thrift::Str(country_code.clone()))]),
                    )]),
                    TakedownReason::BystanderReport { country_code } => Thrift::Struct(vec![(
                        2,
                        Thrift::Struct(vec![(1, Thrift::Str(country_code.clone()))]),
                    )]),
                    TakedownReason::UnspecifiedReason { country_code } => Thrift::Struct(vec![(
                        3,
                        Thrift::Struct(vec![(1, Thrift::Str(country_code.clone()))]),
                    )]),
                    TakedownReason::Dmca => Thrift::Struct(vec![(4, Thrift::Struct(vec![]))]),
                    TakedownReason::HatefulImagery => {
                        Thrift::Struct(vec![(5, Thrift::Struct(vec![]))])
                    }
                    TakedownReason::SensitiveImagery => {
                        Thrift::Struct(vec![(6, Thrift::Struct(vec![]))])
                    }
                    TakedownReason::Unknown => Thrift::Struct(vec![]),
                })
                .collect();
            fields.push((30, Thrift::List(TType::Struct, encoded_reasons)));
        }
        if self.has_card_ref {
            fields.push((118, Thrift::Struct(vec![])));
        }
        if let Some(cid) = self.features.community_id {
            let mut ids = vec![Thrift::I64(cid.get().cast_signed())];
            for &extra in &self.extra_community_ids {
                ids.push(Thrift::I64(extra.cast_signed()));
            }
            fields.push((
                125,
                Thrift::Struct(vec![(1, Thrift::List(TType::I64, ids))]),
            ));
        }
        if let Some(excl) = self.features.exclusive_conversation_author_id {
            fields.push((
                155,
                Thrift::Struct(vec![(1, Thrift::I64(excl.cast_signed()))]),
            ));
        }
        if let Some(tf) = self.features.trusted_friends_list_id {
            fields.push((
                156,
                Thrift::Struct(vec![(1, Thrift::I64(tf.cast_signed()))]),
            ));
        }
        if let Some((is_edit, ids)) = &self.edit_chain {
            let initial = Thrift::Struct(vec![(
                1,
                Thrift::List(
                    TType::I64,
                    ids.iter()
                        .map(|&id| Thrift::I64(id.cast_signed()))
                        .collect(),
                ),
            )]);
            let union = if *is_edit {
                Thrift::Struct(vec![(
                    2,
                    Thrift::Struct(vec![(1, Thrift::I64(1)), (2, initial)]),
                )])
            } else {
                Thrift::Struct(vec![(1, initial)])
            };
            fields.push((157, union));
        }
        fields.push((
            162,
            Thrift::List(
                TType::Struct,
                self.has_media_refs
                    .then(|| Thrift::Struct(vec![]))
                    .into_iter()
                    .collect(),
            ),
        ));
        if let Some(aid) = self.article_id_raw {
            fields.push((
                170,
                Thrift::Struct(vec![(1, Thrift::I64(aid.cast_signed()))]),
            ));
        }
        if let Some(place) = &self.narrowcast_raw {
            fields.push((172, Thrift::Struct(vec![(1, Thrift::Str(place.clone()))])));
        }
        if let Some(rc) = self.features.reaction_context {
            fields.push((
                178,
                Thrift::Struct(vec![
                    (1, Thrift::I64(rc.reacted_to_post_id.cast_signed())),
                    (2, Thrift::I64(rc.reacted_to_user_id.cast_signed())),
                ]),
            ));
        }
        fields.push((
            32766,
            Thrift::List(
                TType::Struct,
                self.features
                    .media
                    .has_uploaded_media
                    .then(|| Thrift::Struct(vec![]))
                    .into_iter()
                    .collect(),
            ),
        ));
        order_rng.shuffle(&mut fields);
        found(Thrift::Struct(fields))
    }
}

impl Shrink for GeneratedTweetWire {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if !self.media_entities.is_empty() {
            let mut s = self.clone();
            s.media_entities.clear();
            s.features.media.has_dmca_media = false;
            s.features.media.geo_allow_list.clear();
            s.features.media.geo_deny_list.clear();
            out.push(s);
        }
        if !self.features.takedown_reasons.is_empty() {
            for reasons in shrink_vec(&self.features.takedown_reasons, 0) {
                let mut s = self.clone();
                s.features.takedown_reasons = reasons;
                out.push(s);
            }
        }
        if self.article_id_raw.is_some() {
            let mut s = self.clone();
            s.article_id_raw = None;
            s.features.article_id = None;
            out.push(s);
        }
        if self.unknown_prefix_fields {
            let mut s = self.clone();
            s.unknown_prefix_fields = false;
            out.push(s);
        }
        out
    }
}

#[test]
fn tweet_source_round_trips_arbitrary_tweet_features() {
    check_prop(
        "tweet_source_round_trips_arbitrary_tweet_features",
        300,
        GeneratedTweetWire::generate,
        |wire| {
            let bytes = Bytes::from(wire.encode());
            let decoded = decode_tweet(&bytes)
                .map_err(|e| format!("decode_tweet error: {e}"))?
                .ok_or_else(|| "decode_tweet returned None on found tweet".to_owned())?;
            if decoded != wire.features {
                return Err(format!(
                    "decode_tweet mismatch:\n  decoded:  {decoded:?}\n  expected: {:?}",
                    wire.features
                ));
            }
            Ok(())
        },
    );
}

#[test]
fn tweet_source_decoders_never_panic_on_arbitrary_or_corrupted_bytes() {
    check_prop(
        "tweet_source_decoders_never_panic_on_arbitrary_or_corrupted_bytes",
        400,
        |rng| {
            let mut bytes = match rng.next_usize(4) {
                0 => rng.bytes(200),
                1 => {
                    let wire = GeneratedTweetWire::generate(rng);
                    let mut b = wire.encode();
                    for _ in 0..rng.range_usize(1, 3) {
                        if b.is_empty() {
                            break;
                        }
                        match rng.next_usize(2) {
                            0 => {
                                let at = rng.next_usize(b.len());
                                b[at] = rng.next_u64() as u8;
                            }
                            _ => {
                                let cut = rng.next_usize(b.len());
                                b.truncate(cut);
                            }
                        }
                    }
                    b
                }
                2 => found(Thrift::I32(*rng.choose(&[-1, 0, 1, 4, 14, 15, 99]))),
                _ => {
                    if rng.bool() {
                        no_row()
                    } else {
                        strato_error(rng.next_u64() as i32, &rng.string(8))
                    }
                }
            };
            if bytes.len() > 2048 {
                bytes.truncate(2048);
            }
            BytesInput(bytes)
        },
        |input| {
            let bytes = Bytes::copy_from_slice(&input.0);
            drop(decode_tweet(&bytes));
            drop(decode_tweet_state(&bytes));
            Ok(())
        },
    );
}
