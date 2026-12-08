use super::{check_prop, shrink_bytes, shrink_vec, Rng, Shrink};
use crate::clients::strato::answer::{found, no_row, strato_error, Thrift};
use crate::get_safety_labels::CachedGetSafetyLabelsResponse;
use crate::hydration::tweet_source::{decode_tweet, decode_tweet_state};
use crate::hydration::CachedTweetRow;
use crate::models::{MediaFeature, NsfwFeature, PostText, ReactionContext, TweetFeatures};
use crate::thrift_read::tests::assert_skips_like_thrift;
use prost::Message;
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use thrift::protocol::TType;
use xai_core_entities::entities::{MediaEntity, TakedownReason};
use xai_strato::Bytes;
use xai_visibility_filtering_proto as vf_pb;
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
struct GeneratedTweetWire {
    features: TweetFeatures,
    has_media_refs: bool,
    has_card_ref: bool,
    media_entities: Vec<(bool, bool, Vec<String>, Vec<String>)>,
    edit_chain: Option<(bool, Vec<u64>)>,
    extra_community_ids: Vec<u64>,
    narrowcast_raw: Option<String>,
    unknown_prefix_fields: bool,
}

impl GeneratedTweetWire {
    fn generate(rng: &mut Rng) -> Self {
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

        let mut takedown_reasons = Vec::new();
        if rng.weighted(1, 3) {
            takedown_reasons.push(TakedownReason::Dmca);
        }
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
        let article_id = rng.bool().then(|| pos_id(rng)).and_then(NonZeroU64::new);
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
            narrowcast_raw,
            unknown_prefix_fields: rng.bool(),
        }
    }

    fn encode(&self) -> Vec<u8> {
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
        let mut rest: Vec<(i16, Thrift)> = Vec::new();
        if self.unknown_prefix_fields {
            rest.push((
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
            rest.push((7, Thrift::List(TType::Struct, entities)));
        }
        if let Some(qid) = self.features.quoted_tweet_id {
            rest.push((
                11,
                Thrift::Struct(vec![
                    (1, Thrift::I64(qid.get().cast_signed())),
                    (2, Thrift::I64(42)),
                ]),
            ));
        }
        if !self.features.takedown_reasons.is_empty() {
            rest.push((
                30,
                Thrift::List(
                    TType::Struct,
                    vec![Thrift::Struct(vec![(4, Thrift::Struct(vec![]))])],
                ),
            ));
        }
        if self.has_card_ref {
            rest.push((118, Thrift::Struct(vec![])));
        }
        if let Some(cid) = self.features.community_id {
            let mut ids = vec![Thrift::I64(cid.get().cast_signed())];
            for &extra in &self.extra_community_ids {
                ids.push(Thrift::I64(extra.cast_signed()));
            }
            rest.push((
                125,
                Thrift::Struct(vec![(1, Thrift::List(TType::I64, ids))]),
            ));
        }
        if let Some(excl) = self.features.exclusive_conversation_author_id {
            rest.push((
                155,
                Thrift::Struct(vec![(1, Thrift::I64(excl.cast_signed()))]),
            ));
        }
        if let Some(tf) = self.features.trusted_friends_list_id {
            rest.push((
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
            rest.push((157, union));
        }
        rest.push((
            162,
            Thrift::List(
                TType::Struct,
                self.has_media_refs
                    .then(|| Thrift::Struct(vec![]))
                    .into_iter()
                    .collect(),
            ),
        ));
        if let Some(aid) = self.features.article_id {
            rest.push((
                170,
                Thrift::Struct(vec![(1, Thrift::I64(aid.get().cast_signed()))]),
            ));
        }
        if let Some(place) = &self.narrowcast_raw {
            rest.push((172, Thrift::Struct(vec![(1, Thrift::Str(place.clone()))])));
        }
        if let Some(rc) = self.features.reaction_context {
            rest.push((
                178,
                Thrift::Struct(vec![
                    (1, Thrift::I64(rc.reacted_to_post_id.cast_signed())),
                    (2, Thrift::I64(rc.reacted_to_user_id.cast_signed())),
                ]),
            ));
        }
        rest.push((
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
        let mut fields = vec![(1, Thrift::I64(10)), (2, Thrift::Struct(core_fields))];
        fields.extend(rest);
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
        if self.unknown_prefix_fields {
            let mut s = self.clone();
            s.unknown_prefix_fields = false;
            out.push(s);
        }
        out
    }
}

#[test]
fn tweet_source_and_cached_row_round_trip_arbitrary_tweet_features() {
    check_prop(
        "tweet_source_and_cached_row_round_trip_arbitrary_tweet_features",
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
            let cached = CachedTweetRow::from_features_for_test(&decoded).features_for_test();
            let expected_cached = TweetFeatures {
                text: PostText::default(),
                ..decoded
            };
            if cached != expected_cached {
                return Err(format!(
                    "CachedTweetRow round-trip mismatch:\n  cached:   {cached:?}\n  expected: {expected_cached:?}"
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

#[derive(Clone, Debug)]
struct GetSafetyLabelsCase {
    results: Vec<(u64, vf_pb::SafetyLabelMap)>,
    failed_ids: Vec<u64>,
}

impl GetSafetyLabelsCase {
    fn generate(rng: &mut Rng) -> Self {
        let n = rng.next_usize(8);
        let mut results = Vec::with_capacity(n);
        let mut seen = Vec::new();
        for _ in 0..n {
            let id = match rng.next_usize(6) {
                0 => 0,
                1 => u64::MAX,
                _ => rng.next_u64() % 50,
            };
            if seen.contains(&id) {
                continue;
            }
            seen.push(id);
            let n_labels = rng.next_usize(4);
            let mut labels = HashMap::new();
            for _ in 0..n_labels {
                let lt = *rng.choose(&[0i32, 1, 5, 19, 42, -1]);
                let src = match rng.next_usize(4) {
                    0 => None,
                    1 => Some(vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                        vf_pb::BotmakerAction {
                            rule_id: rng.i64_edge(),
                        },
                    )),
                    2 => Some(vf_pb::safety_label::SafetyLabelSource::ToolAction(
                        vf_pb::ToolAction {
                            agent_tool: rng.next_u64() as i32,
                            actor_ldap: rng.string(6),
                        },
                    )),
                    _ => Some(
                        vf_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                            vf_pb::GrokAnnotationAction {
                                source: rng.next_u64() as i32,
                            },
                        ),
                    ),
                };
                labels.insert(
                    lt,
                    vf_pb::SafetyLabel {
                        score: rng.bool().then(|| rng.f64_edge()),
                        applicable_users: (0..rng.next_usize(3)).map(|_| rng.i64_edge()).collect(),
                        holdback_experiment: rng.bool().then(|| rng.bool()),
                        source: rng.bool().then(|| rng.string(8)),
                        created_at_msec: rng.bool().then(|| rng.i64_edge()),
                        expires_at_msec: rng.bool().then(|| rng.i64_edge()),
                        applicable_countries: (0..rng.next_usize(3))
                            .map(|_| rng.string(3))
                            .collect(),
                        safety_label_source: src,
                    },
                );
            }
            results.push((id, vf_pb::SafetyLabelMap { labels }));
        }
        let n_failed = rng.next_usize(5);
        let failed_ids: Vec<u64> = (0..n_failed)
            .map(|_| {
                if rng.weighted(1, 5) {
                    0
                } else {
                    rng.next_u64()
                }
            })
            .collect();
        Self {
            results,
            failed_ids,
        }
    }
}

impl Shrink for GetSafetyLabelsCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for results in shrink_vec(&self.results, 0) {
            out.push(Self {
                results,
                failed_ids: self.failed_ids.clone(),
            });
        }
        for failed_ids in shrink_vec(&self.failed_ids, 0) {
            out.push(Self {
                results: self.results.clone(),
                failed_ids,
            });
        }
        out
    }
}

fn label_proto_eq_bits(a: &vf_pb::SafetyLabel, b: &vf_pb::SafetyLabel) -> bool {
    a.score.map(f64::to_bits) == b.score.map(f64::to_bits)
        && a.applicable_users == b.applicable_users
        && a.holdback_experiment == b.holdback_experiment
        && a.source == b.source
        && a.created_at_msec == b.created_at_msec
        && a.expires_at_msec == b.expires_at_msec
        && a.applicable_countries == b.applicable_countries
        && a.safety_label_source == b.safety_label_source
}

#[test]
fn get_safety_labels_direct_encoder_matches_prost_generated_codec() {
    check_prop(
        "get_safety_labels_direct_encoder_matches_prost_generated_codec",
        300,
        GetSafetyLabelsCase::generate,
        |case| {
            let generated_map: HashMap<u64, vf_pb::SafetyLabelMap> =
                case.results.iter().cloned().collect();
            let generated = vf_pb::GetSafetyLabelsResponse {
                results: generated_map.clone(),
                failed_ids: case.failed_ids.clone(),
            };
            let generated_bytes = generated.encode_to_vec();
            let direct_results: Vec<_> = generated_map
                .iter()
                .map(|(&id, map)| (id, Arc::new(map.clone())))
                .collect();
            let direct_bytes = CachedGetSafetyLabelsResponse::encode_for_test(
                direct_results,
                case.failed_ids.clone(),
            );
            if direct_bytes != generated_bytes {
                return Err(format!(
                    "direct encode bytes ({} B) != prost encode bytes ({} B)",
                    direct_bytes.len(),
                    generated_bytes.len()
                ));
            }
            let decoded = vf_pb::GetSafetyLabelsResponse::decode(direct_bytes.as_slice())
                .map_err(|e| format!("prost decode failed: {e}"))?;
            if decoded.failed_ids != case.failed_ids {
                return Err("failed_ids mismatch after decode".to_owned());
            }
            if decoded.results.len() != generated_map.len() {
                return Err("results len mismatch after decode".to_owned());
            }
            for (id, exp_map) in &generated_map {
                let got_map = decoded
                    .results
                    .get(id)
                    .ok_or_else(|| format!("missing tweet id {id}"))?;
                if got_map.labels.len() != exp_map.labels.len() {
                    return Err(format!("label count mismatch for {id}"));
                }
                for (lt, exp_label) in &exp_map.labels {
                    let got_label = got_map
                        .labels
                        .get(lt)
                        .ok_or_else(|| format!("missing label {lt} on {id}"))?;
                    if !label_proto_eq_bits(got_label, exp_label) {
                        return Err(format!("label {lt} mismatch on {id}"));
                    }
                }
            }
            Ok(())
        },
    );
}

#[test]
fn strato_client_decoders_never_panic_on_arbitrary_or_enveloped_bytes() {
    check_prop(
        "strato_client_decoders_never_panic_on_arbitrary_or_enveloped_bytes",
        400,
        |rng| {
            let bytes = match rng.next_usize(3) {
                0 => rng.bytes(160),
                1 => {
                    let mut b = found(gen_thrift_tree(rng, 3));
                    if rng.bool() && !b.is_empty() {
                        let cut = rng.next_usize(b.len());
                        b.truncate(cut);
                    }
                    b
                }
                _ => {
                    if rng.bool() {
                        no_row()
                    } else {
                        strato_error(rng.next_u64() as i32, &rng.string(6))
                    }
                }
            };
            BytesInput(bytes)
        },
        |input| {
            let bytes = &input.0;
            crate::clients::article_client::fuzz_decode(bytes);
            crate::clients::user_location_client::fuzz_decode(bytes);
            crate::clients::user_devices_client::fuzz_decode(bytes);
            crate::clients::trusted_friends_client::fuzz_decode(bytes);
            crate::clients::about_this_account_client::fuzz_decode(bytes);
            crate::clients::label_warm_client::fuzz_decode(bytes);
            crate::hydration::community_source::fuzz_decode(bytes);
            Ok(())
        },
    );
}
