use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use tracing::debug;
use xai_safety_label_store::mval_safety_label_map::{decode_mval, BinaryReader};
use xai_safety_label_store::types::{decode_lkey_bytes, SafetyLabelMap};
use xai_safety_label_store_proto as sls_pb;
#[cfg(test)]
use xai_x_thrift::servo_repo::CachedValue;
use xai_x_thrift::servo_repo::CachedValueStatus;
use xai_x_thrift::tweet_safety_label::{
    SafetyLabel, SafetyLabelMetadata, SafetyLabelSource, SafetyLabelType,
};

#[derive(Debug, PartialEq)]
pub(crate) enum CachedLabels {
    Found(sls_pb::SafetyLabelMap),
    NotFound,
    Miss,
}

#[derive(Debug, Clone)]
pub(crate) struct RawSafetyLabel {
    pub(crate) lkey: [u8; 4],
    pub(crate) mval: Vec<u8>,
}

struct CachedValueSlice<'a> {
    value: Option<&'a [u8]>,
    status: Option<CachedValueStatus>,
}

fn read_cached_value(bytes: &[u8]) -> Option<CachedValueSlice<'_>> {
    let mut reader = BinaryReader::new(bytes);
    let mut value = None;
    let mut status = None;
    reader.read_struct(|r, id| {
        match id {
            1 => value = Some(r.bytes()?),
            2 => status = Some(CachedValueStatus(r.i32()?)),
            3..=6 => {
                r.i64()?;
            }
            7 => {
                r.i16()?;
            }
            _ => return Some(false),
        }
        Some(true)
    })?;
    Some(CachedValueSlice { value, status })
}

pub(crate) fn cached_value(bytes: &[u8]) -> Option<CachedLabels> {
    contain_decode_panic(|| cached_value_inner(bytes)).flatten()
}

fn cached_value_inner(bytes: &[u8]) -> Option<CachedLabels> {
    let cv = read_cached_value(bytes)?;
    match cv.status {
        Some(s) if s == CachedValueStatus::NOT_FOUND || s == CachedValueStatus::DELETED => {
            Some(CachedLabels::NotFound)
        }
        Some(s) if s == CachedValueStatus::FOUND => cv
            .value
            .and_then(decode_mval)
            .map(|labels| CachedLabels::Found(label_map_to_proto(labels))),
        _ => Some(CachedLabels::Miss),
    }
}

pub(crate) fn raw_labels(items: &[RawSafetyLabel]) -> Option<sls_pb::SafetyLabelMap> {
    contain_decode_panic(|| raw_labels_inner(items))
}

#[cfg(test)]
pub(crate) fn raw_label_pairs<'a>(
    items: impl ExactSizeIterator<Item = ([u8; 4], &'a [u8])>,
) -> Option<sls_pb::SafetyLabelMap> {
    contain_decode_panic(|| raw_label_pairs_inner(items))
}

pub(crate) fn contain_decode_panic<T>(decode: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(decode)).ok()
}

fn raw_labels_inner(items: &[RawSafetyLabel]) -> sls_pb::SafetyLabelMap {
    raw_label_pairs_inner(items.iter().map(|item| (item.lkey, item.mval.as_slice())))
}

pub(crate) fn decode_manhattan_label_or_default(
    mval: &[u8],
    label_type: SafetyLabelType,
) -> sls_pb::SafetyLabel {
    match decode_manhattan_mval(mval, label_type) {
        Some(label) => label,
        None => {
            debug!(
                label_type = ?label_type,
                "skipping label value with corrupt mval from manhattan"
            );
            sls_pb::SafetyLabel::default()
        }
    }
}

fn raw_label_pairs_inner<'a>(
    items: impl ExactSizeIterator<Item = ([u8; 4], &'a [u8])>,
) -> sls_pb::SafetyLabelMap {
    let mut labels = HashMap::with_capacity(items.len());
    for (lkey, mval) in items {
        let label_type = decode_lkey_bytes(lkey);
        let label = decode_manhattan_label_or_default(mval, label_type);
        labels.insert(i32::from(label_type), label);
    }
    sls_pb::SafetyLabelMap { labels }
}

const MAX_PREALLOC: usize = 1024;

pub(crate) fn decode_manhattan_mval(
    bytes: &[u8],
    label_type: SafetyLabelType,
) -> Option<sls_pb::SafetyLabel> {
    let mut reader = BinaryReader::new(bytes);
    reader.struct_begin()?;
    loop {
        let (ft, id) = reader.field_begin()??;
        if id == 4 {
            return read_safety_label_proto(&mut reader, label_type);
        }
        reader.skip_thrift(ft)?;
    }
}

fn read_safety_label_proto(
    reader: &mut BinaryReader<'_>,
    label_type: SafetyLabelType,
) -> Option<sls_pb::SafetyLabel> {
    let is_ias = label_type == SafetyLabelType::IAS_REVIEWED;
    let mut out = sls_pb::SafetyLabel::default();
    let mut worst_garm: Option<i32> = None;

    reader.read_struct(|r, id| {
        match id {
            1 => {
                let score = r.f64()?;
                if !is_ias {
                    out.score = Some(score);
                }
            }
            2 => {
                let (_, count) = r.list_begin()?;
                let mut users = Vec::with_capacity(count.min(MAX_PREALLOC));
                for _ in 0..count {
                    users.push(r.read_field(1, BinaryReader::i64)??);
                }
                out.applicable_users = users;
            }
            3 => out.holdback_experiment = Some(r.u8()? != 0),
            4 => out.source = Some(r.string()?.to_owned()),
            6 => read_safety_label_source_union(r, &mut out.safety_label_source)?,
            7 => out.created_at_msec = Some(r.i64()?),
            8 => out.expires_at_msec = Some(r.i64()?),
            9 => worst_garm = read_worst_garm(r)?,
            10 => {
                let (_, count) = r.list_begin()?;
                let mut countries = Vec::with_capacity(count.min(MAX_PREALLOC));
                for _ in 0..count {
                    countries.push(r.string()?.to_owned());
                }
                out.applicable_countries = countries;
            }
            _ => return Some(false),
        }
        Some(true)
    })?;

    if is_ias {
        out.score = worst_garm.map(f64::from);
    }
    Some(out)
}

fn read_safety_label_source_union(
    reader: &mut BinaryReader<'_>,
    dst: &mut Option<sls_pb::safety_label::SafetyLabelSource>,
) -> Option<()> {
    use sls_pb::safety_label::SafetyLabelSource as Proto;
    let mut known: Option<Option<Proto>> = None;
    let mut received = 0usize;
    let mut total = 0usize;

    reader.read_struct(|r, id| {
        total += 1;
        let arm = match id {
            1 => Some(Proto::ToolAction(read_tool_action_proto(r)?)),
            2 => Some(Proto::BotmakerAction(sls_pb::BotmakerAction {
                rule_id: r.read_field(1, BinaryReader::i64)??,
            })),
            3 | 6 => {
                r.read_field(1, BinaryReader::i32)??;
                None
            }
            4 => {
                r.read_field(1, |r| {
                    let (mut has_domain, mut has_entity) = (false, false);
                    r.read_struct(|r, aid| {
                        match aid {
                            1 => {
                                r.i64()?;
                            }
                            2 => {
                                r.i64()?;
                                has_domain = true;
                            }
                            3 => {
                                r.i64()?;
                                has_entity = true;
                            }
                            _ => return Some(false),
                        }
                        Some(true)
                    })?;
                    (has_domain && has_entity).then_some(())
                })??;
                None
            }
            5 => {
                r.read_struct(|r, fid| match fid {
                    1 => r.i32().map(|_| true),
                    2 => r.i64().map(|_| true),
                    _ => Some(false),
                })?;
                None
            }
            7 => Some(Proto::GrokAnnotationAction(sls_pb::GrokAnnotationAction {
                source: r.read_field(1, BinaryReader::i32)??,
            })),
            _ => return Some(false),
        };
        if known.is_none() {
            known = Some(arm);
        }
        received += 1;
        Some(true)
    })?;

    if total == 0 || received > 1 {
        return None;
    }
    if let Some(source) = known {
        *dst = source;
    }
    Some(())
}

fn read_tool_action_proto(reader: &mut BinaryReader<'_>) -> Option<sls_pb::ToolAction> {
    let (mut agent_tool, mut actor_ldap) = (None, None);
    reader.read_struct(|r, id| {
        match id {
            1 => agent_tool = Some(r.i32()?),
            2 => actor_ldap = Some(r.string()?.to_owned()),
            _ => return Some(false),
        }
        Some(true)
    })?;
    Some(sls_pb::ToolAction {
        agent_tool: agent_tool?,
        actor_ldap: actor_ldap?,
    })
}

fn read_worst_garm(reader: &mut BinaryReader<'_>) -> Option<Option<i32>> {
    reader
        .read_field(4, |r| {
            r.read_field(1, |r| {
                r.read_field(2, |r| {
                    let (_, count) = r.list_begin()?;
                    let mut list_worst: Option<i32> = None;
                    for _ in 0..count {
                        let cat = r.read_field(2, BinaryReader::i32)?;
                        let mapped = cat.filter(|c| (0..=3).contains(c)).unwrap_or(4);
                        list_worst = Some(list_worst.map_or(mapped, |prev| prev.max(mapped)));
                    }
                    Some(list_worst)
                })
                .map(Option::flatten)
            })
            .map(Option::flatten)
        })
        .map(Option::flatten)
}

pub(crate) fn label_to_proto(
    label: SafetyLabel,
    label_type: SafetyLabelType,
) -> sls_pb::SafetyLabel {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "SafetyLabelSource is a generated Thrift union; sls_pb::SafetyLabel carries only the BotMaker, tool and Grok annotation sources, so it omits every other source, including any the IDL adds"
    )]
    let safety_label_source = label.safety_label_source.and_then(|src| match src {
        SafetyLabelSource::BotMakerAction(a) => {
            Some(sls_pb::safety_label::SafetyLabelSource::BotmakerAction(
                sls_pb::BotmakerAction { rule_id: a.rule_id },
            ))
        }
        SafetyLabelSource::ToolAction(a) => Some(
            sls_pb::safety_label::SafetyLabelSource::ToolAction(sls_pb::ToolAction {
                agent_tool: i32::from(a.agent_tool),
                actor_ldap: a.actor_ldap,
            }),
        ),
        SafetyLabelSource::GrokAnnotationAction(a) => Some(
            sls_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                sls_pb::GrokAnnotationAction {
                    source: i32::from(a.grok_annotation_source),
                },
            ),
        ),
        _ => None,
    });

    sls_pb::SafetyLabel {
        score: if label_type == SafetyLabelType::IAS_REVIEWED {
            worst_garm_category(label.label_metadata.as_ref()).map(f64::from)
        } else {
            label.score.map(|f| f.into_inner())
        },
        applicable_users: label.applicable_users.map_or_else(Vec::new, |users| {
            users.into_iter().map(|u| u.user_id).collect()
        }),
        holdback_experiment: label.holdback_experiment,
        source: label.source,
        created_at_msec: label.created_at_msec,
        expires_at_msec: label.expires_at_msec,
        applicable_countries: label.applicable_countries.unwrap_or_default(),
        safety_label_source,
    }
}

fn worst_garm_category(metadata: Option<&SafetyLabelMetadata>) -> Option<i32> {
    metadata?
        .attributes
        .as_ref()?
        .ias_score
        .as_ref()?
        .garm_scores
        .as_ref()?
        .iter()
        .map(|score| {
            score
                .garm_category
                .filter(|c| (0..=3).contains(&c.0))
                .map_or(4, |c| c.0)
        })
        .max()
}

pub(crate) fn label_map_to_proto(labels: SafetyLabelMap) -> sls_pb::SafetyLabelMap {
    sls_pb::SafetyLabelMap {
        labels: labels
            .into_iter()
            .map(|(lt, label)| (i32::from(lt), label_to_proto(label, lt)))
            .collect(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use thrift::protocol::{TBinaryOutputProtocol, TSerializable};
    use xai_safety_label_store::types::encode_lkey;
    use xai_x_thrift::tweet_safety_label::{
        BrandSafetyAttributes, GarmCategory, GarmScore, IASPostScore, SafetyLabelType,
    };

    fn cached_value_blob(status: CachedValueStatus, inner: Option<&[u8]>) -> Vec<u8> {
        let cv = CachedValue::new(
            inner.map(|b| b.to_vec()),
            Some(status),
            None::<i64>,
            None::<i64>,
            None::<i64>,
            None::<i64>,
            None::<i16>,
        );
        let mut buf = Vec::new();
        cv.write_to_out_protocol(&mut TBinaryOutputProtocol::new(&mut buf, false))
            .unwrap();
        buf
    }

    pub(crate) fn cached_value_not_found() -> Vec<u8> {
        crate::testing::cached_value_not_found().unwrap()
    }

    pub(crate) fn cached_value_found_mval() -> Vec<u8> {
        let mval_blob: &[u8] = &[
            0x0c, 0x00, 0x03, 0x0c, 0x5f, 0xff, 0x0d, 0x69, 0x14, 0x0c, 0x0c, 0x00, 0x00, 0x00,
            0x01, 0x01, 0xe7, 0x7c, 0x00, 0x00,
        ];
        cached_value_blob(CachedValueStatus::FOUND, Some(mval_blob))
    }

    fn mval(label: &SafetyLabel) -> Vec<u8> {
        crate::testing::mval(label).unwrap()
    }

    pub(crate) fn minimal_mval() -> Vec<u8> {
        mval(&SafetyLabel::default())
    }

    pub(crate) fn mval_with_score(score: f64) -> Vec<u8> {
        mval(&SafetyLabel {
            score: Some(score.into()),
            ..Default::default()
        })
    }

    pub(crate) fn raw_label(lt: SafetyLabelType, mval: Vec<u8>) -> RawSafetyLabel {
        RawSafetyLabel {
            lkey: encode_lkey(lt),
            mval,
        }
    }

    #[test]
    fn cached_value_status_selects_cache_disposition() {
        let found = sls_pb::SafetyLabelMap {
            labels: HashMap::from([(
                i32::from(SafetyLabelType::NSFA_HIGH_PRECISION),
                sls_pb::SafetyLabel::default(),
            )]),
        };
        for (blob, expected) in [
            (cached_value_found_mval(), Some(CachedLabels::Found(found))),
            (cached_value_not_found(), Some(CachedLabels::NotFound)),
            (
                cached_value_blob(CachedValueStatus::DELETED, None),
                Some(CachedLabels::NotFound),
            ),
            (
                cached_value_blob(CachedValueStatus::DO_NOT_CACHE, None),
                Some(CachedLabels::Miss),
            ),
            (
                cached_value_blob(CachedValueStatus::FOUND, Some(&[0xff; 8])),
                None,
            ),
            (cached_value_blob(CachedValueStatus::FOUND, None), None),
        ] {
            assert_eq!(cached_value(&blob), expected);
        }
    }

    #[test]
    fn read_cached_value_matches_thrift_deserializer_across_fields_and_truncations() {
        let mut full = Vec::new();
        CachedValue::new(
            Some(vec![1, 2, 3, 4]),
            Some(CachedValueStatus::FOUND),
            Some(1_700_000_000_001),
            Some(1_700_000_000_002),
            Some(1_700_000_000_003),
            Some(1_700_000_000_004),
            Some(7),
        )
        .write_to_out_protocol(&mut TBinaryOutputProtocol::new(&mut full, false))
        .unwrap();

        let mut with_unknown = full[..full.len() - 1].to_vec();
        with_unknown.extend_from_slice(&[0x0b, 0x00, 99, 0, 0, 0, 6]);
        with_unknown.extend_from_slice(b"future");
        with_unknown.push(0x00);

        for blob in [full.as_slice(), with_unknown.as_slice()] {
            for end in 0..=blob.len() {
                let slice = &blob[..end];
                let expected = xai_x_thrift::deserialize_binary::<CachedValue>(slice).ok();
                let actual = read_cached_value(slice);
                assert_eq!(
                    actual.as_ref().map(|c| (c.value, c.status)),
                    expected.as_ref().map(|c| (c.value.as_deref(), c.status)),
                    "mismatch at prefix len {end}"
                );
            }
        }
    }

    #[test]
    fn a_manhattan_ias_reviewed_label_carries_its_worst_garm_category() {
        let ias_label = |categories: &[i32]| {
            mval(&SafetyLabel {
                label_metadata: Some(SafetyLabelMetadata {
                    attributes: Some(BrandSafetyAttributes {
                        ias_score: Some(IASPostScore {
                            garm_scores: Some(
                                categories
                                    .iter()
                                    .map(|&c| GarmScore {
                                        garm_category: Some(GarmCategory(c)),
                                    })
                                    .collect(),
                            ),
                        }),
                    }),
                }),
                ..Default::default()
            })
        };
        let score = |mval| {
            raw_labels(&[raw_label(SafetyLabelType::IAS_REVIEWED, mval)])
                .unwrap()
                .labels[&i32::from(SafetyLabelType::IAS_REVIEWED)]
                .score
        };
        assert_eq!(score(ias_label(&[0, 2, 1])), Some(2.0));
        assert_eq!(score(ias_label(&[0, 9])), Some(4.0));
    }

    #[test]
    fn an_ias_reviewed_label_without_garm_scores_has_no_score() {
        let manhattan = raw_labels(&[
            raw_label(SafetyLabelType::IAS_REVIEWED, mval_with_score(0.0)),
            raw_label(SafetyLabelType::SPAM, mval_with_score(0.0)),
        ])
        .unwrap();
        let strato = label_map_to_proto(SafetyLabelMap::from([(
            SafetyLabelType::IAS_REVIEWED,
            SafetyLabel {
                score: Some(0.0.into()),
                ..Default::default()
            },
        )]));
        for map in [&manhattan, &strato] {
            assert_eq!(
                map.labels[&i32::from(SafetyLabelType::IAS_REVIEWED)].score,
                None
            );
        }
        assert_eq!(
            manhattan.labels[&i32::from(SafetyLabelType::SPAM)].score,
            Some(0.0)
        );
    }

    #[test]
    fn raw_labels_preserves_label_type_on_corrupt_mval() {
        let items = vec![
            raw_label(SafetyLabelType::SPAM, minimal_mval()),
            raw_label(SafetyLabelType::BOUNCE, vec![0xDE, 0xAD]),
            raw_label(SafetyLabelType::NSFW_HIGH_PRECISION, mval_with_score(0.9)),
        ];
        let map = raw_labels(&items).unwrap();
        assert_eq!(map.labels.len(), 3);
        assert!(map.labels.contains_key(&i32::from(SafetyLabelType::SPAM)));
        assert!(map.labels.contains_key(&i32::from(SafetyLabelType::BOUNCE)));
        assert!(map
            .labels
            .contains_key(&i32::from(SafetyLabelType::NSFW_HIGH_PRECISION)));
        assert_eq!(
            map.labels[&i32::from(SafetyLabelType::BOUNCE)],
            sls_pb::SafetyLabel::default()
        );
    }

    #[test]
    fn min_serialized_size_and_container_limits_match_thrift_binary_protocol() {
        use std::io::Cursor;
        use thrift::protocol::{TBinaryInputProtocol, TInputProtocol, TType};
        use xai_safety_label_store::mval_safety_label_map::{min_serialized_size, MAX_SIZE};

        let proto = TBinaryInputProtocol::new(Cursor::new(&[][..]), false);
        for ttype in [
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
        ] {
            assert_eq!(
                min_serialized_size(ttype),
                proto.min_serialized_size(ttype),
                "min_serialized_size mismatch for {ttype:?}"
            );
        }

        for elem_wire in [0x0fu8, 0x0e, 0x0d] {
            for (count, expect_ok) in [
                (20_971_521i32, true),
                ((MAX_SIZE / 4) as i32, true),
                ((MAX_SIZE / 4) as i32 + 1, false),
            ] {
                let mut hdr = vec![elem_wire];
                hdr.extend_from_slice(&count.to_be_bytes());
                let mut proto = TBinaryInputProtocol::new(Cursor::new(hdr.as_slice()), false);
                let mut reader = BinaryReader::new(&hdr);
                assert_eq!(
                    proto.read_list_begin().is_ok(),
                    expect_ok,
                    "thrift list elem={elem_wire:#x} count={count}"
                );
                assert_eq!(
                    reader.list_begin().is_some(),
                    expect_ok,
                    "reader list elem={elem_wire:#x} count={count}"
                );
            }
        }

        for (count, expect_ok) in [
            (10_000_000i32, true),
            ((MAX_SIZE / 8) as i32, true),
            ((MAX_SIZE / 8) as i32 + 1, false),
        ] {
            let mut hdr = vec![0x0du8, 0x0d];
            hdr.extend_from_slice(&count.to_be_bytes());
            let mut proto = TBinaryInputProtocol::new(Cursor::new(hdr.as_slice()), false);
            let mut reader = BinaryReader::new(&hdr);
            assert_eq!(
                proto.read_map_begin().is_ok(),
                expect_ok,
                "thrift map count={count}"
            );
            assert_eq!(
                reader.map_begin().is_some(),
                expect_ok,
                "reader map count={count}"
            );
        }
    }

    #[test]
    fn non_ias_label_metadata_with_bad_field_type_matches_thrift_decoder() {
        fn old_decode(bytes: &[u8], lt: SafetyLabelType) -> sls_pb::SafetyLabel {
            let label = xai_x_thrift::deserialize_mval::<SafetyLabel>(bytes).unwrap_or_default();
            label_to_proto(label, lt)
        }

        fn new_decode(bytes: &[u8], lt: SafetyLabelType) -> sls_pb::SafetyLabel {
            decode_manhattan_mval(bytes, lt).unwrap_or_default()
        }

        let bad_attributes_type = [
            0x0c, 0x00, 0x04, 0x0c, 0x00, 0x09, 0x08, 0x00, 0x04, 0x0c, 0x00, 0x01, 0x0f, 0x00,
            0x02, 0x0c, 0, 0, 0, 1, 0x08, 0x00, 0x02, 0, 0, 0, 2, 0x00, 0x00, 0x00, 0x00, 0x0f,
            0x00, 0x0a, 0x0b, 0, 0, 0, 2, 0, 0, 0, 2, b'U', b'S', 0, 0, 0, 2, b'D', b'E', 0x00,
            0x00,
        ];

        let bad_garm_category_type = [
            0x0c, 0x00, 0x04, 0x0c, 0x00, 0x09, 0x0c, 0x00, 0x04, 0x0c, 0x00, 0x01, 0x0f, 0x00,
            0x02, 0x0c, 0, 0, 0, 1, 0x02, 0x00, 0x02, 0, 0, 0, 2, 0x00, 0x00, 0x00, 0x00, 0x0f,
            0x00, 0x0a, 0x0b, 0, 0, 0, 1, 0, 0, 0, 2, b'F', b'R', 0x00, 0x00,
        ];

        for (blob, expected_countries) in [
            (bad_attributes_type.as_slice(), vec!["US", "DE"]),
            (bad_garm_category_type.as_slice(), vec!["FR"]),
        ] {
            let expected = old_decode(blob, SafetyLabelType::SPAM);
            let actual = new_decode(blob, SafetyLabelType::SPAM);
            assert_eq!(actual, expected);
            assert_eq!(actual.applicable_countries, expected_countries);
            assert_eq!(actual.score, None);
        }
    }

    #[test]
    fn direct_manhattan_decoder_matches_thrift_decoder_on_all_fields_and_corruptions() {
        use xai_x_thrift::tweet_safety_label::{
            AgentTool, BotMakerAction, BouncerAction, GraphId, GrokAnnotationAction,
            GrokAnnotationSource, PerspectivalUser, SemanticCoreAction, StratoPredictionAction,
            StratoPredictionSource, StreamertailAction, ToolAction, TweetEntityAnnotation,
        };

        fn old_decode(bytes: &[u8], lt: SafetyLabelType) -> sls_pb::SafetyLabel {
            let label = xai_x_thrift::deserialize_mval::<SafetyLabel>(bytes).unwrap_or_default();
            label_to_proto(label, lt)
        }

        fn new_decode(bytes: &[u8], lt: SafetyLabelType) -> sls_pb::SafetyLabel {
            decode_manhattan_mval(bytes, lt).unwrap_or_default()
        }

        let sources = [
            None,
            Some(SafetyLabelSource::ToolAction(ToolAction {
                agent_tool: AgentTool::XREVIEW,
                actor_ldap: "agent_x".to_owned(),
            })),
            Some(SafetyLabelSource::BotMakerAction(BotMakerAction {
                rule_id: 987654321,
            })),
            Some(SafetyLabelSource::StreamertailAction(StreamertailAction {
                graph_id: GraphId::QUALITY_FILTER_PROD,
            })),
            Some(SafetyLabelSource::SemanticCoreAction(SemanticCoreAction {
                tweet_entity_annotation: TweetEntityAnnotation {
                    group_id: Some(12),
                    domain_id: 34,
                    entity_id: 56,
                },
            })),
            Some(SafetyLabelSource::BouncerAction(BouncerAction {
                plan_entry_id: Some(77),
                enrollment_id: Some(88),
            })),
            Some(SafetyLabelSource::StratoPredictionAction(
                StratoPredictionAction {
                    strato_prediction_source: StratoPredictionSource::STRATO_STREAMING,
                },
            )),
            Some(SafetyLabelSource::GrokAnnotationAction(
                GrokAnnotationAction {
                    grok_annotation_source: GrokAnnotationSource::GROX_PTOS,
                },
            )),
        ];

        for (i, src) in sources.into_iter().enumerate() {
            let full = SafetyLabel {
                score: Some((0.125 * i as f64).into()),
                applicable_users: Some(vec![
                    PerspectivalUser { user_id: 1001 },
                    PerspectivalUser { user_id: 2002 },
                ]),
                holdback_experiment: Some(i % 2 == 0),
                source: Some(format!("rule_{i}")),
                safety_label_source: src,
                created_at_msec: Some(1_700_000_000_000 + i as i64),
                expires_at_msec: Some(1_700_000_999_000 + i as i64),
                label_metadata: Some(SafetyLabelMetadata {
                    attributes: Some(BrandSafetyAttributes {
                        ias_score: Some(IASPostScore {
                            garm_scores: Some(vec![
                                GarmScore {
                                    garm_category: Some(GarmCategory(0)),
                                },
                                GarmScore {
                                    garm_category: Some(GarmCategory(2)),
                                },
                            ]),
                        }),
                    }),
                }),
                applicable_countries: Some(vec!["US".to_owned(), "DE".to_owned()]),
            };
            let blob = mval(&full);
            for lt in [SafetyLabelType::SPAM, SafetyLabelType::IAS_REVIEWED] {
                assert_eq!(
                    new_decode(&blob, lt),
                    old_decode(&blob, lt),
                    "case {i} {lt:?}"
                );
                for end in 0..=blob.len() {
                    assert_eq!(
                        new_decode(&blob[..end], lt),
                        old_decode(&blob[..end], lt),
                        "prefix {end} case {i} {lt:?}"
                    );
                }
            }
        }

        for garm_scores in [
            None,
            Some(vec![]),
            Some(vec![GarmScore {
                garm_category: None,
            }]),
            Some(vec![
                GarmScore {
                    garm_category: Some(GarmCategory(1)),
                },
                GarmScore {
                    garm_category: Some(GarmCategory(99)),
                },
            ]),
        ] {
            let blob = mval(&SafetyLabel {
                score: Some(0.5.into()),
                label_metadata: Some(SafetyLabelMetadata {
                    attributes: Some(BrandSafetyAttributes {
                        ias_score: Some(IASPostScore { garm_scores }),
                    }),
                }),
                ..Default::default()
            });
            assert_eq!(
                new_decode(&blob, SafetyLabelType::IAS_REVIEWED),
                old_decode(&blob, SafetyLabelType::IAS_REVIEWED)
            );
        }

        let unknown_arm_blob = [
            0x0c, 0x00, 0x04, 0x0c, 0x00, 0x06, 0x08, 0x00, 99, 0x00, 0x00, 0x00, 0x01, 0x00, 0x0a,
            0x00, 0x07, 0, 0, 0, 0, 0, 0, 0, 42, 0x00, 0x00,
        ];
        assert_eq!(
            new_decode(&unknown_arm_blob, SafetyLabelType::SPAM),
            old_decode(&unknown_arm_blob, SafetyLabelType::SPAM)
        );
        assert_eq!(
            new_decode(&unknown_arm_blob, SafetyLabelType::SPAM).created_at_msec,
            Some(42)
        );

        let empty_union_blob = [
            0x0c, 0x00, 0x04, 0x0c, 0x00, 0x06, 0x00, 0x0a, 0x00, 0x07, 0, 0, 0, 0, 0, 0, 0, 42,
            0x00, 0x00,
        ];
        assert_eq!(
            new_decode(&empty_union_blob, SafetyLabelType::SPAM),
            old_decode(&empty_union_blob, SafetyLabelType::SPAM)
        );
        assert_eq!(
            new_decode(&empty_union_blob, SafetyLabelType::SPAM),
            sls_pb::SafetyLabel::default()
        );

        let mut with_skipped = vec![
            0x0a, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 99, 0x0b, 0x00, 0x02, 0, 0, 0, 2, b'o', b'k',
            0x10, 0x00, 0x03,
        ];
        with_skipped.extend_from_slice(&[0xaa; 16]);
        with_skipped.extend_from_slice(&[
            0x0c, 0x00, 0x04, 0x0c, 0x00, 0x05, 0x0d, 0x00, 0x01, 0x0b, 0x08, 0, 0, 0, 1, 0, 0, 0,
            1, b'k', 0, 0, 0, 7, 0x0f, 0x00, 0x02, 0x06, 0, 0, 0, 2, 0, 1, 0, 2, 0x00, 0x0a, 0x00,
            0x07, 0, 0, 0, 0, 0, 0, 0, 77, 0x00, 0x00,
        ]);
        assert_eq!(
            new_decode(&with_skipped, SafetyLabelType::SPAM),
            old_decode(&with_skipped, SafetyLabelType::SPAM)
        );
        assert_eq!(
            new_decode(&with_skipped, SafetyLabelType::SPAM).created_at_msec,
            Some(77)
        );

        let malformed_cases: &[&[u8]] = &[
            &[
                0x0c, 0x00, 0x04, 0x0b, 0x00, 0x04, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00,
            ],
            &[
                0x0c, 0x00, 0x04, 0x0f, 0x00, 0x0a, 0x0b, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00,
            ],
            &[0x0c, 0x00, 0x04, 0x05, 0x00, 0x01, 0x00, 0x00],
            &[
                0x0c, 0x00, 0x04, 0x0b, 0x00, 0x04, 0, 0, 0, 2, 0xff, 0xfe, 0x00, 0x00,
            ],
            &[
                0x0c, 0x00, 0x04, 0x0f, 0x00, 0x02, 0x0c, 0, 0, 0, 1, 0x00, 0x00, 0x00,
            ],
            &[
                0x0c, 0x00, 0x04, 0x0c, 0x00, 0x06, 0x0c, 0x00, 0x01, 0x08, 0x00, 0x01, 0, 0, 0, 1,
                0x00, 0x00, 0x00, 0x00,
            ],
            &[
                0x0c, 0x00, 0x04, 0x0c, 0x00, 0x06, 0x0c, 0x00, 0x02, 0x0a, 0x00, 0x01, 0, 0, 0, 0,
                0, 0, 0, 1, 0x00, 0x0c, 0x00, 0x07, 0x08, 0x00, 0x01, 0, 0, 0, 1, 0x00, 0x00, 0x00,
                0x00,
            ],
        ];
        for (idx, bytes) in malformed_cases.iter().enumerate() {
            assert_eq!(
                new_decode(bytes, SafetyLabelType::SPAM),
                old_decode(bytes, SafetyLabelType::SPAM),
                "malformed case {idx}"
            );
            assert_eq!(
                decode_manhattan_mval(bytes, SafetyLabelType::SPAM),
                None,
                "malformed case {idx} should fail"
            );
        }

        let rich_blob = mval(&SafetyLabel {
            score: Some(0.95.into()),
            applicable_users: Some(vec![PerspectivalUser { user_id: 42 }]),
            holdback_experiment: Some(true),
            source: Some("botmaker_rule_99".to_owned()),
            safety_label_source: Some(SafetyLabelSource::ToolAction(ToolAction {
                agent_tool: AgentTool::RTP_PLUGIN,
                actor_ldap: "agent".to_owned(),
            })),
            created_at_msec: Some(1 << 40),
            expires_at_msec: Some((1 << 40) + 10_000),
            label_metadata: Some(SafetyLabelMetadata {
                attributes: Some(BrandSafetyAttributes {
                    ias_score: Some(IASPostScore {
                        garm_scores: Some(vec![GarmScore {
                            garm_category: Some(GarmCategory(2)),
                        }]),
                    }),
                }),
            }),
            applicable_countries: Some(vec!["US".to_owned(), "BR".to_owned()]),
        });
        for lt in [
            SafetyLabelType::FOSNR_VIOLENT_SPEECH,
            SafetyLabelType::IAS_REVIEWED,
        ] {
            assert_eq!(new_decode(&rich_blob, lt), old_decode(&rich_blob, lt));
            for at in 0..rich_blob.len() {
                for byte in [0u8, 1, 2, 5, 11, 12, 15, 0x7f, 0xff] {
                    let mut corrupt = rich_blob.clone();
                    corrupt[at] = byte;
                    let got = new_decode(&corrupt, lt);
                    let exp = old_decode(&corrupt, lt);
                    assert_eq!(
                        got.score.map(f64::to_bits),
                        exp.score.map(f64::to_bits),
                        "score mismatch for {lt:?} at byte {at}={byte:#x}"
                    );
                    assert_eq!(
                        sls_pb::SafetyLabel { score: None, ..got },
                        sls_pb::SafetyLabel { score: None, ..exp },
                        "fields mismatch for {lt:?} at byte {at}={byte:#x}"
                    );
                }
            }
        }
    }
}
