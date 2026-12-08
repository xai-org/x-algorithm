use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

use tracing::debug;
use xai_safety_label_store::mval_safety_label_map::decode_mval;
use xai_safety_label_store::types::{decode_lkey_bytes, SafetyLabelMap};
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::servo_repo::{CachedValue, CachedValueStatus};
use xai_x_thrift::tweet_safety_label::{
    SafetyLabel, SafetyLabelMetadata, SafetyLabelSource, SafetyLabelType,
};

#[derive(Debug, PartialEq)]
pub(crate) enum CachedLabels {
    Found(vf_pb::SafetyLabelMap),
    NotFound,
    Miss,
}

#[derive(Debug, Clone)]
pub(crate) struct RawSafetyLabel {
    pub(crate) lkey: [u8; 4],
    pub(crate) mval: Vec<u8>,
}

pub(crate) fn cached_value(bytes: &[u8]) -> Option<CachedLabels> {
    contain_decode_panic(|| cached_value_inner(bytes)).flatten()
}

fn cached_value_inner(bytes: &[u8]) -> Option<CachedLabels> {
    let cv: CachedValue = xai_x_thrift::deserialize_binary(bytes).ok()?;
    match cv.status {
        Some(s) if s == CachedValueStatus::NOT_FOUND || s == CachedValueStatus::DELETED => {
            Some(CachedLabels::NotFound)
        }
        Some(s) if s == CachedValueStatus::FOUND => cv
            .value
            .as_deref()
            .and_then(decode_mval)
            .map(|labels| CachedLabels::Found(label_map_to_proto(labels))),
        _ => Some(CachedLabels::Miss),
    }
}

pub(crate) fn raw_labels(items: &[RawSafetyLabel]) -> Option<vf_pb::SafetyLabelMap> {
    contain_decode_panic(|| raw_labels_inner(items))
}

pub(crate) fn raw_label_pairs<'a>(
    items: impl ExactSizeIterator<Item = ([u8; 4], &'a [u8])>,
) -> Option<vf_pb::SafetyLabelMap> {
    contain_decode_panic(|| raw_label_pairs_inner(items))
}

fn contain_decode_panic<T>(decode: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(decode)).ok()
}

fn raw_labels_inner(items: &[RawSafetyLabel]) -> vf_pb::SafetyLabelMap {
    raw_label_pairs_inner(items.iter().map(|item| (item.lkey, item.mval.as_slice())))
}

fn raw_label_pairs_inner<'a>(
    items: impl ExactSizeIterator<Item = ([u8; 4], &'a [u8])>,
) -> vf_pb::SafetyLabelMap {
    let mut labels = HashMap::with_capacity(items.len());
    for (lkey, mval) in items {
        let label_type = decode_lkey_bytes(lkey);
        let label = match decode_manhattan_mval(mval, label_type) {
            Some(label) => label,
            None => {
                debug!(
                    label_type = ?label_type,
                    "skipping label value with corrupt mval from manhattan"
                );
                vf_pb::SafetyLabel::default()
            }
        };
        labels.insert(i32::from(label_type), label);
    }
    vf_pb::SafetyLabelMap { labels }
}

const MAX_STRUCT_DEPTH: usize = 64;
const MAX_SKIP_DEPTH: i8 = 64;
const MAX_SIZE: usize = 100 * 1024 * 1024;
const MAX_PREALLOC: usize = 1024;

mod wire_type {
    pub const STOP: u8 = 0x00;
    pub const VOID: u8 = 0x01;
    pub const BOOL: u8 = 0x02;
    pub const I08: u8 = 0x03;
    pub const DOUBLE: u8 = 0x04;
    pub const I16: u8 = 0x06;
    pub const I32: u8 = 0x08;
    pub const I64: u8 = 0x0a;
    pub const STRING: u8 = 0x0b;
    pub const STRUCT: u8 = 0x0c;
    pub const MAP: u8 = 0x0d;
    pub const SET: u8 = 0x0e;
    pub const LIST: u8 = 0x0f;
    pub const UUID: u8 = 0x10;
}

fn is_valid_wire_type(byte: u8) -> bool {
    matches!(
        byte,
        wire_type::STOP
            | wire_type::VOID
            | wire_type::BOOL
            | wire_type::I08
            | wire_type::DOUBLE
            | wire_type::I16
            | wire_type::I32
            | wire_type::I64
            | wire_type::STRING
            | wire_type::STRUCT
            | wire_type::MAP
            | wire_type::SET
            | wire_type::LIST
            | wire_type::UUID
    )
}

fn min_serialized_size(ttype: u8) -> usize {
    match ttype {
        wire_type::DOUBLE | wire_type::I64 => 8,
        wire_type::I16 => 2,
        wire_type::I32 | wire_type::STRING | wire_type::MAP | wire_type::SET | wire_type::LIST => 4,
        wire_type::UUID => 16,
        _ => 1,
    }
}

struct BinaryReader<'a> {
    rest: &'a [u8],
    depth: usize,
}

impl<'a> BinaryReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            rest: bytes,
            depth: 0,
        }
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let Some((taken, rest)) = self.rest.split_at_checked(len) else {
            self.rest = &[];
            return None;
        };
        self.rest = rest;
        Some(taken)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u8(&mut self) -> Option<u8> {
        self.array().map(u8::from_be_bytes)
    }

    fn i16(&mut self) -> Option<i16> {
        self.array().map(i16::from_be_bytes)
    }

    fn i32(&mut self) -> Option<i32> {
        self.array().map(i32::from_be_bytes)
    }

    fn i64(&mut self) -> Option<i64> {
        self.array().map(i64::from_be_bytes)
    }

    fn f64(&mut self) -> Option<f64> {
        self.array().map(f64::from_be_bytes)
    }

    fn struct_begin(&mut self) -> Option<()> {
        if self.depth >= MAX_STRUCT_DEPTH {
            return None;
        }
        self.depth += 1;
        Some(())
    }

    fn struct_end(&mut self) {
        self.depth -= 1;
    }

    fn field_begin(&mut self) -> Option<Option<(u8, i16)>> {
        let field_type = self.u8()?;
        if !is_valid_wire_type(field_type) {
            return None;
        }
        if field_type == wire_type::STOP {
            return Some(None);
        }
        Some(Some((field_type, self.i16()?)))
    }

    fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.i32()?).ok()?;
        if len > MAX_SIZE {
            return None;
        }
        self.take(len)
    }

    fn string(&mut self) -> Option<&'a str> {
        str::from_utf8(self.bytes()?).ok()
    }

    fn container_size(&mut self, min_elem: usize) -> Option<usize> {
        let count = usize::try_from(self.i32()?).ok()?;
        count
            .checked_mul(min_elem)
            .is_some_and(|total| total <= MAX_SIZE)
            .then_some(count)
    }

    fn list_begin(&mut self) -> Option<(u8, usize)> {
        let elem_type = self.u8()?;
        if !is_valid_wire_type(elem_type) {
            return None;
        }
        let count = self.container_size(min_serialized_size(elem_type))?;
        Some((elem_type, count))
    }

    fn map_begin(&mut self) -> Option<(u8, u8, usize)> {
        let key_type = self.u8()?;
        let val_type = self.u8()?;
        if !is_valid_wire_type(key_type) || !is_valid_wire_type(val_type) {
            return None;
        }
        let min_entry = min_serialized_size(key_type) + min_serialized_size(val_type);
        let count = self.container_size(min_entry)?;
        Some((key_type, val_type, count))
    }

    fn skip(&mut self, field_type: u8, depth: i8) -> Option<()> {
        if depth <= 0 {
            return None;
        }
        match field_type {
            wire_type::BOOL | wire_type::I08 => {
                self.take(1)?;
            }
            wire_type::I16 => {
                self.take(2)?;
            }
            wire_type::I32 => {
                self.take(4)?;
            }
            wire_type::I64 | wire_type::DOUBLE => {
                self.take(8)?;
            }
            wire_type::STRING => {
                self.bytes()?;
            }
            wire_type::UUID => {
                self.take(16)?;
            }
            wire_type::STRUCT => {
                self.struct_begin()?;
                while let Some((ft, _)) = self.field_begin()? {
                    self.skip(ft, depth - 1)?;
                }
                self.struct_end();
            }
            wire_type::MAP => {
                let (kt, vt, count) = self.map_begin()?;
                for _ in 0..count {
                    self.skip(kt, depth - 1)?;
                    self.skip(vt, depth - 1)?;
                }
            }
            wire_type::SET | wire_type::LIST => {
                let (et, count) = self.list_begin()?;
                for _ in 0..count {
                    self.skip(et, depth - 1)?;
                }
            }
            _ => return None,
        }
        Some(())
    }
}

pub(crate) fn decode_manhattan_mval(
    bytes: &[u8],
    label_type: SafetyLabelType,
) -> Option<vf_pb::SafetyLabel> {
    let mut reader = BinaryReader::new(bytes);
    reader.struct_begin()?;
    loop {
        let Some((ft, id)) = reader.field_begin()? else {
            return None;
        };
        if id == 4 {
            break;
        }
        reader.skip(ft, MAX_SKIP_DEPTH)?;
    }
    read_safety_label_proto(&mut reader, label_type)
}

fn read_safety_label_proto(
    reader: &mut BinaryReader<'_>,
    label_type: SafetyLabelType,
) -> Option<vf_pb::SafetyLabel> {
    let is_ias = label_type == SafetyLabelType::IAS_REVIEWED;
    let mut out = vf_pb::SafetyLabel::default();
    let mut worst_garm: Option<i32> = None;

    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        match id {
            1 => {
                let score = reader.f64()?;
                if !is_ias {
                    out.score = Some(score);
                }
            }
            2 => {
                let (_, count) = reader.list_begin()?;
                let mut users = Vec::with_capacity(count.min(MAX_PREALLOC));
                for _ in 0..count {
                    users.push(read_perspectival_user_id(reader)?);
                }
                out.applicable_users = users;
            }
            3 => {
                out.holdback_experiment = Some(reader.u8()? != 0);
            }
            4 => {
                out.source = Some(reader.string()?.to_owned());
            }
            6 => {
                if let UnionRead::Known(source) = read_safety_label_source_union(reader)? {
                    out.safety_label_source = source;
                }
            }
            7 => {
                out.created_at_msec = Some(reader.i64()?);
            }
            8 => {
                out.expires_at_msec = Some(reader.i64()?);
            }
            9 => {
                worst_garm = read_worst_garm_from_metadata(reader)?;
            }
            10 => {
                let (_, count) = reader.list_begin()?;
                let mut countries = Vec::with_capacity(count.min(MAX_PREALLOC));
                for _ in 0..count {
                    countries.push(reader.string()?.to_owned());
                }
                out.applicable_countries = countries;
            }
            _ => {
                reader.skip(ft, MAX_SKIP_DEPTH)?;
            }
        }
    }
    reader.struct_end();

    if is_ias {
        out.score = worst_garm.map(f64::from);
    }
    Some(out)
}

fn read_perspectival_user_id(reader: &mut BinaryReader<'_>) -> Option<i64> {
    let mut user_id = None;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        if id == 1 {
            user_id = Some(reader.i64()?);
        } else {
            reader.skip(ft, MAX_SKIP_DEPTH)?;
        }
    }
    reader.struct_end();
    user_id
}

enum UnionRead {
    Known(Option<vf_pb::safety_label::SafetyLabelSource>),
    UnknownVariant,
}

fn read_safety_label_source_union(reader: &mut BinaryReader<'_>) -> Option<UnionRead> {
    let mut known: Option<Option<vf_pb::safety_label::SafetyLabelSource>> = None;
    let mut received_field_count = 0usize;
    let mut total_field_count = 0usize;

    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        match id {
            1 => {
                let action = read_tool_action_proto(reader)?;
                if known.is_none() {
                    known = Some(Some(vf_pb::safety_label::SafetyLabelSource::ToolAction(
                        action,
                    )));
                }
                received_field_count += 1;
            }
            2 => {
                let rule_id = read_required_i64_struct(reader, 1)?;
                if known.is_none() {
                    known = Some(Some(
                        vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                            vf_pb::BotmakerAction { rule_id },
                        ),
                    ));
                }
                received_field_count += 1;
            }
            3 | 6 => {
                read_required_i32_struct(reader, 1)?;
                if known.is_none() {
                    known = Some(None);
                }
                received_field_count += 1;
            }
            4 => {
                validate_semantic_core_action(reader)?;
                if known.is_none() {
                    known = Some(None);
                }
                received_field_count += 1;
            }
            5 => {
                validate_bouncer_action(reader)?;
                if known.is_none() {
                    known = Some(None);
                }
                received_field_count += 1;
            }
            7 => {
                let source = read_required_i32_struct(reader, 1)?;
                if known.is_none() {
                    known = Some(Some(
                        vf_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                            vf_pb::GrokAnnotationAction { source },
                        ),
                    ));
                }
                received_field_count += 1;
            }
            _ => {
                reader.skip(ft, MAX_SKIP_DEPTH)?;
            }
        }
        total_field_count += 1;
    }
    reader.struct_end();

    if total_field_count == 0 || received_field_count > 1 {
        return None;
    }
    if received_field_count == 0 {
        return Some(UnionRead::UnknownVariant);
    }
    Some(UnionRead::Known(known?))
}

fn read_tool_action_proto(reader: &mut BinaryReader<'_>) -> Option<vf_pb::ToolAction> {
    let mut agent_tool = None;
    let mut actor_ldap = None;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        match id {
            1 => agent_tool = Some(reader.i32()?),
            2 => actor_ldap = Some(reader.string()?.to_owned()),
            _ => reader.skip(ft, MAX_SKIP_DEPTH)?,
        }
    }
    reader.struct_end();
    Some(vf_pb::ToolAction {
        agent_tool: agent_tool?,
        actor_ldap: actor_ldap?,
    })
}

fn read_required_i32_struct(reader: &mut BinaryReader<'_>, target: i16) -> Option<i32> {
    let mut value = None;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        if id == target {
            value = Some(reader.i32()?);
        } else {
            reader.skip(ft, MAX_SKIP_DEPTH)?;
        }
    }
    reader.struct_end();
    value
}

fn read_required_i64_struct(reader: &mut BinaryReader<'_>, target: i16) -> Option<i64> {
    let mut value = None;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        if id == target {
            value = Some(reader.i64()?);
        } else {
            reader.skip(ft, MAX_SKIP_DEPTH)?;
        }
    }
    reader.struct_end();
    value
}

fn validate_semantic_core_action(reader: &mut BinaryReader<'_>) -> Option<()> {
    let mut has_annotation = false;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        if id == 1 {
            let (mut has_domain, mut has_entity) = (false, false);
            reader.struct_begin()?;
            while let Some((aft, aid)) = reader.field_begin()? {
                match aid {
                    1 => {
                        reader.i64()?;
                    }
                    2 => {
                        reader.i64()?;
                        has_domain = true;
                    }
                    3 => {
                        reader.i64()?;
                        has_entity = true;
                    }
                    _ => reader.skip(aft, MAX_SKIP_DEPTH)?,
                }
            }
            reader.struct_end();
            if !has_domain || !has_entity {
                return None;
            }
            has_annotation = true;
        } else {
            reader.skip(ft, MAX_SKIP_DEPTH)?;
        }
    }
    reader.struct_end();
    has_annotation.then_some(())
}

fn validate_bouncer_action(reader: &mut BinaryReader<'_>) -> Option<()> {
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        match id {
            1 => {
                reader.i32()?;
            }
            2 => {
                reader.i64()?;
            }
            _ => reader.skip(ft, MAX_SKIP_DEPTH)?,
        }
    }
    reader.struct_end();
    Some(())
}

fn read_worst_garm_from_metadata(reader: &mut BinaryReader<'_>) -> Option<Option<i32>> {
    let mut worst = None;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        if id == 4 {
            worst = read_worst_garm_from_attributes(reader)?;
        } else {
            reader.skip(ft, MAX_SKIP_DEPTH)?;
        }
    }
    reader.struct_end();
    Some(worst)
}

fn read_worst_garm_from_attributes(reader: &mut BinaryReader<'_>) -> Option<Option<i32>> {
    let mut worst = None;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        if id == 1 {
            worst = read_worst_garm_from_ias_score(reader)?;
        } else {
            reader.skip(ft, MAX_SKIP_DEPTH)?;
        }
    }
    reader.struct_end();
    Some(worst)
}

fn read_worst_garm_from_ias_score(reader: &mut BinaryReader<'_>) -> Option<Option<i32>> {
    let mut worst = None;
    reader.struct_begin()?;
    while let Some((ft, id)) = reader.field_begin()? {
        if id == 2 {
            let (_, count) = reader.list_begin()?;
            let mut list_worst: Option<i32> = None;
            for _ in 0..count {
                let mut cat: Option<i32> = None;
                reader.struct_begin()?;
                while let Some((gft, gid)) = reader.field_begin()? {
                    if gid == 2 {
                        cat = Some(reader.i32()?);
                    } else {
                        reader.skip(gft, MAX_SKIP_DEPTH)?;
                    }
                }
                reader.struct_end();
                let mapped = cat.filter(|c| (0..=3).contains(c)).unwrap_or(4);
                list_worst = Some(list_worst.map_or(mapped, |prev| prev.max(mapped)));
            }
            worst = list_worst;
        } else {
            reader.skip(ft, MAX_SKIP_DEPTH)?;
        }
    }
    reader.struct_end();
    Some(worst)
}

pub(crate) fn label_to_proto(
    label: SafetyLabel,
    label_type: SafetyLabelType,
) -> vf_pb::SafetyLabel {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "SafetyLabelSource is a generated Thrift union; vf_pb::SafetyLabel carries only the BotMaker, tool and Grok annotation sources, so it omits every other source, including any the IDL adds"
    )]
    let safety_label_source = label.safety_label_source.and_then(|src| match src {
        SafetyLabelSource::BotMakerAction(a) => {
            Some(vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                vf_pb::BotmakerAction { rule_id: a.rule_id },
            ))
        }
        SafetyLabelSource::ToolAction(a) => Some(
            vf_pb::safety_label::SafetyLabelSource::ToolAction(vf_pb::ToolAction {
                agent_tool: i32::from(a.agent_tool),
                actor_ldap: a.actor_ldap,
            }),
        ),
        SafetyLabelSource::GrokAnnotationAction(a) => Some(
            vf_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                vf_pb::GrokAnnotationAction {
                    source: i32::from(a.grok_annotation_source),
                },
            ),
        ),
        _ => None,
    });

    vf_pb::SafetyLabel {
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

fn label_map_to_proto(labels: SafetyLabelMap) -> vf_pb::SafetyLabelMap {
    vf_pb::SafetyLabelMap {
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
        let found = vf_pb::SafetyLabelMap {
            labels: HashMap::from([(
                i32::from(SafetyLabelType::NSFA_HIGH_PRECISION),
                vf_pb::SafetyLabel::default(),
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
            vf_pb::SafetyLabel::default()
        );
    }

    #[test]
    fn min_serialized_size_and_container_limits_match_thrift_binary_protocol() {
        use std::io::Cursor;
        use thrift::protocol::{TBinaryInputProtocol, TInputProtocol, TType};

        let proto = TBinaryInputProtocol::new(Cursor::new(&[][..]), false);
        for (wire, ttype) in [
            (wire_type::STOP, TType::Stop),
            (wire_type::VOID, TType::Void),
            (wire_type::BOOL, TType::Bool),
            (wire_type::I08, TType::I08),
            (wire_type::DOUBLE, TType::Double),
            (wire_type::I16, TType::I16),
            (wire_type::I32, TType::I32),
            (wire_type::I64, TType::I64),
            (wire_type::STRING, TType::String),
            (wire_type::STRUCT, TType::Struct),
            (wire_type::MAP, TType::Map),
            (wire_type::SET, TType::Set),
            (wire_type::LIST, TType::List),
            (wire_type::UUID, TType::Uuid),
        ] {
            assert_eq!(
                min_serialized_size(wire),
                proto.min_serialized_size(ttype),
                "min_serialized_size mismatch for {ttype:?}"
            );
        }

        for elem_wire in [wire_type::LIST, wire_type::SET, wire_type::MAP] {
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
            let mut hdr = vec![wire_type::MAP, wire_type::MAP];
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
        fn old_decode(bytes: &[u8], lt: SafetyLabelType) -> vf_pb::SafetyLabel {
            let label = xai_x_thrift::deserialize_mval::<SafetyLabel>(bytes).unwrap_or_default();
            label_to_proto(label, lt)
        }

        fn new_decode(bytes: &[u8], lt: SafetyLabelType) -> vf_pb::SafetyLabel {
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

        fn old_decode(bytes: &[u8], lt: SafetyLabelType) -> vf_pb::SafetyLabel {
            let label = xai_x_thrift::deserialize_mval::<SafetyLabel>(bytes).unwrap_or_default();
            label_to_proto(label, lt)
        }

        fn new_decode(bytes: &[u8], lt: SafetyLabelType) -> vf_pb::SafetyLabel {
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
            vf_pb::SafetyLabel::default()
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
                        vf_pb::SafetyLabel { score: None, ..got },
                        vf_pb::SafetyLabel { score: None, ..exp },
                        "fields mismatch for {lt:?} at byte {at}={byte:#x}"
                    );
                }
            }
        }
    }
}
