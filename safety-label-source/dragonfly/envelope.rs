use std::collections::HashMap;
use std::sync::LazyLock;
use std::time::Duration;

use prost::encoding::{
    check_wire_type, decode_key, decode_varint, encode_key, encode_varint, encoded_len_varint,
    key_len, skip_field, uint32, uint64, DecodeContext, WireType,
};
use rustc_hash::FxHashSet;
use xai_cache::Key;
use xai_feature_switches::FeatureSwitches;
use xai_safety_label_store::types::{decode_lkey_bytes, safety_label_metas};
use xai_visibility_filtering_proto as vf_pb;

use crate::decode::{self, RawSafetyLabel};
use crate::metrics::RefreshResult;
use crate::remote::prefixed_key;
use crate::source::label_is_live;

const KEY_PREFIX: &str = "sls:";
const VALUE_VERSION: u8 = 2;
const REFRESH_AFTER: Duration = Duration::from_secs(60);
const MIN_TTL: Duration = Duration::from_secs(60);
const DEFAULT_FOUND_TTL: Duration = Duration::from_secs(24 * 60 * 60);
const DEFAULT_NOT_FOUND_TTL: Duration = Duration::from_secs(60 * 60);

const _: () = {
    assert!(MIN_TTL.as_nanos() >= REFRESH_AFTER.as_nanos());
    assert!(DEFAULT_NOT_FOUND_TTL.as_secs() <= DEFAULT_FOUND_TTL.as_secs());
    assert!(DEFAULT_FOUND_TTL.as_secs() <= super::cache::WRITE_TTL_SECS as u64);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelCachePolicy {
    pub found_ttl: Duration,
    pub not_found_ttl: Duration,
    pub refresh_cutoff_ms: u64,
}

impl Default for LabelCachePolicy {
    fn default() -> Self {
        Self {
            found_ttl: DEFAULT_FOUND_TTL,
            not_found_ttl: DEFAULT_NOT_FOUND_TTL,
            refresh_cutoff_ms: 0,
        }
    }
}

impl LabelCachePolicy {
    pub fn from_feature_switches(feature_switches: &FeatureSwitches) -> Self {
        let value = super::read_u64_switches(feature_switches);
        let default = Self::default();
        Self {
            found_ttl: value("rust_vf_safety_label_cache_found_ttl_secs")
                .map_or(default.found_ttl, Duration::from_secs),
            not_found_ttl: value("rust_vf_safety_label_cache_not_found_ttl_secs")
                .map_or(default.not_found_ttl, Duration::from_secs),
            refresh_cutoff_ms: value("rust_vf_safety_label_cache_refresh_cutoff_ms")
                .unwrap_or(default.refresh_cutoff_ms),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ReadContext {
    pub(crate) now_ms: u64,
    pub(crate) policy: LabelCachePolicy,
}

#[derive(Debug, Clone, PartialEq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum Status {
    Found(vf_pb::SafetyLabelMap),
    NotFound,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fill {
    pub(crate) filled_at_ms: u64,
    pub(crate) step: u8,
}

impl Fill {
    pub(crate) fn new(filled_at_ms: u64) -> Self {
        Self {
            filled_at_ms,
            step: 0,
        }
    }

    pub(super) fn due_refresh(self, context: &ReadContext) -> Option<Self> {
        let cutoff_ms = context.policy.refresh_cutoff_ms;
        if self.filled_at_ms < cutoff_ms && cutoff_ms <= context.now_ms {
            return Some(Self::new(context.now_ms));
        }
        let age_ms = context.now_ms.saturating_sub(self.filled_at_ms);
        (self.step == 0 && age_ms >= millis(REFRESH_AFTER)).then_some(Self {
            filled_at_ms: self.filled_at_ms,
            step: 1,
        })
    }
}

#[cfg(test)]
#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct StoredEntry {
    #[prost(uint64, tag = "1")]
    pub(crate) filled_at_ms: u64,
    #[prost(uint32, tag = "2")]
    pub(crate) step: u32,
    #[prost(message, repeated, tag = "3")]
    pub(crate) items: Vec<StoredItem>,
}

#[cfg(test)]
#[derive(Clone, PartialEq, prost::Message)]
pub(crate) struct StoredItem {
    #[prost(bytes = "vec", tag = "1")]
    pub(crate) lkey: Vec<u8>,
    #[prost(bytes = "vec", tag = "2")]
    pub(crate) mval: Vec<u8>,
}

pub(crate) fn encode_entry(fill: Fill, items: &[RawSafetyLabel]) -> Vec<u8> {
    const LKEY_FIELD_HEADER: [u8; 2] = [0x0A, 0x04];
    let step = u32::from(fill.step);
    let item_len = |item: &RawSafetyLabel| {
        LKEY_FIELD_HEADER.len()
            + item.lkey.len()
            + if item.mval.is_empty() {
                0
            } else {
                key_len(2) + encoded_len_varint(item.mval.len() as u64) + item.mval.len()
            }
    };
    let total = 1
        + usize::from(fill.filled_at_ms != 0) * uint64::encoded_len(1, &fill.filled_at_ms)
        + usize::from(step != 0) * uint32::encoded_len(2, &step)
        + items
            .iter()
            .map(|item| {
                let len = item_len(item);
                key_len(3) + encoded_len_varint(len as u64) + len
            })
            .sum::<usize>();

    let mut buf = Vec::with_capacity(total);
    buf.push(VALUE_VERSION);
    if fill.filled_at_ms != 0 {
        uint64::encode(1, &fill.filled_at_ms, &mut buf);
    }
    if step != 0 {
        uint32::encode(2, &step, &mut buf);
    }
    for item in items {
        encode_key(3, WireType::LengthDelimited, &mut buf);
        encode_varint(item_len(item) as u64, &mut buf);
        buf.extend_from_slice(&LKEY_FIELD_HEADER);
        buf.extend_from_slice(&item.lkey);
        if !item.mval.is_empty() {
            encode_key(2, WireType::LengthDelimited, &mut buf);
            encode_varint(item.mval.len() as u64, &mut buf);
            buf.extend_from_slice(&item.mval);
        }
    }
    buf
}

fn item_decode_context() -> DecodeContext {
    static CTX: LazyLock<DecodeContext> = LazyLock::new(|| {
        use prost::bytes::Buf as _;
        struct Capture(Option<DecodeContext>);
        impl prost::Message for Capture {
            fn encode_raw(&self, _: &mut impl prost::bytes::BufMut) {}
            fn merge_field(
                &mut self,
                _: u32,
                _: WireType,
                buf: &mut impl prost::bytes::Buf,
                ctx: DecodeContext,
            ) -> Result<(), prost::DecodeError> {
                self.0 = Some(ctx);
                buf.advance(buf.remaining());
                Ok(())
            }
            fn encoded_len(&self) -> usize {
                0
            }
            fn clear(&mut self) {}
        }
        let mut capture = Capture(None);
        match prost::Message::merge_length_delimited(&mut capture, &[0x02u8, 0x08, 0x00][..]) {
            Ok(()) => capture.0.unwrap_or_default(),
            Err(_) => DecodeContext::default(),
        }
    });
    CTX.clone()
}

fn read_length_delimited<'a>(buf: &mut &'a [u8], wire_type: WireType) -> Option<&'a [u8]> {
    check_wire_type(WireType::LengthDelimited, wire_type).ok()?;
    let len = usize::try_from(decode_varint(buf).ok()?).ok()?;
    let (slice, rest) = buf.split_at_checked(len)?;
    *buf = rest;
    Some(slice)
}

fn decode_stored_item<'a>(mut buf: &'a [u8], ctx: &DecodeContext) -> Option<([u8; 4], &'a [u8])> {
    let mut lkey: &[u8] = &[];
    let mut mval: &[u8] = &[];
    while !buf.is_empty() {
        let (tag, wire_type) = decode_key(&mut buf).ok()?;
        match tag {
            1 => lkey = read_length_delimited(&mut buf, wire_type)?,
            2 => mval = read_length_delimited(&mut buf, wire_type)?,
            _ => skip_field(wire_type, tag, &mut buf, ctx.clone()).ok()?,
        }
    }
    let lkey: [u8; 4] = lkey.try_into().ok()?;
    Some((lkey, mval))
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Envelope {
    pub(crate) fill: Fill,
    pub(crate) status: Status,
}

impl Envelope {
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        decode::contain_decode_panic(|| Self::decode_inner(bytes)).flatten()
    }

    fn decode_inner(bytes: &[u8]) -> Option<Self> {
        let (&version, mut body) = bytes.split_first()?;
        if version != VALUE_VERSION {
            return None;
        }
        let mut filled_at_ms = 0u64;
        let mut step = 0u32;
        let mut has_items = false;
        let mut labels = HashMap::new();
        let ctx = DecodeContext::default();
        let item_ctx = item_decode_context();
        while !body.is_empty() {
            let (tag, wire_type) = decode_key(&mut body).ok()?;
            match tag {
                1 => uint64::merge(wire_type, &mut filled_at_ms, &mut body, ctx.clone()).ok()?,
                2 => uint32::merge(wire_type, &mut step, &mut body, ctx.clone()).ok()?,
                3 => {
                    let item_buf = read_length_delimited(&mut body, wire_type)?;
                    let (lkey, mval) = decode_stored_item(item_buf, &item_ctx)?;
                    has_items = true;
                    let label_type = decode_lkey_bytes(lkey);
                    let id = i32::from(label_type);
                    if is_twemcache_type(id) {
                        labels.insert(
                            id,
                            decode::decode_manhattan_label_or_default(mval, label_type),
                        );
                    }
                }
                _ => skip_field(wire_type, tag, &mut body, ctx.clone()).ok()?,
            }
        }
        let fill = Fill {
            filled_at_ms,
            step: u8::try_from(step).ok()?,
        };
        let status = if has_items {
            Status::Found(vf_pb::SafetyLabelMap { labels })
        } else {
            Status::NotFound
        };
        Some(Self { fill, status })
    }

    pub(super) fn is_live(&self, context: &ReadContext) -> bool {
        let ttl = match self.status {
            Status::Found(_) => context.policy.found_ttl,
            Status::NotFound => context.policy.not_found_ttl,
        };
        context.now_ms.saturating_sub(self.fill.filled_at_ms) < millis(ttl.max(MIN_TTL))
    }

    pub(super) fn labels(&self) -> &HashMap<i32, vf_pb::SafetyLabel> {
        static EMPTY: LazyLock<HashMap<i32, vf_pb::SafetyLabel>> = LazyLock::new(HashMap::new);
        match &self.status {
            Status::Found(labels) => &labels.labels,
            Status::NotFound => &EMPTY,
        }
    }

    pub(super) fn answers_at(
        &self,
        labels: &vf_pb::SafetyLabelMap,
        live_at_ms: Option<u64>,
    ) -> bool {
        labels_equal(self.labels(), &labels.labels, live_at_ms)
    }

    pub(super) fn refresh_result_at(
        &self,
        reread: &vf_pb::SafetyLabelMap,
        live_at_ms: Option<u64>,
    ) -> RefreshResult {
        let now_ms = live_at_ms.map(as_i64_ms);
        let keep = |k: i32, v: &vf_pb::SafetyLabel| {
            now_ms.is_none_or(|now_ms| is_served_label(k, v, now_ms))
        };
        let entry_labels = self.labels();
        if reread
            .labels
            .iter()
            .any(|(&k, rv)| keep(k, rv) && !entry_labels.get(&k).is_some_and(|ev| keep(k, ev)))
        {
            return RefreshResult::Added;
        }
        let mut changed = false;
        let mut rewritten = false;
        for (&label_type, cached) in entry_labels {
            if !keep(label_type, cached) {
                continue;
            }
            let Some(served) = reread
                .labels
                .get(&label_type)
                .filter(|rv| keep(label_type, rv))
            else {
                return RefreshResult::Removed;
            };
            if cached == served {
                continue;
            }
            if differs_only_in_created_at(cached, served) {
                rewritten = true;
            } else {
                changed = true;
            }
        }
        if changed {
            RefreshResult::Changed
        } else if rewritten {
            RefreshResult::Rewritten
        } else {
            RefreshResult::Unchanged
        }
    }

    #[cfg(test)]
    pub(crate) fn refresh_result(&self, reread: &vf_pb::SafetyLabelMap) -> RefreshResult {
        self.refresh_result_at(reread, None)
    }

    pub(crate) fn into_labels(self) -> vf_pb::SafetyLabelMap {
        match self.status {
            Status::Found(labels) => labels,
            Status::NotFound => vf_pb::SafetyLabelMap {
                labels: HashMap::new(),
            },
        }
    }
}

fn as_i64_ms(now_ms: u64) -> i64 {
    i64::try_from(now_ms).unwrap_or(i64::MAX)
}

pub(crate) fn is_served_label(label_type: i32, label: &vf_pb::SafetyLabel, now_ms: i64) -> bool {
    is_twemcache_type(label_type) && label_is_live(label.expires_at_msec, now_ms)
}

fn labels_match_by(
    a: &HashMap<i32, vf_pb::SafetyLabel>,
    b: &HashMap<i32, vf_pb::SafetyLabel>,
    now_ms: i64,
    eq: impl Fn(&vf_pb::SafetyLabel, &vf_pb::SafetyLabel) -> bool,
) -> bool {
    let mut count_a = 0usize;
    for (&k, v) in a {
        if is_served_label(k, v, now_ms) {
            if !b
                .get(&k)
                .is_some_and(|bv| label_is_live(bv.expires_at_msec, now_ms) && eq(v, bv))
            {
                return false;
            }
            count_a += 1;
        }
    }
    let count_b = b
        .iter()
        .filter(|&(&k, v)| is_served_label(k, v, now_ms))
        .count();
    count_a == count_b
}

pub(crate) fn labels_equal(
    a: &HashMap<i32, vf_pb::SafetyLabel>,
    b: &HashMap<i32, vf_pb::SafetyLabel>,
    live_at_ms: Option<u64>,
) -> bool {
    let Some(now_ms) = live_at_ms.map(as_i64_ms) else {
        return a == b;
    };
    labels_match_by(a, b, now_ms, PartialEq::eq)
}

fn label_serving_equal(a: &vf_pb::SafetyLabel, b: &vf_pb::SafetyLabel) -> bool {
    let vf_pb::SafetyLabel {
        score,
        applicable_users,
        holdback_experiment,
        source,
        created_at_msec: _,
        expires_at_msec,
        applicable_countries,
        safety_label_source,
    } = a;
    score == &b.score
        && applicable_users == &b.applicable_users
        && holdback_experiment == &b.holdback_experiment
        && source == &b.source
        && expires_at_msec == &b.expires_at_msec
        && applicable_countries == &b.applicable_countries
        && safety_label_source == &b.safety_label_source
}

pub(crate) fn serving_labels_equal(
    a: &HashMap<i32, vf_pb::SafetyLabel>,
    b: &HashMap<i32, vf_pb::SafetyLabel>,
    now_ms: i64,
) -> bool {
    labels_match_by(a, b, now_ms, label_serving_equal)
}

fn differs_only_in_created_at(a: &vf_pb::SafetyLabel, b: &vf_pb::SafetyLabel) -> bool {
    a.created_at_msec != b.created_at_msec && label_serving_equal(a, b)
}

fn is_twemcache_type(label_type: i32) -> bool {
    static DECODED: LazyLock<FxHashSet<i32>> = LazyLock::new(|| {
        safety_label_metas()
            .iter()
            .map(|meta| i32::from(meta.label_type))
            .collect()
    });
    DECODED.contains(&label_type)
}

#[cfg(test)]
pub(crate) fn twemcache_types_only(mut labels: vf_pb::SafetyLabelMap) -> vf_pb::SafetyLabelMap {
    labels
        .labels
        .retain(|&label_type, _| is_twemcache_type(label_type));
    labels
}

pub(super) fn cache_key(tweet_id: u64) -> Key {
    prefixed_key(KEY_PREFIX, tweet_id)
}

pub(crate) fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
pub(crate) const TEST_VALUE_VERSION: u8 = VALUE_VERSION;

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;
    use xai_x_thrift::tweet_safety_label::SafetyLabelType;

    use crate::decode::tests::minimal_mval;
    use crate::dragonfly::test_support::{
        fill, found, label_created_at, label_map, spam, stored, BASE_MS,
    };
    use crate::remote;

    #[test]
    fn an_entry_round_trips_and_an_unknown_version_or_malformed_body_reads_as_none() {
        let found = Envelope {
            fill: fill(BASE_MS, 1),
            status: Status::Found(spam(0.5)),
        };
        let not_found = Envelope {
            fill: fill(BASE_MS + 1, 2),
            status: Status::NotFound,
        };
        for envelope in [&found, &not_found] {
            assert_eq!(Envelope::decode(&stored(envelope)).as_ref(), Some(envelope));
        }

        let mut other_version = stored(&found);
        other_version[0] = VALUE_VERSION + 1;
        let body = |entry: StoredEntry| [vec![VALUE_VERSION], entry.encode_to_vec()].concat();
        let short_lkey = body(StoredEntry {
            filled_at_ms: BASE_MS,
            step: 0,
            items: vec![StoredItem {
                lkey: vec![0x80, 0x00, 0x00],
                mval: minimal_mval(),
            }],
        });
        let step_past_u8 = body(StoredEntry {
            filled_at_ms: BASE_MS,
            step: 256,
            items: Vec::new(),
        });
        for bytes in [
            other_version,
            short_lkey,
            step_past_u8,
            vec![VALUE_VERSION, 0xFF],
            Vec::new(),
        ] {
            assert_eq!(Envelope::decode(&bytes), None);
        }
    }

    #[test]
    fn an_entry_stores_the_manhattan_items_as_scanned() {
        let item = RawSafetyLabel {
            lkey: [0x80, 0x00, 0x00, 0x01],
            mval: vec![0xDE, 0xAD],
        };
        let filled_at = [0x80, 0xD0, 0x95, 0xFF, 0xBC, 0x31];
        assert_eq!(
            encode_entry(fill(BASE_MS, 1), &[item]),
            [
                &[VALUE_VERSION, 0x08][..],
                &filled_at,
                &[0x10, 0x01, 0x1A, 0x0A, 0x0A, 0x04, 0x80, 0x00, 0x00, 0x01, 0x12, 0x02],
                &[0xDE, 0xAD],
            ]
            .concat()
        );
        assert_eq!(
            encode_entry(fill(BASE_MS, 0), &[]),
            [&[VALUE_VERSION, 0x08][..], &filled_at].concat()
        );
    }

    #[test]
    fn a_refresh_result_prefers_added_then_removed_then_changed_and_a_new_created_at_is_rewritten()
    {
        let spam = |score, at| label_created_at(SafetyLabelType::SPAM, score, Some(at));
        let abusive = || label_created_at(SafetyLabelType::ABUSIVE, 0.5, Some(BASE_MS));
        let result =
            |entry: Vec<_>, reread: Vec<_>| found(entry).refresh_result(&label_map(reread));

        let unchanged = result(vec![spam(0.5, BASE_MS)], vec![spam(0.5, BASE_MS)]);
        let rewritten = result(vec![spam(0.5, BASE_MS)], vec![spam(0.5, BASE_MS + 1)]);
        let changed = result(vec![spam(0.5, BASE_MS)], vec![spam(0.9, BASE_MS + 1)]);
        let removed = result(
            vec![spam(0.5, BASE_MS), abusive()],
            vec![spam(0.9, BASE_MS)],
        );
        let added = result(
            vec![spam(0.5, BASE_MS)],
            vec![spam(0.9, BASE_MS), abusive()],
        );

        assert_eq!(unchanged, RefreshResult::Unchanged);
        assert_eq!(rewritten, RefreshResult::Rewritten);
        assert_eq!(changed, RefreshResult::Changed);
        assert_eq!(removed, RefreshResult::Removed);
        assert_eq!(added, RefreshResult::Added);

        let not_found = Envelope {
            fill: fill(BASE_MS, 0),
            status: Status::NotFound,
        };
        assert_eq!(
            not_found.refresh_result(&label_map([])),
            RefreshResult::Unchanged
        );
        assert_eq!(
            not_found.refresh_result(&label_map([spam(0.5, BASE_MS)])),
            RefreshResult::Added
        );
        assert_eq!(
            found([spam(0.5, BASE_MS)]).refresh_result(&label_map([])),
            RefreshResult::Removed
        );
    }

    #[test]
    fn policy_reads_rust_vf_and_keeps_defaults_for_missing_or_negative_values() {
        let read = |yaml| {
            LabelCachePolicy::from_feature_switches(&FeatureSwitches::load_string(yaml).unwrap())
        };
        assert_eq!(
            read("rust_vf:\n  parameters: {}\n"),
            LabelCachePolicy::default()
        );
        assert_eq!(
            read(
                r#"
rust_vf:
  parameters:
    rust_vf_safety_label_cache_found_ttl_secs: {type: integer, default: 3600}
    rust_vf_safety_label_cache_not_found_ttl_secs: {type: integer, default: -5}
    rust_vf_safety_label_cache_refresh_cutoff_ms: {type: long, default: 1700000000000}
"#
            ),
            LabelCachePolicy {
                found_ttl: Duration::from_secs(3600),
                refresh_cutoff_ms: 1_700_000_000_000,
                ..LabelCachePolicy::default()
            }
        );
    }

    #[test]
    fn cache_keys_are_the_prefix_and_the_decimal_id() {
        let key = |text: String| Key::from_bytes(text.into_bytes());
        assert_eq!(cache_key(0), key("sls:0".to_owned()));
        assert_eq!(cache_key(u64::MAX), key(format!("sls:{}", u64::MAX)));
        assert_eq!(remote::cache_key(42), key("slm_42".to_owned()));
        assert_eq!(
            remote::cache_key(u64::MAX),
            key(format!("slm_{}", u64::MAX))
        );
    }

    #[test]
    fn due_refresh_reaches_a_fixed_point_within_two_transitions() {
        let refresh_ms = millis(REFRESH_AFTER);
        let timestamps = [
            0u64,
            1,
            refresh_ms - 1,
            refresh_ms,
            BASE_MS - refresh_ms,
            BASE_MS - 1,
            BASE_MS,
            BASE_MS + refresh_ms,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &filled_at_ms in &timestamps {
            for step in [0u8, 1, 2, u8::MAX] {
                for &cutoff_ms in &timestamps {
                    for &now_ms in &timestamps {
                        let context = ReadContext {
                            now_ms,
                            policy: LabelCachePolicy {
                                refresh_cutoff_ms: cutoff_ms,
                                ..LabelCachePolicy::default()
                            },
                        };
                        let mut current = Fill { filled_at_ms, step };
                        let mut transitions = 0;
                        while let Some(next) = current.due_refresh(&context) {
                            transitions += 1;
                            assert!(
                                transitions <= 2,
                                "due_refresh did not reach a fixed point for filled={filled_at_ms}, step={step}, cutoff={cutoff_ms}, now={now_ms}"
                            );
                            if current.filled_at_ms < cutoff_ms && cutoff_ms <= now_ms {
                                assert_eq!(next, Fill::new(now_ms));
                            } else {
                                assert_eq!(current.step, 0);
                                assert_eq!(next.step, 1);
                                assert_eq!(next.filled_at_ms, current.filled_at_ms);
                            }
                            current = next;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn decode_matches_prost_recursion_limit_for_nested_unknown_groups() {
        let nested_groups = |depth: usize| {
            let mut bytes = Vec::with_capacity(depth * 2);
            bytes.resize(depth, (4 << 3) | WireType::StartGroup as u8);
            bytes.resize(depth * 2, (4 << 3) | WireType::EndGroup as u8);
            bytes
        };

        for (depth, expect_ok) in [(99, true), (100, false)] {
            let mut item = vec![0x0A, 0x04, 0x80, 0x00, 0x00, 0x01];
            item.extend(nested_groups(depth));
            let mut body = Vec::new();
            encode_key(3, WireType::LengthDelimited, &mut body);
            encode_varint(item.len() as u64, &mut body);
            body.extend_from_slice(&item);
            let env = [&[VALUE_VERSION][..], &body].concat();
            assert_eq!(StoredEntry::decode(body.as_slice()).is_ok(), expect_ok);
            assert_eq!(
                Envelope::decode(&env).is_some(),
                expect_ok,
                "StoredItem unknown-group depth {depth}"
            );
        }

        for (depth, expect_ok) in [(100, true), (101, false)] {
            let body = nested_groups(depth);
            let env = [&[VALUE_VERSION][..], &body].concat();
            assert_eq!(StoredEntry::decode(body.as_slice()).is_ok(), expect_ok);
            assert_eq!(
                Envelope::decode(&env).is_some(),
                expect_ok,
                "StoredEntry unknown-group depth {depth}"
            );
        }
    }
}
