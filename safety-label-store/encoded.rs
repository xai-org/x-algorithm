use std::cell::RefCell;
use std::sync::Arc;

use prost::Message;
use xai_safety_label_store_proto as sls_pb;
use xai_visibility_common::safety_label_wire::{
    MAX_PRESENCE_LABEL_TYPES, validate_presence_label_types,
};

use crate::label_serving::{drop_expired_labels, label_is_live};

const NO_EXPIRY_TAG: u8 = 0;
const HAS_EXPIRY_TAG: u8 = 1;
const EXPIRY_HEADER_LEN: usize = 9;
const SCRATCH_RETAIN_LIMIT: usize = 64 * 1024;

pub(crate) const BITSET_WORDS: usize = 4;
const BITSET_BITS: usize = BITSET_WORDS * 64;

const _: () = {
    assert!(BITSET_BITS == 256);
    let mut values = xai_x_thrift::tweet_safety_label::SafetyLabelType::ENUM_VALUES;
    while let [lt, rest @ ..] = values {
        assert!(lt.0 >= 0 && lt.0 < 256);
        values = rest;
    }
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LabelBitset {
    bits: [u64; BITSET_WORDS],
    overflow: bool,
}

impl LabelBitset {
    fn from_map(map: &sls_pb::SafetyLabelMap) -> Self {
        let mut bits = [0u64; BITSET_WORDS];
        let mut overflow = false;
        for &key in map.labels.keys() {
            if let Ok(idx) = usize::try_from(key)
                && let Some(word) = bits.get_mut(idx >> 6)
            {
                *word |= 1u64 << (idx & 63);
            } else {
                overflow = true;
            }
        }
        Self { bits, overflow }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EncodedLabels {
    payload: Option<EncodedLabelMap>,
    bitset: LabelBitset,
}

impl EncodedLabels {
    pub(crate) fn from_proto(map: &sls_pb::SafetyLabelMap) -> Self {
        if map.labels.is_empty() {
            return Self::default();
        }
        Self {
            payload: EncodedLabelMap::from_proto(map),
            bitset: LabelBitset::from_map(map),
        }
    }

    pub(crate) fn from_live_proto(map: &sls_pb::SafetyLabelMap, now_ms: i64) -> (Self, usize) {
        if map.labels.is_empty() {
            return (Self::default(), 0);
        }
        let has_expired = map.labels.values().any(|label| {
            label.expires_at_msec.is_some() && !label_is_live(label.expires_at_msec, now_ms)
        });
        if !has_expired {
            return (Self::from_proto(map), 0);
        }
        let live = drop_expired_labels(map, now_ms);
        let dropped = map.labels.len() - live.labels.len();
        (Self::from_proto(&live), dropped)
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.payload.is_none()
    }

    #[inline]
    pub(crate) fn bits(&self) -> &[u64; BITSET_WORDS] {
        &self.bitset.bits
    }

    #[inline]
    pub(crate) fn has_overflow(&self) -> bool {
        self.bitset.overflow
    }

    #[inline]
    pub(crate) fn payload(&self) -> Option<&EncodedLabelMap> {
        self.payload.as_ref()
    }

    #[inline]
    pub(crate) fn into_payload(self) -> Option<EncodedLabelMap> {
        self.payload
    }

    #[inline]
    pub(crate) fn into_parts(self) -> (Option<EncodedLabelMap>, [u64; BITSET_WORDS], bool) {
        (self.payload, self.bitset.bits, self.bitset.overflow)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PresenceLabelTypes(Vec<i32>);

impl PresenceLabelTypes {
    pub(crate) fn try_new(label_types: Vec<i32>) -> Result<Self, String> {
        validate_presence_label_types(label_types.len())?;
        Ok(Self(label_types))
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[i32] {
        &self.0
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

pub(crate) struct PresenceQuery<'a> {
    table: [u64; BITSET_BITS],
    query_bits: [u64; BITSET_WORDS],
    has_out_of_range: bool,
    label_types: &'a [i32],
}

impl<'a> PresenceQuery<'a> {
    #[inline]
    pub(crate) fn new(label_types: &'a PresenceLabelTypes) -> Self {
        let label_types = label_types.as_slice();
        let mut table = [0u64; BITSET_BITS];
        let mut query_bits = [0u64; BITSET_WORDS];
        let mut has_out_of_range = false;
        for (bit, &lt) in label_types
            .iter()
            .take(MAX_PRESENCE_LABEL_TYPES)
            .enumerate()
        {
            if let Ok(idx) = usize::try_from(lt)
                && let Some(slot) = table.get_mut(idx)
                && let Some(word) = query_bits.get_mut(idx >> 6)
            {
                *slot |= 1u64 << bit;
                *word |= 1u64 << (idx & 63);
            } else {
                has_out_of_range = true;
            }
        }
        Self {
            table,
            query_bits,
            has_out_of_range,
            label_types,
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.label_types.is_empty()
    }

    #[inline]
    pub(crate) fn has_out_of_range(&self) -> bool {
        self.has_out_of_range
    }

    #[inline]
    pub(crate) fn lookup(&self, key: i32) -> u64 {
        if let Ok(idx) = usize::try_from(key)
            && let Some(&bits) = self.table.get(idx)
        {
            bits
        } else if self.has_out_of_range {
            mask_for_key(key, self.label_types)
        } else {
            0
        }
    }

    #[inline]
    pub(crate) fn match_bitset(&self, bits: &[u64; BITSET_WORDS]) -> u64 {
        let m0 = bits[0] & self.query_bits[0];
        let m1 = bits[1] & self.query_bits[1];
        let m2 = bits[2] & self.query_bits[2];
        let m3 = bits[3] & self.query_bits[3];
        if (m0 | m1 | m2 | m3) == 0 {
            return 0;
        }
        let mut out = 0u64;
        for (word_idx, mut word) in [m0, m1, m2, m3].into_iter().enumerate() {
            let base = word_idx << 6;
            while word != 0 {
                let tz = usize::try_from(word.trailing_zeros()).unwrap_or(0);
                if let Some(&mask) = self.table.get(base + tz) {
                    out |= mask;
                }
                word &= word - 1;
            }
        }
        out
    }

    pub(crate) fn presence_mask_in_map(
        &self,
        map: &sls_pb::SafetyLabelMap,
        now_ms: i64,
    ) -> (u64, usize) {
        if self.is_empty() {
            return (0, 0);
        }
        let mut mask = 0u64;
        let mut dropped = 0usize;
        for (&key, label) in &map.labels {
            if label_is_live(label.expires_at_msec, now_ms) {
                mask |= self.lookup(key);
            } else {
                dropped += 1;
            }
        }
        (mask, dropped)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EncodedLabelMap(Arc<[u8]>);

impl EncodedLabelMap {
        pub(crate) fn from_proto(map: &sls_pb::SafetyLabelMap) -> Option<Self> {
        if map.labels.is_empty() {
            return None;
        }
        let min_expires_at_msec = map
            .labels
            .values()
            .filter_map(|label| label.expires_at_msec)
            .min();
        let encoded_len = map.encoded_len();
        let header_len = if min_expires_at_msec.is_some() {
            EXPIRY_HEADER_LEN
        } else {
            1
        };

        thread_local! {
            static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }

        let bytes = SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.clear();
            scratch.reserve(header_len + encoded_len);
            match min_expires_at_msec {
                Some(min_exp) => {
                    scratch.push(HAS_EXPIRY_TAG);
                    scratch.extend_from_slice(&min_exp.to_le_bytes());
                }
                None => scratch.push(NO_EXPIRY_TAG),
            }
            map.encode_raw(&mut *scratch);
            let out: Arc<[u8]> = Arc::from(scratch.as_slice());
            if scratch.capacity() > SCRATCH_RETAIN_LIMIT {
                scratch.clear();
                scratch.shrink_to_fit();
            }
            out
        });
        Some(Self(bytes))
    }

    pub(crate) fn min_expires_at_msec(&self) -> Option<i64> {
        if self.0.first().copied() != Some(HAS_EXPIRY_TAG) {
            return None;
        }
        let bytes = self.0.get(1..EXPIRY_HEADER_LEN)?;
        let array: [u8; 8] = bytes.try_into().ok()?;
        Some(i64::from_le_bytes(array))
    }

    #[cfg(test)]
    pub(crate) fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    pub(crate) fn wire_bytes(&self) -> &[u8] {
        let start = if self.0.first().copied() == Some(HAS_EXPIRY_TAG) {
            EXPIRY_HEADER_LEN
        } else {
            1
        };
        self.0.get(start..).unwrap_or(&[])
    }

    pub(crate) fn decode_proto(&self) -> sls_pb::SafetyLabelMap {
        sls_pb::SafetyLabelMap::decode(self.wire_bytes()).unwrap_or_default()
    }

    pub(crate) fn is_all_live(&self, now_ms: i64) -> bool {
        match self.min_expires_at_msec() {
            None => true,
            Some(min_exp) => min_exp >= 0 && now_ms >= 0 && min_exp > now_ms,
        }
    }

        pub(crate) fn drop_expired(&self, now_ms: i64) -> (Option<Self>, usize) {
        if self.is_all_live(now_ms) {
            return (Some(self.clone()), 0);
        }
        let decoded = self.decode_proto();
        let live = drop_expired_labels(&decoded, now_ms);
        let dropped = decoded.labels.len() - live.labels.len();
        (Self::from_proto(&live), dropped)
    }

    pub(crate) fn presence_mask(&self, query: &PresenceQuery<'_>, now_ms: i64) -> (u64, usize) {
        if query.is_empty() {
            return (0, 0);
        }
        let decoded = self.decode_proto();
        query.presence_mask_in_map(&decoded, now_ms)
    }
}

#[inline]
fn mask_for_key(key: i32, label_types: &[i32]) -> u64 {
    let mut bits = 0u64;
    let mut bit = 1u64;
    for &wanted in label_types.iter().take(MAX_PRESENCE_LABEL_TYPES) {
        if wanted == key {
            bits |= bit;
        }
        bit = bit.wrapping_shl(1);
    }
    bits
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn label(score: Option<f64>, expires_at_msec: Option<i64>) -> sls_pb::SafetyLabel {
        sls_pb::SafetyLabel {
            score,
            expires_at_msec,
            ..sls_pb::SafetyLabel::default()
        }
    }

    fn query(ids: &[i32]) -> PresenceLabelTypes {
        PresenceLabelTypes::try_new(ids.to_vec()).unwrap()
    }

    #[test]
    fn empty_and_non_expiring_maps_round_trip() {
        assert!(EncodedLabelMap::from_proto(&sls_pb::SafetyLabelMap::default()).is_none());

        let map = sls_pb::SafetyLabelMap {
            labels: HashMap::from([(7, label(Some(0.4), None))]),
        };
        let encoded = EncodedLabelMap::from_proto(&map).unwrap();
        assert_eq!(encoded.min_expires_at_msec(), None);
        assert_eq!(encoded.wire_bytes(), map.encode_to_vec().as_slice());
        assert_eq!(encoded.decode_proto(), map);
        let (same, dropped) = encoded.drop_expired(i64::MAX);
        assert_eq!(dropped, 0);
        assert_eq!(same.unwrap(), encoded);
    }

    #[test]
    fn expiring_maps_track_min_expiry_and_strip_expired_labels() {
        let map = sls_pb::SafetyLabelMap {
            labels: HashMap::from([
                (1, label(Some(0.1), None)),
                (2, label(Some(0.2), Some(5_000))),
                (3, label(Some(0.3), Some(10_000))),
            ]),
        };
        let encoded = EncodedLabelMap::from_proto(&map).unwrap();
        assert_eq!(encoded.min_expires_at_msec(), Some(5_000));

        let (still_live, dropped) = encoded.drop_expired(4_999);
        assert_eq!(dropped, 0);
        assert_eq!(still_live.unwrap().decode_proto(), map);

        let (partial, dropped) = encoded.drop_expired(5_000);
        assert_eq!(dropped, 1);
        let partial = partial.unwrap();
        assert_eq!(partial.min_expires_at_msec(), Some(10_000));
        let mut keys: Vec<i32> = partial.decode_proto().labels.keys().copied().collect();
        keys.sort_unstable();
        assert_eq!(keys, vec![1, 3]);

        let (live_only, dropped) = EncodedLabels::from_live_proto(&map, 10_000);
        assert_eq!(dropped, 2);
        assert_eq!(
            live_only.bitset,
            LabelBitset::from_map(&sls_pb::SafetyLabelMap {
                labels: HashMap::from([(1, label(Some(0.1), None))]),
            })
        );
        let live_payload = live_only.into_payload().unwrap();
        assert_eq!(live_payload.min_expires_at_msec(), None);
        assert_eq!(
            live_payload
                .decode_proto()
                .labels
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![1]
        );

        let all_expired = sls_pb::SafetyLabelMap {
            labels: HashMap::from([(2, label(None, Some(5_000)))]),
        };
        let (empty, dropped) = EncodedLabels::from_live_proto(&all_expired, 5_000);
        assert!(empty.is_empty());
        assert_eq!(empty.bitset, LabelBitset::default());
        assert_eq!(dropped, 1);
    }

    #[test]
    fn min_expiry_handles_extreme_i64_values_without_sentinel_collision() {
        for extreme in [i64::MIN, 0, i64::MAX] {
            let map = sls_pb::SafetyLabelMap {
                labels: HashMap::from([(1, label(None, Some(extreme)))]),
            };
            let encoded = EncodedLabelMap::from_proto(&map).unwrap();
            assert_eq!(encoded.min_expires_at_msec(), Some(extreme));
        }
        let mixed = sls_pb::SafetyLabelMap {
            labels: HashMap::from([
                (1, label(None, Some(i64::MIN))),
                (2, label(None, Some(5_000))),
            ]),
        };
        let encoded = EncodedLabelMap::from_proto(&mixed).unwrap();
        let (filtered, dropped) = encoded.drop_expired(10_000);
        assert_eq!(dropped, 1);
        assert_eq!(
            filtered
                .unwrap()
                .decode_proto()
                .labels
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![1]
        );
    }

    fn prost_reference_mask(map: &sls_pb::SafetyLabelMap, label_types: &[i32], now_ms: i64) -> u64 {
        let mut mask = 0u64;
        for (bit, &wanted) in label_types
            .iter()
            .take(MAX_PRESENCE_LABEL_TYPES)
            .enumerate()
        {
            if map
                .labels
                .get(&wanted)
                .is_some_and(|label| label_is_live(label.expires_at_msec, now_ms))
            {
                mask |= 1u64 << bit;
            }
        }
        mask
    }

    #[test]
    fn presence_mask_matches_prost_decode_across_wire_and_expiry_cases() {
        assert!(PresenceLabelTypes::try_new((0..65).collect()).is_err());

        let rich_label = |expires_at_msec: Option<i64>| sls_pb::SafetyLabel {
            score: Some(0.95),
            applicable_users: vec![11, 22, 33],
            holdback_experiment: Some(true),
            source: Some("botmaker_rule_123".to_owned()),
            created_at_msec: Some(1_000),
            expires_at_msec,
            applicable_countries: vec!["us".to_owned(), "gb".to_owned()],
            safety_label_source: Some(sls_pb::safety_label::SafetyLabelSource::ToolAction(
                sls_pb::ToolAction {
                    agent_tool: 7,
                    actor_ldap: "agent".to_owned(),
                },
            )),
        };

        let non_expiring = sls_pb::SafetyLabelMap {
            labels: HashMap::from([
                (0, rich_label(None)),
                (1, rich_label(None)),
                (95, rich_label(None)),
                (250, label(Some(0.5), None)),
                (-1, label(None, None)),
                (i32::MIN, label(None, None)),
                (i32::MAX, label(None, None)),
            ]),
        };
        let encoded_live = EncodedLabelMap::from_proto(&non_expiring).unwrap();
        let bitset_live = LabelBitset::from_map(&non_expiring);
        assert!(bitset_live.overflow);

        let default_key_empty_value = sls_pb::SafetyLabelMap {
            labels: HashMap::from([(0, sls_pb::SafetyLabel::default())]),
        };
        let encoded_default_empty = EncodedLabelMap::from_proto(&default_key_empty_value).unwrap();
        let default_types = query(&[0, 1]);
        let default_query = PresenceQuery::new(&default_types);
        assert_eq!(
            encoded_default_empty.presence_mask(&default_query, 10_000),
            (0b01, 0)
        );
        assert_eq!(
            default_query.match_bitset(&LabelBitset::from_map(&default_key_empty_value).bits),
            0b01
        );

        let sixty_four: Vec<i32> = (0..64).map(|i| if i == 63 { 250 } else { i }).collect();
        let queries: &[&[i32]] = &[
            &[],
            &[999],
            &[0],
            &[1, 95, 999, 250],
            &[95, 1, 95, 0, 95],
            &[-1, i32::MIN, i32::MAX, 0],
            &sixty_four,
        ];
        for &query_ids in queries {
            let types = query(query_ids);
            let q = PresenceQuery::new(&types);
            let expected = prost_reference_mask(&non_expiring, query_ids, 10_000);
            assert_eq!(
                encoded_live.presence_mask(&q, 10_000),
                (expected, 0),
                "query={query_ids:?}"
            );
            assert_eq!(
                q.presence_mask_in_map(&non_expiring, 10_000),
                (expected, 0),
                "in_map query={query_ids:?}"
            );
            if !q.has_out_of_range() {
                assert_eq!(
                    q.match_bitset(&bitset_live.bits),
                    expected,
                    "bitset query={query_ids:?}"
                );
            }
        }
        assert_eq!(
            encoded_live.presence_mask(&PresenceQuery::new(&query(&sixty_four)), 10_000),
            ((1u64 << 0) | (1u64 << 1) | (1u64 << 63), 0)
        );
        assert_eq!(
            encoded_live.presence_mask(&PresenceQuery::new(&query(&[95, 1, 95, 0, 95])), 10_000),
            (0b11111, 0)
        );

        let expiring = sls_pb::SafetyLabelMap {
            labels: HashMap::from([
                (0, rich_label(None)),
                (10, rich_label(Some(5_000))),
                (120, rich_label(Some(10_000))),
                (200, label(None, Some(i64::MIN))),
            ]),
        };
        let encoded_exp = EncodedLabelMap::from_proto(&expiring).unwrap();
        let exp_query_ids = [0, 10, 120, 200, 10, 999];
        let exp_types = query(&exp_query_ids);
        let exp_query = PresenceQuery::new(&exp_types);
        for now_ms in [0, 4_999, 5_000, 9_999, 10_000, 20_000] {
            let expected_dropped = expiring
                .labels
                .values()
                .filter(|l| !label_is_live(l.expires_at_msec, now_ms))
                .count();
            assert_eq!(
                encoded_exp.presence_mask(&exp_query, now_ms),
                (
                    prost_reference_mask(&expiring, &exp_query_ids, now_ms),
                    expected_dropped
                ),
                "now_ms={now_ms}"
            );
        }

        let future_only = sls_pb::SafetyLabelMap {
            labels: HashMap::from([(7, rich_label(Some(5_000))), (80, rich_label(Some(9_000)))]),
        };
        let encoded_future = EncodedLabelMap::from_proto(&future_only).unwrap();
        let future_types = query(&[7, 80, 99]);
        let future_query = PresenceQuery::new(&future_types);
        assert!(encoded_future.is_all_live(4_999));
        assert_eq!(
            encoded_future.presence_mask(&future_query, 4_999),
            (0b011, 0)
        );
        assert!(!encoded_future.is_all_live(5_000));
        assert_eq!(
            encoded_future.presence_mask(&future_query, 5_000),
            (0b010, 1)
        );
        assert_eq!(encoded_future.presence_mask(&future_query, 9_000), (0, 2));

        let malformed = EncodedLabelMap(Arc::from([NO_EXPIRY_TAG, 0x0A, 0x7F, 0x01]));
        let small_types = query(&[0, 1]);
        let small_query = PresenceQuery::new(&small_types);
        assert_eq!(malformed.presence_mask(&small_query, 0), (0, 0));
    }
}
