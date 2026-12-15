use std::cell::RefCell;
use std::sync::Arc;

use prost::Message;
use xai_visibility_filtering_proto as vf_pb;

use crate::source::{drop_expired_labels, label_is_live};

const NO_EXPIRY_TAG: u8 = 0;
const HAS_EXPIRY_TAG: u8 = 1;
const EXPIRY_HEADER_LEN: usize = 9;
const SCRATCH_RETAIN_LIMIT: usize = 64 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EncodedLabelMap(Arc<[u8]>);

impl EncodedLabelMap {
    pub(crate) fn from_proto(map: &vf_pb::SafetyLabelMap) -> Option<Self> {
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

    pub(crate) fn from_live_proto(
        map: &vf_pb::SafetyLabelMap,
        now_ms: i64,
    ) -> (Option<Self>, usize) {
        if map.labels.is_empty() {
            return (None, 0);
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

    pub(crate) fn min_expires_at_msec(&self) -> Option<i64> {
        if self.0.first().copied() != Some(HAS_EXPIRY_TAG) {
            return None;
        }
        let bytes = self.0.get(1..EXPIRY_HEADER_LEN)?;
        let array: [u8; 8] = bytes.try_into().ok()?;
        Some(i64::from_le_bytes(array))
    }

    pub(crate) fn wire_bytes(&self) -> &[u8] {
        let start = if self.0.first().copied() == Some(HAS_EXPIRY_TAG) {
            EXPIRY_HEADER_LEN
        } else {
            1
        };
        self.0.get(start..).unwrap_or(&[])
    }

    pub(crate) fn decode_proto(&self) -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap::decode(self.wire_bytes()).unwrap_or_default()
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
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn label(score: Option<f64>, expires_at_msec: Option<i64>) -> vf_pb::SafetyLabel {
        vf_pb::SafetyLabel {
            score,
            expires_at_msec,
            ..vf_pb::SafetyLabel::default()
        }
    }

    #[test]
    fn empty_and_non_expiring_maps_round_trip() {
        assert!(EncodedLabelMap::from_proto(&vf_pb::SafetyLabelMap::default()).is_none());

        let map = vf_pb::SafetyLabelMap {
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
        let map = vf_pb::SafetyLabelMap {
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

        let (live_only, dropped) = EncodedLabelMap::from_live_proto(&map, 10_000);
        assert_eq!(dropped, 2);
        let live_only = live_only.unwrap();
        assert_eq!(live_only.min_expires_at_msec(), None);
        assert_eq!(
            live_only
                .decode_proto()
                .labels
                .keys()
                .copied()
                .collect::<Vec<_>>(),
            vec![1]
        );

        let all_expired = vf_pb::SafetyLabelMap {
            labels: HashMap::from([(2, label(None, Some(5_000)))]),
        };
        let (none, dropped) = EncodedLabelMap::from_live_proto(&all_expired, 5_000);
        assert!(none.is_none());
        assert_eq!(dropped, 1);
    }

    #[test]
    fn min_expiry_handles_extreme_i64_values_without_sentinel_collision() {
        for extreme in [i64::MIN, 0, i64::MAX] {
            let map = vf_pb::SafetyLabelMap {
                labels: HashMap::from([(1, label(None, Some(extreme)))]),
            };
            let encoded = EncodedLabelMap::from_proto(&map).unwrap();
            assert_eq!(encoded.min_expires_at_msec(), Some(extreme));
        }
        let mixed = vf_pb::SafetyLabelMap {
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
}
