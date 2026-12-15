use std::cell::RefCell;
use std::sync::Arc;

use enum_map::EnumMap;
use prost::bytes::BufMut;
use prost::encoding::{encode_key, encode_varint, encoded_len_varint, key_len, uint64, WireType};
use prost::Message;
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::time::Instant;
use xai_visibility_filtering_proto as vf_pb;

use crate::encoded::EncodedLabelMap;
use crate::remote::{FailureKind, LookupError};
use crate::source::SafetyLabelSource;

const ENCODE_SCRATCH_RETAIN_LIMIT: usize = 256 * 1024;
const ENCODE_SCRATCH_SHRUNK_CAP: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("GetSafetyLabels invariant violation: requested={requested} accounted={accounted}")]
pub struct AccountedMismatch {
    pub requested: usize,
    pub accounted: usize,
}

pub fn dedup_tweet_ids(ids: &mut Vec<u64>) {
    if ids.len() > 1 {
        let mut seen = FxHashSet::with_capacity_and_hasher(ids.len(), Default::default());
        ids.retain(|&id| seen.insert(id));
    }
}

#[derive(Debug)]
enum BatchResults {
    Parsed(Vec<(u64, Arc<vf_pb::SafetyLabelMap>)>),
    Encoded(Vec<(u64, Option<EncodedLabelMap>)>),
}

#[derive(Debug)]
pub struct GetSafetyLabelsBatch {
    results: BatchResults,
    failed_ids: Vec<u64>,
}

impl GetSafetyLabelsBatch {
    pub(crate) fn empty() -> Self {
        Self {
            results: BatchResults::Encoded(Vec::new()),
            failed_ids: Vec::new(),
        }
    }

    pub(crate) fn from_parsed(
        results: Vec<(u64, Arc<vf_pb::SafetyLabelMap>)>,
        failed_ids: Vec<u64>,
    ) -> Self {
        Self {
            results: BatchResults::Parsed(results),
            failed_ids,
        }
    }

    pub(crate) fn from_encoded(
        results: Vec<(u64, Option<EncodedLabelMap>)>,
        failed_ids: Vec<u64>,
    ) -> Self {
        Self {
            results: BatchResults::Encoded(results),
            failed_ids,
        }
    }

    pub async fn fetch(
        source: &SafetyLabelSource,
        mut tweet_ids: Vec<u64>,
        deadline: Option<Instant>,
    ) -> Result<(Self, EnumMap<FailureKind, usize>), AccountedMismatch> {
        dedup_tweet_ids(&mut tweet_ids);
        Self::fetch_unique(source, &tweet_ids, deadline).await
    }

    pub async fn fetch_unique(
        source: &SafetyLabelSource,
        unique_ids: &[u64],
        deadline: Option<Instant>,
    ) -> Result<(Self, EnumMap<FailureKind, usize>), AccountedMismatch> {
        source.get_batch_unique(unique_ids, deadline).await
    }

    pub fn try_from_resolved(
        resolved: FxHashMap<u64, Result<Arc<vf_pb::SafetyLabelMap>, LookupError>>,
        requested_count: usize,
    ) -> Result<(Self, EnumMap<FailureKind, usize>), AccountedMismatch> {
        let accounted = resolved.len();
        if accounted != requested_count {
            return Err(AccountedMismatch {
                requested: requested_count,
                accounted,
            });
        }

        let mut results = Vec::with_capacity(accounted);
        let mut failed_ids = Vec::new();
        let mut failures = EnumMap::default();

        for (id, lookup_result) in resolved {
            match lookup_result {
                Ok(label_map) => results.push((id, label_map)),
                Err(e) => {
                    failed_ids.push(id);
                    failures[e.kind] += 1;
                }
            }
        }

        failed_ids.sort_unstable();

        Ok((Self::from_parsed(results, failed_ids), failures))
    }

    pub fn results_len(&self) -> usize {
        match &self.results {
            BatchResults::Parsed(results) => results.len(),
            BatchResults::Encoded(results) => results.len(),
        }
    }

    pub fn result_ids(&self) -> impl Iterator<Item = u64> + '_ {
        let slice_len = self.results_len();
        (0..slice_len).filter_map(|i| match &self.results {
            BatchResults::Parsed(results) => results.get(i).map(|(id, _)| *id),
            BatchResults::Encoded(results) => results.get(i).map(|(id, _)| *id),
        })
    }

    pub fn decoded_results(&self) -> Vec<(u64, vf_pb::SafetyLabelMap)> {
        match &self.results {
            BatchResults::Parsed(results) => results
                .iter()
                .map(|(id, map)| (*id, (**map).clone()))
                .collect(),
            BatchResults::Encoded(results) => results
                .iter()
                .map(|(id, payload)| {
                    (
                        *id,
                        payload.as_ref().map_or_else(
                            vf_pb::SafetyLabelMap::default,
                            EncodedLabelMap::decode_proto,
                        ),
                    )
                })
                .collect(),
        }
    }

    pub fn failed_ids(&self) -> &[u64] {
        &self.failed_ids
    }

    pub fn encode(&self, buf: &mut impl BufMut) {
        thread_local! {
            static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|cell| {
            let mut out = cell.borrow_mut();
            out.clear();
            match &self.results {
                BatchResults::Encoded(results) => {
                    let mut total_len = if self.failed_ids.is_empty() {
                        0
                    } else {
                        uint64::encoded_len_packed(2, &self.failed_ids)
                    };
                    for (id, payload) in results {
                        let msg_len = payload.as_ref().map_or(0, |e| e.wire_bytes().len());
                        let entry_len = map_entry_len(*id, msg_len);
                        total_len += key_len(1) + encoded_len_varint(entry_len as u64) + entry_len;
                    }
                    out.reserve(total_len);
                    for (id, payload) in results {
                        match payload {
                            None => write_map_entry(*id, 0, &mut out, |_| {}),
                            Some(encoded) => {
                                let wire = encoded.wire_bytes();
                                write_map_entry(*id, wire.len(), &mut out, |buf| {
                                    buf.extend_from_slice(wire);
                                });
                            }
                        }
                    }
                }
                BatchResults::Parsed(results) => {
                    for (id, label_map) in results {
                        let msg_len = if label_map.labels.is_empty() {
                            0
                        } else {
                            label_map.encoded_len()
                        };
                        write_map_entry(*id, msg_len, &mut out, |buf| label_map.encode_raw(buf));
                    }
                }
            }
            uint64::encode_packed(2, &self.failed_ids, &mut *out);
            buf.put_slice(&out);
            if out.capacity() > ENCODE_SCRATCH_RETAIN_LIMIT {
                out.clear();
                out.shrink_to(ENCODE_SCRATCH_SHRUNK_CAP);
            }
        });
    }
}

#[inline]
fn map_entry_len(id: u64, msg_len: usize) -> usize {
    let key_bytes = if id == 0 {
        0
    } else {
        uint64::encoded_len(1, &id)
    };
    let val_bytes = if msg_len == 0 {
        0
    } else {
        key_len(2) + encoded_len_varint(msg_len as u64) + msg_len
    };
    key_bytes + val_bytes
}

#[inline]
fn write_map_entry(
    id: u64,
    msg_len: usize,
    out: &mut Vec<u8>,
    write_msg: impl FnOnce(&mut Vec<u8>),
) {
    encode_key(1, WireType::LengthDelimited, out);
    encode_varint(map_entry_len(id, msg_len) as u64, out);
    if id != 0 {
        uint64::encode(1, &id, out);
    }
    if msg_len > 0 {
        encode_key(2, WireType::LengthDelimited, out);
        encode_varint(msg_len as u64, out);
        write_msg(out);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::testing::FakeLabels;

    fn labels_with_entry(type_id: i32) -> vf_pb::SafetyLabelMap {
        vf_pb::SafetyLabelMap {
            labels: HashMap::from([(
                type_id,
                vf_pb::SafetyLabel {
                    score: Some(0.5),
                    ..vf_pb::SafetyLabel::default()
                },
            )]),
        }
    }

    fn prod_shaped_label_map(id: u64) -> vf_pb::SafetyLabelMap {
        let label_count = 3 + i32::try_from(id % 4).unwrap();
        vf_pb::SafetyLabelMap {
            labels: (0..label_count)
                .map(|i| {
                    let msec = (1_i64 << 40) + i64::from(i);
                    let label = vf_pb::SafetyLabel {
                        score: Some(f64::from(i) / 7.0),
                        applicable_users: Vec::new(),
                        holdback_experiment: None,
                        source: Some(format!("botmaker_rule_source_{id:04}_{i:02}")),
                        created_at_msec: Some(msec),
                        expires_at_msec: Some(msec + (1 << 30)),
                        applicable_countries: if i % 3 == 0 {
                            vec!["us".to_owned(), "de".to_owned()]
                        } else {
                            Vec::new()
                        },
                        safety_label_source: Some(
                            vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                                vf_pb::BotmakerAction { rule_id: msec },
                            ),
                        ),
                    };
                    (i * 7 + 1, label)
                })
                .collect(),
        }
    }

    #[test]
    fn try_from_resolved_accounts_for_requested_ids_and_counts_failures() {
        let (batch, failure_counts) = GetSafetyLabelsBatch::try_from_resolved(
            FxHashMap::from_iter([
                (1, Ok(Arc::new(labels_with_entry(11)))),
                (4, Ok(Arc::new(labels_with_entry(44)))),
                (
                    2,
                    Err(LookupError::new(FailureKind::ManhattanDecode, "decode")),
                ),
                (
                    3,
                    Err(LookupError::new(FailureKind::ManhattanFetch, "mh down")),
                ),
            ]),
            4,
        )
        .unwrap();

        assert_eq!(batch.results_len(), 2);
        assert_eq!(batch.failed_ids(), &[2, 3]);
        assert_eq!(failure_counts[FailureKind::ManhattanFetch], 1);
        assert_eq!(failure_counts[FailureKind::ManhattanDecode], 1);
        assert_eq!(failure_counts[FailureKind::LabelCacheUnavailable], 0);
        assert_eq!(failure_counts[FailureKind::Deadline], 0);

        let missing = GetSafetyLabelsBatch::try_from_resolved(
            FxHashMap::from_iter([(7, Ok(Arc::new(labels_with_entry(22))))]),
            2,
        )
        .unwrap_err();
        assert_eq!(
            missing,
            AccountedMismatch {
                requested: 2,
                accounted: 1,
            }
        );

        let extra = GetSafetyLabelsBatch::try_from_resolved(
            FxHashMap::from_iter([
                (7, Ok(Arc::new(vf_pb::SafetyLabelMap::default()))),
                (8, Err(LookupError::new(FailureKind::Deadline, "timeout"))),
            ]),
            1,
        )
        .unwrap_err();
        assert_eq!(
            extra,
            AccountedMismatch {
                requested: 1,
                accounted: 2,
            }
        );
    }

    #[tokio::test]
    async fn fetch_deduplicates_input_ids() {
        let source = FakeLabels::default().not_found(1).failing(2).into_source();
        let (batch, failures) = GetSafetyLabelsBatch::fetch(&source, vec![1, 1, 2, 1, 2], None)
            .await
            .unwrap();

        assert_eq!(batch.results_len(), 1);
        assert_eq!(batch.result_ids().collect::<Vec<_>>(), vec![1]);
        assert_eq!(batch.failed_ids(), &[2]);
        assert_eq!(failures[FailureKind::ManhattanFetch], 1);
    }

    #[test]
    fn batch_encodes_the_generated_bytes() {
        let cases = [
            ("empty", Vec::new(), Vec::new()),
            ("failed only", Vec::new(), vec![3, 1 << 40]),
            (
                "empty label map",
                vec![(5, vf_pb::SafetyLabelMap::default())],
                Vec::new(),
            ),
            (
                "default entry in label map",
                vec![(
                    6,
                    vf_pb::SafetyLabelMap {
                        labels: HashMap::from([(0, vf_pb::SafetyLabel::default())]),
                    },
                )],
                Vec::new(),
            ),
            ("id zero", vec![(0, prod_shaped_label_map(0))], Vec::new()),
            (
                "id zero, empty label map",
                vec![(0, vf_pb::SafetyLabelMap::default())],
                Vec::new(),
            ),
            ("single", vec![(7, prod_shaped_label_map(7))], vec![8]),
            (
                "multi",
                (1..=50)
                    .map(|id| (id, prod_shaped_label_map(id)))
                    .chain([(51, vf_pb::SafetyLabelMap::default())])
                    .collect(),
                vec![52, 53],
            ),
        ];
        for (name, label_maps, failed_ids) in cases {
            let mut generated = HashMap::new();
            for (id, label_map) in label_maps {
                generated.insert(id, label_map);
            }
            let cached: Vec<_> = generated
                .iter()
                .map(|(&id, label_map)| (id, Arc::new(label_map.clone())))
                .collect();
            let encoded: Vec<_> = generated
                .iter()
                .map(|(&id, label_map)| (id, EncodedLabelMap::from_proto(label_map)))
                .collect();
            let generated_bytes = vf_pb::GetSafetyLabelsResponse {
                results: generated,
                failed_ids: failed_ids.clone(),
            }
            .encode_to_vec();
            let mut cached_bytes = Vec::new();
            GetSafetyLabelsBatch::from_parsed(cached, failed_ids.clone()).encode(&mut cached_bytes);
            assert_eq!(cached_bytes, generated_bytes, "{name} (parsed)");

            let mut encoded_bytes = Vec::new();
            GetSafetyLabelsBatch::from_encoded(encoded, failed_ids).encode(&mut encoded_bytes);
            assert_eq!(encoded_bytes, generated_bytes, "{name} (encoded)");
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
    fn batch_direct_encoder_matches_prost_across_randomized_edge_cases() {
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            fn next_usize(&mut self, bound: usize) -> usize {
                usize::try_from(self.next_u64() % u64::try_from(bound).unwrap()).unwrap()
            }
            fn bool(&mut self) -> bool {
                (self.next_u64() & 1) == 1
            }
            fn i64_edge(&mut self) -> i64 {
                match self.next_usize(8) {
                    0 => 0,
                    1 => 1,
                    2 => -1,
                    3 => i64::MIN,
                    4 => i64::MAX,
                    5 => 1i64 << 40,
                    _ => self.next_u64().cast_signed(),
                }
            }
            fn f64_edge(&mut self) -> f64 {
                match self.next_usize(10) {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 1.0,
                    3 => -1.0,
                    4 => f64::NAN,
                    5 => f64::from_bits(0x7ff8_0000_0000_0001),
                    6 => f64::INFINITY,
                    7 => f64::NEG_INFINITY,
                    8 => f64::MAX,
                    _ => f64::from(u32::try_from(self.next_usize(500)).unwrap()) / 100.0,
                }
            }
            fn string(&mut self, max_len: usize) -> String {
                const PARTS: &[&str] = &["a", "US", "DE", "_", "0", " ", "\u{00e9}", "\u{1f680}"];
                let len = self.next_usize(max_len + 1);
                let mut out = String::new();
                for _ in 0..len {
                    out.push_str(PARTS[self.next_usize(PARTS.len())]);
                }
                out
            }
        }

        const LABEL_TYPES: [i32; 6] = [0, 1, 5, 19, 42, -1];
        for case in 0..300u64 {
            let mut rng = SplitMix64(0x5a7e_1abe_1000_0000u64.wrapping_add(case));
            let n = rng.next_usize(8);
            let mut generated_map = HashMap::with_capacity(n);
            for _ in 0..n {
                let id = match rng.next_usize(6) {
                    0 => 0,
                    1 => u64::MAX,
                    _ => rng.next_u64() % 50,
                };
                if generated_map.contains_key(&id) {
                    continue;
                }
                let n_labels = rng.next_usize(4);
                let mut labels = HashMap::with_capacity(n_labels);
                for _ in 0..n_labels {
                    let lt = LABEL_TYPES[rng.next_usize(LABEL_TYPES.len())];
                    let src = match rng.next_usize(4) {
                        0 => None,
                        1 => Some(vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                            vf_pb::BotmakerAction {
                                rule_id: rng.i64_edge(),
                            },
                        )),
                        2 => Some(vf_pb::safety_label::SafetyLabelSource::ToolAction(
                            vf_pb::ToolAction {
                                agent_tool: i32::try_from(rng.next_u64() % 100).unwrap(),
                                actor_ldap: rng.string(6),
                            },
                        )),
                        _ => Some(
                            vf_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                                vf_pb::GrokAnnotationAction {
                                    source: i32::try_from(rng.next_u64() % 100).unwrap(),
                                },
                            ),
                        ),
                    };
                    let n_users = rng.next_usize(3);
                    let n_countries = rng.next_usize(3);
                    labels.insert(
                        lt,
                        vf_pb::SafetyLabel {
                            score: rng.bool().then(|| rng.f64_edge()),
                            applicable_users: (0..n_users).map(|_| rng.i64_edge()).collect(),
                            holdback_experiment: rng.bool().then(|| rng.bool()),
                            source: rng.bool().then(|| rng.string(8)),
                            created_at_msec: rng.bool().then(|| rng.i64_edge()),
                            expires_at_msec: rng.bool().then(|| rng.i64_edge()),
                            applicable_countries: (0..n_countries).map(|_| rng.string(3)).collect(),
                            safety_label_source: src,
                        },
                    );
                }
                generated_map.insert(id, vf_pb::SafetyLabelMap { labels });
            }
            let n_failed = rng.next_usize(5);
            let failed_ids: Vec<u64> = (0..n_failed)
                .map(|_| match rng.next_usize(5) {
                    0 => 0,
                    1 => u64::MAX,
                    _ => rng.next_u64(),
                })
                .collect();

            let direct_results: Vec<_> = generated_map
                .iter()
                .map(|(&id, map)| (id, Arc::new(map.clone())))
                .collect();
            let encoded_results: Vec<_> = generated_map
                .iter()
                .map(|(&id, map)| (id, EncodedLabelMap::from_proto(map)))
                .collect();
            let generated = vf_pb::GetSafetyLabelsResponse {
                results: generated_map.clone(),
                failed_ids: failed_ids.clone(),
            };
            let generated_bytes = generated.encode_to_vec();
            let mut direct_bytes = Vec::new();
            GetSafetyLabelsBatch::from_parsed(direct_results, failed_ids.clone())
                .encode(&mut direct_bytes);
            assert_eq!(direct_bytes, generated_bytes, "case {case} (parsed)");

            let mut encoded_bytes = Vec::new();
            GetSafetyLabelsBatch::from_encoded(encoded_results, failed_ids.clone())
                .encode(&mut encoded_bytes);
            assert_eq!(encoded_bytes, generated_bytes, "case {case} (encoded)");

            let decoded = vf_pb::GetSafetyLabelsResponse::decode(direct_bytes.as_slice()).unwrap();
            assert_eq!(decoded.failed_ids, failed_ids, "case {case}");
            assert_eq!(decoded.results.len(), generated_map.len(), "case {case}");
            for (id, exp_map) in &generated_map {
                let got_map = decoded.results.get(id).unwrap();
                assert_eq!(got_map.labels.len(), exp_map.labels.len(), "case {case}");
                for (lt, exp_label) in &exp_map.labels {
                    let got_label = got_map.labels.get(lt).unwrap();
                    assert!(
                        label_proto_eq_bits(got_label, exp_label),
                        "case {case} tweet {id} label {lt}"
                    );
                }
            }
        }
    }
}
