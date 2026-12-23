use std::cell::RefCell;

use prost::bytes::BufMut;
use prost::encoding::{encode_key, encode_varint, encoded_len_varint, key_len, uint64, WireType};

use crate::encoded::EncodedLabelMap;
#[cfg(test)]
use xai_safety_label_store_proto as sls_pb;

const ENCODE_SCRATCH_RETAIN_LIMIT: usize = 256 * 1024;
const ENCODE_SCRATCH_SHRUNK_CAP: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("label store batch invariant violation: requested={requested} accounted={accounted}")]
pub(crate) struct AccountedMismatch {
    pub(crate) requested: usize,
    pub(crate) accounted: usize,
}

#[derive(Debug)]
pub(crate) struct GetSafetyLabelsBatch {
    results: Vec<(u64, Option<EncodedLabelMap>)>,
    failed_ids: Vec<u64>,
}

impl GetSafetyLabelsBatch {
    pub(crate) fn empty() -> Self {
        Self {
            results: Vec::new(),
            failed_ids: Vec::new(),
        }
    }

    pub(crate) fn new(results: Vec<(u64, Option<EncodedLabelMap>)>, failed_ids: Vec<u64>) -> Self {
        Self {
            results,
            failed_ids,
        }
    }

    pub(crate) fn results_len(&self) -> usize {
        self.results.len()
    }

    #[cfg(test)]
    pub(crate) fn result_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.results.iter().map(|(id, _)| *id)
    }

    #[cfg(test)]
    pub(crate) fn decoded_results(&self) -> Vec<(u64, sls_pb::SafetyLabelMap)> {
        self.results
            .iter()
            .map(|(id, payload)| {
                (
                    *id,
                    payload.as_ref().map_or_else(
                        sls_pb::SafetyLabelMap::default,
                        EncodedLabelMap::decode_proto,
                    ),
                )
            })
            .collect()
    }

    pub(crate) fn failed_ids(&self) -> &[u64] {
        &self.failed_ids
    }

    pub fn encode(&self, buf: &mut impl BufMut) {
        thread_local! {
            static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        SCRATCH.with(|cell| {
            let mut out = cell.borrow_mut();
            out.clear();
            let mut total_len = if self.failed_ids.is_empty() {
                0
            } else {
                uint64::encoded_len_packed(2, &self.failed_ids)
            };
            for (id, payload) in &self.results {
                let msg_len = payload.as_ref().map_or(0, |e| e.wire_bytes().len());
                let entry_len = map_entry_len(*id, msg_len);
                total_len += key_len(1) + encoded_len_varint(entry_len as u64) + entry_len;
            }
            out.reserve(total_len);
            for (id, payload) in &self.results {
                let wire = payload
                    .as_ref()
                    .map_or(&[][..], EncodedLabelMap::wire_bytes);
                write_map_entry(*id, wire, &mut out);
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
fn write_map_entry(id: u64, wire: &[u8], out: &mut Vec<u8>) {
    encode_key(1, WireType::LengthDelimited, out);
    encode_varint(map_entry_len(id, wire.len()) as u64, out);
    if id != 0 {
        uint64::encode(1, &id, out);
    }
    if !wire.is_empty() {
        encode_key(2, WireType::LengthDelimited, out);
        encode_varint(wire.len() as u64, out);
        out.extend_from_slice(wire);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use prost::Message;

    use super::*;

    fn prod_shaped_label_map(id: u64) -> sls_pb::SafetyLabelMap {
        let label_count = 3 + i32::try_from(id % 4).unwrap();
        sls_pb::SafetyLabelMap {
            labels: (0..label_count)
                .map(|i| {
                    let msec = (1_i64 << 40) + i64::from(i);
                    let label = sls_pb::SafetyLabel {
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
                            sls_pb::safety_label::SafetyLabelSource::BotmakerAction(
                                sls_pb::BotmakerAction { rule_id: msec },
                            ),
                        ),
                    };
                    (i * 7 + 1, label)
                })
                .collect(),
        }
    }

    #[test]
    fn batch_encodes_the_generated_bytes() {
        let cases = [
            ("empty", Vec::new(), Vec::new()),
            ("failed only", Vec::new(), vec![3, 1 << 40]),
            (
                "empty label map",
                vec![(5, sls_pb::SafetyLabelMap::default())],
                Vec::new(),
            ),
            (
                "default entry in label map",
                vec![(
                    6,
                    sls_pb::SafetyLabelMap {
                        labels: HashMap::from([(0, sls_pb::SafetyLabel::default())]),
                    },
                )],
                Vec::new(),
            ),
            ("id zero", vec![(0, prod_shaped_label_map(0))], Vec::new()),
            (
                "id zero, empty label map",
                vec![(0, sls_pb::SafetyLabelMap::default())],
                Vec::new(),
            ),
            ("single", vec![(7, prod_shaped_label_map(7))], vec![8]),
            (
                "multi",
                (1..=50)
                    .map(|id| (id, prod_shaped_label_map(id)))
                    .chain([(51, sls_pb::SafetyLabelMap::default())])
                    .collect(),
                vec![52, 53],
            ),
        ];
        for (name, label_maps, failed_ids) in cases {
            let mut generated = HashMap::new();
            for (id, label_map) in label_maps {
                generated.insert(id, label_map);
            }
            let encoded: Vec<_> = generated
                .iter()
                .map(|(&id, label_map)| (id, EncodedLabelMap::from_proto(label_map)))
                .collect();
            let generated_bytes = sls_pb::GetSafetyLabelsResponse {
                results: generated,
                failed_ids: failed_ids.clone(),
            }
            .encode_to_vec();

            let mut encoded_bytes = Vec::new();
            GetSafetyLabelsBatch::new(encoded, failed_ids).encode(&mut encoded_bytes);
            assert_eq!(encoded_bytes, generated_bytes, "{name}");
        }
    }

    fn label_proto_eq_bits(a: &sls_pb::SafetyLabel, b: &sls_pb::SafetyLabel) -> bool {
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
                        1 => Some(sls_pb::safety_label::SafetyLabelSource::BotmakerAction(
                            sls_pb::BotmakerAction {
                                rule_id: rng.i64_edge(),
                            },
                        )),
                        2 => Some(sls_pb::safety_label::SafetyLabelSource::ToolAction(
                            sls_pb::ToolAction {
                                agent_tool: i32::try_from(rng.next_u64() % 100).unwrap(),
                                actor_ldap: rng.string(6),
                            },
                        )),
                        _ => Some(
                            sls_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                                sls_pb::GrokAnnotationAction {
                                    source: i32::try_from(rng.next_u64() % 100).unwrap(),
                                },
                            ),
                        ),
                    };
                    let n_users = rng.next_usize(3);
                    let n_countries = rng.next_usize(3);
                    labels.insert(
                        lt,
                        sls_pb::SafetyLabel {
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
                generated_map.insert(id, sls_pb::SafetyLabelMap { labels });
            }
            let n_failed = rng.next_usize(5);
            let failed_ids: Vec<u64> = (0..n_failed)
                .map(|_| match rng.next_usize(5) {
                    0 => 0,
                    1 => u64::MAX,
                    _ => rng.next_u64(),
                })
                .collect();

            let encoded_results: Vec<_> = generated_map
                .iter()
                .map(|(&id, map)| (id, EncodedLabelMap::from_proto(map)))
                .collect();
            let generated = sls_pb::GetSafetyLabelsResponse {
                results: generated_map.clone(),
                failed_ids: failed_ids.clone(),
            };
            let generated_bytes = generated.encode_to_vec();

            let mut encoded_bytes = Vec::new();
            GetSafetyLabelsBatch::new(encoded_results, failed_ids.clone())
                .encode(&mut encoded_bytes);
            assert_eq!(encoded_bytes, generated_bytes, "case {case}");

            let decoded =
                sls_pb::GetSafetyLabelsResponse::decode(encoded_bytes.as_slice()).unwrap();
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
