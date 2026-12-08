use std::fmt::Debug;

use thrift::OrderedFloat;
use xai_safety_label_store::types::encode_lkey;
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::tweet_safety_label::{
    AgentTool, BotMakerAction, BouncerAction, BrandSafetyAttributes, GarmCategory, GarmScore,
    GraphId, GrokAnnotationAction, GrokAnnotationSource, IASPostScore, PerspectivalUser,
    SafetyLabel, SafetyLabelMetadata, SafetyLabelSource, SafetyLabelType, SemanticCoreAction,
    StratoPredictionAction, StratoPredictionSource, StreamertailAction, ToolAction,
    TweetEntityAnnotation,
};

use crate::decode::{
    RawSafetyLabel, cached_value, decode_manhattan_mval, label_to_proto, raw_labels,
};
use crate::dragonfly::envelope::{Envelope, Fill, encode_entry};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn weighted(&mut self, num: usize, den: usize) -> bool {
        self.next_usize(den) < num
    }

    fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.next_usize(items.len())]
    }

    fn i64_edge(&mut self) -> i64 {
        match self.next_usize(7) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i64::MIN,
            4 => i64::MAX,
            5 => 1i64 << 40,
            _ => self.next_u64().cast_signed(),
        }
    }

    fn i32_edge(&mut self) -> i32 {
        match self.next_usize(7) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i32::MIN,
            4 => i32::MAX,
            5 => 4,
            _ => self.next_u64() as i32,
        }
    }

    fn f64_edge(&mut self) -> f64 {
        match self.next_usize(9) {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0,
            3 => -1.0,
            4 => f64::NAN,
            5 => f64::INFINITY,
            6 => f64::NEG_INFINITY,
            7 => f64::MAX,
            _ => (self.next_usize(500) as f64) / 100.0,
        }
    }

    fn string(&mut self, max_len: usize) -> String {
        const PARTS: &[&str] = &["a", "US", "DE", "_", "0", "\u{00e9}", "\u{1f525}"];
        let len = self.next_usize(max_len + 1);
        let mut out = String::new();
        for _ in 0..len {
            out.push_str(self.choose(PARTS));
        }
        out
    }

    fn bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        (0..len).map(|_| self.next_u64() as u8).collect()
    }
}

fn prop_cases(default_cases: usize) -> usize {
    std::env::var("VF_PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_cases)
}

fn prop_seed(name: &str) -> u64 {
    if let Ok(seed) = std::env::var("VF_PROPTEST_SEED")
        && let Ok(parsed) = seed.parse::<u64>()
    {
        return parsed;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn shrink_bytes(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    if bytes.is_empty() {
        return out;
    }
    out.push(Vec::new());
    if bytes.len() > 1 {
        let mid = bytes.len() / 2;
        out.push(bytes[..mid].to_vec());
        out.push(bytes[mid..].to_vec());
    }
    for i in 0..bytes.len() {
        let mut without = Vec::with_capacity(bytes.len() - 1);
        without.extend_from_slice(&bytes[..i]);
        without.extend_from_slice(&bytes[i + 1..]);
        out.push(without);
    }
    for i in 0..bytes.len() {
        if bytes[i] != 0 {
            let mut zeroed = bytes.to_vec();
            zeroed[i] = 0;
            out.push(zeroed);
        }
    }
    out
}

fn run_check<T>(check: &impl Fn(&T) -> Result<(), String>, input: &T) -> Result<(), String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(input))) {
        Ok(res) => res,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic");
            Err(format!("panicked: {msg}"))
        }
    }
}

fn check_prop<T: Clone + Debug>(
    name: &str,
    default_cases: usize,
    mut generate: impl FnMut(&mut Rng) -> T,
    shrink: impl Fn(&T) -> Vec<T>,
    check: impl Fn(&T) -> Result<(), String>,
) {
    let cases = prop_cases(default_cases);
    let base_seed = prop_seed(name);
    for case in 0..cases {
        let seed = base_seed.wrapping_add(case as u64);
        let mut rng = Rng::new(seed);
        let input = generate(&mut rng);
        if let Err(mut failure) = run_check(&check, &input) {
            let mut current = input;
            let mut steps = 0usize;
            for _ in 0..400 {
                let mut shrunk = false;
                for candidate in shrink(&current) {
                    if let Err(err) = run_check(&check, &candidate) {
                        current = candidate;
                        failure = err;
                        steps += 1;
                        shrunk = true;
                        break;
                    }
                }
                if !shrunk {
                    break;
                }
            }
            panic!(
                "property `{name}` failed on case {case}/{cases} (seed={seed}, shrunk {steps} steps)\n\
                 minimal input: {current:?}\n\
                 reason: {failure}"
            );
        }
    }
}

fn proto_eq_bits(a: &vf_pb::SafetyLabel, b: &vf_pb::SafetyLabel) -> bool {
    a.score.map(f64::to_bits) == b.score.map(f64::to_bits)
        && a.applicable_users == b.applicable_users
        && a.holdback_experiment == b.holdback_experiment
        && a.source == b.source
        && a.created_at_msec == b.created_at_msec
        && a.expires_at_msec == b.expires_at_msec
        && a.applicable_countries == b.applicable_countries
        && a.safety_label_source == b.safety_label_source
}

fn option_proto_eq_bits(a: Option<&vf_pb::SafetyLabel>, b: Option<&vf_pb::SafetyLabel>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => proto_eq_bits(x, y),
        (None, Some(_)) | (Some(_), None) => false,
    }
}

fn ref_decode_manhattan(bytes: &[u8], lt: SafetyLabelType) -> Option<vf_pb::SafetyLabel> {
    xai_x_thrift::deserialize_mval::<SafetyLabel>(bytes)
        .ok()
        .map(|label| label_to_proto(label, lt))
}

fn gen_safety_label(rng: &mut Rng) -> SafetyLabel {
    let safety_label_source = match rng.next_usize(8) {
        0 => None,
        1 => Some(SafetyLabelSource::ToolAction(ToolAction {
            agent_tool: *rng.choose(AgentTool::ENUM_VALUES),
            actor_ldap: rng.string(8),
        })),
        2 => Some(SafetyLabelSource::BotMakerAction(BotMakerAction {
            rule_id: rng.i64_edge(),
        })),
        3 => Some(SafetyLabelSource::StreamertailAction(StreamertailAction {
            graph_id: *rng.choose(GraphId::ENUM_VALUES),
        })),
        4 => Some(SafetyLabelSource::SemanticCoreAction(SemanticCoreAction {
            tweet_entity_annotation: TweetEntityAnnotation {
                group_id: rng.bool().then(|| rng.i64_edge()),
                domain_id: rng.i64_edge(),
                entity_id: rng.i64_edge(),
            },
        })),
        5 => Some(SafetyLabelSource::BouncerAction(BouncerAction {
            plan_entry_id: rng.bool().then(|| rng.i32_edge()),
            enrollment_id: rng.bool().then(|| rng.i64_edge()),
        })),
        6 => Some(SafetyLabelSource::StratoPredictionAction(
            StratoPredictionAction {
                strato_prediction_source: *rng.choose(StratoPredictionSource::ENUM_VALUES),
            },
        )),
        _ => Some(SafetyLabelSource::GrokAnnotationAction(
            GrokAnnotationAction {
                grok_annotation_source: *rng.choose(GrokAnnotationSource::ENUM_VALUES),
            },
        )),
    };
    let applicable_users = rng.bool().then(|| {
        let n = rng.next_usize(4);
        (0..n)
            .map(|_| PerspectivalUser {
                user_id: rng.i64_edge(),
            })
            .collect()
    });
    let applicable_countries = rng.bool().then(|| {
        let n = rng.next_usize(4);
        (0..n).map(|_| rng.string(4)).collect()
    });
    let label_metadata = rng.bool().then(|| {
        let attributes = rng.bool().then(|| {
            let ias_score = rng.bool().then(|| {
                let garm_scores = rng.bool().then(|| {
                    let n = rng.next_usize(4);
                    (0..n)
                        .map(|_| GarmScore {
                            garm_category: rng
                                .weighted(3, 4)
                                .then(|| GarmCategory(*rng.choose(&[-1, 0, 1, 2, 3, 4, 99]))),
                        })
                        .collect()
                });
                IASPostScore { garm_scores }
            });
            BrandSafetyAttributes { ias_score }
        });
        SafetyLabelMetadata { attributes }
    });
    SafetyLabel {
        score: rng.bool().then(|| OrderedFloat::from(rng.f64_edge())),
        applicable_users,
        holdback_experiment: rng.bool().then(|| rng.bool()),
        source: rng.bool().then(|| rng.string(12)),
        safety_label_source,
        created_at_msec: rng.bool().then(|| rng.i64_edge()),
        expires_at_msec: rng.bool().then(|| rng.i64_edge()),
        label_metadata,
        applicable_countries,
    }
}

#[derive(Clone, Debug)]
enum WireVal {
    Bool(u8),
    I08(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    Double(f64),
    Bytes(Vec<u8>),
    Uuid([u8; 16]),
    Struct(Vec<(i16, WireVal)>),
    List(u8, Vec<WireVal>),
    Set(u8, Vec<WireVal>),
    Map(u8, u8, Vec<(WireVal, WireVal)>),
}

impl WireVal {
    fn wire_type(&self) -> u8 {
        match self {
            Self::Bool(_) => 0x02,
            Self::I08(_) => 0x03,
            Self::Double(_) => 0x04,
            Self::I16(_) => 0x06,
            Self::I32(_) => 0x08,
            Self::I64(_) => 0x0a,
            Self::Bytes(_) => 0x0b,
            Self::Struct(_) => 0x0c,
            Self::Map(..) => 0x0d,
            Self::Set(..) => 0x0e,
            Self::List(..) => 0x0f,
            Self::Uuid(_) => 0x10,
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::Bool(b) => out.push(*b),
            Self::I08(v) => out.push(v.cast_unsigned()),
            Self::I16(v) => out.extend_from_slice(&v.to_be_bytes()),
            Self::I32(v) => out.extend_from_slice(&v.to_be_bytes()),
            Self::I64(v) => out.extend_from_slice(&v.to_be_bytes()),
            Self::Double(v) => out.extend_from_slice(&v.to_be_bytes()),
            Self::Bytes(b) => {
                out.extend_from_slice(&(b.len() as i32).to_be_bytes());
                out.extend_from_slice(b);
            }
            Self::Uuid(u) => out.extend_from_slice(u),
            Self::Struct(fields) => {
                for (id, val) in fields {
                    out.push(val.wire_type());
                    out.extend_from_slice(&id.to_be_bytes());
                    val.write(out);
                }
                out.push(0x00);
            }
            Self::List(et, items) | Self::Set(et, items) => {
                out.push(*et);
                out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                for item in items {
                    item.write(out);
                }
            }
            Self::Map(kt, vt, entries) => {
                out.push(*kt);
                out.push(*vt);
                out.extend_from_slice(&(entries.len() as i32).to_be_bytes());
                for (k, v) in entries {
                    k.write(out);
                    v.write(out);
                }
            }
        }
    }
}

fn gen_wire_val(rng: &mut Rng, depth: usize) -> WireVal {
    let max_kind = if depth == 0 { 8 } else { 12 };
    match rng.next_usize(max_kind) {
        0 => WireVal::Bool(*rng.choose(&[0, 1, 2, 0xff])),
        1 => WireVal::I08(rng.next_u64() as i8),
        2 => WireVal::I16(rng.next_u64() as i16),
        3 => WireVal::I32(rng.i32_edge()),
        4 => WireVal::I64(rng.i64_edge()),
        5 => WireVal::Double(rng.f64_edge()),
        6 => {
            if rng.weighted(1, 5) {
                WireVal::Bytes(vec![0xff, 0xfe, b'x'])
            } else {
                WireVal::Bytes(rng.string(6).into_bytes())
            }
        }
        7 => WireVal::Uuid([rng.next_u64() as u8; 16]),
        8 => {
            let n = rng.next_usize(4);
            let fields = (0..n)
                .map(|_| {
                    let id = *rng.choose(&[1i16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99]);
                    (id, gen_wire_val(rng, depth - 1))
                })
                .collect();
            WireVal::Struct(fields)
        }
        9 => {
            let n = rng.next_usize(3);
            let items: Vec<_> = (0..n).map(|_| WireVal::I32(rng.i32_edge())).collect();
            WireVal::List(0x08, items)
        }
        10 => {
            let n = rng.next_usize(3);
            let items: Vec<_> = (0..n).map(|_| WireVal::I64(rng.i64_edge())).collect();
            WireVal::Set(0x0a, items)
        }
        _ => {
            let n = rng.next_usize(3);
            let entries: Vec<_> = (0..n)
                .map(|_| (WireVal::I32(rng.i32_edge()), WireVal::I64(rng.i64_edge())))
                .collect();
            WireVal::Map(0x08, 0x0a, entries)
        }
    }
}

fn gen_label_field(rng: &mut Rng) -> (i16, WireVal) {
    let id = *rng.choose(&[1i16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 42]);
    if rng.weighted(1, 4) {
        return (id, gen_wire_val(rng, 2));
    }
    let val = match id {
        1 => WireVal::Double(rng.f64_edge()),
        2 => {
            let n = rng.next_usize(3);
            let users = (0..n)
                .map(|_| {
                    if rng.weighted(1, 5) {
                        WireVal::Struct(vec![])
                    } else {
                        WireVal::Struct(vec![(1, WireVal::I64(rng.i64_edge()))])
                    }
                })
                .collect();
            WireVal::List(0x0c, users)
        }
        3 => WireVal::Bool(*rng.choose(&[0, 1, 2, 0xff])),
        4 => {
            if rng.weighted(1, 5) {
                WireVal::Bytes(vec![0xff, 0xfe])
            } else {
                WireVal::Bytes(rng.string(6).into_bytes())
            }
        }
        6 => {
            let arm_count = rng.next_usize(3);
            let mut arms = Vec::with_capacity(arm_count);
            for _ in 0..arm_count {
                let arm_id = *rng.choose(&[1i16, 2, 3, 4, 5, 6, 7, 99]);
                let arm_val = match arm_id {
                    1 => WireVal::Struct(vec![
                        (1, WireVal::I32(rng.i32_edge())),
                        (2, WireVal::Bytes(rng.string(5).into_bytes())),
                    ]),
                    2 => WireVal::Struct(vec![(1, WireVal::I64(rng.i64_edge()))]),
                    3 | 6 | 7 => WireVal::Struct(vec![(1, WireVal::I32(rng.i32_edge()))]),
                    4 => WireVal::Struct(vec![(
                        1,
                        WireVal::Struct(vec![
                            (1, WireVal::I64(rng.i64_edge())),
                            (2, WireVal::I64(rng.i64_edge())),
                            (3, WireVal::I64(rng.i64_edge())),
                        ]),
                    )]),
                    5 => WireVal::Struct(vec![
                        (1, WireVal::I32(rng.i32_edge())),
                        (2, WireVal::I64(rng.i64_edge())),
                    ]),
                    _ => gen_wire_val(rng, 1),
                };
                arms.push((arm_id, arm_val));
            }
            WireVal::Struct(arms)
        }
        7 | 8 => WireVal::I64(rng.i64_edge()),
        9 => {
            let n = rng.next_usize(3);
            let scores = (0..n)
                .map(|_| {
                    if rng.weighted(1, 4) {
                        WireVal::Struct(vec![])
                    } else {
                        WireVal::Struct(vec![(
                            2,
                            WireVal::I32(*rng.choose(&[-1, 0, 1, 2, 3, 4, 9])),
                        )])
                    }
                })
                .collect();
            WireVal::Struct(vec![(
                4,
                WireVal::Struct(vec![(
                    1,
                    WireVal::Struct(vec![(2, WireVal::List(0x0c, scores))]),
                )]),
            )])
        }
        10 => {
            let n = rng.next_usize(3);
            let items = (0..n)
                .map(|_| WireVal::Bytes(rng.string(4).into_bytes()))
                .collect();
            WireVal::List(0x0b, items)
        }
        _ => gen_wire_val(rng, 1),
    };
    (id, val)
}

#[test]
fn manhattan_mval_direct_decoder_matches_generated_thrift_on_arbitrary_structs() {
    check_prop(
        "manhattan_mval_direct_decoder_matches_generated_thrift_on_arbitrary_structs",
        400,
        |rng| {
            let label = gen_safety_label(rng);
            let lt = if rng.bool() {
                SafetyLabelType::IAS_REVIEWED
            } else {
                SafetyLabelType::SPAM
            };
            let prefix_fields = rng.next_usize(4);
            let mut prefix = Vec::with_capacity(prefix_fields);
            for i in 0..prefix_fields {
                let id = *rng.choose(&[1i16, 2, 3, 5, 9]);
                prefix.push((id.wrapping_add(i as i16), gen_wire_val(rng, 1)));
            }
            let mut blob = Vec::new();
            for (id, val) in prefix {
                if id == 4 {
                    continue;
                }
                blob.push(val.wire_type());
                blob.extend_from_slice(&id.to_be_bytes());
                val.write(&mut blob);
            }
            let inner = crate::testing::mval(&label).unwrap();
            blob.extend_from_slice(&inner);
            (lt, blob)
        },
        |(lt, bytes)| shrink_bytes(bytes).into_iter().map(|b| (*lt, b)).collect(),
        |(lt, bytes)| {
            let actual = decode_manhattan_mval(bytes, *lt);
            let expected = ref_decode_manhattan(bytes, *lt);
            if !option_proto_eq_bits(actual.as_ref(), expected.as_ref()) {
                return Err(format!(
                    "mismatch for {lt:?} on {:02x?}:\n  actual:   {actual:?}\n  expected: {expected:?}",
                    bytes
                ));
            }
            Ok(())
        },
    );
}

#[test]
fn manhattan_mval_direct_decoder_matches_generated_thrift_on_arbitrary_wire_asts() {
    check_prop(
        "manhattan_mval_direct_decoder_matches_generated_thrift_on_arbitrary_wire_asts",
        600,
        |rng| {
            let lt = if rng.bool() {
                SafetyLabelType::IAS_REVIEWED
            } else {
                SafetyLabelType::SPAM
            };
            let prefix_n = rng.next_usize(3);
            let mut mval_fields = Vec::new();
            for _ in 0..prefix_n {
                let id = *rng.choose(&[1i16, 2, 3, 5, 6]);
                mval_fields.push((id, gen_wire_val(rng, 1)));
            }
            let field_n = rng.next_usize(6);
            let label_fields: Vec<_> = (0..field_n).map(|_| gen_label_field(rng)).collect();
            mval_fields.push((4, WireVal::Struct(label_fields)));
            let mut blob = Vec::new();
            WireVal::Struct(mval_fields).write(&mut blob);
            if rng.weighted(1, 12) {
                let depth = 61 + rng.next_usize(6);
                let mut nested = vec![0x0c, 0x00, 0x04, 0x0c, 0x00, 0x63];
                if rng.bool() {
                    nested.extend([0x0c, 0x00, 0x01].repeat(depth));
                    nested.extend(vec![0x00; depth + 3]);
                } else {
                    nested.extend([0x0f, 0x00, 0x00, 0x00, 0x01].repeat(depth));
                    nested.extend([0x0a, 0x00, 0x00, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 7]);
                    nested.extend([0x00, 0x00]);
                }
                blob = nested;
            }
            if rng.weighted(1, 5) && !blob.is_empty() {
                let cut = rng.next_usize(blob.len());
                blob.truncate(cut);
            } else if rng.weighted(1, 5) && !blob.is_empty() {
                let at = rng.next_usize(blob.len());
                blob[at] = *rng.choose(&[0x00, 0x01, 0x02, 0x05, 0x0b, 0x0c, 0x0f, 0x7f, 0xff]);
            }
            (lt, blob)
        },
        |(lt, bytes)| shrink_bytes(bytes).into_iter().map(|b| (*lt, b)).collect(),
        |(lt, bytes)| {
            let actual = decode_manhattan_mval(bytes, *lt);
            let expected = ref_decode_manhattan(bytes, *lt);
            if !option_proto_eq_bits(actual.as_ref(), expected.as_ref()) {
                return Err(format!(
                    "wire AST mismatch for {lt:?} on {:02x?}:\n  actual:   {actual:?}\n  expected: {expected:?}",
                    bytes
                ));
            }
            Ok(())
        },
    );
}

#[test]
fn decoders_never_panic_on_arbitrary_bytes_and_envelope_round_trips() {
    check_prop(
        "decoders_never_panic_on_arbitrary_bytes",
        500,
        |rng| rng.bytes(192),
        |bytes| shrink_bytes(bytes),
        |bytes| {
            for lt in [SafetyLabelType::SPAM, SafetyLabelType::IAS_REVIEWED] {
                let actual = decode_manhattan_mval(bytes, lt);
                let expected = ref_decode_manhattan(bytes, lt);
                if !option_proto_eq_bits(actual.as_ref(), expected.as_ref()) {
                    return Err(format!(
                        "raw byte mismatch for {lt:?} on {:02x?}:\n  actual:   {actual:?}\n  expected: {expected:?}",
                        bytes
                    ));
                }
            }
            let _ = cached_value(bytes);
            let _ = Envelope::decode(bytes);
            Ok(())
        },
    );

    check_prop(
        "cached_value_and_envelope_round_trip",
        200,
        |rng| {
            let count = rng.next_usize(5);
            let items: Vec<RawSafetyLabel> = (0..count)
                .map(|_| {
                    let lt = *rng.choose(&[
                        SafetyLabelType::SPAM,
                        SafetyLabelType::BOUNCE,
                        SafetyLabelType::NSFW_HIGH_PRECISION,
                        SafetyLabelType::IAS_REVIEWED,
                        SafetyLabelType::FOSNR_VIOLENT_SPEECH,
                    ]);
                    let mval = if rng.weighted(1, 6) {
                        rng.bytes(16)
                    } else {
                        crate::testing::mval(&gen_safety_label(rng)).unwrap()
                    };
                    RawSafetyLabel {
                        lkey: encode_lkey(lt),
                        mval,
                    }
                })
                .collect();
            let filled_at_ms = rng.next_u64() & ((1u64 << 50) - 1);
            (filled_at_ms, items)
        },
        |_| Vec::new(),
        |(filled_at_ms, items)| {
            let fill = Fill::new(*filled_at_ms);
            let expected =
                raw_labels(items).ok_or_else(|| "raw_labels panicked unexpectedly".to_owned())?;
            let encoded = encode_entry(fill, items.clone());
            let decoded = Envelope::decode(&encoded)
                .ok_or_else(|| "Envelope::decode returned None on valid entry".to_owned())?;
            let decoded_map = decoded.into_labels();
            if decoded_map.labels.len() != expected.labels.len() {
                return Err(format!(
                    "envelope label count mismatch: {} vs {}",
                    decoded_map.labels.len(),
                    expected.labels.len()
                ));
            }
            for (k, exp) in &expected.labels {
                let got = decoded_map
                    .labels
                    .get(k)
                    .ok_or_else(|| format!("missing label key {k}"))?;
                if !proto_eq_bits(got, exp) {
                    return Err(format!(
                        "label {k} mismatch:\n  got: {got:?}\n  exp: {exp:?}"
                    ));
                }
            }
            Ok(())
        },
    );
}
