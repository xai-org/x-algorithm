use std::collections::HashMap;
use std::fmt::{self, Debug};

use serde::de::{self, Deserializer, Visitor};
use serde::ser::{self, Serializer};
use thrift::OrderedFloat;
use thrift::protocol::{
    TBinaryOutputProtocol, TFieldIdentifier, TListIdentifier, TMapIdentifier, TOutputProtocol,
    TType,
};
use xai_x_thrift::tweet_safety_label::{
    AgentTool, BotMakerAction, BouncerAction, BrandSafetyAttributes, GarmCategory, GarmScore,
    GraphId, GrokAnnotationAction, GrokAnnotationSource, IASPostScore, PerspectivalUser,
    SafetyLabel, SafetyLabelMetadata, SafetyLabelSource, SafetyLabelType, SemanticCoreAction,
    StratoPredictionAction, StratoPredictionSource, StreamertailAction, ToolAction,
    TweetEntityAnnotation,
};

use crate::mval_safety_label_map::decode_mval;
use crate::types::{
    SafetyLabelMap, decode_lkey_bytes, encode_lkey, encode_pkey, idl_enum_values, is_placeholder,
    label_meta, label_type_from_ident, label_type_from_strato_name, safety_label_metas,
    serde_label_type, snake_to_pascal, strato_name,
};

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

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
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

    fn i32_edge(&mut self) -> i32 {
        match self.next_usize(7) {
            0 => 0,
            1 => 1,
            2 => -1,
            3 => i32::MIN,
            4 => i32::MAX,
            _ => self.next_u64() as i32,
        }
    }

    fn f64_edge(&mut self) -> f64 {
        match self.next_usize(11) {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0,
            3 => -1.0,
            4 => 0.5,
            5 => f64::MIN_POSITIVE,
            6 => f64::MAX,
            7 => f64::NAN,
            8 => f64::INFINITY,
            9 => f64::NEG_INFINITY,
            _ => (self.next_usize(1000) as f64) / 100.0 - 5.0,
        }
    }

    fn string(&mut self, max_len: usize) -> String {
        const ALPHABET: &[&str] = &[
            "a",
            "Z",
            "0",
            "_",
            "-",
            "/",
            "US",
            "DE",
            "\u{00e9}",
            "\u{1f680}",
        ];
        let len = self.next_usize(max_len + 1);
        let mut out = String::new();
        for _ in 0..len {
            out.push_str(self.choose(ALPHABET));
        }
        out
    }

    fn bytes(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.next_usize(max_len + 1);
        (0..len).map(|_| self.next_u64() as u8).collect()
    }
}

fn prop_cases(default_cases: usize) -> usize {
    std::env::var("SLS_PROPTEST_CASES")
        .or_else(|_| std::env::var("VF_PROPTEST_CASES"))
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_cases)
}

fn prop_seed(name: &str) -> u64 {
    if let Ok(seed) =
        std::env::var("SLS_PROPTEST_SEED").or_else(|_| std::env::var("VF_PROPTEST_SEED"))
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
            for _ in 0..300 {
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

const fn java_hash(s: &str) -> i16 {
    let mut bytes = s.as_bytes();
    let mut h: i32 = 0;
    while let [byte, rest @ ..] = bytes {
        h = h.wrapping_mul(31).wrapping_add(*byte as i32);
        bytes = rest;
    }
    (h & 0xffff) as i16
}

fn enum_names(name: &str) -> Vec<(String, i32)> {
    idl_enum_values(name)
        .map(|(ident, value)| (snake_to_pascal(ident), value))
        .collect()
}

struct V3Writer<'a> {
    proto: TBinaryOutputProtocol<&'a mut Vec<u8>>,
}

impl V3Writer<'_> {
    fn field(&mut self, field_type: TType, id: i16) {
        let field = TFieldIdentifier::new::<Option<String>, String, i16>(None, field_type, id);
        self.proto.write_field_begin(&field).unwrap();
    }

    fn stop(&mut self) {
        self.proto.write_field_stop().unwrap();
    }

    fn some(&mut self, id: i16, field_type: TType, write: impl FnOnce(&mut Self)) {
        self.field(TType::Struct, id);
        self.field(field_type, java_hash("Some"));
        write(self);
        self.stop();
    }

    fn none(&mut self, id: i16) {
        self.field(TType::Struct, id);
        self.field(TType::Void, java_hash("None"));
        self.stop();
    }

    fn i64(&mut self, value: i64) {
        self.proto.write_i64(value ^ i64::MIN).unwrap();
    }

    fn i32(&mut self, value: i32) {
        self.proto.write_i32(value ^ i32::MIN).unwrap();
    }

    fn key(&mut self, name: &str) {
        self.field(TType::Void, java_hash(name));
        self.stop();
    }

    fn enum_value(&mut self, id: i16, name: &str) {
        self.field(TType::Struct, id);
        self.key(name);
    }

    fn string(&mut self, id: i16, value: &str) {
        self.field(TType::String, id);
        self.proto.write_string(value).unwrap();
    }

    fn list(&mut self, id: i16, element_type: TType, len: i32, write: impl FnOnce(&mut Self)) {
        self.some(id, TType::List, |w| {
            let list = TListIdentifier::new(element_type, len);
            w.proto.write_list_begin(&list).unwrap();
            write(w);
        });
    }
}

#[derive(Clone, Debug)]
struct GeneratedEntry {
    strato_name: String,
    expected_type: Option<SafetyLabelType>,
    label: SafetyLabel,
    bool_wire_byte: u8,
    emit_explicit_nones: bool,
    extra_unknown_fields: bool,
    field_order: [u8; 9],
    reverse_subfields: bool,
}

#[derive(Clone, Debug)]
struct GeneratedMap {
    is_none: bool,
    prefix_unknown_mval_fields: bool,
    prefix_unknown_v3_fields: bool,
    entries: Vec<GeneratedEntry>,
}

fn gen_source(
    rng: &mut Rng,
    agent_tools: &[(String, i32)],
    graph_ids: &[(String, i32)],
    strato_sources: &[(String, i32)],
    grok_sources: &[(String, i32)],
) -> Option<SafetyLabelSource> {
    match rng.next_usize(8) {
        0 => None,
        1 => Some(SafetyLabelSource::ToolAction(ToolAction {
            agent_tool: AgentTool(rng.choose(agent_tools).1),
            actor_ldap: rng.string(8),
        })),
        2 => Some(SafetyLabelSource::BotMakerAction(BotMakerAction {
            rule_id: rng.i64_edge(),
        })),
        3 => Some(SafetyLabelSource::StreamertailAction(StreamertailAction {
            graph_id: GraphId(rng.choose(graph_ids).1),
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
                strato_prediction_source: StratoPredictionSource(rng.choose(strato_sources).1),
            },
        )),
        _ => Some(SafetyLabelSource::GrokAnnotationAction(
            GrokAnnotationAction {
                grok_annotation_source: GrokAnnotationSource(rng.choose(grok_sources).1),
            },
        )),
    }
}

fn gen_map(
    rng: &mut Rng,
    agent_tools: &[(String, i32)],
    graph_ids: &[(String, i32)],
    strato_sources: &[(String, i32)],
    grok_sources: &[(String, i32)],
    garm_categories: &[(String, i32)],
) -> GeneratedMap {
    let metas = safety_label_metas();
    if rng.weighted(1, 10) {
        return GeneratedMap {
            is_none: true,
            prefix_unknown_mval_fields: rng.bool(),
            prefix_unknown_v3_fields: rng.bool(),
            entries: Vec::new(),
        };
    }
    let count = rng.next_usize(6);
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let (strato_name, expected_type) = if rng.weighted(1, 8) {
            ("UnknownFutureLabelType".to_owned(), None)
        } else {
            let meta = rng.choose(metas);
            (meta.strato_name.to_owned(), Some(meta.label_type))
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
        let label_metadata = rng.weighted(1, 3).then(|| {
            let attributes = rng.bool().then(|| {
                let ias_score = rng.bool().then(|| {
                    let garm_scores = rng.bool().then(|| {
                        let n = rng.next_usize(4);
                        (0..n)
                            .map(|_| GarmScore {
                                garm_category: rng
                                    .weighted(3, 4)
                                    .then(|| GarmCategory(rng.choose(garm_categories).1)),
                            })
                            .collect()
                    });
                    IASPostScore { garm_scores }
                });
                BrandSafetyAttributes { ias_score }
            });
            SafetyLabelMetadata { attributes }
        });
        let holdback_experiment = rng.bool().then(|| rng.bool());
        let bool_wire_byte = match holdback_experiment {
            Some(true) => *rng.choose(&[1u8, 2, 42, 0xff]),
            Some(false) | None => 0,
        };
        let mut field_order = [0u8, 1, 2, 3, 4, 5, 6, 7, 8];
        rng.shuffle(&mut field_order);
        entries.push(GeneratedEntry {
            strato_name,
            expected_type,
            label: SafetyLabel {
                score: rng.bool().then(|| OrderedFloat::from(rng.f64_edge())),
                applicable_users,
                holdback_experiment,
                source: rng.bool().then(|| rng.string(10)),
                safety_label_source: gen_source(
                    rng,
                    agent_tools,
                    graph_ids,
                    strato_sources,
                    grok_sources,
                ),
                created_at_msec: rng.bool().then(|| rng.i64_edge()),
                expires_at_msec: rng.bool().then(|| rng.i64_edge()),
                label_metadata,
                applicable_countries,
            },
            bool_wire_byte,
            emit_explicit_nones: rng.bool(),
            extra_unknown_fields: rng.bool(),
            field_order,
            reverse_subfields: rng.bool(),
        });
    }
    GeneratedMap {
        is_none: false,
        prefix_unknown_mval_fields: rng.bool(),
        prefix_unknown_v3_fields: rng.bool(),
        entries,
    }
}

fn find_enum_name(table: &[(String, i32)], value: i32) -> &str {
    &table.iter().find(|(_, v)| *v == value).unwrap().0
}

fn write_unknown_strato_fields(w: &mut V3Writer<'_>, tag_prefix: &str) {
    w.none(java_hash(&format!("{tag_prefix}None")));
    w.field(TType::String, java_hash(&format!("{tag_prefix}Str")));
    w.proto.write_string("skipme").unwrap();
    w.field(TType::Map, java_hash(&format!("{tag_prefix}Map")));
    w.proto
        .write_map_begin(&TMapIdentifier::new(TType::String, TType::I64, 1))
        .unwrap();
    w.proto.write_string("k").unwrap();
    w.i64(7);
    w.field(TType::List, java_hash(&format!("{tag_prefix}List")));
    w.proto
        .write_list_begin(&TListIdentifier::new(TType::I16, 2))
        .unwrap();
    w.proto.write_i16(1).unwrap();
    w.proto.write_i16(-2).unwrap();
}

fn encode_generated_map(
    map: &GeneratedMap,
    agent_tools: &[(String, i32)],
    graph_ids: &[(String, i32)],
    strato_sources: &[(String, i32)],
    grok_sources: &[(String, i32)],
    garm_categories: &[(String, i32)],
) -> (Vec<u8>, SafetyLabelMap) {
    let mut bytes = Vec::new();
    let w = &mut V3Writer {
        proto: TBinaryOutputProtocol::new(&mut bytes, false),
    };
    if map.prefix_unknown_mval_fields {
        w.field(TType::I32, 1);
        w.proto.write_i32(42).unwrap();
        w.field(TType::String, 2);
        w.proto.write_string("prefix").unwrap();
        w.field(TType::Uuid, 5);
        w.proto.transport.extend_from_slice(&[0x5a; 16]);
    }
    w.field(TType::Struct, 3);
    if map.prefix_unknown_v3_fields {
        w.field(TType::I64, java_hash("extraV3Field"));
        w.i64(99);
        w.field(TType::Set, java_hash("extraV3Set"));
        w.proto
            .write_list_begin(&TListIdentifier::new(TType::Bool, 2))
            .unwrap();
        w.proto.transport.extend_from_slice(&[0, 1]);
    }
    w.field(TType::Struct, java_hash("labels"));
    if map.is_none {
        w.field(TType::Void, java_hash("None"));
        w.stop();
        w.stop();
        w.stop();
        return (bytes, HashMap::new());
    }
    w.field(TType::Map, java_hash("Some"));
    w.proto
        .write_map_begin(&TMapIdentifier::new(
            TType::Struct,
            TType::Struct,
            map.entries.len() as i32,
        ))
        .unwrap();
    let mut expected = HashMap::new();
    for entry in &map.entries {
        w.key(&entry.strato_name);
        if entry.extra_unknown_fields {
            write_unknown_strato_fields(w, "unknownHead");
        }
        let label = &entry.label;
        for &slot in &entry.field_order {
            match slot {
                0 => match label.score {
                    Some(score) => w.some(java_hash("score"), TType::Double, |w| {
                        w.proto.write_double(score.into_inner()).unwrap();
                    }),
                    None if entry.emit_explicit_nones => w.none(java_hash("score")),
                    None => {}
                },
                1 => match label.holdback_experiment {
                    Some(_) => w.some(java_hash("holdbackExperiment"), TType::Bool, |w| {
                        w.proto.transport.push(entry.bool_wire_byte);
                    }),
                    None if entry.emit_explicit_nones => w.none(java_hash("holdbackExperiment")),
                    None => {}
                },
                2 => match &label.source {
                    Some(source) => w.some(java_hash("source"), TType::String, |w| {
                        w.proto.write_string(source).unwrap();
                    }),
                    None if entry.emit_explicit_nones => w.none(java_hash("source")),
                    None => {}
                },
                3 => match label.created_at_msec {
                    Some(ts) => w.some(java_hash("createdAtMsec"), TType::I64, |w| w.i64(ts)),
                    None if entry.emit_explicit_nones => w.none(java_hash("createdAtMsec")),
                    None => {}
                },
                4 => match label.expires_at_msec {
                    Some(ts) => w.some(java_hash("expiresAtMsec"), TType::I64, |w| w.i64(ts)),
                    None if entry.emit_explicit_nones => w.none(java_hash("expiresAtMsec")),
                    None => {}
                },
                5 => match &label.applicable_users {
                    Some(users) => {
                        w.list(
                            java_hash("applicableUsers"),
                            TType::Struct,
                            users.len() as i32,
                            |w| {
                                for user in users {
                                    if entry.extra_unknown_fields {
                                        w.field(TType::I32, java_hash("extraUserField"));
                                        w.i32(7);
                                    }
                                    w.field(TType::I64, java_hash("userId"));
                                    w.i64(user.user_id);
                                    w.stop();
                                }
                            },
                        );
                    }
                    None if entry.emit_explicit_nones => w.none(java_hash("applicableUsers")),
                    None => {}
                },
                6 => match &label.applicable_countries {
                    Some(countries) => {
                        w.list(
                            java_hash("applicableCountries"),
                            TType::String,
                            countries.len() as i32,
                            |w| {
                                for country in countries {
                                    w.proto.write_string(country).unwrap();
                                }
                            },
                        );
                    }
                    None if entry.emit_explicit_nones => w.none(java_hash("applicableCountries")),
                    None => {}
                },
                7 => match &label.safety_label_source {
                    Some(source) => {
                        w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
                            match source {
                                SafetyLabelSource::ToolAction(a) => {
                                    w.field(TType::Struct, java_hash("ToolAction"));
                                    if entry.reverse_subfields {
                                        w.string(java_hash("actorLdap"), &a.actor_ldap);
                                        w.enum_value(
                                            java_hash("agentTool"),
                                            find_enum_name(agent_tools, a.agent_tool.0),
                                        );
                                    } else {
                                        w.enum_value(
                                            java_hash("agentTool"),
                                            find_enum_name(agent_tools, a.agent_tool.0),
                                        );
                                        w.string(java_hash("actorLdap"), &a.actor_ldap);
                                    }
                                    w.stop();
                                }
                                SafetyLabelSource::BotMakerAction(a) => {
                                    w.field(TType::Struct, java_hash("BotMakerAction"));
                                    w.field(TType::I64, java_hash("ruleId"));
                                    w.i64(a.rule_id);
                                    w.stop();
                                }
                                SafetyLabelSource::StreamertailAction(a) => {
                                    w.field(TType::Struct, java_hash("StreamertailAction"));
                                    w.enum_value(
                                        java_hash("graphId"),
                                        find_enum_name(graph_ids, a.graph_id.0),
                                    );
                                    w.stop();
                                }
                                SafetyLabelSource::SemanticCoreAction(a) => {
                                    w.field(TType::Struct, java_hash("SemanticCoreAction"));
                                    w.field(TType::Struct, java_hash("tweetEntityAnnotation"));
                                    if entry.reverse_subfields {
                                        w.field(TType::I64, java_hash("entityId"));
                                        w.i64(a.tweet_entity_annotation.entity_id);
                                        w.field(TType::I64, java_hash("domainId"));
                                        w.i64(a.tweet_entity_annotation.domain_id);
                                        if let Some(group_id) = a.tweet_entity_annotation.group_id {
                                            w.field(TType::I64, java_hash("groupId"));
                                            w.i64(group_id);
                                        }
                                    } else {
                                        if let Some(group_id) = a.tweet_entity_annotation.group_id {
                                            w.field(TType::I64, java_hash("groupId"));
                                            w.i64(group_id);
                                        }
                                        w.field(TType::I64, java_hash("domainId"));
                                        w.i64(a.tweet_entity_annotation.domain_id);
                                        w.field(TType::I64, java_hash("entityId"));
                                        w.i64(a.tweet_entity_annotation.entity_id);
                                    }
                                    w.stop();
                                    w.stop();
                                }
                                SafetyLabelSource::BouncerAction(a) => {
                                    w.field(TType::Struct, java_hash("BouncerAction"));
                                    let emit_plan = |w: &mut V3Writer<'_>| match a.plan_entry_id {
                                        Some(id) => {
                                            w.some(java_hash("planEntryId"), TType::I32, |w| {
                                                w.i32(id);
                                            });
                                        }
                                        None if entry.emit_explicit_nones => {
                                            w.none(java_hash("planEntryId"));
                                        }
                                        None => {}
                                    };
                                    let emit_enroll = |w: &mut V3Writer<'_>| match a.enrollment_id {
                                        Some(id) => {
                                            w.some(java_hash("enrollmentId"), TType::I64, |w| {
                                                w.i64(id);
                                            });
                                        }
                                        None if entry.emit_explicit_nones => {
                                            w.none(java_hash("enrollmentId"));
                                        }
                                        None => {}
                                    };
                                    if entry.reverse_subfields {
                                        emit_enroll(w);
                                        emit_plan(w);
                                    } else {
                                        emit_plan(w);
                                        emit_enroll(w);
                                    }
                                    w.stop();
                                }
                                SafetyLabelSource::StratoPredictionAction(a) => {
                                    w.field(TType::Struct, java_hash("StratoPredictionAction"));
                                    w.enum_value(
                                        java_hash("stratoPredictionSource"),
                                        find_enum_name(
                                            strato_sources,
                                            a.strato_prediction_source.0,
                                        ),
                                    );
                                    w.stop();
                                }
                                SafetyLabelSource::GrokAnnotationAction(a) => {
                                    w.field(TType::Struct, java_hash("GrokAnnotationAction"));
                                    w.enum_value(
                                        java_hash("grokAnnotationSource"),
                                        find_enum_name(grok_sources, a.grok_annotation_source.0),
                                    );
                                    w.stop();
                                }
                            }
                            w.stop();
                        });
                    }
                    None if entry.emit_explicit_nones => w.none(java_hash("safetyLabelSource")),
                    None => {}
                },
                _ => match &label.label_metadata {
                    Some(metadata) => {
                        w.some(java_hash("labelMetadata"), TType::Struct, |w| {
                            if entry.extra_unknown_fields {
                                w.none(java_hash("unknownMetaField"));
                            }
                            match &metadata.attributes {
                                Some(attrs) => {
                                    w.some(java_hash("attributes"), TType::Struct, |w| {
                                        if let Some(ias) = &attrs.ias_score {
                                            w.field(TType::Struct, java_hash("IasScore"));
                                            match &ias.garm_scores {
                                                Some(scores) => {
                                                    w.list(
                                                        java_hash("garmScores"),
                                                        TType::Struct,
                                                        scores.len() as i32,
                                                        |w| {
                                                            for score in scores {
                                                                if entry.extra_unknown_fields {
                                                                    w.enum_value(
                                                                        java_hash("garmType"),
                                                                        "Adult",
                                                                    );
                                                                }
                                                                if let Some(cat) =
                                                                    score.garm_category
                                                                {
                                                                    w.enum_value(
                                                                        java_hash("garmCategory"),
                                                                        find_enum_name(
                                                                            garm_categories,
                                                                            cat.0,
                                                                        ),
                                                                    );
                                                                }
                                                                w.stop();
                                                            }
                                                        },
                                                    );
                                                }
                                                None if entry.emit_explicit_nones => {
                                                    w.none(java_hash("garmScores"));
                                                }
                                                None => {}
                                            }
                                            w.stop();
                                        }
                                        w.stop();
                                    });
                                }
                                None if entry.emit_explicit_nones => {
                                    w.none(java_hash("attributes"));
                                }
                                None => {}
                            }
                            w.stop();
                        });
                    }
                    None if entry.emit_explicit_nones => w.none(java_hash("labelMetadata")),
                    None => {}
                },
            }
        }
        if entry.extra_unknown_fields {
            write_unknown_strato_fields(w, "unknownTail");
        }
        w.stop();

        if let Some(lt) = entry.expected_type {
            expected.insert(lt, entry.label.clone());
        }
    }
    w.stop();
    w.stop();
    w.stop();
    (bytes, expected)
}

fn shrink_generated_map(map: &GeneratedMap) -> Vec<GeneratedMap> {
    let mut out = Vec::new();
    if map.entries.len() > 1 {
        for i in 0..map.entries.len() {
            let mut shrunk = map.clone();
            shrunk.entries.remove(i);
            out.push(shrunk);
        }
    }
    if map.prefix_unknown_mval_fields {
        let mut shrunk = map.clone();
        shrunk.prefix_unknown_mval_fields = false;
        out.push(shrunk);
    }
    if map.prefix_unknown_v3_fields {
        let mut shrunk = map.clone();
        shrunk.prefix_unknown_v3_fields = false;
        out.push(shrunk);
    }
    for i in 0..map.entries.len() {
        let e = &map.entries[i];
        if e.extra_unknown_fields {
            let mut shrunk = map.clone();
            shrunk.entries[i].extra_unknown_fields = false;
            out.push(shrunk);
        }
        if e.emit_explicit_nones {
            let mut shrunk = map.clone();
            shrunk.entries[i].emit_explicit_nones = false;
            out.push(shrunk);
        }
        if e.reverse_subfields {
            let mut shrunk = map.clone();
            shrunk.entries[i].reverse_subfields = false;
            out.push(shrunk);
        }
    }
    out
}

fn label_eq_bits(a: &SafetyLabel, b: &SafetyLabel) -> bool {
    a.score.map(|s| s.into_inner().to_bits()) == b.score.map(|s| s.into_inner().to_bits())
        && a.applicable_users == b.applicable_users
        && a.holdback_experiment == b.holdback_experiment
        && a.source == b.source
        && a.safety_label_source == b.safety_label_source
        && a.created_at_msec == b.created_at_msec
        && a.expires_at_msec == b.expires_at_msec
        && a.label_metadata == b.label_metadata
        && a.applicable_countries == b.applicable_countries
}

fn map_eq_bits(a: &SafetyLabelMap, b: &SafetyLabelMap) -> bool {
    a.len() == b.len()
        && a.iter()
            .all(|(k, v)| b.get(k).is_some_and(|bv| label_eq_bits(v, bv)))
}

#[test]
fn mval_v3_round_trips_generated_safety_label_maps() {
    let agent_tools = enum_names("AgentTool");
    let graph_ids = enum_names("GraphId");
    let strato_sources = enum_names("StratoPredictionSource");
    let grok_sources = enum_names("GrokAnnotationSource");
    let garm_categories = enum_names("GarmCategory");

    check_prop(
        "mval_v3_round_trips_generated_safety_label_maps",
        300,
        |rng| {
            gen_map(
                rng,
                &agent_tools,
                &graph_ids,
                &strato_sources,
                &grok_sources,
                &garm_categories,
            )
        },
        shrink_generated_map,
        |map| {
            let (bytes, expected) = encode_generated_map(
                map,
                &agent_tools,
                &graph_ids,
                &strato_sources,
                &grok_sources,
                &garm_categories,
            );
            let actual = decode_mval(&bytes)
                .ok_or_else(|| format!("decode_mval returned None on {} bytes", bytes.len()))?;
            if !map_eq_bits(&actual, &expected) {
                return Err(format!(
                    "decoded mismatch:\n  actual:   {actual:?}\n  expected: {expected:?}"
                ));
            }
            for (lt, label) in &actual {
                let mut mval = vec![0x0c, 0x00, 0x04];
                mval.extend(
                    xai_x_thrift::serialize_binary(label)
                        .map_err(|e| format!("serialize_binary failed for {lt:?}: {e}"))?,
                );
                mval.push(0x00);
                let thrift_decoded: SafetyLabel = xai_x_thrift::deserialize_mval(&mval)
                    .map_err(|e| format!("deserialize_mval failed for {lt:?}: {e}"))?;
                let mut normalized_actual = label.clone();
                if let Some(SafetyLabelSource::SemanticCoreAction(ref mut a)) =
                    normalized_actual.safety_label_source
                    && a.tweet_entity_annotation.group_id.is_none()
                {
                    a.tweet_entity_annotation.group_id = Some(0);
                }
                if !label_eq_bits(&normalized_actual, &thrift_decoded) {
                    return Err(format!(
                        "cross-codec mismatch for {lt:?}:\n  strato: {normalized_actual:?}\n  thrift: {thrift_decoded:?}"
                    ));
                }
            }
            Ok(())
        },
    );
}

#[test]
fn mval_v3_truncation_at_every_offset_never_panics() {
    let agent_tools = enum_names("AgentTool");
    let graph_ids = enum_names("GraphId");
    let strato_sources = enum_names("StratoPredictionSource");
    let grok_sources = enum_names("GrokAnnotationSource");
    let garm_categories = enum_names("GarmCategory");

    check_prop(
        "mval_v3_truncation_at_every_offset_never_panics",
        80,
        |rng| {
            gen_map(
                rng,
                &agent_tools,
                &graph_ids,
                &strato_sources,
                &grok_sources,
                &garm_categories,
            )
        },
        shrink_generated_map,
        |map| {
            let (bytes, _) = encode_generated_map(
                map,
                &agent_tools,
                &graph_ids,
                &strato_sources,
                &grok_sources,
                &garm_categories,
            );
            for end in 0..=bytes.len() {
                let _ = decode_mval(&bytes[..end]);
            }
            Ok(())
        },
    );
}

fn write_hostile_wire_val(rng: &mut Rng, out: &mut Vec<u8>, depth: usize) -> u8 {
    let kind = if depth == 0 {
        rng.next_usize(9)
    } else {
        rng.next_usize(15)
    };
    match kind {
        0 => 0x01,
        1 => {
            out.push(*rng.choose(&[0, 1, 2, 0xff]));
            0x02
        }
        2 => {
            out.push(rng.next_u64() as u8);
            0x03
        }
        3 => {
            out.extend_from_slice(&rng.f64_edge().to_be_bytes());
            0x04
        }
        4 => {
            out.extend_from_slice(&(rng.next_u64() as i16).to_be_bytes());
            0x06
        }
        5 => {
            out.extend_from_slice(&rng.i32_edge().to_be_bytes());
            0x08
        }
        6 => {
            out.extend_from_slice(&rng.i64_edge().to_be_bytes());
            0x0a
        }
        7 => {
            if rng.weighted(1, 5) {
                let bad_len: i32 = *rng.choose(&[-1, i32::MIN, 100 * 1024 * 1024 + 1, i32::MAX]);
                out.extend_from_slice(&bad_len.to_be_bytes());
            } else if rng.weighted(1, 4) {
                let b = [0xffu8, 0xfe, b'z'];
                out.extend_from_slice(&(b.len() as i32).to_be_bytes());
                out.extend_from_slice(&b);
            } else {
                let s = rng.string(6);
                out.extend_from_slice(&(s.len() as i32).to_be_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            0x0b
        }
        8 => {
            out.extend_from_slice(&[rng.next_u64() as u8; 16]);
            0x10
        }
        9 => {
            let n = rng.next_usize(4);
            let known_tags = [
                java_hash("Some"),
                java_hash("None"),
                java_hash("score"),
                java_hash("source"),
                java_hash("holdbackExperiment"),
                java_hash("createdAtMsec"),
                java_hash("expiresAtMsec"),
                java_hash("safetyLabelSource"),
                java_hash("applicableUsers"),
                java_hash("applicableCountries"),
                java_hash("labelMetadata"),
                java_hash("attributes"),
                java_hash("IasScore"),
                java_hash("garmScores"),
                java_hash("garmCategory"),
                java_hash("ToolAction"),
                java_hash("BotMakerAction"),
                java_hash("BouncerAction"),
                java_hash("SemanticCoreAction"),
                java_hash("userId"),
                java_hash("ruleId"),
                99,
            ];
            for _ in 0..n {
                let mut val_bytes = Vec::new();
                let t = write_hostile_wire_val(rng, &mut val_bytes, depth - 1);
                let tag = *rng.choose(&known_tags);
                out.push(t);
                out.extend_from_slice(&tag.to_be_bytes());
                out.extend_from_slice(&val_bytes);
            }
            out.push(0x00);
            0x0c
        }
        10 => {
            let count: i32 = *rng.choose(&[0, 1, 100_000_000, 50_000_000, i32::MAX, -1, i32::MIN]);
            out.push(0x01);
            out.extend_from_slice(&count.to_be_bytes());
            if rng.bool() { 0x0f } else { 0x0e }
        }
        11 => {
            let kt = *rng.choose(&[0x00u8, 0x01, 0x05, 0x08, 0x0b, 0x0c, 0x0f, 0x10, 0xff]);
            let vt = *rng.choose(&[0x00u8, 0x01, 0x05, 0x08, 0x0b, 0x0c, 0x0f, 0x10, 0xff]);
            let count: i32 = *rng.choose(&[0, 1, 2, 50_000_000, 100_000_000, -1, i32::MAX]);
            out.push(kt);
            out.push(vt);
            out.extend_from_slice(&count.to_be_bytes());
            0x0d
        }
        12 => {
            let nest = 60 + rng.next_usize(9);
            if rng.bool() {
                for _ in 0..nest {
                    out.extend_from_slice(&[0x0c, 0x00, 0x01]);
                }
                out.extend(std::iter::repeat_n(0x00u8, nest + 1));
                0x0c
            } else {
                for _ in 0..nest {
                    out.extend_from_slice(&[0x0f, 0x00, 0x00, 0x00, 0x01]);
                }
                out.extend_from_slice(&[0x08, 0x00, 0x00, 0x00, 0x01, 0, 0, 0, 1]);
                0x0f
            }
        }
        13 => {
            let n = rng.next_usize(4);
            out.push(0x08);
            out.extend_from_slice(&(n as i32).to_be_bytes());
            for _ in 0..n {
                out.extend_from_slice(&rng.i32_edge().to_be_bytes());
            }
            0x0f
        }
        _ => *rng.choose(&[0x00, 0x05, 0x07, 0x09, 0x11, 0x7f, 0xff]),
    }
}

#[test]
fn mval_v3_adversarial_wire_asts_never_panic_oom_or_spin() {
    check_prop(
        "mval_v3_adversarial_wire_asts_never_panic_oom_or_spin",
        400,
        |rng| {
            let mut blob = Vec::new();
            if rng.bool() {
                let mut val = Vec::new();
                let t = write_hostile_wire_val(rng, &mut val, 2);
                blob.push(t);
                blob.extend_from_slice(&1i16.to_be_bytes());
                blob.extend_from_slice(&val);
            }
            blob.extend_from_slice(&[0x0c, 0x00, 0x03]);
            if rng.bool() {
                let mut val = Vec::new();
                let t = write_hostile_wire_val(rng, &mut val, 2);
                blob.push(t);
                blob.extend_from_slice(&java_hash("preLabels").to_be_bytes());
                blob.extend_from_slice(&val);
            }
            blob.push(0x0c);
            blob.extend_from_slice(&java_hash("labels").to_be_bytes());
            blob.push(0x0d);
            blob.extend_from_slice(&java_hash("Some").to_be_bytes());
            let entries = 1 + rng.next_usize(2);
            blob.push(0x0c);
            blob.push(0x0c);
            blob.extend_from_slice(&(entries as i32).to_be_bytes());
            for _ in 0..entries {
                blob.push(0x01);
                let tag = if rng.bool() {
                    java_hash("Spam")
                } else {
                    java_hash("IasReviewed")
                };
                blob.extend_from_slice(&tag.to_be_bytes());
                blob.push(0x00);
                let mut body = Vec::new();
                let _ = write_hostile_wire_val(rng, &mut body, 3);
                blob.extend_from_slice(&body);
            }
            blob.extend_from_slice(&[0x00, 0x00, 0x00]);
            blob
        },
        |bytes| shrink_bytes(bytes),
        |bytes| {
            let _ = decode_mval(bytes);
            Ok(())
        },
    );
}

#[test]
fn mval_v3_mistyped_strato_option_fields_preserve_sibling_fields() {
    #[derive(Clone, Debug)]
    struct MistypedCase {
        target_field: &'static str,
        wrong_type_kind: u8,
        score: f64,
        created_at: i64,
    }

    const TARGETS: &[&str] = &[
        "safetyLabelSource",
        "applicableUsers",
        "applicableCountries",
        "labelMetadata",
    ];

    check_prop(
        "mval_v3_mistyped_strato_option_fields_preserve_sibling_fields",
        250,
        |rng| MistypedCase {
            target_field: rng.choose(TARGETS),
            wrong_type_kind: rng.next_usize(6) as u8,
            score: rng.f64_edge(),
            created_at: rng.i64_edge(),
        },
        |_| Vec::new(),
        |case| {
            let mut bytes = Vec::new();
            let w = &mut V3Writer {
                proto: TBinaryOutputProtocol::new(&mut bytes, false),
            };
            w.field(TType::Struct, 3);
            w.field(TType::Struct, java_hash("labels"));
            w.field(TType::Map, java_hash("Some"));
            w.proto
                .write_map_begin(&TMapIdentifier::new(TType::Struct, TType::Struct, 1))
                .unwrap();
            w.key("Spam");

            let tag = java_hash(case.target_field);
            match case.wrong_type_kind {
                0 => {
                    w.string(tag, "not-an-option");
                }
                1 => {
                    w.some(tag, TType::I64, |w| w.i64(42));
                }
                2 => {
                    w.list(tag, TType::Void, 100_000_000, |_| {});
                }
                3 => {
                    w.list(tag, TType::I32, 2, |w| {
                        w.i32(1);
                        w.i32(2);
                    });
                }
                4 => {
                    w.some(tag, TType::Void, |_| {});
                }
                _ => {
                    w.some(tag, TType::Struct, |w| {
                        w.string(java_hash("FutureVariant"), "x");
                        w.stop();
                    });
                }
            }
            w.some(java_hash("score"), TType::Double, |w| {
                w.proto.write_double(case.score).unwrap();
            });
            w.some(java_hash("createdAtMsec"), TType::I64, |w| {
                w.i64(case.created_at);
            });
            w.stop();
            w.stop();
            w.stop();
            w.stop();

            let decoded = decode_mval(&bytes)
                .ok_or_else(|| format!("decode_mval returned None for {case:?}"))?;
            let spam = decoded
                .get(&SafetyLabelType::SPAM)
                .ok_or_else(|| "missing SPAM label".to_owned())?;
            if spam.score.map(|s| s.into_inner().to_bits()) != Some(case.score.to_bits()) {
                return Err(format!(
                    "sibling score lost: got {:?}, expected {}",
                    spam.score, case.score
                ));
            }
            if spam.created_at_msec != Some(case.created_at) {
                return Err(format!(
                    "sibling created_at_msec lost: got {:?}, expected {}",
                    spam.created_at_msec, case.created_at
                ));
            }
            Ok(())
        },
    );
}

#[test]
fn mval_v3_never_panics_on_arbitrary_or_mutated_bytes() {
    let agent_tools = enum_names("AgentTool");
    let graph_ids = enum_names("GraphId");
    let strato_sources = enum_names("StratoPredictionSource");
    let grok_sources = enum_names("GrokAnnotationSource");
    let garm_categories = enum_names("GarmCategory");

    check_prop(
        "mval_v3_never_panics_on_arbitrary_or_mutated_bytes",
        500,
        |rng| {
            if rng.bool() {
                return rng.bytes(256);
            }
            let map = gen_map(
                rng,
                &agent_tools,
                &graph_ids,
                &strato_sources,
                &grok_sources,
                &garm_categories,
            );
            let (mut bytes, _) = encode_generated_map(
                &map,
                &agent_tools,
                &graph_ids,
                &strato_sources,
                &grok_sources,
                &garm_categories,
            );
            let mutations = 1 + rng.next_usize(4);
            for _ in 0..mutations {
                if bytes.is_empty() {
                    break;
                }
                match rng.next_usize(3) {
                    0 => {
                        let at = rng.next_usize(bytes.len());
                        bytes[at] = rng.next_u64() as u8;
                    }
                    1 => {
                        let cut = rng.next_usize(bytes.len());
                        bytes.truncate(cut);
                    }
                    _ => {
                        let at = rng.next_usize(bytes.len());
                        bytes.insert(at, rng.next_u64() as u8);
                    }
                }
            }
            bytes
        },
        |bytes| shrink_bytes(bytes),
        |bytes| {
            let _ = decode_mval(bytes);
            Ok(())
        },
    );
}

#[derive(Debug)]
struct SerdeErr(String);

impl fmt::Display for SerdeErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SerdeErr {}

impl ser::Error for SerdeErr {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl de::Error for SerdeErr {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct I32Ser;

impl Serializer for I32Ser {
    type Ok = i32;
    type Error = SerdeErr;
    type SerializeSeq = ser::Impossible<i32, SerdeErr>;
    type SerializeTuple = ser::Impossible<i32, SerdeErr>;
    type SerializeTupleStruct = ser::Impossible<i32, SerdeErr>;
    type SerializeTupleVariant = ser::Impossible<i32, SerdeErr>;
    type SerializeMap = ser::Impossible<i32, SerdeErr>;
    type SerializeStruct = ser::Impossible<i32, SerdeErr>;
    type SerializeStructVariant = ser::Impossible<i32, SerdeErr>;

    fn serialize_i32(self, v: i32) -> Result<i32, SerdeErr> {
        Ok(v)
    }
    fn serialize_bool(self, _: bool) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_i8(self, _: i8) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_i16(self, _: i16) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_i64(self, _: i64) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_u8(self, _: u8) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_u16(self, _: u16) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_u32(self, _: u32) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_u64(self, _: u64) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_f32(self, _: f32) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_f64(self, _: f64) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_char(self, _: char) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_str(self, _: &str) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_none(self) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_some<T: ?Sized + serde::Serialize>(self, _: &T) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_unit(self) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<i32, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, SerdeErr> {
        Err(SerdeErr("expected i32".into()))
    }
}

struct I32De(i32);

impl<'de> Deserializer<'de> for I32De {
    type Error = SerdeErr;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i32(self.0)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

#[test]
fn pkey_lkey_serde_and_type_lookups_preserve_invariants() {
    check_prop(
        "pkey_lkey_serde_and_type_lookups_preserve_invariants",
        500,
        |rng| {
            (
                rng.i64_edge(),
                rng.i64_edge(),
                rng.i32_edge(),
                rng.i32_edge(),
            )
        },
        |_| Vec::new(),
        |&(a64, b64, a32, b32)| {
            let ea = encode_pkey(a64);
            let eb = encode_pkey(b64);
            if a64.cmp(&b64) != ea.cmp(&eb) {
                return Err(format!("pkey order mismatch for {a64} vs {b64}"));
            }
            let decoded_a64 = i64::from_be_bytes(ea) ^ i64::MIN;
            if decoded_a64 != a64 {
                return Err(format!("pkey round-trip mismatch: {a64} -> {decoded_a64}"));
            }
            let la = SafetyLabelType::from(a32);
            let lb = SafetyLabelType::from(b32);
            let ela = encode_lkey(la);
            let elb = encode_lkey(lb);
            if a32.cmp(&b32) != ela.cmp(&elb) {
                return Err(format!("lkey order mismatch for {a32} vs {b32}"));
            }
            if decode_lkey_bytes(ela) != la {
                return Err(format!("lkey round-trip mismatch for {a32}"));
            }
            let wire = serde_label_type::serialize(&la, I32Ser)
                .map_err(|e| format!("serde serialize failed: {e}"))?;
            if wire != a32 {
                return Err(format!("serde wire mismatch: {wire} != {a32}"));
            }
            let rt = serde_label_type::deserialize(I32De(wire))
                .map_err(|e| format!("serde deserialize failed: {e}"))?;
            if rt != la {
                return Err(format!("serde round-trip mismatch: {rt:?} != {la:?}"));
            }
            if let Some(meta) = label_meta(la) {
                if label_type_from_ident(meta.ident) != Some(la)
                    || label_type_from_strato_name(meta.strato_name) != Some(la)
                    || strato_name(la) != Some(meta.strato_name)
                    || is_placeholder(meta.ident, a32)
                {
                    return Err(format!("lookup table inconsistency for {meta:?}"));
                }
            } else if strato_name(la).is_some() {
                return Err(format!(
                    "strato_name present when label_meta is None for {la:?}"
                ));
            }
            Ok(())
        },
    );
}
