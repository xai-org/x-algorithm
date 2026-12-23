use std::collections::{BTreeMap, BTreeSet, HashMap};

use thrift::protocol::{
    TBinaryOutputProtocol, TFieldIdentifier, TListIdentifier, TMapIdentifier, TOutputProtocol,
    TType,
};
use thrift::OrderedFloat;
use xai_x_thrift::tweet_safety_label::{
    ActionType, AgentTool, BotMakerAction, BouncerAction, BrandSafetyAttributes, GarmCategory,
    GarmScore, GraphId, GrokAnnotationAction, GrokAnnotationSource, IASPostScore, PerspectivalUser,
    SafetyLabel, SafetyLabelMetadata, SafetyLabelSource, SafetyLabelType, SemanticCoreAction,
    StratoPredictionAction, StratoPredictionSource, StreamertailAction, ToolAction,
    TweetEntityAnnotation,
};

use crate::mval_safety_label_map::decode_mval;
use crate::types::{
    idl_enum_values, is_placeholder, label_meta, label_type_from_ident,
    label_type_from_strato_name, safety_label_metas, snake_to_pascal, strato_name,
};

const THRIFT_IDL: &str = include_str!("../../xai-x-thrift/thrift/tweet_safety_label.thrift");
const GENERATED_RS: &str = include_str!("../../xai-x-thrift/src/generated/tweet_safety_label.rs");

const fn java_hash(s: &str) -> i16 {
    let mut bytes = s.as_bytes();
    let mut h: i32 = 0;
    while let [byte, rest @ ..] = bytes {
        h = h.wrapping_mul(31).wrapping_add(*byte as i32);
        bytes = rest;
    }
    (h & 0xffff) as i16
}

fn generated_enum_consts(type_name: &str) -> HashMap<&'static str, i32> {
    let prefix = format!(": {type_name} = {type_name}(");
    GENERATED_RS
        .lines()
        .filter_map(|line| {
            let (ident, rest) = line
                .trim()
                .strip_prefix("pub const ")?
                .split_once(&prefix)?;
            Some((ident, rest.strip_suffix(");")?.parse::<i32>().ok()?))
        })
        .collect()
}

fn idl_type_names(keyword: &str) -> BTreeSet<&'static str> {
    let prefix = format!("{keyword} ");
    THRIFT_IDL
        .lines()
        .filter_map(|line| {
            let trimmed = line.split_once("//").map_or(line, |(c, _)| c).trim();
            let rest = trimmed.strip_prefix(&prefix)?;
            let name = rest.split(|c: char| c.is_whitespace() || c == '{').next()?;
            (!name.is_empty()).then_some(name)
        })
        .collect()
}

fn idl_fields(keyword: &str, name: &str) -> BTreeMap<i16, &'static str> {
    let header = format!("{keyword} {name} {{");
    let Some((_, after)) = THRIFT_IDL.split_once(&header) else {
        panic!("tweet_safety_label.thrift has no {keyword} {name}");
    };
    let Some((body, _)) = after.split_once('}') else {
        panic!("{keyword} {name} is unclosed");
    };
    body.lines()
        .map(|line| line.split_once("//").map_or(line, |(c, _)| c).trim())
        .filter(|line| !line.is_empty())
        .map(|line| {
            let (id_str, rest) = line
                .split_once(':')
                .unwrap_or_else(|| panic!("{keyword} {name} line {line:?} has no field id"));
            let id: i16 = id_str.trim().parse().unwrap();
            let field_name = rest
                .trim_end_matches([',', ';'])
                .split_whitespace()
                .last()
                .unwrap();
            (id, field_name)
        })
        .collect()
}

fn generated_values() -> HashMap<&'static str, i32> {
    let generated = generated_enum_consts("SafetyLabelType");
    assert_eq!(
        generated.len(),
        SafetyLabelType::ENUM_VALUES.len(),
        "every generated SafetyLabelType constant reads"
    );
    generated
}

fn assert_no_hash_collisions<'a>(scope: &str, names: impl IntoIterator<Item = &'a str>) {
    let mut seen: HashMap<i16, &'a str> = HashMap::new();
    for name in names {
        let tag = java_hash(name);
        if let Some(prev) = seen.insert(tag, name) {
            panic!("Strato tag collision in {scope}: {prev:?} and {name:?} both hash to {tag}");
        }
    }
}

struct DriftV3Writer<'a> {
    proto: TBinaryOutputProtocol<&'a mut Vec<u8>>,
}

impl DriftV3Writer<'_> {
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

    fn key(&mut self, name: &str) {
        self.field(TType::Void, java_hash(name));
        self.stop();
    }

    fn enum_value(&mut self, id: i16, name: &str) {
        self.field(TType::Struct, id);
        self.key(name);
    }

    fn i64(&mut self, value: i64) {
        self.proto.write_i64(value ^ i64::MIN).unwrap();
    }

    fn i32(&mut self, value: i32) {
        self.proto.write_i32(value ^ i32::MIN).unwrap();
    }
}

fn encode_single_label(
    label_strato_name: &str,
    write_fields: impl FnOnce(&mut DriftV3Writer<'_>),
) -> Vec<u8> {
    let mut bytes = Vec::new();
    let w = &mut DriftV3Writer {
        proto: TBinaryOutputProtocol::new(&mut bytes, false),
    };
    w.field(TType::Struct, 3);
    w.field(TType::Struct, java_hash("labels"));
    w.field(TType::Map, java_hash("Some"));
    w.proto
        .write_map_begin(&TMapIdentifier::new(TType::Struct, TType::Struct, 1))
        .unwrap();
    w.key(label_strato_name);
    write_fields(w);
    w.stop();
    w.stop();
    w.stop();
    w.stop();
    bytes
}

#[test]
fn every_thrift_label_is_mapped_or_a_placeholder() {
    for (ident, value) in generated_values() {
        let label_type = SafetyLabelType::from(value);
        if is_placeholder(ident, value) {
            assert_eq!(
                label_meta(label_type),
                None,
                "placeholder {ident} is mapped"
            );
            continue;
        }
        let meta = label_meta(label_type).unwrap_or_else(|| panic!("{ident} is not mapped"));
        assert_eq!(meta.ident, ident);
        assert_eq!(label_type_from_ident(ident), Some(label_type), "{ident}");
        assert_eq!(
            label_type_from_strato_name(&snake_to_pascal(ident)),
            Some(label_type),
            "{ident}"
        );
    }
}

#[test]
fn parsed_inventory_matches_generated_enum() {
    assert_eq!(
        idl_enum_values("SafetyLabelType").collect::<HashMap<_, _>>(),
        generated_values(),
        "parsed inventory differs from generated SafetyLabelType"
    );
}

#[test]
fn every_idl_enum_matches_generated_constants_and_enum_values() {
    let expected_enums = BTreeSet::from([
        "SafetyLabelType",
        "AgentTool",
        "GraphId",
        "StratoPredictionSource",
        "GrokAnnotationSource",
        "GarmCategory",
        "ActionType",
    ]);
    assert_eq!(
        idl_type_names("enum"),
        expected_enums,
        "new or removed enum in tweet_safety_label.thrift; update drift checks and decoders"
    );

    fn check_enum<E: Copy + Into<i32> + std::fmt::Debug>(name: &str, enum_values: &[E]) {
        let idl: HashMap<&str, i32> = idl_enum_values(name).collect();
        let generated = generated_enum_consts(name);
        assert_eq!(
            generated.len(),
            enum_values.len(),
            "{name}: generated const count != ENUM_VALUES.len()"
        );
        assert_eq!(
            idl.len(),
            enum_values.len(),
            "{name}: IDL value count != ENUM_VALUES.len()"
        );
        let idl_vals: BTreeSet<i32> = idl.values().copied().collect();
        let gen_vals: BTreeSet<i32> = generated.values().copied().collect();
        let ev_vals: BTreeSet<i32> = enum_values.iter().map(|v| (*v).into()).collect();
        assert_eq!(idl_vals, gen_vals, "{name}: IDL values != generated consts");
        assert_eq!(gen_vals, ev_vals, "{name}: generated consts != ENUM_VALUES");
        assert_eq!(
            idl_vals.len(),
            idl.len(),
            "{name}: duplicate numeric enum values"
        );

        let pascal_names: Vec<String> = idl.keys().map(|ident| snake_to_pascal(ident)).collect();
        assert_no_hash_collisions(name, pascal_names.iter().map(String::as_str));
    }

    check_enum("SafetyLabelType", SafetyLabelType::ENUM_VALUES);
    check_enum("AgentTool", AgentTool::ENUM_VALUES);
    check_enum("GraphId", GraphId::ENUM_VALUES);
    check_enum(
        "StratoPredictionSource",
        StratoPredictionSource::ENUM_VALUES,
    );
    check_enum("GrokAnnotationSource", GrokAnnotationSource::ENUM_VALUES);
    check_enum("GarmCategory", GarmCategory::ENUM_VALUES);
    check_enum("ActionType", ActionType::ENUM_VALUES);
}

#[test]
fn every_idl_struct_and_union_field_is_pinned() {
    let expected_structs = BTreeSet::from([
        "ToolAction",
        "BotMakerAction",
        "StreamertailAction",
        "TweetEntityAnnotation",
        "SemanticCoreAction",
        "BouncerAction",
        "StratoPredictionAction",
        "GrokAnnotationAction",
        "GarmScore",
        "IASPostScore",
        "BrandSafetyAttributes",
        "SafetyLabelMetadata",
        "PerspectivalUser",
        "SafetyLabel",
        "SafetyLabelMap",
        "TweetSafetyLabelEvent",
    ]);
    assert_eq!(
        idl_type_names("struct"),
        expected_structs,
        "new or removed struct in tweet_safety_label.thrift; update drift checks and decoders"
    );
    assert_eq!(
        idl_type_names("union"),
        BTreeSet::from(["SafetyLabelSource"]),
        "new or removed union in tweet_safety_label.thrift; update drift checks and decoders"
    );

    let expected_struct_fields: &[(&str, &[(i16, &str)])] = &[
        ("ToolAction", &[(1, "agentTool"), (2, "actorLdap")]),
        ("BotMakerAction", &[(1, "ruleId")]),
        ("StreamertailAction", &[(1, "graphId")]),
        (
            "TweetEntityAnnotation",
            &[(1, "groupId"), (2, "domainId"), (3, "entityId")],
        ),
        ("SemanticCoreAction", &[(1, "tweetEntityAnnotation")]),
        ("BouncerAction", &[(1, "planEntryId"), (2, "enrollmentId")]),
        ("StratoPredictionAction", &[(1, "stratoPredictionSource")]),
        ("GrokAnnotationAction", &[(1, "grokAnnotationSource")]),
        ("GarmScore", &[(2, "garmCategory")]),
        ("IASPostScore", &[(2, "garmScores")]),
        ("BrandSafetyAttributes", &[(1, "iasScore")]),
        ("SafetyLabelMetadata", &[(4, "attributes")]),
        ("PerspectivalUser", &[(1, "user_id")]),
        (
            "SafetyLabel",
            &[
                (1, "score"),
                (2, "applicable_users"),
                (3, "holdback_experiment"),
                (4, "source"),
                (6, "safetyLabelSource"),
                (7, "created_at_msec"),
                (8, "expires_at_msec"),
                (9, "label_metadata"),
                (10, "applicable_countries"),
            ],
        ),
        ("SafetyLabelMap", &[(1, "labels")]),
        (
            "TweetSafetyLabelEvent",
            &[
                (1, "tweetId"),
                (2, "labelType"),
                (3, "actionType"),
                (4, "label"),
                (5, "timestampMs"),
            ],
        ),
    ];
    for &(struct_name, fields) in expected_struct_fields {
        let actual = idl_fields("struct", struct_name);
        let expected: BTreeMap<i16, &str> = fields.iter().copied().collect();
        assert_eq!(
            actual, expected,
            "struct {struct_name} fields drifted from pinned decoder schema"
        );
    }

    let source_arms = idl_fields("union", "SafetyLabelSource");
    let expected_arms = BTreeMap::from([
        (1, "toolAction"),
        (2, "botMakerAction"),
        (3, "streamertailAction"),
        (4, "semanticCoreAction"),
        (5, "bouncerAction"),
        (6, "stratoPredictionAction"),
        (7, "grokAnnotationAction"),
    ]);
    assert_eq!(
        source_arms, expected_arms,
        "union SafetyLabelSource arms drifted from pinned decoder schema"
    );

    assert_no_hash_collisions("Option", ["Some", "None"]);
    assert_no_hash_collisions(
        "SafetyLabel",
        [
            "score",
            "applicableUsers",
            "holdbackExperiment",
            "source",
            "safetyLabelSource",
            "createdAtMsec",
            "expiresAtMsec",
            "labelMetadata",
            "applicableCountries",
        ],
    );
    assert_no_hash_collisions(
        "SafetyLabelSource",
        [
            "ToolAction",
            "BotMakerAction",
            "StreamertailAction",
            "SemanticCoreAction",
            "BouncerAction",
            "StratoPredictionAction",
            "GrokAnnotationAction",
        ],
    );
    assert_no_hash_collisions("ToolAction", ["agentTool", "actorLdap"]);
    assert_no_hash_collisions("TweetEntityAnnotation", ["groupId", "domainId", "entityId"]);
    assert_no_hash_collisions("BouncerAction", ["planEntryId", "enrollmentId"]);
}

#[test]
fn mapped_labels_fixture_is_bijective_with_safety_label_metas() {
    let fixture: BTreeSet<(&str, i32, &str)> = include_str!("../tests/fixtures/mapped_labels.txt")
        .lines()
        .map(|line| {
            let [ident, value, name] = line.split(' ').collect::<Vec<_>>()[..] else {
                panic!("expected IDENT value StratoName in {line:?}");
            };
            (ident, value.parse::<i32>().unwrap(), name)
        })
        .collect();
    let metas: BTreeSet<(&str, i32, &str)> = safety_label_metas()
        .iter()
        .map(|m| (m.ident, i32::from(m.label_type), m.strato_name))
        .collect();
    assert_eq!(
        fixture, metas,
        "tests/fixtures/mapped_labels.txt drifted from safety_label_metas()"
    );
}

#[test]
fn every_mapped_label_and_enum_variant_round_trips_through_decode_mval() {
    for meta in safety_label_metas() {
        assert_eq!(strato_name(meta.label_type), Some(meta.strato_name));
        let blob = encode_single_label(meta.strato_name, |w| {
            w.some(java_hash("score"), TType::Double, |w| {
                w.proto.write_double(0.5).unwrap();
            });
        });
        let decoded = decode_mval(&blob).unwrap_or_else(|| panic!("failed on {}", meta.ident));
        assert_eq!(decoded.len(), 1, "{}", meta.ident);
        assert_eq!(
            decoded.get(&meta.label_type).and_then(|l| l.score),
            Some(OrderedFloat::from(0.5)),
            "{}",
            meta.ident
        );
    }

    for (ident, value) in generated_values() {
        if !is_placeholder(ident, value) {
            continue;
        }
        let blob = encode_single_label(&snake_to_pascal(ident), |_| {});
        let decoded = decode_mval(&blob).unwrap();
        assert!(decoded.is_empty(), "placeholder {ident} should be dropped");
    }

    for (ident, value) in idl_enum_values("AgentTool") {
        let name = snake_to_pascal(ident);
        let blob = encode_single_label("Spam", |w| {
            w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
                w.field(TType::Struct, java_hash("ToolAction"));
                w.enum_value(java_hash("agentTool"), &name);
                w.field(TType::String, java_hash("actorLdap"));
                w.proto.write_string("actor").unwrap();
                w.stop();
                w.stop();
            });
        });
        let decoded = decode_mval(&blob).unwrap();
        assert_eq!(
            decoded[&SafetyLabelType::SPAM].safety_label_source,
            Some(SafetyLabelSource::ToolAction(ToolAction {
                agent_tool: AgentTool(value),
                actor_ldap: "actor".to_owned(),
            })),
            "AgentTool::{ident}"
        );
    }

    for (ident, value) in idl_enum_values("GraphId") {
        let name = snake_to_pascal(ident);
        let blob = encode_single_label("Spam", |w| {
            w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
                w.field(TType::Struct, java_hash("StreamertailAction"));
                w.enum_value(java_hash("graphId"), &name);
                w.stop();
                w.stop();
            });
        });
        let decoded = decode_mval(&blob).unwrap();
        assert_eq!(
            decoded[&SafetyLabelType::SPAM].safety_label_source,
            Some(SafetyLabelSource::StreamertailAction(StreamertailAction {
                graph_id: GraphId(value),
            })),
            "GraphId::{ident}"
        );
    }

    for (ident, value) in idl_enum_values("StratoPredictionSource") {
        let name = snake_to_pascal(ident);
        let blob = encode_single_label("Spam", |w| {
            w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
                w.field(TType::Struct, java_hash("StratoPredictionAction"));
                w.enum_value(java_hash("stratoPredictionSource"), &name);
                w.stop();
                w.stop();
            });
        });
        let decoded = decode_mval(&blob).unwrap();
        assert_eq!(
            decoded[&SafetyLabelType::SPAM].safety_label_source,
            Some(SafetyLabelSource::StratoPredictionAction(
                StratoPredictionAction {
                    strato_prediction_source: StratoPredictionSource(value),
                }
            )),
            "StratoPredictionSource::{ident}"
        );
    }

    for (ident, value) in idl_enum_values("GrokAnnotationSource") {
        let name = snake_to_pascal(ident);
        let blob = encode_single_label("Spam", |w| {
            w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
                w.field(TType::Struct, java_hash("GrokAnnotationAction"));
                w.enum_value(java_hash("grokAnnotationSource"), &name);
                w.stop();
                w.stop();
            });
        });
        let decoded = decode_mval(&blob).unwrap();
        assert_eq!(
            decoded[&SafetyLabelType::SPAM].safety_label_source,
            Some(SafetyLabelSource::GrokAnnotationAction(
                GrokAnnotationAction {
                    grok_annotation_source: GrokAnnotationSource(value),
                }
            )),
            "GrokAnnotationSource::{ident}"
        );
    }

    for (ident, value) in idl_enum_values("GarmCategory") {
        let name = snake_to_pascal(ident);
        let blob = encode_single_label("IasReviewed", |w| {
            w.some(java_hash("labelMetadata"), TType::Struct, |w| {
                w.some(java_hash("attributes"), TType::Struct, |w| {
                    w.field(TType::Struct, java_hash("IasScore"));
                    w.some(java_hash("garmScores"), TType::List, |w| {
                        w.proto
                            .write_list_begin(&TListIdentifier::new(TType::Struct, 1))
                            .unwrap();
                        w.enum_value(java_hash("garmCategory"), &name);
                        w.stop();
                    });
                    w.stop();
                    w.stop();
                });
                w.stop();
            });
        });
        let decoded = decode_mval(&blob).unwrap();
        assert_eq!(
            decoded[&SafetyLabelType::IAS_REVIEWED].label_metadata,
            Some(SafetyLabelMetadata {
                attributes: Some(BrandSafetyAttributes {
                    ias_score: Some(IASPostScore {
                        garm_scores: Some(vec![GarmScore {
                            garm_category: Some(GarmCategory(value)),
                        }]),
                    }),
                }),
            }),
            "GarmCategory::{ident}"
        );
    }

    let full_blob = encode_single_label("Spam", |w| {
        w.some(java_hash("score"), TType::Double, |w| {
            w.proto.write_double(0.75).unwrap();
        });
        w.some(java_hash("applicableUsers"), TType::List, |w| {
            w.proto
                .write_list_begin(&TListIdentifier::new(TType::Struct, 1))
                .unwrap();
            w.field(TType::I64, java_hash("userId"));
            w.i64(42);
            w.stop();
        });
        w.some(java_hash("holdbackExperiment"), TType::Bool, |w| {
            w.proto.transport.push(1);
        });
        w.some(java_hash("source"), TType::String, |w| {
            w.proto.write_string("src").unwrap();
        });
        w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
            w.field(TType::Struct, java_hash("BotMakerAction"));
            w.field(TType::I64, java_hash("ruleId"));
            w.i64(99);
            w.stop();
            w.stop();
        });
        w.some(java_hash("createdAtMsec"), TType::I64, |w| w.i64(1000));
        w.some(java_hash("expiresAtMsec"), TType::I64, |w| w.i64(2000));
        w.some(java_hash("labelMetadata"), TType::Struct, |w| {
            w.some(java_hash("attributes"), TType::Struct, |w| {
                w.field(TType::Struct, java_hash("IasScore"));
                w.some(java_hash("garmScores"), TType::List, |w| {
                    w.proto
                        .write_list_begin(&TListIdentifier::new(TType::Struct, 1))
                        .unwrap();
                    w.enum_value(java_hash("garmCategory"), "Safe");
                    w.stop();
                });
                w.stop();
                w.stop();
            });
            w.stop();
        });
        w.some(java_hash("applicableCountries"), TType::List, |w| {
            w.proto
                .write_list_begin(&TListIdentifier::new(TType::String, 1))
                .unwrap();
            w.proto.write_string("US").unwrap();
        });
    });
    assert_eq!(
        decode_mval(&full_blob).unwrap()[&SafetyLabelType::SPAM],
        SafetyLabel {
            score: Some(OrderedFloat::from(0.75)),
            applicable_users: Some(vec![PerspectivalUser { user_id: 42 }]),
            holdback_experiment: Some(true),
            source: Some("src".to_owned()),
            safety_label_source: Some(SafetyLabelSource::BotMakerAction(BotMakerAction {
                rule_id: 99,
            })),
            created_at_msec: Some(1000),
            expires_at_msec: Some(2000),
            label_metadata: Some(SafetyLabelMetadata {
                attributes: Some(BrandSafetyAttributes {
                    ias_score: Some(IASPostScore {
                        garm_scores: Some(vec![GarmScore {
                            garm_category: Some(GarmCategory::SAFE),
                        }]),
                    }),
                }),
            }),
            applicable_countries: Some(vec!["US".to_owned()]),
        }
    );

    for group_id in [None, Some(7i64)] {
        let blob = encode_single_label("Spam", |w| {
            w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
                w.field(TType::Struct, java_hash("SemanticCoreAction"));
                w.field(TType::Struct, java_hash("tweetEntityAnnotation"));
                if let Some(g) = group_id {
                    w.field(TType::I64, java_hash("groupId"));
                    w.i64(g);
                }
                w.field(TType::I64, java_hash("domainId"));
                w.i64(11);
                w.field(TType::I64, java_hash("entityId"));
                w.i64(22);
                w.stop();
                w.stop();
                w.stop();
            });
        });
        assert_eq!(
            decode_mval(&blob).unwrap()[&SafetyLabelType::SPAM].safety_label_source,
            Some(SafetyLabelSource::SemanticCoreAction(SemanticCoreAction {
                tweet_entity_annotation: TweetEntityAnnotation {
                    group_id,
                    domain_id: 11,
                    entity_id: 22,
                },
            }))
        );
    }

    let bouncer_blob = encode_single_label("Spam", |w| {
        w.some(java_hash("safetyLabelSource"), TType::Struct, |w| {
            w.field(TType::Struct, java_hash("BouncerAction"));
            w.some(java_hash("planEntryId"), TType::I32, |w| w.i32(123));
            w.some(java_hash("enrollmentId"), TType::I64, |w| w.i64(456));
            w.stop();
            w.stop();
        });
    });
    assert_eq!(
        decode_mval(&bouncer_blob).unwrap()[&SafetyLabelType::SPAM].safety_label_source,
        Some(SafetyLabelSource::BouncerAction(BouncerAction {
            plan_entry_id: Some(123),
            enrollment_id: Some(456),
        }))
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholders_match_their_values() {
        assert!(is_placeholder("RESERVED_200", 200));
        assert!(is_placeholder("DEPRECATED_LABEL_144", 144));
        assert!(!is_placeholder("RESERVED_200", 201));
        assert!(!is_placeholder("DEPRECATED_LABEL_144", 145));
        assert!(!is_placeholder("RESERVERD_200", 200));
        assert!(!is_placeholder("RESERVED_FUTURE", 200));
        assert!(!is_placeholder("DEPRECATED_144", 144));
    }
}
