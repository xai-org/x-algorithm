use std::collections::HashMap;
use std::sync::LazyLock;

use thrift::protocol::TType;

use xai_x_thrift::tweet_safety_label::{
    AgentTool, BotMakerAction, BouncerAction, BrandSafetyAttributes, GarmCategory, GarmScore,
    GraphId, GrokAnnotationAction, GrokAnnotationSource, IASPostScore, PerspectivalUser,
    SafetyLabel, SafetyLabelMetadata, SafetyLabelSource, SafetyLabelType, SemanticCoreAction,
    StratoPredictionAction, StratoPredictionSource, StreamertailAction, ToolAction,
    TweetEntityAnnotation,
};

use crate::types::{idl_enum_values, safety_label_metas, snake_to_pascal, SafetyLabelMap};

mod strato_tags {
    use super::java_hash;

    pub const SOME: i16 = java_hash("Some");
    pub const LABELS: i16 = java_hash("labels");

    pub const SCORE: i16 = java_hash("score");
    pub const APPLICABLE_USERS: i16 = java_hash("applicableUsers");
    pub const HOLDBACK_EXPERIMENT: i16 = java_hash("holdbackExperiment");
    pub const SOURCE: i16 = java_hash("source");
    pub const CREATED_AT_MSEC: i16 = java_hash("createdAtMsec");
    pub const EXPIRES_AT_MSEC: i16 = java_hash("expiresAtMsec");
    pub const APPLICABLE_COUNTRIES: i16 = java_hash("applicableCountries");
    pub const SAFETY_LABEL_SOURCE: i16 = java_hash("safetyLabelSource");
    pub const LABEL_METADATA: i16 = java_hash("labelMetadata");

    pub const ATTRIBUTES: i16 = java_hash("attributes");
    pub const IAS_SCORE: i16 = java_hash("IasScore");
    pub const GARM_SCORES: i16 = java_hash("garmScores");
    pub const GARM_CATEGORY: i16 = java_hash("garmCategory");

    pub const USER_ID: i16 = java_hash("userId");

    pub const TOOL_ACTION: i16 = java_hash("ToolAction");
    pub const BOT_MAKER_ACTION: i16 = java_hash("BotMakerAction");
    pub const STREAMERTAIL_ACTION: i16 = java_hash("StreamertailAction");
    pub const SEMANTIC_CORE_ACTION: i16 = java_hash("SemanticCoreAction");
    pub const BOUNCER_ACTION: i16 = java_hash("BouncerAction");
    pub const STRATO_PREDICTION_ACTION: i16 = java_hash("StratoPredictionAction");
    pub const GROK_ANNOTATION_ACTION: i16 = java_hash("GrokAnnotationAction");

    pub const AGENT_TOOL: i16 = java_hash("agentTool");
    pub const ACTOR_LDAP: i16 = java_hash("actorLdap");
    pub const RULE_ID: i16 = java_hash("ruleId");
    pub const GRAPH_ID: i16 = java_hash("graphId");
    pub const TWEET_ENTITY_ANNOTATION: i16 = java_hash("tweetEntityAnnotation");
    pub const GROUP_ID: i16 = java_hash("groupId");
    pub const DOMAIN_ID: i16 = java_hash("domainId");
    pub const ENTITY_ID: i16 = java_hash("entityId");
    pub const PLAN_ENTRY_ID: i16 = java_hash("planEntryId");
    pub const ENROLLMENT_ID: i16 = java_hash("enrollmentId");
    pub const STRATO_PREDICTION_SOURCE: i16 = java_hash("stratoPredictionSource");
    pub const GROK_ANNOTATION_SOURCE: i16 = java_hash("grokAnnotationSource");

    const fn all_distinct(tags: &[i16]) -> bool {
        let mut i = 0;
        while i < tags.len() {
            let mut j = i + 1;
            while j < tags.len() {
                if tags[i] == tags[j] {
                    return false;
                }
                j += 1;
            }
            i += 1;
        }
        true
    }

    const _: () = {
        assert!(all_distinct(&[SOME, java_hash("None")]));
        assert!(all_distinct(&[
            SCORE,
            APPLICABLE_USERS,
            HOLDBACK_EXPERIMENT,
            SOURCE,
            CREATED_AT_MSEC,
            EXPIRES_AT_MSEC,
            APPLICABLE_COUNTRIES,
            SAFETY_LABEL_SOURCE,
            LABEL_METADATA,
        ]));
        assert!(all_distinct(&[
            TOOL_ACTION,
            BOT_MAKER_ACTION,
            STREAMERTAIL_ACTION,
            SEMANTIC_CORE_ACTION,
            BOUNCER_ACTION,
            STRATO_PREDICTION_ACTION,
            GROK_ANNOTATION_ACTION,
        ]));
        assert!(all_distinct(&[AGENT_TOOL, ACTOR_LDAP]));
        assert!(all_distinct(&[GROUP_ID, DOMAIN_ID, ENTITY_ID]));
        assert!(all_distinct(&[PLAN_ENTRY_ID, ENROLLMENT_ID]));
    };
}

struct TagMap<E> {
    slots: Box<[Option<(i16, E)>]>,
    mask: usize,
}

impl<E: Copy> TagMap<E> {
    fn from_iter(iter: impl IntoIterator<Item = (i16, E)>) -> Self {
        let items: Vec<(i16, E)> = iter.into_iter().collect();
        let cap = items.len().saturating_mul(2).next_power_of_two().max(8);
        let mask = cap - 1;
        let mut slots = vec![None; cap].into_boxed_slice();
        for (k, v) in items {
            let mut idx = Self::hash(k) & mask;
            loop {
                match slots[idx] {
                    None => {
                        slots[idx] = Some((k, v));
                        break;
                    }
                    Some((existing, _)) if existing == k => {
                        slots[idx] = Some((k, v));
                        break;
                    }
                    Some(_) => idx = (idx + 1) & mask,
                }
            }
        }
        Self { slots, mask }
    }

    #[inline]
    fn hash(k: i16) -> usize {
        usize::from(k.cast_unsigned()).wrapping_mul(0x9e37_79b9) >> 16
    }

    #[inline]
    fn get(&self, key: i16) -> Option<E> {
        let mut idx = Self::hash(key) & self.mask;
        loop {
            match self.slots[idx] {
                None => return None,
                Some((k, v)) if k == key => return Some(v),
                Some(_) => idx = (idx + 1) & self.mask,
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    #[cfg(test)]
    fn values(&self) -> impl Iterator<Item = E> + '_ {
        self.slots.iter().flatten().map(|&(_, v)| v)
    }
}

fn enum_tags<E: From<i32> + Copy>(name: &str) -> TagMap<E> {
    TagMap::from_iter(
        idl_enum_values(name)
            .map(|(ident, value)| (java_hash(&snake_to_pascal(ident)), E::from(value))),
    )
}

static AGENT_TOOLS: LazyLock<TagMap<AgentTool>> = LazyLock::new(|| enum_tags("AgentTool"));
static GRAPH_IDS: LazyLock<TagMap<GraphId>> = LazyLock::new(|| enum_tags("GraphId"));
static STRATO_PREDICTION_SOURCES: LazyLock<TagMap<StratoPredictionSource>> =
    LazyLock::new(|| enum_tags("StratoPredictionSource"));
static GROK_ANNOTATION_SOURCES: LazyLock<TagMap<GrokAnnotationSource>> =
    LazyLock::new(|| enum_tags("GrokAnnotationSource"));
static GARM_CATEGORIES: LazyLock<TagMap<GarmCategory>> =
    LazyLock::new(|| enum_tags("GarmCategory"));
static LABEL_TYPES: LazyLock<TagMap<SafetyLabelType>> = LazyLock::new(|| {
    TagMap::from_iter(
        safety_label_metas()
            .iter()
            .map(|meta| (java_hash(meta.strato_name), meta.label_type)),
    )
});

const fn java_hash(s: &str) -> i16 {
    let mut bytes = s.as_bytes();
    let mut h: i32 = 0;
    while let [byte, rest @ ..] = bytes {
        h = h.wrapping_mul(31).wrapping_add(*byte as i32);
        bytes = rest;
    }
    (h & 0xffff) as i16
}

pub fn decode_mval(blob: &[u8]) -> Option<SafetyLabelMap> {
    let mut reader = BinaryReader::new(blob);
    skip_to_field(&mut reader, 3)?;
    skip_to_field(&mut reader, strato_tags::LABELS)?;

    reader.struct_begin()?;
    let Some((_, strato_tags::SOME)) = reader.field_begin()? else {
        return Some(HashMap::new());
    };

    let (_, _, size) = reader.map_begin()?;
    let mut labels = HashMap::new();

    for _ in 0..size {
        let (key_type, key_tag) = reader.field_begin()??;
        if key_type != TType::Void || reader.u8()? != 0 {
            return None;
        }

        let label = read_safety_label_strato(&mut reader)?;

        if let Some(lt) = LABEL_TYPES.get(key_tag) {
            labels.insert(lt, label);
        }
    }

    Some(labels)
}

fn read_safety_label_strato(reader: &mut BinaryReader<'_>) -> Option<SafetyLabel> {
    let mut label = SafetyLabel::default();
    read_struct(reader, TType::Struct, |reader, field_type, id| {
        match id {
            strato_tags::SCORE => {
                label.score =
                    read_option(reader, BinaryReader::f64).map(thrift::OrderedFloat::from);
            }
            strato_tags::HOLDBACK_EXPERIMENT => {
                label.holdback_experiment = read_option(reader, |r| Some(r.u8()? != 0));
            }
            strato_tags::SOURCE => {
                label.source = read_option(reader, |r| r.string().map(str::to_owned));
            }
            strato_tags::CREATED_AT_MSEC => {
                label.created_at_msec = read_option(reader, read_strato_i64);
            }
            strato_tags::EXPIRES_AT_MSEC => {
                label.expires_at_msec = read_option(reader, read_strato_i64);
            }
            strato_tags::SAFETY_LABEL_SOURCE => {
                label.safety_label_source =
                    read_strato_option(reader, field_type, read_safety_label_source)?;
            }
            strato_tags::APPLICABLE_USERS => {
                label.applicable_users =
                    read_strato_option(reader, field_type, |reader, ttype| {
                        read_list(reader, ttype, |reader, ttype| {
                            let user_id =
                                read_field(reader, ttype, strato_tags::USER_ID, read_i64)?;
                            Some(user_id.map(|user_id| PerspectivalUser { user_id }))
                        })
                    })?;
            }
            strato_tags::APPLICABLE_COUNTRIES => {
                label.applicable_countries =
                    read_strato_option(reader, field_type, |reader, ttype| {
                        read_list(reader, ttype, read_string)
                    })?;
            }
            strato_tags::LABEL_METADATA => {
                label.label_metadata = read_strato_option(reader, field_type, read_label_metadata)?;
            }
            _ => return Some(false),
        }
        Some(true)
    })?;
    Some(label)
}

fn read_label_metadata(
    reader: &mut BinaryReader<'_>,
    ttype: TType,
) -> Option<Option<SafetyLabelMetadata>> {
    if ttype != TType::Struct {
        skip(reader, ttype, STRATO_SKIP)?;
        return Some(None);
    }
    let attributes = read_field(reader, ttype, strato_tags::ATTRIBUTES, |reader, ttype| {
        read_strato_option(reader, ttype, read_brand_safety_attributes)
    })?;
    Some(Some(SafetyLabelMetadata { attributes }))
}

fn read_brand_safety_attributes(
    reader: &mut BinaryReader<'_>,
    ttype: TType,
) -> Option<Option<BrandSafetyAttributes>> {
    let mut ias_score = None;
    let read = read_struct(reader, ttype, |reader, ttype, id| {
        if id != strato_tags::IAS_SCORE {
            return Some(false);
        }
        if ttype != TType::Struct {
            skip(reader, ttype, STRATO_SKIP)?;
            return Some(true);
        }
        let garm_scores = read_field(reader, ttype, strato_tags::GARM_SCORES, |r, t| {
            read_strato_option(r, t, |r, t| read_list(r, t, read_garm_score))
        })?;
        ias_score = Some(IASPostScore { garm_scores });
        Some(true)
    })?;
    Some(read.then_some(BrandSafetyAttributes { ias_score }))
}

fn read_garm_score(reader: &mut BinaryReader<'_>, ttype: TType) -> Option<Option<GarmScore>> {
    if ttype != TType::Struct {
        skip(reader, ttype, STRATO_SKIP)?;
        return Some(None);
    }
    let garm_category = read_field(reader, ttype, strato_tags::GARM_CATEGORY, |r, t| {
        read_enum(r, t, &GARM_CATEGORIES).map(|c| Some(c.unwrap_or(GarmCategory::FLOOR)))
    })?;
    Some(Some(GarmScore { garm_category }))
}

fn read_struct<'a>(
    reader: &mut BinaryReader<'a>,
    ttype: TType,
    mut read_field: impl FnMut(&mut BinaryReader<'a>, TType, i16) -> Option<bool>,
) -> Option<bool> {
    if ttype != TType::Struct {
        skip(reader, ttype, STRATO_SKIP)?;
        return Some(false);
    }
    reader.struct_begin()?;
    while let Some((field_type, id)) = reader.field_begin()? {
        if !read_field(reader, field_type, id)? {
            skip(reader, field_type, STRATO_SKIP)?;
        }
    }
    reader.struct_end();
    Some(true)
}

fn read_field<'a, T>(
    reader: &mut BinaryReader<'a>,
    ttype: TType,
    id: i16,
    read: impl FnOnce(&mut BinaryReader<'a>, TType) -> Option<Option<T>>,
) -> Option<Option<T>> {
    let mut read = Some(read);
    let mut value = None;
    read_struct(reader, ttype, |reader, field_type, field_id| {
        let Some(read) = read.take_if(|_| field_id == id) else {
            return Some(false);
        };
        value = read(reader, field_type)?;
        Some(true)
    })?;
    Some(value)
}

fn read_strato_option<'a, T>(
    reader: &mut BinaryReader<'a>,
    ttype: TType,
    read: impl FnOnce(&mut BinaryReader<'a>, TType) -> Option<Option<T>>,
) -> Option<Option<T>> {
    read_field(reader, ttype, strato_tags::SOME, read)
}

fn typed<'a, T>(
    reader: &mut BinaryReader<'a>,
    ttype: TType,
    expected: TType,
    read: impl FnOnce(&mut BinaryReader<'a>) -> Option<Option<T>>,
) -> Option<Option<T>> {
    if ttype == expected {
        return read(reader);
    }
    skip(reader, ttype, STRATO_SKIP)?;
    Some(None)
}

fn read_list<'a, T>(
    reader: &mut BinaryReader<'a>,
    ttype: TType,
    mut read: impl FnMut(&mut BinaryReader<'a>, TType) -> Option<Option<T>>,
) -> Option<Option<Vec<T>>> {
    typed(reader, ttype, TType::List, |reader| {
        let (element_type, size) = reader.list_begin()?;
        if element_type == TType::Void && size > 0 {
            if read(reader, TType::Void)?.is_none() {
                return Some(None);
            }
        }
        let mut values = Some(Vec::new());
        for _ in 0..size {
            let value = read(reader, element_type)?;
            values = values.zip(value).map(|(mut values, value)| {
                values.push(value);
                values
            });
        }
        Some(values)
    })
}

fn read_enum<E: Copy>(
    reader: &mut BinaryReader<'_>,
    ttype: TType,
    tags: &TagMap<E>,
) -> Option<Option<E>> {
    let mut value = None;
    read_struct(reader, ttype, |_, field_type, id| {
        if field_type != TType::Void {
            return Some(false);
        }
        value = tags.get(id);
        Some(true)
    })?;
    Some(value)
}

fn read_i64(reader: &mut BinaryReader<'_>, ttype: TType) -> Option<Option<i64>> {
    typed(reader, ttype, TType::I64, |reader| {
        Some(Some(read_strato_i64(reader)?))
    })
}

fn read_i32(reader: &mut BinaryReader<'_>, ttype: TType) -> Option<Option<i32>> {
    typed(reader, ttype, TType::I32, |reader| {
        Some(Some(reader.i32()? ^ i32::MIN))
    })
}

fn read_string(reader: &mut BinaryReader<'_>, ttype: TType) -> Option<Option<String>> {
    typed(reader, ttype, TType::String, |reader| {
        Some(Some(reader.string()?.to_owned()))
    })
}

fn read_safety_label_source(
    reader: &mut BinaryReader<'_>,
    ttype: TType,
) -> Option<Option<SafetyLabelSource>> {
    use strato_tags::*;
    use SafetyLabelSource as S;
    let mut source = None;
    read_struct(reader, ttype, |reader, ttype, id| {
        source = match id {
            TOOL_ACTION => read_tool_action(reader, ttype)?.map(S::ToolAction),
            BOT_MAKER_ACTION => read_field(reader, ttype, RULE_ID, read_i64)?
                .map(|rule_id| S::BotMakerAction(BotMakerAction { rule_id })),
            STREAMERTAIL_ACTION => {
                read_field(reader, ttype, GRAPH_ID, |r, t| read_enum(r, t, &GRAPH_IDS))?
                    .map(|graph_id| S::StreamertailAction(StreamertailAction { graph_id }))
            }
            SEMANTIC_CORE_ACTION => read_field(
                reader,
                ttype,
                TWEET_ENTITY_ANNOTATION,
                read_tweet_entity_annotation,
            )?
            .map(|tweet_entity_annotation| {
                S::SemanticCoreAction(SemanticCoreAction {
                    tweet_entity_annotation,
                })
            }),
            BOUNCER_ACTION => read_bouncer_action(reader, ttype)?.map(S::BouncerAction),
            STRATO_PREDICTION_ACTION => {
                read_field(reader, ttype, STRATO_PREDICTION_SOURCE, |r, t| {
                    read_enum(r, t, &STRATO_PREDICTION_SOURCES)
                })?
                .map(|strato_prediction_source| {
                    S::StratoPredictionAction(StratoPredictionAction {
                        strato_prediction_source,
                    })
                })
            }
            GROK_ANNOTATION_ACTION => read_field(reader, ttype, GROK_ANNOTATION_SOURCE, |r, t| {
                read_enum(r, t, &GROK_ANNOTATION_SOURCES)
            })?
            .map(|grok_annotation_source| {
                S::GrokAnnotationAction(GrokAnnotationAction {
                    grok_annotation_source,
                })
            }),
            _ => return Some(false),
        };
        Some(true)
    })?;
    Some(source)
}

fn read_tool_action(reader: &mut BinaryReader<'_>, ttype: TType) -> Option<Option<ToolAction>> {
    let (mut agent_tool, mut actor_ldap) = (None, None);
    read_struct(reader, ttype, |reader, ttype, id| {
        match id {
            strato_tags::AGENT_TOOL => agent_tool = read_enum(reader, ttype, &AGENT_TOOLS)?,
            strato_tags::ACTOR_LDAP => actor_ldap = read_string(reader, ttype)?,
            _ => return Some(false),
        }
        Some(true)
    })?;
    Some(
        agent_tool
            .zip(actor_ldap)
            .map(|(agent_tool, actor_ldap)| ToolAction {
                agent_tool,
                actor_ldap,
            }),
    )
}

fn read_tweet_entity_annotation(
    reader: &mut BinaryReader<'_>,
    ttype: TType,
) -> Option<Option<TweetEntityAnnotation>> {
    let (mut group_id, mut domain_id, mut entity_id) = (None, None, None);
    read_struct(reader, ttype, |reader, ttype, id| {
        let field = match id {
            strato_tags::GROUP_ID => &mut group_id,
            strato_tags::DOMAIN_ID => &mut domain_id,
            strato_tags::ENTITY_ID => &mut entity_id,
            _ => return Some(false),
        };
        *field = read_i64(reader, ttype)?;
        Some(true)
    })?;
    Some(
        domain_id
            .zip(entity_id)
            .map(|(domain_id, entity_id)| TweetEntityAnnotation {
                group_id,
                domain_id,
                entity_id,
            }),
    )
}

fn read_bouncer_action(
    reader: &mut BinaryReader<'_>,
    ttype: TType,
) -> Option<Option<BouncerAction>> {
    let (mut plan_entry_id, mut enrollment_id) = (None, None);
    let read = read_struct(reader, ttype, |reader, ttype, id| {
        match id {
            strato_tags::PLAN_ENTRY_ID => {
                plan_entry_id = read_strato_option(reader, ttype, read_i32)?;
            }
            strato_tags::ENROLLMENT_ID => {
                enrollment_id = read_strato_option(reader, ttype, read_i64)?;
            }
            _ => return Some(false),
        }
        Some(true)
    })?;
    Some(read.then_some(BouncerAction {
        plan_entry_id,
        enrollment_id,
    }))
}

fn read_strato_i64(reader: &mut BinaryReader<'_>) -> Option<i64> {
    Some(reader.i64()? ^ i64::MIN)
}

fn read_option<'a, T>(
    reader: &mut BinaryReader<'a>,
    read: impl FnOnce(&mut BinaryReader<'a>) -> Option<T>,
) -> Option<T> {
    reader.struct_begin()?;
    let value = if let Some((_, strato_tags::SOME)) = reader.field_begin()? {
        Some(read(reader)?)
    } else {
        None
    };
    if let Some(Some((field_type, _))) = reader.field_begin() {
        let _ = skip(reader, field_type, THRIFT_SKIP);
    }
    reader.struct_end();
    value
}

fn skip_to_field(reader: &mut BinaryReader<'_>, target_id: i16) -> Option<()> {
    reader.struct_begin()?;
    loop {
        let (field_type, id) = reader.field_begin()??;
        if id == target_id {
            return Some(());
        }
        skip(reader, field_type, THRIFT_SKIP)?;
    }
}

#[derive(Clone, Copy)]
enum Skip {
    Thrift { depth: i8 },
    Strato { depth: i8 },
}

fn skip(reader: &mut BinaryReader<'_>, ttype: TType, mode: Skip) -> Option<()> {
    let inner = match mode {
        Skip::Thrift { depth: 0 } | Skip::Strato { depth: 0 } => return None,
        Skip::Thrift { depth } => Skip::Thrift { depth: depth - 1 },
        Skip::Strato { depth } => Skip::Strato { depth: depth - 1 },
    };
    match (ttype, mode) {
        (TType::Void, Skip::Strato { .. }) => {}
        (TType::String, Skip::Strato { .. }) => {
            reader.string()?;
        }
        (TType::String, Skip::Thrift { .. }) => {
            reader.bytes()?;
        }
        (TType::Uuid, Skip::Thrift { .. }) => {
            reader.take(16)?;
        }
        (TType::Struct, _) => {
            reader.struct_begin()?;
            while let Some((field_type, _)) = reader.field_begin()? {
                skip(reader, field_type, inner)?;
            }
            reader.struct_end();
        }
        (TType::Map, _) => {
            let (kt, vt, size) = reader.map_begin()?;
            if matches!(mode, Skip::Strato { .. }) && kt == TType::Void && vt == TType::Void {
                if size > 0 {
                    skip(reader, kt, inner)?;
                }
                return Some(());
            }
            for _ in 0..size {
                skip(reader, kt, inner)?;
                skip(reader, vt, inner)?;
            }
        }
        (TType::List | TType::Set, _) => {
            let (element_type, size) = reader.list_begin()?;
            if matches!(mode, Skip::Strato { .. }) && element_type == TType::Void {
                if size > 0 {
                    skip(reader, element_type, inner)?;
                }
                return Some(());
            }
            for _ in 0..size {
                skip(reader, element_type, inner)?;
            }
        }
        _ => {
            reader.take(fixed_width(ttype)?)?;
        }
    }
    Some(())
}

const THRIFT_SKIP: Skip = Skip::Thrift { depth: 64 };
const STRATO_SKIP: Skip = Skip::Strato { depth: 64 };
const MAX_STRUCT_DEPTH: usize = 64;
#[doc(hidden)]
pub const MAX_SIZE: usize = 100 * 1024 * 1024;

fn fixed_width(ttype: TType) -> Option<usize> {
    match ttype {
        TType::Bool | TType::I08 => Some(1),
        TType::I16 => Some(2),
        TType::I32 => Some(4),
        TType::I64 | TType::Double => Some(8),
        _ => None,
    }
}

#[doc(hidden)]
pub struct BinaryReader<'a> {
    rest: &'a [u8],
    depth: usize,
}

impl<'a> BinaryReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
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

    pub fn u8(&mut self) -> Option<u8> {
        self.array().map(u8::from_be_bytes)
    }

    pub fn i16(&mut self) -> Option<i16> {
        self.array().map(i16::from_be_bytes)
    }

    pub fn i32(&mut self) -> Option<i32> {
        self.array().map(i32::from_be_bytes)
    }

    pub fn i64(&mut self) -> Option<i64> {
        self.array().map(i64::from_be_bytes)
    }

    pub fn f64(&mut self) -> Option<f64> {
        self.array().map(f64::from_be_bytes)
    }

    pub fn struct_begin(&mut self) -> Option<()> {
        if self.depth >= MAX_STRUCT_DEPTH {
            return None;
        }
        self.depth += 1;
        Some(())
    }

    pub fn struct_end(&mut self) {
        self.depth -= 1;
    }

    pub fn field_begin(&mut self) -> Option<Option<(TType, i16)>> {
        let field_type = field_type_from_u8(self.u8()?)?;
        if field_type == TType::Stop {
            return Some(None);
        }
        Some(Some((field_type, self.i16()?)))
    }

    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.i32()?).ok()?;
        if len > MAX_SIZE {
            return None;
        }
        self.take(len)
    }

    pub fn string(&mut self) -> Option<&'a str> {
        std::str::from_utf8(self.bytes()?).ok()
    }

    pub fn list_begin(&mut self) -> Option<(TType, usize)> {
        let element_type = field_type_from_u8(self.u8()?)?;
        let size = self.container_size(min_serialized_size(element_type))?;
        Some((element_type, size))
    }

    pub fn map_begin(&mut self) -> Option<(TType, TType, usize)> {
        let key_type = field_type_from_u8(self.u8()?)?;
        let value_type = field_type_from_u8(self.u8()?)?;
        let size =
            self.container_size(min_serialized_size(key_type) + min_serialized_size(value_type))?;
        Some((key_type, value_type, size))
    }

    pub fn skip_thrift(&mut self, ttype: TType) -> Option<()> {
        skip(self, ttype, THRIFT_SKIP)
    }

    pub fn read_struct(
        &mut self,
        mut on_field: impl FnMut(&mut Self, i16) -> Option<bool>,
    ) -> Option<()> {
        self.struct_begin()?;
        while let Some((ft, id)) = self.field_begin()? {
            if !on_field(self, id)? {
                self.skip_thrift(ft)?;
            }
        }
        self.struct_end();
        Some(())
    }

    pub fn read_field<T>(
        &mut self,
        target: i16,
        mut read: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<Option<T>> {
        let mut value = None;
        self.read_struct(|r, id| {
            if id == target {
                value = Some(read(r)?);
                return Some(true);
            }
            Some(false)
        })?;
        Some(value)
    }

    fn container_size(&mut self, min_element_size: usize) -> Option<usize> {
        let elements = usize::try_from(self.i32()?).ok()?;
        elements
            .checked_mul(min_element_size)
            .is_some_and(|total| total <= MAX_SIZE)
            .then_some(elements)
    }
}

fn field_type_from_u8(byte: u8) -> Option<TType> {
    Some(match byte {
        0x00 => TType::Stop,
        0x01 => TType::Void,
        0x02 => TType::Bool,
        0x03 => TType::I08,
        0x04 => TType::Double,
        0x06 => TType::I16,
        0x08 => TType::I32,
        0x0a => TType::I64,
        0x0b => TType::String,
        0x0c => TType::Struct,
        0x0d => TType::Map,
        0x0e => TType::Set,
        0x0f => TType::List,
        0x10 => TType::Uuid,
        _ => return None,
    })
}

#[doc(hidden)]
pub fn min_serialized_size(ttype: TType) -> usize {
    match ttype {
        TType::Double | TType::I64 => 8,
        TType::I16 => 2,
        TType::I32 | TType::String | TType::Map | TType::Set | TType::List => 4,
        TType::Uuid => 16,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use thrift::protocol::{
        TBinaryOutputProtocol, TFieldIdentifier, TListIdentifier, TMapIdentifier, TOutputProtocol,
    };
    use thrift::OrderedFloat;

    const NONE: i16 = java_hash("None");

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
            self.field(field_type, strato_tags::SOME);
            write(self);
            self.stop();
        }

        fn score(&mut self, score: f64) {
            self.some(strato_tags::SCORE, TType::Double, |w| {
                w.proto.write_double(score).unwrap();
            });
        }

        fn none(&mut self, id: i16) {
            self.field(TType::Struct, id);
            self.field(TType::Void, NONE);
            self.stop();
        }

        fn i64(&mut self, value: i64) {
            self.proto.write_i64(value ^ i64::MIN).unwrap();
        }

        fn raw(&mut self, bytes: &[u8]) {
            self.proto.transport.extend_from_slice(bytes);
        }

        fn key(&mut self, name: &str) {
            self.field(TType::Void, java_hash(name));
            self.stop();
        }

        fn list(&mut self, id: i16, element_type: TType, len: i32, write: impl FnOnce(&mut Self)) {
            self.some(id, TType::List, |w| {
                let list = TListIdentifier::new(element_type, len);
                w.proto.write_list_begin(&list).unwrap();
                write(w);
            });
        }
    }

    fn label_map(
        count: i32,
        before_v3: impl FnOnce(&mut V3Writer<'_>),
        before_labels: impl FnOnce(&mut V3Writer<'_>),
        write: impl FnOnce(&mut V3Writer<'_>),
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        let w = &mut V3Writer {
            proto: TBinaryOutputProtocol::new(&mut bytes, false),
        };
        before_v3(w);
        w.field(TType::Struct, 3);
        before_labels(w);
        w.field(TType::Struct, strato_tags::LABELS);
        w.field(TType::Map, strato_tags::SOME);
        let map = TMapIdentifier::new(TType::Struct, TType::Struct, count);
        w.proto.write_map_begin(&map).unwrap();
        write(w);
        w.stop();
        w.stop();
        w.stop();
        bytes
    }

    fn malicious_url_label(write: impl FnOnce(&mut V3Writer<'_>)) -> Vec<u8> {
        label_map(
            1,
            |_| {},
            |_| {},
            |w| {
                w.key("MaliciousUrl");
                write(w);
                w.stop();
            },
        )
    }

    fn odd_label_map() -> Vec<u8> {
        label_map(
            4,
            |w| {
                w.field(TType::I32, 1);
                w.proto.write_i32(7).unwrap();
                w.field(TType::String, 2);
                w.proto.write_string("skipped").unwrap();
                w.field(TType::Uuid, 4);
                w.raw(&[9; 16]);
            },
            |w| {
                w.field(TType::Map, 5);
                w.proto
                    .write_map_begin(&TMapIdentifier::new(TType::String, TType::I64, 1))
                    .unwrap();
                w.proto.write_string("k").unwrap();
                w.proto.write_i64(1).unwrap();
                w.field(TType::Set, 6);
                w.proto
                    .write_list_begin(&TListIdentifier::new(TType::I16, 2))
                    .unwrap();
                w.raw(&[0, 1, 0, 2]);
            },
            |w| {
                w.key("NsfwHighPrecision");
                w.some(strato_tags::HOLDBACK_EXPERIMENT, TType::Bool, |w| {
                    w.raw(&[2])
                });
                w.field(TType::Struct, strato_tags::SCORE);
                w.field(TType::Double, strato_tags::SOME);
                w.proto.write_double(0.25).unwrap();
                w.field(TType::I32, 1);
                w.proto.write_i32(5).unwrap();
                w.some(strato_tags::SOURCE, TType::String, |w| {
                    w.proto.write_string("source").unwrap();
                });
                w.stop();

                w.key("MaliciousUrl");
                w.some(strato_tags::HOLDBACK_EXPERIMENT, TType::Bool, |w| {
                    w.raw(&[0])
                });
                w.field(TType::Struct, strato_tags::CREATED_AT_MSEC);
                w.stop();
                w.some(strato_tags::EXPIRES_AT_MSEC, TType::Double, |w| {
                    w.proto.write_double(1.5).unwrap();
                });
                w.list(strato_tags::APPLICABLE_USERS, TType::Struct, 2, |w| {
                    for user in [11, 12] {
                        w.field(TType::I64, java_hash("userId"));
                        w.i64(user);
                        w.stop();
                    }
                });
                w.stop();

                w.key("NotALabelType");
                w.score(0.9);
                w.stop();

                w.key("GrokNsfaV2");
                w.field(TType::Struct, strato_tags::SOURCE);
                w.field(TType::String, strato_tags::SOME);
                w.proto.write_string("tail").unwrap();
                w.field(TType::Void, NONE);
                w.stop();
                w.score(0.75);
                w.stop();
            },
        )
    }

    fn realistic_label_map() -> Vec<u8> {
        label_map(
            2,
            |_| {},
            |_| {},
            |w| {
                for (name, score) in [("NsfwHighPrecision", 0.5), ("MaliciousUrl", 0.75)] {
                    w.key(name);
                    w.score(score);
                    w.none(strato_tags::APPLICABLE_USERS);
                    w.none(strato_tags::HOLDBACK_EXPERIMENT);
                    w.some(strato_tags::SOURCE, TType::String, |w| {
                        w.proto.write_string(name).unwrap();
                    });
                    w.some(strato_tags::SAFETY_LABEL_SOURCE, TType::Struct, |w| {
                        w.field(TType::Struct, strato_tags::BOT_MAKER_ACTION);
                        w.field(TType::I64, java_hash("ruleId"));
                        w.i64(1_700_000);
                        w.stop();
                        w.stop();
                    });
                    w.some(strato_tags::CREATED_AT_MSEC, TType::I64, |w| w.i64(1 << 40));
                    w.some(strato_tags::EXPIRES_AT_MSEC, TType::I64, |w| {
                        w.i64((1 << 40) + 1)
                    });
                    w.none(java_hash("safetyLabelMetadata"));
                    w.list(strato_tags::APPLICABLE_COUNTRIES, TType::String, 2, |w| {
                        w.proto.write_string("US").unwrap();
                        w.proto.write_string("BR").unwrap();
                    });
                    w.stop();
                }
            },
        )
    }

    fn source_tail(tail: &[u8]) -> Vec<u8> {
        malicious_url_label(|w| {
            w.field(TType::Struct, strato_tags::SOURCE);
            w.field(TType::String, strato_tags::SOME);
            w.proto.write_string("s").unwrap();
            w.raw(tail);
            w.score(0.5);
        })
    }

    fn nested_structs(depth: usize) -> Vec<u8> {
        [[0x0c, 0, 1].repeat(depth), vec![0; depth + 1]].concat()
    }

    fn nested_lists(depth: usize) -> Vec<u8> {
        let mut bytes = vec![0x0f, 0, 1];
        bytes.extend([0x0f, 0, 0, 0, 1].repeat(depth - 1));
        bytes.extend([0x0a, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 7]);
        bytes
    }

    fn after_leaked_structs(leaks: usize) -> Vec<u8> {
        malicious_url_label(|w| {
            for _ in 0..leaks {
                w.field(TType::Struct, strato_tags::HOLDBACK_EXPERIMENT);
                w.field(TType::Bool, strato_tags::SOME);
                w.raw(&[1]);
                w.raw(&[[0x0c, 0, 1].repeat(3), vec![0xff]].concat());
            }
            w.score(0.5);
        })
    }

    fn label(score: Option<f64>, source: Option<&str>) -> SafetyLabel {
        SafetyLabel {
            score: score.map(OrderedFloat::from),
            source: source.map(str::to_owned),
            ..SafetyLabel::default()
        }
    }

    #[test]
    fn decodes_as_the_thrift_protocol_decoder_did() {
        let odd = Some(HashMap::from([
            (
                SafetyLabelType::NSFW_HIGH_PRECISION,
                SafetyLabel {
                    holdback_experiment: Some(true),
                    ..label(Some(0.25), Some("source"))
                },
            ),
            (
                SafetyLabelType::MALICIOUS_URL,
                SafetyLabel {
                    holdback_experiment: Some(false),
                    applicable_users: Some(vec![
                        PerspectivalUser { user_id: 11 },
                        PerspectivalUser { user_id: 12 },
                    ]),
                    ..SafetyLabel::default()
                },
            ),
            (SafetyLabelType::GROK_NSFA_V2, label(None, Some("tail"))),
        ]));
        let realistic = |score, source| SafetyLabel {
            safety_label_source: Some(SafetyLabelSource::BotMakerAction(BotMakerAction {
                rule_id: 1_700_000,
            })),
            created_at_msec: Some(1 << 40),
            expires_at_msec: Some((1 << 40) + 1),
            applicable_countries: Some(vec!["US".to_owned(), "BR".to_owned()]),
            ..label(Some(score), Some(source))
        };
        let malicious_url = |label| Some(HashMap::from([(SafetyLabelType::MALICIOUS_URL, label)]));
        let odd_bytes = odd_label_map();
        let lists_ahead_of_v3 = |depth: usize| {
            label_map(
                1,
                |w| w.raw(&nested_lists(depth)),
                |_| {},
                |w| {
                    w.key("MaliciousUrl");
                    w.stop();
                },
            )
        };

        assert_eq!(decode_mval(&odd_bytes), odd);
        assert_eq!(decode_mval(&odd_bytes[..odd_bytes.len() - 3]), odd);
        assert_eq!(
            decode_mval(&realistic_label_map()),
            Some(HashMap::from([
                (
                    SafetyLabelType::NSFW_HIGH_PRECISION,
                    realistic(0.5, "NsfwHighPrecision"),
                ),
                (
                    SafetyLabelType::MALICIOUS_URL,
                    realistic(0.75, "MaliciousUrl")
                ),
            ]))
        );
        assert_eq!(
            decode_mval(&lists_ahead_of_v3(63)),
            malicious_url(SafetyLabel::default())
        );
        assert_eq!(
            decode_mval(&after_leaked_structs(19)),
            malicious_url(SafetyLabel {
                holdback_experiment: Some(true),
                ..label(Some(0.5), None)
            })
        );

        let at = |pattern: &[u8], offset: usize| {
            odd_bytes
                .windows(pattern.len())
                .position(|w| w == pattern)
                .unwrap()
                + offset
        };
        let cut = |end: usize| odd_bytes[..end].to_vec();
        let with = |at: usize, byte: u8| {
            let mut bytes = odd_bytes.clone();
            bytes[at] = byte;
            bytes
        };
        let source = b"\0\0\0\x06source";
        let users = [0x0f, 0x69, 0x14, 0x0c];
        let failed = [
            ("empty", Vec::new()),
            ("cut mid field header", cut(2)),
            ("cut mid score", cut(at(&0.25f64.to_be_bytes(), 4))),
            ("cut mid user list", cut(at(&users, 6))),
            ("cut mid option tail", cut(at(b"tail", 5))),
            ("bad type byte", with(0, 0x05)),
            (
                "bad option type byte",
                with(at(&[0x0b, 0x69, 0x14], 0), 0x05),
            ),
            ("negative string length", with(at(source, 0), 0xff)),
            ("oversize string length", with(at(source, 0), 0x7f)),
            ("negative list size", with(at(&users, 4), 0xff)),
            ("oversize list size", with(at(&users, 4), 0x7f)),
            ("tail of bad type", source_tail(&[0x05, 0x12, 0x34])),
            ("tail of 62 structs", source_tail(&nested_structs(62))),
            ("64 lists ahead of V3", lists_ahead_of_v3(64)),
            ("20 leaked structs", after_leaked_structs(20)),
        ];
        for (name, bytes) in failed {
            assert_eq!(decode_mval(&bytes), None, "{name}");
        }

        let score_kept = [
            ("void", vec![0x01, 0x23, 0x58]),
            ("negative length", vec![0x0b, 0, 9, 0xff, 0xff, 0xff, 0xff]),
            ("oversize length", vec![0x0b, 0, 9, 6, 64, 0, 1]),
            ("oversize list", vec![0x0f, 0, 9, 0x0a, 0, 0xc8, 0, 1]),
            ("63 lists", nested_lists(63)),
        ];
        for (name, tail) in score_kept {
            let expected = malicious_url(label(Some(0.5), Some("s")));
            assert_eq!(decode_mval(&source_tail(&tail)), expected, "{name}");
        }
        let score_lost = [
            ("bad element type", vec![0x0f, 0, 9, 0x05, 0, 0, 0, 1]),
            ("61 structs", nested_structs(61)),
            ("64 lists", nested_lists(64)),
        ];
        for (name, tail) in score_lost {
            let expected = malicious_url(label(None, Some("s")));
            assert_eq!(decode_mval(&source_tail(&tail)), expected, "{name}");
        }
    }

    #[test]
    fn decode_never_panics_on_any_prefix_or_byte_substitution() {
        for bytes in [
            odd_label_map(),
            realistic_label_map(),
            after_leaked_structs(20),
            MVAL_NONE_LABELS.to_vec(),
            include_bytes!("../tests/fixtures/twemcache_agent_fosnr.mval").to_vec(),
        ] {
            for end in 0..=bytes.len() {
                decode_mval(&bytes[..end]);
            }
            for at in 0..bytes.len() {
                for byte in 0..=u8::MAX {
                    let mut corrupt = bytes.clone();
                    corrupt[at] = byte;
                    decode_mval(&corrupt);
                }
            }
        }
    }

    #[test]
    fn java_hash_is_javas_string_hash_code() {
        for (name, tag) in [("Some", 26900), ("None", 9048), ("expiresAtMsec", -11285)] {
            assert_eq!(java_hash(name), tag, "{name}");
        }
    }

    #[test]
    fn each_enum_value_has_its_own_strato_tag() {
        fn check<E: Copy + Ord + std::fmt::Debug>(tags: &TagMap<E>, generated: &[E]) {
            assert_eq!(tags.len(), generated.len(), "{generated:?}");
            assert_eq!(
                tags.values().collect::<BTreeSet<_>>(),
                generated.iter().copied().collect(),
            );
        }
        check(&AGENT_TOOLS, AgentTool::ENUM_VALUES);
        check(&GRAPH_IDS, GraphId::ENUM_VALUES);
        check(
            &STRATO_PREDICTION_SOURCES,
            StratoPredictionSource::ENUM_VALUES,
        );
        check(&GROK_ANNOTATION_SOURCES, GrokAnnotationSource::ENUM_VALUES);
        check(&GARM_CATEGORIES, GarmCategory::ENUM_VALUES);
        let label_types: Vec<_> = safety_label_metas().iter().map(|m| m.label_type).collect();
        check(&LABEL_TYPES, &label_types);
    }

    #[test]
    fn a_captured_twemcache_value_decodes_as_the_same_posts_manhattan_labels() {
        let hex = |s: &str| {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect::<Vec<u8>>()
        };
        let manhattan: SafetyLabelMap = include_str!("../tests/fixtures/manhattan_agent_fosnr.hex")
            .lines()
            .map(|line| {
                let (lkey, mval) = line.split_once(' ').unwrap();
                let label: SafetyLabel = xai_x_thrift::deserialize_mval(&hex(mval)).unwrap();
                let lkey = hex(lkey).try_into().unwrap();
                (crate::types::decode_lkey_bytes(lkey), label)
            })
            .collect();
        let twemcache = decode_mval(include_bytes!(
            "../tests/fixtures/twemcache_agent_fosnr.mval"
        ))
        .unwrap();

        assert_eq!(twemcache, manhattan);
        assert!(matches!(
            twemcache[&SafetyLabelType::FOSNR_VIOLENT_SPEECH].safety_label_source,
            Some(SafetyLabelSource::ToolAction(_))
        ));
    }

    type WriteLabel = fn(&mut V3Writer<'_>);

    impl V3Writer<'_> {
        fn enum_value(&mut self, id: i16, value: &str) {
            self.field(TType::Struct, id);
            self.key(value);
        }

        fn source_arm(&mut self, arm: i16, write: impl FnOnce(&mut Self)) {
            self.some(strato_tags::SAFETY_LABEL_SOURCE, TType::Struct, |w| {
                w.field(TType::Struct, arm);
                write(w);
                w.stop();
                w.stop();
            });
        }

        fn string(&mut self, id: i16, value: &str) {
            self.field(TType::String, id);
            self.proto.write_string(value).unwrap();
        }
    }

    #[test]
    fn decodes_each_safety_label_source_arm() {
        use strato_tags::*;
        use SafetyLabelSource as S;
        fn decodes(write: impl FnOnce(&mut V3Writer<'_>), source: SafetyLabelSource) {
            assert_eq!(
                decode_mval(&malicious_url_label(write)),
                Some(HashMap::from([(
                    SafetyLabelType::MALICIOUS_URL,
                    SafetyLabel {
                        safety_label_source: Some(source.clone()),
                        ..SafetyLabel::default()
                    }
                )])),
                "{source:?}"
            );
        }
        for (value, agent_tool) in [
            ("RtpPlugin", AgentTool::RTP_PLUGIN),
            ("PAdmin", AgentTool::P_ADMIN),
            ("Xreview", AgentTool::XREVIEW),
        ] {
            let actor_ldap = "agent".to_owned();
            decodes(
                |w| {
                    w.source_arm(TOOL_ACTION, |w| {
                        w.enum_value(AGENT_TOOL, value);
                        w.string(ACTOR_LDAP, &actor_ldap);
                    });
                },
                S::ToolAction(ToolAction {
                    agent_tool,
                    actor_ldap: actor_ldap.clone(),
                }),
            );
        }
        for (arm, field, value, source) in [
            (
                STREAMERTAIL_ACTION,
                GRAPH_ID,
                "QualityFilterProd",
                S::StreamertailAction(StreamertailAction {
                    graph_id: GraphId::QUALITY_FILTER_PROD,
                }),
            ),
            (
                STRATO_PREDICTION_ACTION,
                STRATO_PREDICTION_SOURCE,
                "StratoStreaming",
                S::StratoPredictionAction(StratoPredictionAction {
                    strato_prediction_source: StratoPredictionSource::STRATO_STREAMING,
                }),
            ),
            (
                GROK_ANNOTATION_ACTION,
                GROK_ANNOTATION_SOURCE,
                "GroxPtos",
                S::GrokAnnotationAction(GrokAnnotationAction {
                    grok_annotation_source: GrokAnnotationSource::GROX_PTOS,
                }),
            ),
        ] {
            decodes(
                |w| w.source_arm(arm, |w| w.enum_value(field, value)),
                source,
            );
        }
        decodes(
            |w| {
                w.source_arm(BOT_MAKER_ACTION, |w| {
                    w.field(TType::I64, RULE_ID);
                    w.i64(1209);
                });
            },
            S::BotMakerAction(BotMakerAction { rule_id: 1209 }),
        );
        decodes(
            |w| {
                w.source_arm(SEMANTIC_CORE_ACTION, |w| {
                    w.field(TType::Struct, TWEET_ENTITY_ANNOTATION);
                    for (id, value) in [(GROUP_ID, 54), (DOMAIN_ID, 148), (ENTITY_ID, 9)] {
                        w.field(TType::I64, id);
                        w.i64(value);
                    }
                    w.stop();
                });
            },
            S::SemanticCoreAction(SemanticCoreAction {
                tweet_entity_annotation: TweetEntityAnnotation {
                    group_id: Some(54),
                    domain_id: 148,
                    entity_id: 9,
                },
            }),
        );
        decodes(
            |w| {
                w.source_arm(BOUNCER_ACTION, |w| {
                    w.some(PLAN_ENTRY_ID, TType::I32, |w| {
                        w.proto.write_i32(1_610_280_154 ^ i32::MIN).unwrap();
                    });
                    w.none(ENROLLMENT_ID);
                });
            },
            S::BouncerAction(BouncerAction {
                plan_entry_id: Some(1_610_280_154),
                enrollment_id: None,
            }),
        );
    }

    #[test]
    fn an_unusable_source_users_or_countries_value_drops_only_that_field() {
        use strato_tags::*;
        let cases: [(&str, WriteLabel); 9] = [
            ("unknown arm", |w| {
                w.source_arm(java_hash("FutureAction"), |w| {
                    w.field(TType::I64, RULE_ID);
                    w.i64(1);
                });
            }),
            ("unknown enum value", |w| {
                w.source_arm(TOOL_ACTION, |w| {
                    w.enum_value(AGENT_TOOL, "FutureTool");
                    w.string(ACTOR_LDAP, "agent");
                });
            }),
            ("missing required field", |w| {
                w.source_arm(TOOL_ACTION, |w| w.enum_value(AGENT_TOOL, "Att"));
            }),
            ("field of another type", |w| {
                w.source_arm(BOT_MAKER_ACTION, |w| w.string(RULE_ID, "1209"));
            }),
            ("source of another type", |w| {
                w.some(SAFETY_LABEL_SOURCE, TType::String, |w| {
                    w.proto.write_string("ToolAction").unwrap();
                });
            }),
            ("users of another element type", |w| {
                w.list(APPLICABLE_USERS, TType::I64, 1, |w| w.i64(11));
            }),
            ("user without a user id", |w| {
                w.list(APPLICABLE_USERS, TType::Struct, 2, |w| {
                    w.field(TType::I64, USER_ID);
                    w.i64(11);
                    w.stop();
                    w.stop();
                });
            }),
            ("countries of another element type", |w| {
                w.list(APPLICABLE_COUNTRIES, TType::I32, 1, |w| {
                    w.proto.write_i32(1).unwrap();
                });
            }),
            ("countries not a list", |w| {
                w.some(APPLICABLE_COUNTRIES, TType::String, |w| {
                    w.proto.write_string("US").unwrap();
                });
            }),
        ];
        for (name, write) in cases {
            let bytes = malicious_url_label(|w| {
                write(w);
                w.score(0.5);
                w.some(CREATED_AT_MSEC, TType::I64, |w| w.i64(7));
            });
            assert_eq!(
                decode_mval(&bytes),
                Some(HashMap::from([(
                    SafetyLabelType::MALICIOUS_URL,
                    SafetyLabel {
                        created_at_msec: Some(7),
                        ..label(Some(0.5), None)
                    }
                )])),
                "{name}"
            );
        }
    }

    const MVAL_NONE_LABELS: &[u8] = &[
        0x0c, 0x00, 0x03, 0x0c, 0x5f, 0xff, 0x01, 0x23, 0x58, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn the_ias_reviewed_label_keeps_its_garm_categories() {
        let ias_label = |categories: &'static [&'static str]| {
            move |w: &mut V3Writer<'_>| {
                w.key("IasReviewed");
                w.some(strato_tags::LABEL_METADATA, TType::Struct, |w| {
                    w.some(strato_tags::ATTRIBUTES, TType::Struct, |w| {
                        w.field(TType::Struct, strato_tags::IAS_SCORE);
                        w.list(
                            strato_tags::GARM_SCORES,
                            TType::Struct,
                            categories.len() as i32,
                            |w| {
                                for category in categories {
                                    w.enum_value(java_hash("garmType"), "Adult");
                                    w.enum_value(strato_tags::GARM_CATEGORY, category);
                                    w.stop();
                                }
                            },
                        );
                        w.stop();
                        w.stop();
                    });
                    w.stop();
                });
                w.stop();
            }
        };
        let map = |categories| {
            label_map(
                2,
                |_| {},
                |_| {},
                |w| {
                    ias_label(categories)(w);
                    w.key("MaliciousUrl");
                    w.score(0.5);
                    w.stop();
                },
            )
        };

        let categories = |blob: Vec<u8>| {
            let labels = decode_mval(&blob).unwrap();
            assert_eq!(labels.len(), 2);
            let scores = labels[&SafetyLabelType::IAS_REVIEWED]
                .label_metadata
                .clone()?
                .attributes?
                .ias_score?
                .garm_scores?;
            Some(
                scores
                    .into_iter()
                    .map(|s| s.garm_category)
                    .collect::<Vec<_>>(),
            )
        };

        assert_eq!(
            categories(map(&["Safe", "MediumRisk", "Unheard"])),
            Some(vec![
                Some(GarmCategory::SAFE),
                Some(GarmCategory::MEDIUM_RISK),
                Some(GarmCategory::FLOOR),
            ])
        );
        assert_eq!(categories(map(&[])), Some(vec![]));
    }

    #[test]
    fn decode_mval_none_labels_returns_empty_map() {
        let result = decode_mval(MVAL_NONE_LABELS).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn void_containers_and_deep_lists_do_not_oom_spin_or_overflow() {
        let garm_void_list = label_map(
            1,
            |_| {},
            |_| {},
            |w| {
                w.key("IasReviewed");
                w.some(java_hash("labelMetadata"), TType::Struct, |w| {
                    w.some(java_hash("attributes"), TType::Struct, |w| {
                        w.field(TType::Struct, java_hash("IasScore"));
                        w.list(java_hash("garmScores"), TType::Void, 100_000_000, |_| {});
                        w.stop();
                        w.stop();
                    });
                    w.stop();
                });
                w.stop();
            },
        );
        let decoded = decode_mval(&garm_void_list).unwrap();
        let garm_scores = decoded[&SafetyLabelType::IAS_REVIEWED]
            .label_metadata
            .as_ref()
            .and_then(|m| m.attributes.as_ref())
            .and_then(|a| a.ias_score.as_ref())
            .and_then(|s| s.garm_scores.as_ref());
        assert_eq!(garm_scores, None);

        let skipped_void_containers = label_map(
            1,
            |_| {},
            |_| {},
            |w| {
                w.key("IasReviewed");
                w.field(TType::List, java_hash("unknownVoidList"));
                w.proto
                    .write_list_begin(&TListIdentifier::new(TType::Void, 100_000_000))
                    .unwrap();
                w.field(TType::Map, java_hash("unknownVoidMap"));
                w.proto
                    .write_map_begin(&TMapIdentifier::new(TType::Void, TType::Void, 50_000_000))
                    .unwrap();
                w.stop();
            },
        );
        assert!(decode_mval(&skipped_void_containers).is_some());

        let deep_lists = label_map(
            1,
            |_| {},
            |_| {},
            |w| {
                w.key("IasReviewed");
                let mut nested = vec![0x0f, 0x00, 0x01];
                nested.extend([0x0f, 0x00, 0x00, 0x00, 0x01].repeat(200));
                nested.extend([0x0a, 0x00, 0x00, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 1]);
                w.raw(&nested);
                w.stop();
            },
        );
        assert_eq!(decode_mval(&deep_lists), None);
    }
}
