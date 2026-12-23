use std::collections::HashMap;
use std::sync::LazyLock;

use xai_x_thrift::tweet_safety_label::SafetyLabel;
pub use xai_x_thrift::tweet_safety_label::SafetyLabelType;

pub type SafetyLabelMap = HashMap<SafetyLabelType, SafetyLabel>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetyLabelFailure {
    LookupFailed,
    BatchFailed,
}

const THRIFT_IDL: &str = include_str!("../../xai-x-thrift/thrift/tweet_safety_label.thrift");

pub(crate) fn idl_enum_values(name: &str) -> impl Iterator<Item = (&'static str, i32)> {
    let Some((body, _)) = THRIFT_IDL
        .split_once(&format!("enum {name} {{"))
        .and_then(|(_, rest)| rest.split_once('}'))
    else {
        panic!("tweet_safety_label.thrift has no enum {name}");
    };
    body.lines()
        .map(|line| line.split_once("//").map_or(line, |(code, _)| code).trim())
        .filter(|line| !line.is_empty())
        .map(move |line| {
            line.strip_suffix(',')
                .unwrap_or(line)
                .split_once('=')
                .and_then(|(ident, value)| Some((ident.trim(), value.trim().parse().ok()?)))
                .unwrap_or_else(|| panic!("enum {name} line {line:?} is not IDENT = integer"))
        })
}

pub(crate) fn is_placeholder(ident: &str, value: i32) -> bool {
    ["RESERVED_", "DEPRECATED_LABEL_"].iter().any(|prefix| {
        ident
            .strip_prefix(prefix)
            .and_then(|suffix| suffix.parse::<i32>().ok())
            == Some(value)
    })
}

pub fn safety_label_metas() -> &'static [SafetyLabelMeta] {
    static METAS: LazyLock<Vec<SafetyLabelMeta>> = LazyLock::new(|| {
        idl_enum_values("SafetyLabelType")
            .filter(|&(ident, value)| !is_placeholder(ident, value))
            .map(|(ident, value)| SafetyLabelMeta {
                ident,
                label_type: SafetyLabelType::from(value),
                strato_name: snake_to_pascal(ident).leak(),
            })
            .collect()
    });
    &METAS
}

pub(crate) fn snake_to_pascal(ident: &str) -> String {
    let mut out = String::with_capacity(ident.len());
    for word in ident.split('_') {
        let mut chars = word.chars();
        let Some(head) = chars.next() else {
            continue;
        };
        out.push(head.to_ascii_uppercase());
        if word.bytes().any(|b| b.is_ascii_lowercase()) {
            out.push_str(chars.as_str());
        } else {
            for c in chars {
                out.push(c.to_ascii_lowercase());
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafetyLabelMeta {
    pub ident: &'static str,
    pub label_type: SafetyLabelType,
    pub strato_name: &'static str,
}

pub fn label_meta(label_type: SafetyLabelType) -> Option<&'static SafetyLabelMeta> {
    safety_label_metas()
        .iter()
        .find(|m| m.label_type == label_type)
}

pub fn label_type_from_ident(ident: &str) -> Option<SafetyLabelType> {
    safety_label_metas()
        .iter()
        .find(|m| m.ident == ident)
        .map(|m| m.label_type)
}

pub fn strato_name(label_type: SafetyLabelType) -> Option<&'static str> {
    label_meta(label_type).map(|m| m.strato_name)
}

pub fn label_type_from_strato_name(name: &str) -> Option<SafetyLabelType> {
    safety_label_metas()
        .iter()
        .find(|m| m.strato_name == name)
        .map(|m| m.label_type)
}

pub fn encode_pkey(tweet_id: i64) -> [u8; 8] {
    (tweet_id ^ i64::MIN).to_be_bytes()
}

pub fn encode_lkey(label_type: SafetyLabelType) -> [u8; 4] {
    (i32::from(label_type) ^ i32::MIN).to_be_bytes()
}

pub fn decode_lkey_bytes(bytes: [u8; 4]) -> SafetyLabelType {
    SafetyLabelType::from(i32::from_be_bytes(bytes) ^ i32::MIN)
}

pub mod serde_label_type {
    use serde::{Deserialize, Deserializer, Serializer};
    use xai_x_thrift::tweet_safety_label::SafetyLabelType;

    pub fn serialize<S>(lt: &SafetyLabelType, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_i32(i32::from(*lt))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<SafetyLabelType, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = i32::deserialize(deserializer)?;
        Ok(SafetyLabelType::from(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_labels_keep_their_values_and_strato_names() {
        for line in include_str!("../tests/fixtures/mapped_labels.txt").lines() {
            let [ident, value, strato_name] = line.split(' ').collect::<Vec<_>>()[..] else {
                panic!("expected IDENT value StratoName in {line:?}");
            };
            let meta = label_meta(SafetyLabelType::from(value.parse::<i32>().unwrap()));
            assert_eq!(
                meta.map(|meta| (meta.ident, meta.strato_name)),
                Some((ident, strato_name))
            );
        }
    }

    #[test]
    fn mixed_case_words_keep_their_case() {
        for (ident, expected) in [
            ("PAdmin", "PAdmin"),
            ("Pandabear", "Pandabear"),
            ("TOP_VEG", "TopVeg"),
            ("RTP_PLUGIN", "RtpPlugin"),
            ("BA2", "Ba2"),
        ] {
            assert_eq!(snake_to_pascal(ident), expected);
        }
    }

    #[test]
    fn lookups_roundtrip() {
        for meta in safety_label_metas() {
            assert_eq!(label_meta(meta.label_type), Some(meta));
            assert_eq!(label_type_from_ident(meta.ident), Some(meta.label_type));
            assert_eq!(strato_name(meta.label_type), Some(meta.strato_name));
            assert_eq!(
                label_type_from_strato_name(meta.strato_name),
                Some(meta.label_type)
            );
        }
        let spam = label_meta(SafetyLabelType::SPAM).unwrap();
        assert_eq!(spam.ident, "SPAM");
        assert_eq!(spam.strato_name, "Spam");
    }

    #[test]
    fn unmapped_labels_return_none() {
        assert_eq!(strato_name(SafetyLabelType::DEPRECATED_LABEL_144), None);
        assert_eq!(label_meta(SafetyLabelType::DEPRECATED_LABEL_144), None);
        assert_eq!(label_type_from_strato_name("NoSuchLabel"), None);
        assert_eq!(label_type_from_ident("NO_SUCH_LABEL"), None);
    }

    #[test]
    fn pkey_encoding_roundtrip() {
        let tweet_id: i64 = 1234567890123;
        let encoded = encode_pkey(tweet_id);
        let raw = i64::from_be_bytes(encoded);
        let decoded = raw ^ i64::MIN;
        assert_eq!(decoded, tweet_id);
    }

    #[test]
    fn native_encoding_sort_order() {
        let neg = encode_pkey(-1i64);
        let zero = encode_pkey(0i64);
        let pos = encode_pkey(1i64);
        assert!(neg < zero);
        assert!(zero < pos);
    }

    #[test]
    fn lkey_encoding_roundtrip() {
        let label_type = SafetyLabelType::BOUNCE;
        let encoded = encode_lkey(label_type);
        assert_eq!(decode_lkey_bytes(encoded), label_type);
    }
}
