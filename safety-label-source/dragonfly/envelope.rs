use std::collections::HashMap;
use std::sync::LazyLock;
use std::time::Duration;

use prost::Message;
use rustc_hash::FxHashSet;
use xai_cache::Key;
use xai_feature_switches::{FeatureSwitches, RecipientBuilder};
use xai_safety_label_store::types::safety_label_metas;
use xai_visibility_filtering_proto as vf_pb;

use crate::decode::{self, RawSafetyLabel};
use crate::metrics::RefreshResult;
use crate::remote::prefixed_key;
use crate::source::drop_expired_labels;

const KEY_PREFIX: &str = "sls:";
const VALUE_VERSION: u8 = 2;
const REFRESH_AFTER: Duration = Duration::from_secs(60);
const MIN_TTL: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelCachePolicy {
    pub found_ttl: Duration,
    pub not_found_ttl: Duration,
    pub refresh_cutoff_ms: u64,
}

impl Default for LabelCachePolicy {
    fn default() -> Self {
        Self {
            found_ttl: Duration::from_secs(24 * 60 * 60),
            not_found_ttl: Duration::from_secs(60 * 60),
            refresh_cutoff_ms: 0,
        }
    }
}

impl LabelCachePolicy {
    pub fn from_feature_switches(feature_switches: &FeatureSwitches) -> Self {
        let results = feature_switches.match_recipient(&RecipientBuilder::new().build());
        let value = |key| {
            results
                .get_i64_no_impression(key)
                .and_then(|value| u64::try_from(value).ok())
        };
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
pub(super) enum Status {
    Found(vf_pb::SafetyLabelMap),
    NotFound,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fill {
    pub(super) filled_at_ms: u64,
    pub(super) step: u8,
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

#[derive(Clone, PartialEq, prost::Message)]
pub(super) struct StoredEntry {
    #[prost(uint64, tag = "1")]
    pub(super) filled_at_ms: u64,
    #[prost(uint32, tag = "2")]
    pub(super) step: u32,
    #[prost(message, repeated, tag = "3")]
    pub(super) items: Vec<StoredItem>,
}

#[derive(Clone, PartialEq, prost::Message)]
pub(super) struct StoredItem {
    #[prost(bytes = "vec", tag = "1")]
    pub(super) lkey: Vec<u8>,
    #[prost(bytes = "vec", tag = "2")]
    pub(super) mval: Vec<u8>,
}

pub(super) fn encode_entry(fill: Fill, items: Vec<RawSafetyLabel>) -> Vec<u8> {
    let entry = StoredEntry {
        filled_at_ms: fill.filled_at_ms,
        step: u32::from(fill.step),
        items: items
            .into_iter()
            .map(|item| StoredItem {
                lkey: item.lkey.to_vec(),
                mval: item.mval,
            })
            .collect(),
    };
    let mut buf = vec![VALUE_VERSION];
    buf.extend(entry.encode_to_vec());
    buf
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Envelope {
    pub(super) fill: Fill,
    pub(super) status: Status,
}

impl Envelope {
    pub(super) fn decode(bytes: &[u8]) -> Option<Self> {
        let (&version, body) = bytes.split_first()?;
        if version != VALUE_VERSION {
            return None;
        }
        let entry = StoredEntry::decode(body).ok()?;
        let fill = Fill {
            filled_at_ms: entry.filled_at_ms,
            step: u8::try_from(entry.step).ok()?,
        };
        if entry.items.is_empty() {
            return Some(Self {
                fill,
                status: Status::NotFound,
            });
        }
        if entry.items.iter().any(|item| item.lkey.len() != 4) {
            return None;
        }
        let labels = decode::raw_label_pairs(entry.items.iter().map(|item| {
            let lkey: [u8; 4] = item.lkey.as_slice().try_into().unwrap_or([0; 4]);
            (lkey, item.mval.as_slice())
        }))?;
        Some(Self {
            fill,
            status: Status::Found(twemcache_types_only(labels)),
        })
    }

    pub(super) fn is_live(&self, context: &ReadContext) -> bool {
        let ttl = match self.status {
            Status::Found(_) => context.policy.found_ttl,
            Status::NotFound => context.policy.not_found_ttl,
        };
        context.now_ms.saturating_sub(self.fill.filled_at_ms) < millis(ttl.max(MIN_TTL))
    }

    pub(super) fn filtered(&self, now_ms: u64) -> Self {
        let status = match &self.status {
            Status::Found(labels) => Status::Found(filtered_labels(labels, now_ms)),
            Status::NotFound => Status::NotFound,
        };
        Self {
            fill: self.fill,
            status,
        }
    }

    pub(super) fn answers(&self, labels: &vf_pb::SafetyLabelMap) -> bool {
        match &self.status {
            Status::Found(cached) => cached == labels,
            Status::NotFound => labels.labels.is_empty(),
        }
    }

    pub(super) fn refresh_result(&self, reread: &vf_pb::SafetyLabelMap) -> RefreshResult {
        let empty = HashMap::new();
        let entry_labels = match &self.status {
            Status::Found(labels) => &labels.labels,
            Status::NotFound => &empty,
        };
        if reread
            .labels
            .keys()
            .any(|label_type| !entry_labels.contains_key(label_type))
        {
            return RefreshResult::Added;
        }
        if entry_labels.len() > reread.labels.len() {
            return RefreshResult::Removed;
        }
        let mut rewritten = false;
        for (label_type, cached) in entry_labels {
            let Some(served) = reread.labels.get(label_type) else {
                return RefreshResult::Removed;
            };
            if cached == served {
                continue;
            }
            if differs_only_in_created_at(cached, served) {
                rewritten = true;
            } else {
                return RefreshResult::Changed;
            }
        }
        if rewritten {
            RefreshResult::Rewritten
        } else {
            RefreshResult::Unchanged
        }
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

fn differs_only_in_created_at(a: &vf_pb::SafetyLabel, b: &vf_pb::SafetyLabel) -> bool {
    let vf_pb::SafetyLabel {
        score,
        applicable_users,
        holdback_experiment,
        source,
        created_at_msec,
        expires_at_msec,
        applicable_countries,
        safety_label_source,
    } = a;
    created_at_msec != &b.created_at_msec
        && score == &b.score
        && applicable_users == &b.applicable_users
        && holdback_experiment == &b.holdback_experiment
        && source == &b.source
        && expires_at_msec == &b.expires_at_msec
        && applicable_countries == &b.applicable_countries
        && safety_label_source == &b.safety_label_source
}

pub(super) fn filtered_labels(
    labels: &vf_pb::SafetyLabelMap,
    now_ms: u64,
) -> vf_pb::SafetyLabelMap {
    let now_ms = i64::try_from(now_ms).unwrap_or(i64::MAX);
    twemcache_types_only(drop_expired_labels(labels, now_ms))
}

fn twemcache_types_only(mut labels: vf_pb::SafetyLabelMap) -> vf_pb::SafetyLabelMap {
    static DECODED: LazyLock<FxHashSet<i32>> = LazyLock::new(|| {
        safety_label_metas()
            .iter()
            .map(|meta| i32::from(meta.label_type))
            .collect()
    });
    labels
        .labels
        .retain(|label_type, _| DECODED.contains(label_type));
    labels
}

pub(super) fn cache_key(tweet_id: u64) -> Key {
    prefixed_key(KEY_PREFIX, tweet_id)
}

pub(crate) fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
pub(super) const TEST_VALUE_VERSION: u8 = VALUE_VERSION;

#[cfg(test)]
mod tests {
    use super::*;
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
            encode_entry(fill(BASE_MS, 1), vec![item]),
            [
                &[VALUE_VERSION, 0x08][..],
                &filled_at,
                &[0x10, 0x01, 0x1A, 0x0A, 0x0A, 0x04, 0x80, 0x00, 0x00, 0x01, 0x12, 0x02],
                &[0xDE, 0xAD],
            ]
            .concat()
        );
        assert_eq!(
            encode_entry(fill(BASE_MS, 0), Vec::new()),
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
}
