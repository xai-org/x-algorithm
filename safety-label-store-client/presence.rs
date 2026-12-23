use std::collections::HashMap;
use std::fmt;
use std::iter::FusedIterator;
use std::marker::PhantomData;

use xai_safety_label_store::{SafetyLabelFailure, SafetyLabelType};
use xai_visibility_common::safety_label_wire::MAX_PRESENCE_LABEL_TYPES;

#[inline]
pub(crate) const fn valid_bits_mask(requested_len: usize) -> u64 {
    if requested_len == 0 {
        0
    } else if requested_len >= MAX_PRESENCE_LABEL_TYPES {
        u64::MAX
    } else {
        (1u64 << requested_len) - 1
    }
}

pub(crate) const fn assert_valid_schema(wire_types: &[i32], label_count: usize) {
    assert!(
        !wire_types.is_empty(),
        "label schema must declare at least one label",
    );
    assert!(
        wire_types.len() <= MAX_PRESENCE_LABEL_TYPES,
        "label schema exceeds maximum of 64 labels",
    );
    assert!(
        wire_types.len() == label_count,
        "label schema ALL length must match WIRE_LABEL_TYPES length",
    );
    let mut outer = wire_types;
    while let Some((&head, tail)) = outer.split_first() {
        let mut inner = tail;
        while let Some((&other, rest)) = inner.split_first() {
            assert!(
                head != other,
                "label schema contains duplicate SafetyLabelType",
            );
            inner = rest;
        }
        outer = tail;
    }
}

pub trait LabelSchema: __macro_support::SealedSchema {
        #[inline]
    fn safety_label_type(self) -> SafetyLabelType {
        usize::try_from(self.bit_index())
            .ok()
            .and_then(|idx| Self::WIRE_LABEL_TYPES.get(idx))
            .copied()
            .map(SafetyLabelType::from)
            .unwrap_or(SafetyLabelType(0))
    }
}

mod sealed_value {
    use super::{LabelSchema, Presence};

    pub trait SealedValue: Copy {
        const MAX_LABELS: usize;
        fn from_mask(mask: u64) -> Self;
    }

    impl<S: LabelSchema> SealedValue for Presence<S> {
        const MAX_LABELS: usize = S::WIRE_LABEL_TYPES.len();

        #[inline]
        fn from_mask(mask: u64) -> Self {
            Self::from_bits(mask)
        }
    }

    impl SealedValue for bool {
        const MAX_LABELS: usize = 1;

        #[inline]
        fn from_mask(mask: u64) -> Self {
            (mask & 1) != 0
        }
    }
}

#[doc(hidden)]
pub trait PresenceValue: sealed_value::SealedValue {}

impl<S: LabelSchema> PresenceValue for Presence<S> {}
impl PresenceValue for bool {}

#[derive(Clone, Copy)]
enum SpecRepr {
    Static(&'static [i32]),
    Single([i32; 1]),
}

#[derive(Clone, Copy)]
pub struct LabelPresenceSpec(SpecRepr);

impl LabelPresenceSpec {
        #[inline]
    pub const fn for_schema<S: LabelSchema>() -> Self {
        const {
            assert_valid_schema(S::WIRE_LABEL_TYPES, S::ALL.len());
        }
        Self(SpecRepr::Static(S::WIRE_LABEL_TYPES))
    }

        #[inline]
    pub const fn for_label(label: SafetyLabelType) -> Self {
        Self(SpecRepr::Single([label.0]))
    }

        #[inline]
    pub const fn wire_types(&self) -> &[i32] {
        match &self.0 {
            SpecRepr::Static(slice) => slice,
            SpecRepr::Single(one) => one.as_slice(),
        }
    }
}

impl PartialEq for LabelPresenceSpec {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.wire_types() == other.wire_types()
    }
}

impl Eq for LabelPresenceSpec {}

impl fmt::Debug for LabelPresenceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("LabelPresenceSpec")
            .field(&self.wire_types())
            .finish()
    }
}

#[derive(Clone, Debug, Default)]
pub struct RawPresenceBatch {
    label_count: u8,
    masks: Vec<u64>,
    failures: Vec<(usize, SafetyLabelFailure)>,
}

impl PartialEq for RawPresenceBatch {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.masks == other.masks && self.failures == other.failures
    }
}

impl Eq for RawPresenceBatch {}

impl RawPresenceBatch {
        pub fn new(
        label_count: usize,
        mut masks: Vec<u64>,
        mut failures: Vec<(usize, SafetyLabelFailure)>,
    ) -> Self {
        let is_clean = failures
            .windows(2)
            .all(|w| w.first().zip(w.get(1)).is_some_and(|(a, b)| a.0 < b.0))
            && failures.last().is_none_or(|&(i, _)| i < masks.len());
        if !is_clean {
            failures.retain(|&(i, _)| i < masks.len());
            failures.sort_unstable_by_key(|&(i, _)| i);
            failures.dedup_by_key(|(i, _)| *i);
        }

        let clamped_count = label_count.min(MAX_PRESENCE_LABEL_TYPES);
        let valid = valid_bits_mask(clamped_count);
        if valid != u64::MAX {
            for mask in &mut masks {
                *mask &= valid;
            }
        }
        for &(idx, _) in &failures {
            if let Some(mask) = masks.get_mut(idx) {
                *mask = 0;
            }
        }
        let label_count = u8::try_from(clamped_count).unwrap_or(64);
        Self {
            label_count,
            masks,
            failures,
        }
    }

        pub fn empty(tweet_count: usize) -> Self {
        Self {
            label_count: 0,
            masks: vec![0; tweet_count],
            failures: Vec::new(),
        }
    }

        pub fn all_failed(tweet_count: usize, failure: SafetyLabelFailure) -> Self {
        Self {
            label_count: 0,
            masks: vec![0; tweet_count],
            failures: (0..tweet_count).map(|idx| (idx, failure)).collect(),
        }
    }

        #[inline]
    pub fn len(&self) -> usize {
        self.masks.len()
    }

        #[inline]
    pub fn is_empty(&self) -> bool {
        self.masks.is_empty()
    }

        #[inline]
    pub fn failed_count(&self) -> usize {
        self.failures.len()
    }

    fn clamp_to(&mut self, max_labels: usize) {
        if usize::from(self.label_count) <= max_labels {
            return;
        }
        let valid = valid_bits_mask(max_labels);
        if valid != u64::MAX {
            for mask in &mut self.masks {
                *mask &= valid;
            }
        }
        self.label_count = u8::try_from(max_labels.min(MAX_PRESENCE_LABEL_TYPES)).unwrap_or(64);
    }

    #[inline]
    fn get_raw(&self, index: usize) -> Option<Result<u64, SafetyLabelFailure>> {
        let &mask = self.masks.get(index)?;
        if !self.failures.is_empty()
            && let Ok(pos) = self.failures.binary_search_by_key(&index, |&(i, _)| i)
            && let Some(&(_, failure)) = self.failures.get(pos)
        {
            return Some(Err(failure));
        }
        Some(Ok(mask))
    }

    #[inline]
    fn results(&self) -> RawPresenceResults<'_> {
        RawPresenceResults {
            masks: self.masks.iter(),
            failures: &self.failures,
            index: 0,
        }
    }

    fn index_by_id(
        &self,
        tweet_ids: &[u64],
    ) -> (HashMap<u64, Result<u64, SafetyLabelFailure>>, usize) {
        assert_eq!(
            tweet_ids.len(),
            self.masks.len(),
            "PresenceBatch::into_by_id tweet_ids length ({}) does not match batch length ({})",
            tweet_ids.len(),
            self.masks.len(),
        );
        let mut entries = HashMap::with_capacity(tweet_ids.len());
        let mut failures = self.failures.as_slice();
        let mut failed_count = 0usize;
        for (idx, (&id, &mask)) in tweet_ids.iter().zip(self.masks.iter()).enumerate() {
            let entry = if let Some((&(fail_idx, failure), rest)) = failures.split_first()
                && fail_idx == idx
            {
                failures = rest;
                Err(failure)
            } else {
                Ok(mask)
            };
            entries.entry(id).or_insert_with(|| {
                if entry.is_err() {
                    failed_count += 1;
                }
                entry
            });
        }
        (entries, failed_count)
    }
}

struct RawPresenceResults<'a> {
    masks: std::slice::Iter<'a, u64>,
    failures: &'a [(usize, SafetyLabelFailure)],
    index: usize,
}

impl Iterator for RawPresenceResults<'_> {
    type Item = Result<u64, SafetyLabelFailure>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let &mask = self.masks.next()?;
        let idx = self.index;
        self.index += 1;
        if let Some((&(fail_idx, failure), rest)) = self.failures.split_first()
            && fail_idx == idx
        {
            self.failures = rest;
            return Some(Err(failure));
        }
        Some(Ok(mask))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.masks.size_hint()
    }
}

impl ExactSizeIterator for RawPresenceResults<'_> {
    fn len(&self) -> usize {
        self.masks.len()
    }
}

impl FusedIterator for RawPresenceResults<'_> {}

struct LabelBitsIter<S> {
    remaining: u64,
    _schema: PhantomData<fn() -> S>,
}

impl<S: LabelSchema> Iterator for LabelBitsIter<S> {
    type Item = S;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.remaining != 0 {
            let tz = self.remaining.trailing_zeros();
            self.remaining &= self.remaining - 1;
            if let Ok(bit) = usize::try_from(tz)
                && let Some(&label) = S::ALL.get(bit)
            {
                return Some(label);
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

impl<S: LabelSchema> ExactSizeIterator for LabelBitsIter<S> {
    fn len(&self) -> usize {
        usize::try_from(self.remaining.count_ones()).unwrap_or(usize::MAX)
    }
}

impl<S: LabelSchema> FusedIterator for LabelBitsIter<S> {}

pub struct LabelSet<S> {
    bits: u64,
    _schema: PhantomData<fn() -> S>,
}

impl<S> Clone for LabelSet<S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for LabelSet<S> {}

impl<S> PartialEq for LabelSet<S> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl<S> Eq for LabelSet<S> {}

impl<S> LabelSet<S> {
        pub const EMPTY: Self = Self {
        bits: 0,
        _schema: PhantomData,
    };

    #[inline]
    pub(crate) const fn from_bits(bits: u64) -> Self {
        Self {
            bits,
            _schema: PhantomData,
        }
    }

        #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
            _schema: PhantomData,
        }
    }

        #[inline]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }
}

impl<S: LabelSchema> LabelSet<S> {
        pub const ALL: Self = {
        assert_valid_schema(S::WIRE_LABEL_TYPES, S::ALL.len());
        Self {
            bits: valid_bits_mask(S::WIRE_LABEL_TYPES.len()),
            _schema: PhantomData,
        }
    };

        #[inline]
    pub fn iter(self) -> impl ExactSizeIterator<Item = S> + FusedIterator {
        LabelBitsIter {
            remaining: self.bits,
            _schema: PhantomData,
        }
    }
}

impl<S: LabelSchema + fmt::Debug> fmt::Debug for LabelSet<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

pub struct Presence<S> {
    bits: u64,
    _schema: PhantomData<fn() -> S>,
}

impl<S> Clone for Presence<S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for Presence<S> {}

impl<S> PartialEq for Presence<S> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl<S> Eq for Presence<S> {}

impl<S> Presence<S> {
        pub const EMPTY: Self = Self {
        bits: 0,
        _schema: PhantomData,
    };

    #[inline]
    pub(crate) const fn from_bits(bits: u64) -> Self {
        Self {
            bits,
            _schema: PhantomData,
        }
    }

        #[inline]
    pub const fn has_any(self, labels: LabelSet<S>) -> bool {
        (self.bits & labels.bits) != 0
    }

        #[inline]
    pub const fn has_all(self, labels: LabelSet<S>) -> bool {
        (self.bits & labels.bits) == labels.bits
    }

        #[inline]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

        #[inline]
    pub const fn count(self) -> u32 {
        self.bits.count_ones()
    }
}

impl<S: LabelSchema> Presence<S> {
        #[inline]
    pub fn has(self, label: S) -> bool {
        ((self.bits >> label.bit_index()) & 1) != 0
    }

        #[inline]
    pub fn iter(self) -> impl ExactSizeIterator<Item = S> + FusedIterator {
        LabelBitsIter {
            remaining: self.bits,
            _schema: PhantomData,
        }
    }
}

impl<S> From<LabelSet<S>> for Presence<S> {
    #[inline]
    fn from(labels: LabelSet<S>) -> Self {
        Self::from_bits(labels.bits)
    }
}

impl<S: LabelSchema> From<S> for Presence<S> {
    #[inline]
    fn from(label: S) -> Self {
        Self::from_bits(1u64 << label.bit_index())
    }
}

impl<S: LabelSchema + fmt::Debug> fmt::Debug for Presence<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

pub struct PresenceBatch<T> {
    raw: RawPresenceBatch,
    _item: PhantomData<fn() -> T>,
}

impl<T> fmt::Debug for PresenceBatch<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PresenceBatch")
            .field("len", &self.len())
            .field("failed_count", &self.failed_count())
            .finish()
    }
}

impl<T> PresenceBatch<T> {
        #[inline]
    pub fn len(&self) -> usize {
        self.raw.len()
    }

        #[inline]
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

        #[inline]
    pub fn failed_count(&self) -> usize {
        self.raw.failed_count()
    }
}

impl<T: PresenceValue> PresenceBatch<T> {
    pub(crate) fn from_raw(mut raw: RawPresenceBatch) -> Self {
        raw.clamp_to(T::MAX_LABELS);
        Self {
            raw,
            _item: PhantomData,
        }
    }

        #[inline]
    pub fn get(&self, index: usize) -> Option<Result<T, SafetyLabelFailure>> {
        self.raw.get_raw(index).map(|res| res.map(T::from_mask))
    }

        #[inline]
    pub fn results(
        &self,
    ) -> impl ExactSizeIterator<Item = Result<T, SafetyLabelFailure>> + FusedIterator + '_ {
        self.raw.results().map(|res| res.map(T::from_mask))
    }

        pub fn into_by_id(self, tweet_ids: &[u64]) -> PresenceById<T> {
        let (entries, failed_count) = self.raw.index_by_id(tweet_ids);
        PresenceById {
            entries,
            failed_count,
            _item: PhantomData,
        }
    }
}

pub struct PresenceById<T> {
    entries: HashMap<u64, Result<u64, SafetyLabelFailure>>,
    failed_count: usize,
    _item: PhantomData<fn() -> T>,
}

impl<T> fmt::Debug for PresenceById<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PresenceById")
            .field("len", &self.len())
            .field("failed_count", &self.failed_count())
            .finish()
    }
}

impl<T> PresenceById<T> {
        #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

        #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

        #[inline]
    pub fn failed_count(&self) -> usize {
        self.failed_count
    }
}

impl<T: PresenceValue> PresenceById<T> {
        #[inline]
    pub fn get(&self, tweet_id: u64) -> Option<Result<T, SafetyLabelFailure>> {
        self.entries
            .get(&tweet_id)
            .copied()
            .map(|res| res.map(T::from_mask))
    }
}

#[doc(hidden)]
pub mod __macro_support {
    use xai_safety_label_store::SafetyLabelType;
    use xai_visibility_common::safety_label_wire::MAX_PRESENCE_LABEL_TYPES;

    use super::{LabelSchema, LabelSet, assert_valid_schema as validate_schema};

    pub trait SealedSchema: Copy + Eq + Sized + Send + Sync + 'static {
        const WIRE_LABEL_TYPES: &'static [i32];
        const ALL: &'static [Self];
        fn bit_index(self) -> u32;
    }

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    pub struct LabelIndex(u8);

    impl LabelIndex {
        #[inline]
        pub const fn from_wire_types(wire_types: &[i32], label: SafetyLabelType) -> Self {
            assert!(
                !wire_types.is_empty() && wire_types.len() <= MAX_PRESENCE_LABEL_TYPES,
                "label schema must declare between 1 and 64 labels",
            );
            let mut slice = wire_types;
            let mut idx = 0u8;
            let mut found = false;
            let mut result = 0u8;
            while let Some((&head, tail)) = slice.split_first() {
                if head == label.0 {
                    found = true;
                    result = idx;
                    break;
                }
                idx = idx.saturating_add(1);
                slice = tail;
            }
            assert!(found, "label not present in schema");
            Self(result)
        }

        #[inline]
        pub const fn bit(self) -> u64 {
            1u64 << self.0
        }

        #[inline]
        pub const fn as_u32(self) -> u32 {
            self.0 as u32
        }

        #[inline]
        pub const fn as_usize(self) -> usize {
            self.0 as usize
        }
    }

    #[inline]
    pub const fn label_wire_id(label: SafetyLabelType) -> i32 {
        label.0
    }

    #[inline]
    pub const fn assert_valid_schema(wire_types: &[i32], label_count: usize) {
        validate_schema(wire_types, label_count);
    }

    #[inline]
    pub const fn label_set_from_bits<S: LabelSchema>(bits: u64) -> LabelSet<S> {
        LabelSet::from_bits(bits)
    }
}

#[macro_export]
macro_rules! label_schema {
    (
        $(#[$meta:meta])*
        $vis:vis $name:ident: $($label:ident),+ $(,)?
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        $vis struct $name($crate::__macro_support::LabelIndex);

        const _: () = {
            $crate::__macro_support::assert_valid_schema(
                <$name as $crate::__macro_support::SealedSchema>::WIRE_LABEL_TYPES,
                <$name as $crate::__macro_support::SealedSchema>::ALL.len(),
            );
        };

        impl $name {
            $(
                pub const $label: Self = Self($crate::__macro_support::LabelIndex::from_wire_types(
                    <Self as $crate::__macro_support::SealedSchema>::WIRE_LABEL_TYPES,
                    $crate::SafetyLabelType::$label,
                ));
            )+

            #[doc(hidden)]
            #[inline]
            pub const fn __bit(self) -> u64 {
                self.0.bit()
            }
        }

        impl $crate::__macro_support::SealedSchema for $name {
            const WIRE_LABEL_TYPES: &'static [i32] = &[
                $( $crate::__macro_support::label_wire_id($crate::SafetyLabelType::$label) ),+
            ];

            const ALL: &'static [Self] = &[
                $( Self::$label ),+
            ];

            #[inline]
            fn bit_index(self) -> u32 {
                self.0.as_u32()
            }
        }

        impl $crate::LabelSchema for $name {}

        impl ::core::fmt::Debug for $name {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                const NAMES: &[&str] = &[ $( ::core::stringify!($label) ),+ ];
                match NAMES.get(self.0.as_usize()) {
                    ::core::option::Option::Some(name) => ::core::fmt::Display::fmt(name, f),
                    ::core::option::Option::None => {
                        ::core::write!(f, "{}({})", ::core::stringify!($name), self.0.as_u32())
                    }
                }
            }
        }
    };
}

#[macro_export]
macro_rules! label_set {
    ($schema:ty: $($label:ident),+ $(,)?) => {{
        const {
            let mut bits = 0u64;
            $(
                let label: $schema = <$schema>::$label;
                bits |= label.__bit();
            )+
            $crate::__macro_support::label_set_from_bits::<$schema>(bits)
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::__macro_support::SealedSchema;

    label_schema!(ThreeLabels: SPAM, NSFW_HIGH_PRECISION, SOFT_NSFW);

    label_schema!(
        Full64Labels:
        SPAM, LOW_QUALITY, NSFW_HIGH_PRECISION, NSFW_HIGH_RECALL, ABUSIVE, ABUSIVE_HIGH_RECALL,
        LOW_QUALITY_HIGH_RECALL, PERSONA_NON_GRATA, RECOMMENDATIONS_LOW_QUALITY, EXPERIMENTATION,
        SPAM_HIGH_RECALL, DUPLICATE_CONTENT, LIVE_LOW_QUALITY, NSFA_HIGH_RECALL, PDNA,
        SEARCH_BLACKLIST, LOW_QUALITY_MENTION, BYSTANDER_ABUSIVE, AUTOMATION_HIGH_RECALL,
        GORE_AND_VIOLENCE, UNTRUSTED_URL, GORE_AND_VIOLENCE_HIGH_RECALL, NSFW_VIDEO,
        NSFW_NEAR_PERFECT, AUTOMATION, NSFW_CARD_IMAGE, DUPLICATE_MENTION, ABUSIVE_HIGH_RECALL_2,
        BYSTANDER_ABUSIVE_2, EXPERIMENTATION_2, ABUSIVE_HIGH_RECALL_3, BYSTANDER_ABUSIVE_3,
        EXPERIMENTATION_3, BOUNCE, HIGH_TOXICITY_SCORE, HIGH_PBLOCK_SCORE,
        EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_1, EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_2,
        EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_3, EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_4,
        FOR_EMERGENCY_USE_ONLY, EXPERIMENTAL_1_SEH, EXPERIMENTAL_2_SEH, EXPERIMENTAL_3_SEH,
        EXPERIMENTAL_4_SEH, EXPERIMENTAL_5_SEH, EXPERIMENTAL_6_SEH, EXPERIMENTAL_7_SEH,
        EXPERIMENTAL_8_SEH, EXPERIMENTAL_9_SEH, EXPERIMENTAL_10_SEH,
        SEARCH_HIGH_VISIBILITY_DENYLIST, HIGH_PROACTIVE_TOS_SCORE, SAFETY_CRISIS,
        EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_5, EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_6,
        EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_7, EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_8,
        EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_9, EXPERIMENTAL_HIGH_HEALTH_MODEL_SCORE_10,
        HIGH_P_SPAMMY_TWEET_SCORE, DO_NOT_AMPLIFY, MISINFO_CIVIC, MISINFO_COVID19,
    );

    const NSFW_LABELS: LabelSet<ThreeLabels> =
        label_set!(ThreeLabels: NSFW_HIGH_PRECISION, SOFT_NSFW);
    const SPAM_LABELS: LabelSet<ThreeLabels> = label_set!(ThreeLabels: SPAM);

    #[test]
    fn static_schema_normalizes_bits_failures_sets_and_by_id() {
        assert_eq!(NSFW_LABELS.union(SPAM_LABELS), LabelSet::<ThreeLabels>::ALL);
        assert_eq!(
            NSFW_LABELS.iter().collect::<Vec<_>>(),
            vec![ThreeLabels::NSFW_HIGH_PRECISION, ThreeLabels::SOFT_NSFW]
        );
        assert_eq!(
            ThreeLabels::SOFT_NSFW.safety_label_type(),
            SafetyLabelType::SOFT_NSFW
        );
        assert_eq!(format!("{:?}", ThreeLabels::SOFT_NSFW), "SOFT_NSFW");

        assert!(Presence::<ThreeLabels>::EMPTY.is_empty());
        assert_eq!(
            Presence::from(ThreeLabels::SPAM).iter().collect::<Vec<_>>(),
            vec![ThreeLabels::SPAM]
        );
        assert_eq!(
            Presence::from(NSFW_LABELS).iter().collect::<Vec<_>>(),
            vec![ThreeLabels::NSFW_HIGH_PRECISION, ThreeLabels::SOFT_NSFW]
        );

        let raw = RawPresenceBatch::new(
            64,
            vec![0b101 | (1u64 << 60), 0b010, 0, 1u64 << 60],
            vec![
                (1, SafetyLabelFailure::LookupFailed),
                (1, SafetyLabelFailure::BatchFailed),
                (99, SafetyLabelFailure::BatchFailed),
            ],
        );
        let batch = PresenceBatch::<Presence<ThreeLabels>>::from_raw(raw);
        assert_eq!(batch.len(), 4);
        assert_eq!(batch.failed_count(), 1);

        let results: Vec<_> = batch.results().collect();
        let first = results[0].unwrap();
        assert!(first.has(ThreeLabels::SPAM));
        assert!(!first.has(ThreeLabels::NSFW_HIGH_PRECISION));
        assert!(first.has_any(NSFW_LABELS));
        assert!(!first.has_all(NSFW_LABELS));
        assert!(first.has_all(label_set!(ThreeLabels: SPAM, SOFT_NSFW)));
        assert!(!first.has_any(LabelSet::EMPTY));
        assert_eq!(first.count(), 2);
        assert_eq!(
            first.iter().collect::<Vec<_>>(),
            vec![ThreeLabels::SPAM, ThreeLabels::SOFT_NSFW]
        );
        assert_eq!(results[1], Err(SafetyLabelFailure::LookupFailed));
        assert!(results[2].unwrap().is_empty());
        assert!(results[3].unwrap().is_empty());
        assert_eq!(batch.get(0), Some(Ok(first)));
        assert_eq!(batch.get(4), None);

        let by_id = batch.into_by_id(&[10, 20, 30, 10]);
        assert_eq!(by_id.len(), 3);
        assert_eq!(by_id.failed_count(), 1);
        assert_eq!(by_id.get(10), Some(Ok(first)));
        assert_eq!(by_id.get(20), Some(Err(SafetyLabelFailure::LookupFailed)));
        assert_eq!(by_id.get(999), None);

        let bit63 = label_set!(Full64Labels: MISINFO_COVID19);
        let full = PresenceBatch::<Presence<Full64Labels>>::from_raw(RawPresenceBatch::new(
            Full64Labels::WIRE_LABEL_TYPES.len(),
            vec![1u64 << 63],
            Vec::new(),
        ));
        let p63 = full.get(0).unwrap().unwrap();
        assert!(!p63.has(Full64Labels::SPAM));
        assert!(p63.has(Full64Labels::MISINFO_COVID19));
        assert!(p63.has_all(bit63));
        assert_eq!(
            p63.iter().collect::<Vec<_>>(),
            vec![Full64Labels::MISINFO_COVID19]
        );
    }

    #[test]
    fn single_label_spec_batch_and_by_id() {
        label_schema!(OneSoftNsfw: SOFT_NSFW);
        let for_label = LabelPresenceSpec::for_label(SafetyLabelType::SOFT_NSFW);
        let for_schema = LabelPresenceSpec::for_schema::<OneSoftNsfw>();
        assert_eq!(for_label, for_schema);
        assert_eq!(for_label.wire_types(), &[SafetyLabelType::SOFT_NSFW.0]);

        let raw = RawPresenceBatch::new(
            1,
            vec![0b11, 0b10, 0b01, 0],
            vec![(2, SafetyLabelFailure::LookupFailed)],
        );
        let batch = PresenceBatch::<bool>::from_raw(raw);
        assert_eq!(batch.len(), 4);
        assert_eq!(batch.failed_count(), 1);
        assert_eq!(
            batch.results().collect::<Vec<_>>(),
            vec![
                Ok(true),
                Ok(false),
                Err(SafetyLabelFailure::LookupFailed),
                Ok(false),
            ]
        );
        assert_eq!(batch.get(0), Some(Ok(true)));
        assert_eq!(batch.get(4), None);

        let by_id = batch.into_by_id(&[10, 20, 30, 10]);
        assert_eq!(by_id.len(), 3);
        assert_eq!(by_id.failed_count(), 1);
        assert_eq!(by_id.get(10), Some(Ok(true)));
        assert_eq!(by_id.get(20), Some(Ok(false)));
        assert_eq!(by_id.get(30), Some(Err(SafetyLabelFailure::LookupFailed)));
        assert_eq!(by_id.get(999), None);

        for (batch_len, ids) in [(3, &[10, 20][..]), (2, &[10, 20, 30][..])] {
            let batch = PresenceBatch::<bool>::from_raw(RawPresenceBatch::empty(batch_len));
            let err = std::panic::catch_unwind(move || batch.into_by_id(ids)).unwrap_err();
            let message = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(
                message.contains("does not match batch length"),
                "unexpected panic message: {message}"
            );
        }
    }
}
