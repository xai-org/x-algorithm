pub use xai_x_thrift::tweet_safety_label::SafetyLabelType;

use xai_safety_label_store_proto as sls_pb;

#[derive(Clone, Debug, Default)]
struct LabelSet {
    words: [u64; 4],
    overflow: Vec<SafetyLabelType>,
}

impl LabelSet {
    #[inline]
    fn slot(label: SafetyLabelType) -> Option<(usize, u64)> {
        let raw = u32::try_from(label.0).ok()?;
        let word = usize::try_from(raw / 64).ok()?;
        (word < 4).then(|| (word, 1u64 << (raw % 64)))
    }

    #[inline]
    fn insert(&mut self, label: SafetyLabelType) {
        if let Some((word, bit)) = Self::slot(label) {
            if let Some(slot) = self.words.get_mut(word) {
                *slot |= bit;
            }
        } else if !self.overflow.contains(&label) {
            self.overflow.push(label);
        }
    }

    #[inline]
    fn contains(&self, label: SafetyLabelType) -> bool {
        if let Some((word, bit)) = Self::slot(label) {
            self.words.get(word).is_some_and(|w| w & bit != 0)
        } else {
            self.overflow.contains(&label)
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0
            && self.overflow.is_empty()
    }
}

#[derive(Clone, Debug, Default)]
pub struct SafetyLabelMap {
    types: LabelSet,
    by_agent: LabelSet,
    sources: Vec<(SafetyLabelType, String)>,
}

impl SafetyLabelMap {
            pub(crate) const SOURCE_READ_LABELS: [SafetyLabelType; 7] = [
        SafetyLabelType::LOW_QUALITY,
        SafetyLabelType::MISINFO_CIVIC,
        SafetyLabelType::MISINFO_GENERIC,
        SafetyLabelType::MISINFO_MEDICAL,
        SafetyLabelType::MISINFO_CRISIS,
        SafetyLabelType::IPI_DEVELOPMENT_ONLY,
        SafetyLabelType::FOR_EMERGENCY_USE_ONLY,
    ];

    #[cfg(test)]
    pub fn new(label_types: impl IntoIterator<Item = SafetyLabelType>) -> Self {
        let mut types = LabelSet::default();
        for label in label_types {
            types.insert(label);
        }
        Self {
            types,
            by_agent: LabelSet::default(),
            sources: Vec::new(),
        }
    }

    #[cfg(test)]
    pub fn assigned_by_agent(mut self, label_type: SafetyLabelType) -> Self {
        self.by_agent.insert(label_type);
        self
    }

    #[cfg(test)]
    pub fn with_source(mut self, label_type: SafetyLabelType, source: &str) -> Self {
        self.types.insert(label_type);
        self.sources.push((label_type, source.to_owned()));
        self
    }

    pub fn from_proto_label_types(proto: &sls_pb::SafetyLabelMap) -> Self {
        let mut map = Self::default();
        for (&label_type, label) in &proto.labels {
            let label_type = SafetyLabelType(label_type);
            map.types.insert(label_type);
            if matches!(
                label.safety_label_source,
                Some(sls_pb::safety_label::SafetyLabelSource::ToolAction(_))
            ) {
                map.by_agent.insert(label_type);
            }
            if let Some(source) = &label.source
                && Self::SOURCE_READ_LABELS.contains(&label_type)
            {
                map.sources.push((label_type, source.clone()));
            }
        }
        map
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.types.is_empty()
    }

    #[inline]
    pub fn has_label(&self, label_type: SafetyLabelType) -> bool {
        self.types.contains(label_type)
    }

        #[inline]
    pub fn is_by_agent(&self, label_type: SafetyLabelType) -> bool {
        self.by_agent.contains(label_type)
    }

        pub fn source(&self, label_type: SafetyLabelType) -> Option<&str> {
        self.sources
            .iter()
            .find(|(held, _)| *held == label_type)
            .map(|(_, source)| source.as_str())
    }
}
