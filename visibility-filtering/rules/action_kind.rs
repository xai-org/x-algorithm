use crate::hydration::Hydrators;
use crate::models::{Verdict, VerdictAction};

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum ActionKind {
    Appealable,
    Drop,
    Tombstone,
    FosnrSoftIntervention,
    FosnrInterstitial,
    LabelInterstitial,
    MediaRestriction,
    SoftIntervention,
    LimitedEngagement,
}

#[derive(Clone, Copy)]
pub(super) struct Filled {
    pub(super) label_interstitial: bool,
    pub(super) media: bool,
    pub(super) engagement: bool,
}

impl ActionKind {
    pub(crate) const fn severity(self) -> u8 {
        match self {
            Self::Appealable => 18,
            Self::Drop => 17,
            Self::Tombstone => 16,
            Self::FosnrSoftIntervention | Self::FosnrInterstitial => 13,
            Self::LabelInterstitial => 11,
            Self::MediaRestriction => 10,
            Self::SoftIntervention => 8,
            Self::LimitedEngagement => 6,
        }
    }

    pub(super) const fn suppressed_by(self, filled: Filled) -> bool {
        match self {
            Self::LabelInterstitial => filled.label_interstitial,
            Self::MediaRestriction => filled.media,
            Self::SoftIntervention => filled.label_interstitial || filled.media,
            Self::Appealable
            | Self::Drop
            | Self::Tombstone
            | Self::FosnrSoftIntervention
            | Self::FosnrInterstitial
            | Self::LimitedEngagement => false,
        }
    }

    pub(super) const fn admits_defaults(self, filled: Filled) -> bool {
        let own_slot_filled = match self {
            Self::LabelInterstitial => filled.label_interstitial,
            Self::MediaRestriction => filled.media,
            Self::LimitedEngagement => filled.engagement,
            Self::Appealable
            | Self::Drop
            | Self::Tombstone
            | Self::FosnrSoftIntervention
            | Self::FosnrInterstitial
            | Self::SoftIntervention => false,
        };
        !own_slot_filled && !self.suppressed_by(filled)
    }

    pub(super) const fn bucket(self) -> Bucket {
        match self {
            Self::Appealable
            | Self::Drop
            | Self::Tombstone
            | Self::FosnrSoftIntervention
            | Self::FosnrInterstitial => Bucket::Withholding,
            Self::LabelInterstitial | Self::MediaRestriction | Self::SoftIntervention => {
                Bucket::Media
            }
            Self::LimitedEngagement => Bucket::Engagement,
        }
    }

    pub(crate) const fn verdict_action(self) -> VerdictAction {
        match self {
            Self::Appealable => VerdictAction::Appealable,
            Self::Drop => VerdictAction::Drop,
            Self::Tombstone => VerdictAction::Tombstone,
            Self::FosnrInterstitial | Self::LabelInterstitial | Self::MediaRestriction => {
                VerdictAction::Interstitial
            }
            Self::FosnrSoftIntervention | Self::SoftIntervention => VerdictAction::SoftIntervention,
            Self::LimitedEngagement => VerdictAction::LimitedEngagement,
        }
    }

    #[cfg(test)]
    pub(super) const fn catalog(self) -> (&'static str, &'static str) {
        match self {
            Self::Appealable => ("appealable", "fosnr"),
            Self::Drop => ("drop", "withholding"),
            Self::Tombstone => ("tombstone", "withholding"),
            Self::FosnrSoftIntervention => ("fosnr soft intervention", "fosnr"),
            Self::FosnrInterstitial => ("fosnr interstitial", "fosnr"),
            Self::LabelInterstitial => ("label interstitial", "label-interstitial"),
            Self::MediaRestriction => ("media restriction", "media"),
            Self::SoftIntervention => ("soft intervention", "fosnr"),
            Self::LimitedEngagement => ("limited engagement", "engagement"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Bucket {
    Withholding,
    Media,
    Engagement,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Defaults {
    withholding: Hydrators,
    media: Hydrators,
    engagement: Hydrators,
}

impl Defaults {
    pub(super) fn admit(&mut self, bucket: Bucket, reads: Hydrators) {
        let slot = match bucket {
            Bucket::Withholding => &mut self.withholding,
            Bucket::Media => &mut self.media,
            Bucket::Engagement => &mut self.engagement,
        };
        *slot = slot.union(reads);
    }

    pub(super) fn relied_on_by(self, verdict: &Verdict) -> Hydrators {
        let keep = match verdict {
            Verdict::Withheld(decided) => decided.value.kind().bucket(),
            Verdict::Fosnr(decided) => decided.value.kind().bucket(),
            Verdict::Shown { .. } => Bucket::Engagement,
        };
        match keep {
            Bucket::Withholding => self.withholding,
            Bucket::Media => self.withholding.union(self.media),
            Bucket::Engagement => self.withholding.union(self.media).union(self.engagement),
        }
    }
}
