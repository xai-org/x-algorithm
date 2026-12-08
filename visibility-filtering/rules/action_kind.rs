use crate::hydration::Hydrators;
use crate::models::{Verdict, VerdictAction};

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr, strum::VariantArray)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum ActionKind {
    Appealable,
    Drop,
    Tombstone,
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
            Self::LabelInterstitial => 11,
            Self::MediaRestriction => 10,
            Self::SoftIntervention => 8,
            Self::LimitedEngagement => 6,
        }
    }

    pub(super) const fn kept_by(self, filled: Filled) -> Option<Effect> {
        match self {
            Self::LabelInterstitial if filled.label_interstitial => {
                Some(Effect::KeptEarlierLabelInterstitial)
            }
            Self::MediaRestriction if filled.media => Some(Effect::KeptEarlierMedia),
            Self::SoftIntervention if filled.label_interstitial => {
                Some(Effect::KeptEarlierLabelInterstitial)
            }
            Self::SoftIntervention if filled.media => Some(Effect::KeptEarlierMediaInsteadOfFosnr),
            Self::Appealable
            | Self::Drop
            | Self::Tombstone
            | Self::LabelInterstitial
            | Self::MediaRestriction
            | Self::SoftIntervention
            | Self::LimitedEngagement => None,
        }
    }

    pub(super) const fn admits_defaults(self, filled: Filled) -> bool {
        let own_slot_filled = match self {
            Self::LabelInterstitial => filled.label_interstitial,
            Self::MediaRestriction => filled.media,
            Self::LimitedEngagement => filled.engagement,
            Self::Appealable | Self::Drop | Self::Tombstone | Self::SoftIntervention => false,
        };
        !own_slot_filled && self.kept_by(filled).is_none()
    }

    pub(super) const fn bucket(self) -> Bucket {
        match self {
            Self::Appealable | Self::Drop | Self::Tombstone => Bucket::Withholding,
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
            Self::LabelInterstitial | Self::MediaRestriction => VerdictAction::Interstitial,
            Self::SoftIntervention => VerdictAction::SoftIntervention,
            Self::LimitedEngagement => VerdictAction::LimitedEngagement,
        }
    }

    #[cfg(test)]
    pub(super) const fn ends_the_fold(self) -> bool {
        matches!(
            self,
            Self::Appealable | Self::Drop | Self::Tombstone | Self::SoftIntervention
        )
    }

    #[cfg(test)]
    pub(super) const fn lands_in_fosnr(self) -> bool {
        matches!(self, Self::Appealable | Self::SoftIntervention)
    }

    #[cfg(test)]
    pub(super) const fn catalog(self) -> (&'static str, &'static str) {
        match self {
            Self::Appealable => ("appealable", "fosnr"),
            Self::Drop => ("drop", "withholding"),
            Self::Tombstone => ("tombstone", "withholding"),
            Self::LabelInterstitial => ("label interstitial", "label-interstitial"),
            Self::MediaRestriction => ("media restriction", "media"),
            Self::SoftIntervention => ("soft intervention", "fosnr"),
            Self::LimitedEngagement => ("limited engagement", "engagement"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    DidNotApply,
    Decided,
    AfterTerminal,
    FilledMedia,
    KeptEarlierMedia,
    KeptEarlierMediaInsteadOfFosnr,
    FilledLabelInterstitial,
    KeptEarlierLabelInterstitial,
    FilledEngagement,
    AddedEngagementReason,
    DuplicateEngagementReason,
    SkippedByExperiment,
}

impl Effect {
    pub(super) const fn changes_verdict(self) -> bool {
        match self {
            Self::Decided
            | Self::FilledMedia
            | Self::FilledLabelInterstitial
            | Self::FilledEngagement
            | Self::AddedEngagementReason => true,
            Self::DidNotApply
            | Self::AfterTerminal
            | Self::KeptEarlierMedia
            | Self::KeptEarlierMediaInsteadOfFosnr
            | Self::KeptEarlierLabelInterstitial
            | Self::DuplicateEngagementReason
            | Self::SkippedByExperiment => false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(super) enum Bucket {
    Withholding = 0,
    Media = 1,
    Engagement = 2,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Defaults([Hydrators; 3]);

impl Defaults {
    #[expect(clippy::indexing_slicing, reason = "Bucket has 3 variants (0..=2)")]
    pub(super) fn get(self, bucket: Bucket) -> Hydrators {
        self.0[bucket as usize]
    }

    #[expect(clippy::indexing_slicing, reason = "Bucket has 3 variants (0..=2)")]
    pub(super) fn admit(&mut self, bucket: Bucket, reads: Hydrators) {
        self.0[bucket as usize] = self.0[bucket as usize].union(reads);
    }

    pub(super) fn relied_on_by(self, verdict: &Verdict) -> Self {
        let keep = match verdict {
            Verdict::Withheld(decided) => decided.value.kind().bucket(),
            Verdict::Fosnr(decided) => decided.value.kind().bucket(),
            Verdict::Shown { .. } => return self,
        };
        let mut retained = Self::default();
        for bucket in [Bucket::Withholding, Bucket::Media, Bucket::Engagement] {
            if bucket <= keep {
                retained.admit(bucket, self.get(bucket));
            }
        }
        retained
    }

    pub(super) fn all(self) -> Hydrators {
        self.0[0].union(self.0[1]).union(self.0[2])
    }
}
