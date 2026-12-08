use serde::{Deserialize, Serialize};
use thrift::protocol::{TInputProtocol, TOutputProtocol, TType};
use xai_strato::MValCodec;
use xai_visibility_filtering_proto as vf_pb;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct KeywordMatch {
    pub keyword: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, strum::FromRepr)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SafetyResultReason {
    Episodic = 1,
    AbuseEpisodicEncourageSelfHarm = 2,
    AbuseEpisodicHatefulConduct = 3,
    AbuseGlorificationOfViolence = 4,
    AbuseGratuitousGore = 5,
    AbuseMobHarassment = 6,
    AbuseMomentOfDeathOrDeceasedUser = 7,
    AbusePrivateInformation = 8,
    AbuseRightToPrivacy = 9,
    AbuseThreatToExpose = 10,
    AbuseViolentSexualConduct = 11,
    AbuseViolentThreatHatefulConduct = 12,
    AbuseViolentThreatOrBounty = 13,
    OneOff = 14,
    VotingMisinformation = 15,
    HackedMaterials = 16,
    Scams = 17,
    PlatformManipulation = 18,
    MisinfoCivic = 19,
    MisinfoCovid19 = 20,
    MisinfoGeneric = 21,
    MisinfoMedical = 22,
    MisinfoCrisis = 23,
    DevelopmentOnlyPublicInterest = 24,
    FosnrHatefulConduct = 25,
    FosnrAbuse = 26,
    FosnrUnspecified = 27,
    FosnrViolentSpeech = 28,
    FosnrCivicIntegrity = 29,
    FosnrSyntheticAndManipulatedMedia = 30,
    NsfwHighPrecision = 31,
    GoreAndViolenceHighPrecision = 32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct SafetyResult {
    pub reason: Option<SafetyResultReason>,
    pub action: Action,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub enum Action {
    #[default]
    NotEvaluated,
    Allow,
    Drop(DropReason),
    Interstitial,
    Downrank,
    Tombstone,
    Avoid,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct DropReason {}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum FilteredReason {
    ContainNsfwMedia,
    AuthorBlockViewer,
    PossiblyUndesirable,
    UnspecifiedReason,
    AuthorAccountIsInactive,
    AuthorIsProtected,
    AuthorIsUnsafe,
    ReportedTweet,
    TweetMatchesViewerMutedKeyword(KeywordMatch),
    TweetIsBounced,
    SafetyResult(SafetyResult),
    AuthorIsDeactivated,
    AuthorIsSuspended,
    ViewerMutesAuthor,
    TweetIsNullcast,
    ExclusiveTweet,
    ViewerBlocksAuthor,
}

enum ThriftField {
    Consumed,
    Skip,
}

fn read_thrift_struct(
    proto: &mut dyn TInputProtocol,
    mut on_field: impl FnMut(Option<i16>, &mut dyn TInputProtocol) -> ThriftField,
) {
    proto.read_struct_begin().unwrap();
    loop {
        let field = proto.read_field_begin().unwrap();
        if field.field_type == TType::Stop {
            break;
        }
        if matches!(on_field(field.id, proto), ThriftField::Skip) {
            proto.skip(field.field_type).unwrap();
        }
        proto.read_field_end().unwrap();
    }
    proto.read_struct_end().unwrap();
}

macro_rules! mval_decode_struct {
    ($ty:ty, |$proto:ident| $body:block) => {
        impl MValCodec for $ty {
            fn thrift_type() -> TType {
                TType::Struct
            }

            fn from_thrift($proto: &mut dyn TInputProtocol) -> Self $body

            fn to_thrift(&self, _proto: &mut dyn TOutputProtocol) {
                panic!(concat!("Not implemented: to_thrift for ", stringify!($ty)))
            }
        }
    };
}

mval_decode_struct!(KeywordMatch, |proto| {
    let mut keyword = String::new();
    read_thrift_struct(proto, |id, proto| match id {
        Some(1) => {
            keyword = proto.read_string().unwrap();
            ThriftField::Consumed
        }
        _ => ThriftField::Skip,
    });
    KeywordMatch { keyword }
});

mval_decode_struct!(SafetyResult, |proto| {
    let mut reason = None;
    let mut action = Action::default();
    read_thrift_struct(proto, |id, proto| match id {
        Some(1) => {
            reason = usize::try_from(proto.read_i32().unwrap())
                .ok()
                .and_then(SafetyResultReason::from_repr);
            ThriftField::Consumed
        }
        Some(2) => {
            action = Action::from_thrift(proto);
            ThriftField::Consumed
        }
        _ => ThriftField::Skip,
    });
    SafetyResult { reason, action }
});

mval_decode_struct!(Action, |proto| {
    let mut result = Action::NotEvaluated;
    read_thrift_struct(proto, |id, proto| match id {
        Some(3) => {
            result = Action::Drop(DropReason::from_thrift(proto));
            ThriftField::Consumed
        }
        Some(13) => {
            read_thrift_struct(proto, |sub_id, _| {
                if sub_id == Some(5) {
                    result = Action::Avoid;
                }
                ThriftField::Skip
            });
            ThriftField::Consumed
        }
        other => {
            if let Some(action) = match other {
                Some(1) => Some(Action::NotEvaluated),
                Some(2) => Some(Action::Allow),
                Some(6) => Some(Action::Tombstone),
                Some(15) => Some(Action::Avoid),
                _ => None,
            } {
                result = action;
            }
            ThriftField::Skip
        }
    });
    result
});

mval_decode_struct!(DropReason, |proto| {
    read_thrift_struct(proto, |_, _| ThriftField::Skip);
    DropReason {}
});

mval_decode_struct!(FilteredReason, |proto| {
    let mut result = FilteredReason::UnspecifiedReason;
    read_thrift_struct(proto, |id, proto| {
        match id {
            Some(9) => {
                result =
                    FilteredReason::TweetMatchesViewerMutedKeyword(KeywordMatch::from_thrift(proto))
            }
            Some(11) => result = FilteredReason::SafetyResult(SafetyResult::from_thrift(proto)),
            Some(id) if let Some(reason) = Self::of_bool_field(id) => {
                proto.read_bool().unwrap();
                result = reason;
            }
            _ => return ThriftField::Skip,
        }
        ThriftField::Consumed
    });
    result
});

macro_rules! proto_oneof {
    (
        $model:ident <-> $proto:path { $field:ident: $oneof:path },
        default: $default:ident,
        $(thrift_bools: [$($tid:literal => $t_unit:ident),* $(,)?],)?
        bool_variants: [$($unit:ident),* $(,)?],
        payload_variants: [$($payload:ident),* $(,)?] $(,)?
    ) => {
        $(
            impl $model {
                fn of_bool_field(id: i16) -> Option<Self> {
                    Some(match id {
                        $($tid => Self::$t_unit,)*
                        _ => return None,
                    })
                }
            }
        )?

        impl From<$proto> for $model {
            fn from(value: $proto) -> Self {
                use $oneof as P;
                match value.$field {
                    $($(Some(P::$t_unit(_)) => Self::$t_unit,)*)?
                    $(Some(P::$unit(_)) => Self::$unit,)*
                    $(Some(P::$payload(v)) => Self::$payload(v.into()),)*
                    None => Self::$default,
                }
            }
        }

        impl From<$model> for $proto {
            fn from(value: $model) -> Self {
                use $oneof as P;
                let $field = Some(match value {
                    $($($model::$t_unit => P::$t_unit(true),)*)?
                    $($model::$unit => P::$unit(true),)*
                    $($model::$payload(v) => P::$payload(v.into()),)*
                });
                $proto { $field }
            }
        }
    };
}

impl From<vf_pb::KeywordMatch> for KeywordMatch {
    fn from(value: vf_pb::KeywordMatch) -> Self {
        Self {
            keyword: value.keyword,
        }
    }
}

impl From<KeywordMatch> for vf_pb::KeywordMatch {
    fn from(value: KeywordMatch) -> Self {
        Self {
            keyword: value.keyword,
        }
    }
}

impl From<vf_pb::DropReason> for DropReason {
    fn from(_: vf_pb::DropReason) -> Self {
        Self {}
    }
}

impl From<DropReason> for vf_pb::DropReason {
    fn from(_: DropReason) -> Self {
        Self {}
    }
}

impl From<vf_pb::SafetyResult> for SafetyResult {
    fn from(value: vf_pb::SafetyResult) -> Self {
        Self {
            reason: None,
            action: value.action.map(Action::from).unwrap_or_default(),
        }
    }
}

impl From<SafetyResult> for vf_pb::SafetyResult {
    fn from(value: SafetyResult) -> Self {
        Self {
            action: Some(value.action.into()),
        }
    }
}

proto_oneof! {
    Action <-> vf_pb::Action { kind: vf_pb::action::Kind },
    default: NotEvaluated,
    bool_variants: [NotEvaluated, Allow, Interstitial, Downrank, Tombstone, Avoid],
    payload_variants: [Drop],
}

proto_oneof! {
    FilteredReason <-> vf_pb::FilteredReason { reason: vf_pb::filtered_reason::Reason },
    default: UnspecifiedReason,
    thrift_bools: [
        1 => ContainNsfwMedia,
        2 => AuthorBlockViewer,
        3 => PossiblyUndesirable,
        4 => UnspecifiedReason,
        5 => AuthorAccountIsInactive,
        6 => AuthorIsProtected,
        7 => AuthorIsUnsafe,
        8 => ReportedTweet,
        10 => TweetIsBounced,
        12 => AuthorIsDeactivated,
        13 => AuthorIsSuspended,
        14 => ViewerMutesAuthor,
        15 => TweetIsNullcast,
        16 => ExclusiveTweet,
    ],
    bool_variants: [ViewerBlocksAuthor],
    payload_variants: [TweetMatchesViewerMutedKeyword, SafetyResult],
}

#[cfg(test)]
mod proto_conversion_tests {
    use super::*;

    #[test]
    fn roundtrip_keyword_match_reason() {
        let model_reason = FilteredReason::TweetMatchesViewerMutedKeyword(KeywordMatch {
            keyword: "spoilers".to_string(),
        });
        let proto_reason: vf_pb::FilteredReason = model_reason.clone().into();
        let back_to_model: FilteredReason = proto_reason.into();
        assert_eq!(model_reason, back_to_model);
    }

    #[test]
    fn map_safety_result_with_action() {
        let model_safety = SafetyResult {
            reason: Some(SafetyResultReason::MisinfoGeneric),
            action: Action::Drop(DropReason {}),
        };
        let proto: vf_pb::SafetyResult = model_safety.clone().into();
        let back: SafetyResult = proto.into();
        assert!(back.reason.is_none());
        assert!(matches!(back.action, Action::Drop(_)));
    }
}
