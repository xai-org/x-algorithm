use xai_safety_label_store_proto as sls_pb;
use xai_x_thrift::tweet_safety_label::{
    AgentTool, BotMakerAction, GrokAnnotationAction, GrokAnnotationSource, PerspectivalUser,
    SafetyLabel, SafetyLabelSource, SafetyLabelType, ToolAction,
};

use crate::types::SafetyLabelMap;

pub fn proto_to_safety_label(label: sls_pb::SafetyLabel) -> SafetyLabel {
    SafetyLabel {
        score: label.score.map(thrift::OrderedFloat::from),
        applicable_users: (!label.applicable_users.is_empty()).then(|| {
            label
                .applicable_users
                .into_iter()
                .map(PerspectivalUser::new)
                .collect()
        }),
        holdback_experiment: label.holdback_experiment,
        source: label.source,
        safety_label_source: label.safety_label_source.map(|src| match src {
            sls_pb::safety_label::SafetyLabelSource::BotmakerAction(action) => {
                SafetyLabelSource::BotMakerAction(BotMakerAction::new(action.rule_id))
            }
            sls_pb::safety_label::SafetyLabelSource::ToolAction(action) => {
                SafetyLabelSource::ToolAction(ToolAction::new(
                    AgentTool::from(action.agent_tool),
                    action.actor_ldap,
                ))
            }
            sls_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(action) => {
                SafetyLabelSource::GrokAnnotationAction(GrokAnnotationAction::new(
                    GrokAnnotationSource::from(action.source),
                ))
            }
        }),
        created_at_msec: label.created_at_msec,
        expires_at_msec: label.expires_at_msec,
        label_metadata: None,
        applicable_countries: (!label.applicable_countries.is_empty())
            .then_some(label.applicable_countries),
    }
}

pub fn proto_to_safety_label_map(proto: sls_pb::SafetyLabelMap) -> SafetyLabelMap {
    proto
        .labels
        .into_iter()
        .map(|(type_id, label)| (SafetyLabelType::from(type_id), proto_to_safety_label(label)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn proto_safety_label_sources_and_fields_convert_to_thrift() {
        let botmaker = proto_to_safety_label(sls_pb::SafetyLabel {
            safety_label_source: Some(sls_pb::safety_label::SafetyLabelSource::BotmakerAction(
                sls_pb::BotmakerAction { rule_id: 42 },
            )),
            ..Default::default()
        });
        assert_eq!(
            botmaker.safety_label_source,
            Some(SafetyLabelSource::BotMakerAction(BotMakerAction::new(42)))
        );

        let grok = proto_to_safety_label(sls_pb::SafetyLabel {
            safety_label_source: Some(
                sls_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                    sls_pb::GrokAnnotationAction { source: 1 },
                ),
            ),
            ..Default::default()
        });
        assert_eq!(
            grok.safety_label_source,
            Some(SafetyLabelSource::GrokAnnotationAction(
                GrokAnnotationAction::new(GrokAnnotationSource::GROX_PTOS)
            ))
        );

        assert_eq!(
            proto_to_safety_label(sls_pb::SafetyLabel::default()).safety_label_source,
            None
        );

        let full = sls_pb::SafetyLabel {
            score: Some(0.75),
            applicable_users: vec![7, 8],
            holdback_experiment: Some(true),
            source: Some("model".to_owned()),
            created_at_msec: Some(100),
            expires_at_msec: Some(200),
            applicable_countries: vec!["us".to_owned(), "de".to_owned()],
            safety_label_source: Some(sls_pb::safety_label::SafetyLabelSource::ToolAction(
                sls_pb::ToolAction {
                    agent_tool: 15,
                    actor_ldap: "someone".to_owned(),
                },
            )),
        };
        let proto = sls_pb::SafetyLabelMap {
            labels: HashMap::from([(1, full), (2, sls_pb::SafetyLabel::default())]),
        };

        assert_eq!(
            proto_to_safety_label_map(proto),
            SafetyLabelMap::from([
                (
                    SafetyLabelType::from(1),
                    SafetyLabel {
                        score: Some(thrift::OrderedFloat::from(0.75)),
                        applicable_users: Some(vec![
                            PerspectivalUser::new(7),
                            PerspectivalUser::new(8),
                        ]),
                        holdback_experiment: Some(true),
                        source: Some("model".to_owned()),
                        safety_label_source: Some(SafetyLabelSource::ToolAction(ToolAction::new(
                            AgentTool::BME,
                            "someone".to_owned(),
                        ))),
                        created_at_msec: Some(100),
                        expires_at_msec: Some(200),
                        label_metadata: None,
                        applicable_countries: Some(vec!["us".to_owned(), "de".to_owned()]),
                    }
                ),
                (SafetyLabelType::from(2), SafetyLabel::default()),
            ])
        );
    }
}
