use xai_safety_label_store_proto as sls_pb;

pub(crate) fn label_is_live(expires_at_msec: Option<i64>, now_ms: i64) -> bool {
    match expires_at_msec {
        Some(expires_at_msec) => expires_at_msec.wrapping_sub(now_ms) > 0,
        None => true,
    }
}

pub(crate) fn drop_expired_labels(
    map: &sls_pb::SafetyLabelMap,
    now_ms: i64,
) -> sls_pb::SafetyLabelMap {
    sls_pb::SafetyLabelMap {
        labels: map
            .labels
            .iter()
            .filter(|(_, label)| label_is_live(label.expires_at_msec, now_ms))
            .map(|(id, label)| (*id, label.clone()))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn label(expires_at_msec: Option<i64>) -> sls_pb::SafetyLabel {
        sls_pb::SafetyLabel {
            expires_at_msec,
            ..sls_pb::SafetyLabel::default()
        }
    }

    #[test]
    fn label_is_live_handles_expiry_boundaries_and_wrapping_edges() {
        assert!(label_is_live(None, 10_000));
        assert!(label_is_live(Some(10_001), 10_000));
        assert!(!label_is_live(Some(10_000), 10_000));
        assert!(!label_is_live(Some(9_999), 10_000));
        assert!(label_is_live(Some(i64::MIN), 10_000));
        assert!(!label_is_live(Some(i64::MAX), i64::MAX));
    }

    #[test]
    fn drop_expired_labels_keeps_only_live_entries() {
        let map = sls_pb::SafetyLabelMap {
            labels: HashMap::from([
                (1, label(None)),
                (2, label(Some(10_000))),
                (3, label(Some(10_001))),
            ]),
        };
        let live = drop_expired_labels(&map, 10_000);
        let mut keys: Vec<i32> = live.labels.keys().copied().collect();
        keys.sort_unstable();
        assert_eq!(keys, vec![1, 3]);
    }
}
