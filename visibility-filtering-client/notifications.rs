use std::num::NonZeroU64;

use anyhow::{bail, Result};
use xai_visibility_filtering_proto as vf_pb;
use xai_x_thrift::safety_level::SafetyLevel;

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    strum::IntoStaticStr,
    strum::VariantArray,
)]
#[strum(serialize_all = "snake_case")]
pub enum NotificationKind {
    Follow,
    FollowRequestAccepted,
    Mention,
    Reply,
    MediaTagged,
    Like,
    Repost,
    Quote,
    ContactJoined,
    AddedToList,
    ListSubscription,
}

impl NotificationKind {
    pub const fn level(self) -> SafetyLevel {
        match self {
            Self::Follow => SafetyLevel::NOTIFICATIONS_FOLLOW,
            Self::FollowRequestAccepted
            | Self::Mention
            | Self::Reply
            | Self::MediaTagged
            | Self::Like
            | Self::Repost
            | Self::Quote
            | Self::ContactJoined
            | Self::AddedToList
            | Self::ListSubscription => SafetyLevel::NOTIFICATIONS_WRITER_V2,
        }
    }

    pub fn of_proto(kind: &vf_pb::notification::Kind) -> (Self, Option<u64>) {
        use vf_pb::notification::Kind;
        match kind {
            Kind::Follow(_) => (Self::Follow, None),
            Kind::FollowRequestAccepted(_) => (Self::FollowRequestAccepted, None),
            Kind::Mention(vf_pb::Mention { post_id }) => (Self::Mention, Some(*post_id)),
            Kind::Reply(vf_pb::Reply { post_id }) => (Self::Reply, Some(*post_id)),
            Kind::MediaTagged(vf_pb::MediaTagged { post_id }) => {
                (Self::MediaTagged, Some(*post_id))
            }
            Kind::Like(vf_pb::Like { post_id }) => (Self::Like, Some(*post_id)),
            Kind::Repost(vf_pb::Repost { source_post_id }) => (Self::Repost, Some(*source_post_id)),
            Kind::Quote(vf_pb::Quote { post_id }) => (Self::Quote, Some(*post_id)),
            Kind::ContactJoined(_) => (Self::ContactJoined, None),
            Kind::AddedToList(_) => (Self::AddedToList, None),
            Kind::ListSubscription(_) => (Self::ListSubscription, None),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Notification {
    Follow {
        actor_id: u64,
    },
    FollowRequestAccepted {
        actor_id: u64,
    },
    Like {
        actor_id: u64,
        post_id: NonZeroU64,
    },
    Repost {
        actor_id: u64,
        source_post_id: NonZeroU64,
    },
    ContactJoined {
        actor_id: u64,
    },
    AddedToList {
        actor_id: u64,
    },
    ListSubscription {
        actor_id: u64,
    },
}

impl Notification {
    pub(crate) fn into_proto(self) -> vf_pb::Notification {
        use vf_pb::notification::Kind;
        let (actor_id, kind) = match self {
            Self::Follow { actor_id } => (actor_id, Kind::Follow(vf_pb::Follow {})),
            Self::FollowRequestAccepted { actor_id } => (
                actor_id,
                Kind::FollowRequestAccepted(vf_pb::FollowRequestAccepted {}),
            ),
            Self::Like { actor_id, post_id } => (
                actor_id,
                Kind::Like(vf_pb::Like {
                    post_id: post_id.get(),
                }),
            ),
            Self::Repost {
                actor_id,
                source_post_id,
            } => (
                actor_id,
                Kind::Repost(vf_pb::Repost {
                    source_post_id: source_post_id.get(),
                }),
            ),
            Self::ContactJoined { actor_id } => {
                (actor_id, Kind::ContactJoined(vf_pb::ContactJoined {}))
            }
            Self::AddedToList { actor_id } => (actor_id, Kind::AddedToList(vf_pb::AddedToList {})),
            Self::ListSubscription { actor_id } => {
                (actor_id, Kind::ListSubscription(vf_pb::ListSubscription {}))
            }
        };
        vf_pb::Notification {
            actor_id,
            kind: Some(kind),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostNotification {
    pub kind: PostKind,
    pub actor_id: u64,
    pub post_id: NonZeroU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostKind {
    Mention,
    Reply,
    MediaTagged,
    Quote,
}

impl PostKind {
    pub(crate) const fn kind(self) -> NotificationKind {
        match self {
            Self::Mention => NotificationKind::Mention,
            Self::Reply => NotificationKind::Reply,
            Self::MediaTagged => NotificationKind::MediaTagged,
            Self::Quote => NotificationKind::Quote,
        }
    }
}

impl PostNotification {
    pub(crate) fn into_proto(self) -> vf_pb::Notification {
        use vf_pb::notification::Kind;
        let post_id = self.post_id.get();
        vf_pb::Notification {
            actor_id: self.actor_id,
            kind: Some(match self.kind {
                PostKind::Mention => Kind::Mention(vf_pb::Mention { post_id }),
                PostKind::Reply => Kind::Reply(vf_pb::Reply { post_id }),
                PostKind::MediaTagged => Kind::MediaTagged(vf_pb::MediaTagged { post_id }),
                PostKind::Quote => Kind::Quote(vf_pb::Quote { post_id }),
            }),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotificationOutcome {
    Allowed,
    Dropped {
        reason: Option<vf_pb::NotificationDropReason>,
    },
    Failed,
}

impl NotificationOutcome {
    pub(crate) fn decode(
        outcome: Option<vf_pb::notification_visibility_result::Outcome>,
    ) -> Result<Self> {
        use vf_pb::notification_visibility_result::Outcome;
        Ok(match outcome {
            Some(Outcome::Allowed(_)) => Self::Allowed,
            Some(Outcome::Dropped(dropped)) => Self::Dropped {
                reason: dropped.reason.map(|reason| {
                    vf_pb::NotificationDropReason::try_from(reason).unwrap_or_default()
                }),
            },
            Some(Outcome::Failed(_)) => Self::Failed,
            None => bail!("missing VF notification outcome"),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotificationBatch<'a> {
    User {
        safety_level: SafetyLevel,
        notifications: &'a [Notification],
    },
    Post(&'a [PostNotification]),
}

impl NotificationBatch<'_> {
    pub(crate) fn into_request(
        self,
        recipient_id: u64,
    ) -> Option<vf_pb::FilterNotificationsRequest> {
        let (safety_level, notifications) = match self {
            Self::User {
                safety_level,
                notifications,
            } => {
                if notifications.is_empty() {
                    return None;
                }
                (
                    safety_level,
                    notifications.iter().map(|n| n.into_proto()).collect(),
                )
            }
            Self::Post(notifications) => {
                let first = notifications.first()?;
                (
                    first.kind.kind().level(),
                    notifications.iter().map(|n| n.into_proto()).collect(),
                )
            }
        };
        Some(vf_pb::FilterNotificationsRequest {
            safety_level: safety_level.0,
            recipient_id,
            notifications,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::serve_xds_stub;
    use std::sync::{Arc, Mutex};
    use tonic::{Request, Response, Status};
    use vf_pb::notification_visibility_result::Outcome;
    use vf_pb::visibility_filtering_service_server::VisibilityFilteringService;
    use xai_visibility_common::testing::Recording;

    const RECIPIENT: u64 = 7;

    type Answer =
        fn(&vf_pb::FilterNotificationsRequest) -> Vec<vf_pb::NotificationVisibilityResult>;

    struct AnswerStub {
        requests: Arc<Mutex<Vec<vf_pb::FilterNotificationsRequest>>>,
        answer: Answer,
    }

    #[tonic::async_trait]
    impl VisibilityFilteringService for AnswerStub {
        async fn filter_notifications(
            &self,
            request: Request<vf_pb::FilterNotificationsRequest>,
        ) -> Result<Response<vf_pb::FilterNotificationsResponse>, Status> {
            let request = request.into_inner();
            let results = (self.answer)(&request);
            self.requests.lock().unwrap().push(request);
            Ok(Response::new(vf_pb::FilterNotificationsResponse {
                results,
            }))
        }
    }

    struct HangStub;

    #[tonic::async_trait]
    impl VisibilityFilteringService for HangStub {
        async fn filter_notifications(
            &self,
            _: Request<vf_pb::FilterNotificationsRequest>,
        ) -> Result<Response<vf_pb::FilterNotificationsResponse>, Status> {
            std::future::pending().await
        }
    }

    struct UnimplementedStub;

    impl VisibilityFilteringService for UnimplementedStub {}

    async fn filter_against<S: VisibilityFilteringService>(
        stub: S,
        timeout_ms: u64,
        notifications: &[Notification],
    ) -> (Result<Vec<NotificationOutcome>>, Arc<Recording>) {
        let (client, server) = serve_xds_stub(stub, timeout_ms).await;
        let sr = Arc::new(Recording::default());
        let result = client
            .with_stats(sr.clone())
            .filter_notifications(
                RECIPIENT,
                NotificationBatch::User {
                    safety_level: SafetyLevel::NOTIFICATIONS_FOLLOW,
                    notifications,
                },
            )
            .await;
        server.abort();
        (result, sr)
    }

    fn visibility_result(outcome: Option<Outcome>) -> vf_pb::NotificationVisibilityResult {
        vf_pb::NotificationVisibilityResult { outcome }
    }

    fn by_actor(
        request: &vf_pb::FilterNotificationsRequest,
    ) -> Vec<vf_pb::NotificationVisibilityResult> {
        request
            .notifications
            .iter()
            .map(|n| {
                visibility_result(Some(match n.actor_id {
                    10 => Outcome::Allowed(vf_pb::Allowed {}),
                    11 => Outcome::Dropped(vf_pb::Dropped {
                        reason: Some(vf_pb::NotificationDropReason::RecipientBlocksActor as i32),
                    }),
                    13 => Outcome::Dropped(vf_pb::Dropped { reason: Some(99) }),
                    _ => Outcome::Failed(vf_pb::Failed {}),
                }))
            })
            .collect()
    }

    #[test]
    fn each_user_notification_encodes_its_own_message() {
        use vf_pb::notification::Kind;
        for (notification, kind) in [
            (
                Notification::FollowRequestAccepted { actor_id: 10 },
                Kind::FollowRequestAccepted(vf_pb::FollowRequestAccepted {}),
            ),
            (
                Notification::Like {
                    actor_id: 10,
                    post_id: NonZeroU64::new(20).unwrap(),
                },
                Kind::Like(vf_pb::Like { post_id: 20 }),
            ),
            (
                Notification::Repost {
                    actor_id: 10,
                    source_post_id: NonZeroU64::new(20).unwrap(),
                },
                Kind::Repost(vf_pb::Repost { source_post_id: 20 }),
            ),
            (
                Notification::ContactJoined { actor_id: 10 },
                Kind::ContactJoined(vf_pb::ContactJoined {}),
            ),
            (
                Notification::AddedToList { actor_id: 10 },
                Kind::AddedToList(vf_pb::AddedToList {}),
            ),
            (
                Notification::ListSubscription { actor_id: 10 },
                Kind::ListSubscription(vf_pb::ListSubscription {}),
            ),
        ] {
            assert_eq!(
                notification.into_proto(),
                vf_pb::Notification {
                    actor_id: 10,
                    kind: Some(kind),
                },
                "{notification:?}"
            );
        }
    }

    #[tokio::test]
    async fn post_notifications_go_out_at_level_72_each_kind_as_its_own_message() {
        use vf_pb::notification::Kind;
        let requests = Arc::new(Mutex::new(Vec::new()));
        let (client, server) = serve_xds_stub(
            AnswerStub {
                requests: requests.clone(),
                answer: by_actor,
            },
            1_000,
        )
        .await;
        let post = |kind| PostNotification {
            kind,
            actor_id: 10,
            post_id: NonZeroU64::new(20).unwrap(),
        };
        let outcomes = client
            .filter_notifications(
                RECIPIENT,
                NotificationBatch::Post(&[
                    post(PostKind::Mention),
                    post(PostKind::Reply),
                    post(PostKind::MediaTagged),
                    post(PostKind::Quote),
                ]),
            )
            .await;
        server.abort();
        assert_eq!(outcomes.unwrap(), vec![NotificationOutcome::Allowed; 4]);
        let sent = |kind| vf_pb::Notification {
            actor_id: 10,
            kind: Some(kind),
        };
        assert_eq!(
            *requests.lock().unwrap(),
            vec![vf_pb::FilterNotificationsRequest {
                safety_level: 72,
                recipient_id: RECIPIENT,
                notifications: vec![
                    sent(Kind::Mention(vf_pb::Mention { post_id: 20 })),
                    sent(Kind::Reply(vf_pb::Reply { post_id: 20 })),
                    sent(Kind::MediaTagged(vf_pb::MediaTagged { post_id: 20 })),
                    sent(Kind::Quote(vf_pb::Quote { post_id: 20 })),
                ],
            }]
        );
    }

    fn follows(actors: &[u64]) -> Vec<Notification> {
        actors
            .iter()
            .map(|&actor_id| Notification::Follow { actor_id })
            .collect()
    }

    #[tokio::test]
    async fn sends_the_level_number_and_follows_and_records_a_completed_call_with_outcomes_in_request_order(
    ) {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let (outcomes, sr) = filter_against(
            AnswerStub {
                requests: requests.clone(),
                answer: by_actor,
            },
            1_000,
            &follows(&[11, 10, 12, 11, 13]),
        )
        .await;
        assert_eq!(
            outcomes.unwrap(),
            vec![
                NotificationOutcome::Dropped {
                    reason: Some(vf_pb::NotificationDropReason::RecipientBlocksActor)
                },
                NotificationOutcome::Allowed,
                NotificationOutcome::Failed,
                NotificationOutcome::Dropped {
                    reason: Some(vf_pb::NotificationDropReason::RecipientBlocksActor)
                },
                NotificationOutcome::Dropped {
                    reason: Some(vf_pb::NotificationDropReason::Unspecified)
                },
            ]
        );
        let follow = |actor_id| vf_pb::Notification {
            actor_id,
            kind: Some(vf_pb::notification::Kind::Follow(vf_pb::Follow {})),
        };
        assert_eq!(
            *requests.lock().unwrap(),
            vec![vf_pb::FilterNotificationsRequest {
                safety_level: 246,
                recipient_id: RECIPIENT,
                notifications: vec![follow(11), follow(10), follow(12), follow(11), follow(13)],
            }]
        );
        assert_eq!(
            sr.series(),
            [
                "incr vf_client_filter_notifications_requests|outcome=completed",
                "observe_vm vf_client_filter_notifications_latency_ms",
            ]
        );
    }

    #[tokio::test]
    async fn a_short_response_a_missing_outcome_an_rpc_error_or_a_missed_deadline_fails_the_call() {
        let answer_stub = |answer| AnswerStub {
            requests: Arc::default(),
            answer,
        };
        let notifications = follows(&[10, 11]);
        let (short, sr) = filter_against(
            answer_stub(|request| {
                let mut results = by_actor(request);
                results.pop();
                results
            }),
            1_000,
            &notifications,
        )
        .await;
        assert_eq!(
            short.unwrap_err().to_string(),
            "VF notification count mismatch"
        );
        assert_eq!(
            sr.series(),
            [
                "incr vf_client_filter_notifications_requests|outcome=failed",
                "observe_vm vf_client_filter_notifications_latency_ms",
            ]
        );
        let (missing, sr) = filter_against(
            answer_stub(|request| {
                let mut results = by_actor(request);
                results[1].outcome = None;
                results
            }),
            1_000,
            &notifications,
        )
        .await;
        assert_eq!(
            missing.unwrap_err().to_string(),
            "missing VF notification outcome"
        );
        assert_eq!(
            sr.series(),
            [
                "incr vf_client_filter_notifications_requests|outcome=failed",
                "observe_vm vf_client_filter_notifications_latency_ms",
            ]
        );

        let code = |result: Result<Vec<NotificationOutcome>>| {
            result
                .unwrap_err()
                .downcast_ref::<Status>()
                .map(Status::code)
        };
        let (unimplemented, sr) = filter_against(UnimplementedStub, 1_000, &notifications).await;
        assert_eq!(code(unimplemented), Some(tonic::Code::Unimplemented));
        assert_eq!(
            sr.series(),
            [
                "incr vf_client_filter_notifications_batch_errors|code=other",
                "incr vf_client_filter_notifications_requests|outcome=failed",
                "observe_vm vf_client_filter_notifications_latency_ms",
            ]
        );
        let (deadline, sr) = filter_against(HangStub, 50, &notifications).await;
        assert_eq!(code(deadline), Some(tonic::Code::DeadlineExceeded));
        assert_eq!(
            sr.count(
                "vf_client_filter_notifications_requests",
                &[("outcome", "failed")],
            ),
            1
        );
        assert!(sr
            .series()
            .contains(&"observe_vm vf_client_filter_notifications_latency_ms".to_string()));
    }
}
