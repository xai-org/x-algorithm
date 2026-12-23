use std::time::Duration;

pub const INBOUND_ALLOWANCE: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum RequestOutcome {
    Started,
    Cancelled,
    Success,
    Failure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum DeadlineOutcome {
    Absent,
    Within,
    Overrun,
    CancelledEarly,
    CancelledAtDeadline,
    CancelledNoDeadline,
}

impl DeadlineOutcome {
    pub fn of(
        outcome: RequestOutcome,
        grpc_timeout: Option<Duration>,
        elapsed: Duration,
    ) -> Option<Self> {
        match (outcome, grpc_timeout) {
            (RequestOutcome::Started | RequestOutcome::Failure, _) => None,
            (RequestOutcome::Success, None) => Some(Self::Absent),
            (RequestOutcome::Cancelled, None) => Some(Self::CancelledNoDeadline),
            (RequestOutcome::Success, Some(deadline)) => Some(if elapsed <= deadline {
                Self::Within
            } else {
                Self::Overrun
            }),
            (RequestOutcome::Cancelled, Some(deadline)) => {
                Some(if elapsed.saturating_add(INBOUND_ALLOWANCE) < deadline {
                    Self::CancelledEarly
                } else {
                    Self::CancelledAtDeadline
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deadline_outcome_classifies_boundaries_and_inbound_allowance() {
        let deadline = Some(Duration::from_millis(400));
        let of = |outcome, ms| DeadlineOutcome::of(outcome, deadline, Duration::from_millis(ms));
        assert_eq!(
            of(RequestOutcome::Cancelled, 394),
            Some(DeadlineOutcome::CancelledEarly)
        );
        assert_eq!(
            of(RequestOutcome::Cancelled, 395),
            Some(DeadlineOutcome::CancelledAtDeadline)
        );
        assert_eq!(
            of(RequestOutcome::Cancelled, 401),
            Some(DeadlineOutcome::CancelledAtDeadline)
        );
        assert_eq!(
            DeadlineOutcome::of(RequestOutcome::Cancelled, None, Duration::ZERO),
            Some(DeadlineOutcome::CancelledNoDeadline)
        );
        assert_eq!(
            DeadlineOutcome::of(RequestOutcome::Success, None, Duration::ZERO),
            Some(DeadlineOutcome::Absent)
        );
        assert_eq!(
            of(RequestOutcome::Success, 400),
            Some(DeadlineOutcome::Within)
        );
        assert_eq!(
            of(RequestOutcome::Success, 401),
            Some(DeadlineOutcome::Overrun)
        );
        assert_eq!(of(RequestOutcome::Failure, 5), None);
        assert_eq!(of(RequestOutcome::Started, 0), None);
        assert_eq!(
            DeadlineOutcome::of(
                RequestOutcome::Cancelled,
                Some(Duration::from_millis(3)),
                Duration::ZERO,
            ),
            Some(DeadlineOutcome::CancelledAtDeadline)
        );
        assert_eq!(
            DeadlineOutcome::of(RequestOutcome::Cancelled, deadline, Duration::MAX),
            Some(DeadlineOutcome::CancelledAtDeadline)
        );
    }
}
