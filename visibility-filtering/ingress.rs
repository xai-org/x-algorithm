use crate::models::{
    AuthorId, NotificationKind, PlacedCandidate, Placement, RawCandidate, RequestFacts,
    RequestViewer, RetweetMerge, TweetId,
};
use crate::params::{ClientSwitches, RequestedSwitches};
use crate::post_evaluator::PostBatch;
use crate::rules::notification_kind::{self, Judged};
use crate::rules::{LevelError, QuoteEntries, RuleEngine, SafetyLevel, WireLevel};
use tonic::Status;
use xai_twittercontext_proto::TwitterContextViewer;
use xai_visibility_filtering_proto as vf_pb;

pub(crate) struct Request<R> {
    pub(crate) viewer: RequestViewer,
    pub(crate) rows: R,
}

pub(crate) enum Entry {
    Judged(PlacedCandidate),
    NotJudged,
}

pub(crate) struct Notifications<S> {
    pub(crate) facts: RequestFacts,
    pub(crate) rows: Vec<(NotificationKind, S)>,
}

pub(crate) enum NotificationRequest {
    Users(Notifications<NotificationUser>),
    Posts(Notifications<NotificationPost>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NotificationUser {
    pub(crate) actor: AuthorId,
    pub(crate) recipient_post: Option<TweetId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NotificationPost {
    pub(crate) post: TweetId,
    pub(crate) actor: AuthorId,
}

#[derive(Clone, Copy)]
enum LevelRpc {
    FilterTweets,
    EvaluateTweets,
    FilterNotifications,
}

pub(crate) fn level(wire: WireLevel) -> Result<SafetyLevel, Status> {
    let rpc = match wire {
        WireLevel::FilterTweets(_) => LevelRpc::FilterTweets,
        WireLevel::EvaluateTweets(_) => LevelRpc::EvaluateTweets,
    };
    SafetyLevel::parse(wire).map_err(|error| refused(rpc, error))
}

pub(crate) fn notification_level(number: i32) -> Result<SafetyLevel, Status> {
    SafetyLevel::notification_level(number)
        .map_err(|error| refused(LevelRpc::FilterNotifications, error))
}

pub(crate) fn filter_tweets(
    request: vf_pb::VisibilityFilterRequest,
) -> Request<Vec<PlacedCandidate>> {
    let rows = request
        .tweets
        .iter()
        .map(|tweet| {
            PlacedCandidate::standalone(RawCandidate {
                tweet_id: TweetId(tweet.tweet_id),
                request_author_id: tweet.author_id,
            })
        })
        .collect();
    Request {
        viewer: RequestViewer::new(request.viewer_id, request.country_code),
        rows,
    }
}

pub(crate) fn evaluate_tweets(
    request: &vf_pb::EvaluateTweetsRequest,
    context: Option<TwitterContextViewer>,
    level: SafetyLevel,
) -> Request<Vec<Entry>> {
    let judges_quote_entries = match level.spec().quote_entries() {
        QuoteEntries::NotJudged => false,
        QuoteEntries::Judged | QuoteEntries::JudgedWithQuotePass { .. } => true,
    };
    let rows = request
        .tweets
        .iter()
        .map(|tweet| {
            let placement = match &tweet.quote_context {
                None => Placement::Standalone,
                Some(quote) if judges_quote_entries => Placement::InnerQuoted {
                    outer: TweetId(quote.outer_tweet_id),
                },
                Some(_) => return Entry::NotJudged,
            };
            Entry::Judged(PlacedCandidate {
                candidate: RawCandidate {
                    tweet_id: TweetId(tweet.tweet_id),
                    request_author_id: None,
                },
                placement,
            })
        })
        .collect();
    Request {
        viewer: RequestViewer::with_context(request.viewer_id, context),
        rows,
    }
}

pub(crate) fn filter_notifications(
    request: &vf_pb::FilterNotificationsRequest,
    level: Result<SafetyLevel, Status>,
    rule_engine: &RuleEngine,
    client_switches: &ClientSwitches,
) -> Result<(SafetyLevel, NotificationRequest), Status> {
    let viewer = RequestViewer::new(Some(request.recipient_id), None);
    if viewer.id().is_none() {
        return Err(Status::invalid_argument(
            "FilterNotifications needs a recipient",
        ));
    }
    let level = level?;
    let mut users = Vec::new();
    let mut posts = Vec::new();
    for notification in &request.notifications {
        let (kind, post) = notification
            .kind
            .as_ref()
            .map(NotificationKind::of_proto)
            .ok_or_else(|| Status::invalid_argument("a notification has no kind VF serves"))?;
        let actor = AuthorId(notification.actor_id);
        let judged = level.judges(kind).then(|| notification_kind::judged(kind));
        match (judged, post) {
            (Some(Judged::Actor), None) => users.push((
                kind,
                NotificationUser {
                    actor,
                    recipient_post: None,
                },
            )),
            (_, Some(0)) => {
                return Err(Status::invalid_argument("a notification names no post"));
            }
            (Some(Judged::ActorOnRecipientPost(_)), Some(post)) => users.push((
                kind,
                NotificationUser {
                    actor,
                    recipient_post: Some(TweetId(post)),
                },
            )),
            (_, Some(_)) if actor.0 == 0 => {
                return Err(Status::invalid_argument(
                    "a post notification names no actor",
                ));
            }
            (Some(Judged::ActorPost(_)), Some(post)) => posts.push((
                kind,
                NotificationPost {
                    post: TweetId(post),
                    actor,
                },
            )),
            (None, _)
            | (Some(Judged::Actor), Some(_))
            | (Some(Judged::ActorOnRecipientPost(_) | Judged::ActorPost(_)), None) => {
                return Err(Status::invalid_argument(
                    "the safety level does not serve this notification kind",
                ));
            }
        }
    }
    let facts = client_switches.resolve_facts(
        viewer,
        RequestedSwitches {
            rule_switches: rule_engine.rule_switches(level),
            experiments: rule_engine.experiments(level),
            ..RequestedSwitches::default()
        },
    );
    let request = match (users.is_empty(), posts.is_empty()) {
        (false, false) => {
            return Err(Status::invalid_argument(
                "a request mixes user and post notifications",
            ));
        }
        (true, false) => NotificationRequest::Posts(Notifications { facts, rows: posts }),
        (_, true) => NotificationRequest::Users(Notifications { facts, rows: users }),
    };
    Ok((level, request))
}

fn refused(rpc: LevelRpc, error: LevelError) -> Status {
    match (rpc, error) {
        (LevelRpc::FilterTweets | LevelRpc::EvaluateTweets, LevelError::Unknown) => {
            Status::invalid_argument("unknown safety level")
        }
        (LevelRpc::FilterTweets | LevelRpc::EvaluateTweets, LevelError::NotServed) => {
            Status::unimplemented("safety level has no Rust policy")
        }
        (LevelRpc::FilterNotifications, LevelError::Unknown) => {
            Status::invalid_argument("not a notification safety level")
        }
        (LevelRpc::FilterNotifications, LevelError::NotServed) => {
            Status::unimplemented("FilterNotifications does not serve this safety level")
        }
    }
}

pub(crate) fn filter_tweets_batch(
    rule_engine: &RuleEngine,
    client_switches: &ClientSwitches,
    viewer: RequestViewer,
    safety_level: SafetyLevel,
    candidates: Vec<PlacedCandidate>,
) -> PostBatch {
    let facts = client_switches.resolve_facts(
        viewer,
        RequestedSwitches {
            rule_switches: rule_engine.rule_switches(safety_level),
            experiments: rule_engine.experiments(safety_level),
            ..RequestedSwitches::default()
        },
    );
    PostBatch {
        facts,
        safety_level,
        candidates,
        retweet_merge: RetweetMerge::Unmerged,
        quote_pass: crate::quote::QuotePassMode::Off,
    }
}

pub(crate) fn evaluate_tweets_batch(
    rule_engine: &RuleEngine,
    client_switches: &ClientSwitches,
    viewer: RequestViewer,
    safety_level: SafetyLevel,
    candidates: Vec<PlacedCandidate>,
) -> PostBatch {
    let facts = client_switches.resolve_facts(
        viewer,
        RequestedSwitches {
            client_capability: true,
            rule_switches: rule_engine.rule_switches(safety_level),
            ..RequestedSwitches::default()
        },
    );
    PostBatch {
        facts,
        safety_level,
        candidates,
        retweet_merge: RetweetMerge::Merged,
        quote_pass: crate::quote::QuotePassMode::Off,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tonic::Code::{InvalidArgument, Unimplemented};
    use xai_x_thrift::safety_level::SafetyLevel as ThriftLevel;

    #[test]
    fn each_rpc_refuses_an_unknown_and_an_unserved_level_with_its_code_and_message() {
        const UNKNOWN: i32 = 9_999;
        for (name, result, code, message) in [
            (
                "filter_tweets unknown",
                Err(refused(LevelRpc::FilterTweets, LevelError::Unknown)),
                InvalidArgument,
                "unknown safety level",
            ),
            (
                "filter_tweets not served",
                Err(refused(LevelRpc::FilterTweets, LevelError::NotServed)),
                Unimplemented,
                "safety level has no Rust policy",
            ),
            (
                "evaluate_tweets unknown",
                level(WireLevel::EvaluateTweets(UNKNOWN)),
                InvalidArgument,
                "unknown safety level",
            ),
            (
                "evaluate_tweets 247",
                level(WireLevel::EvaluateTweets(
                    ThriftLevel::IMMERSIVE_EXPANDED_RECOMMENDATIONS.0,
                )),
                Unimplemented,
                "safety level has no Rust policy",
            ),
            (
                "filter_notifications unknown",
                notification_level(UNKNOWN),
                InvalidArgument,
                "not a notification safety level",
            ),
            (
                "filter_notifications 8",
                notification_level(ThriftLevel::TIMELINE_HOME.0),
                Unimplemented,
                "FilterNotifications does not serve this safety level",
            ),
            (
                "filter_notifications 247",
                notification_level(ThriftLevel::IMMERSIVE_EXPANDED_RECOMMENDATIONS.0),
                Unimplemented,
                "FilterNotifications does not serve this safety level",
            ),
        ] {
            let status = result.expect_err(name);
            assert_eq!((status.code(), status.message()), (code, message), "{name}");
        }
    }
}
