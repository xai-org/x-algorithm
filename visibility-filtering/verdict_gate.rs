use crate::models::viewer::Client;
use crate::models::NotificationKind;
use crate::result_label::{filter_label, state_label, Label, NONE};
use crate::rules::{LevelSpec, SafetyLevel};
use crate::treatment::{notification_reason_label, search_reason_label};
use anyhow::{anyhow, bail};
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use std::collections::btree_map::Entry;
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use std::slice;
use std::time::Duration;
use tonic::metadata::MetadataMap;
use tonic::transport::Channel;
use tonic::Request;
use xai_visibility_filtering::evaluated::EvaluationResult;
use xai_visibility_filtering::notifications::{
    Notification, NotificationBatch, NotificationOutcome, PostKind, PostNotification,
};
use xai_visibility_filtering::search::{SearchContext, SearchOutcome, SearchRequest};
use xai_visibility_filtering::vf_client::XaiVfClient;
use xai_visibility_filtering_proto as vf_pb;
use xai_visibility_filtering_proto::visibility_filtering_service_client::VisibilityFilteringServiceClient;
use xai_x_thrift::action::{Action, InterstitialAction, MediaInterstitial};
use xai_x_thrift::get_tweet_fields::TweetFieldsResultState;
use xai_x_thrift::safety_level::SafetyLevel as ThriftLevel;
use xai_x_thrift::safety_result::FilteredReason;

pub const GRPC_PORT: u16 = 50051;

pub fn tls_domain(dc: &str) -> String {
    format!("visibility.visibility-filtering-service.staging.{dc}.s2s.twttr.net")
}

const CALL_TIMEOUT_MS: u64 = 5_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseFile {
    fixtures: BTreeMap<String, u64>,
    cases: Vec<CaseSpec>,
}

#[derive(Default)]
struct VerdictMap(BTreeMap<String, VerdictFields>);

impl<'de> Deserialize<'de> for VerdictMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> de::Visitor<'de> for Visitor {
            type Value = VerdictMap;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map of safety level verdicts with unique keys")
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, VerdictFields>()? {
                    match entries.entry(key) {
                        Entry::Vacant(slot) => {
                            slot.insert(value);
                        }
                        Entry::Occupied(slot) => {
                            return Err(de::Error::custom(format!(
                                "duplicate key `{}`",
                                slot.key()
                            )));
                        }
                    }
                }
                Ok(VerdictMap(entries))
            }
        }

        deserializer.deserialize_map(Visitor)
    }
}

#[derive(Deserialize)]
struct CaseSpec {
    #[serde(default)]
    viewer: Option<String>,
    post: String,
    #[serde(default = "us")]
    country: String,
    #[serde(default)]
    client: Client,
    #[serde(default)]
    quoted_in: Option<String>,
    expect: VerdictFields,
    #[serde(default)]
    filter_tweets: VerdictMap,
    #[serde(default)]
    filter_search: VerdictMap,
    #[serde(default)]
    actor: Option<String>,
    #[serde(default)]
    filter_notifications: BTreeMap<GateNotificationKind, VerdictFields>,
    #[serde(flatten)]
    evaluate_tweets: VerdictMap,
}

const US: &str = "us";

fn us() -> String {
    US.to_string()
}

fn parse_level<W>(
    name: &str,
    rpc: &str,
    wire: fn(&LevelSpec) -> Option<W>,
) -> anyhow::Result<(SafetyLevel, W)> {
    let level: SafetyLevel = name
        .parse()
        .map_err(|_| anyhow!("unknown safety level `{name}`"))?;
    let wire = wire(&level.spec()).ok_or_else(|| anyhow!("`{name}` is not served by {rpc}"))?;
    Ok((level, wire))
}

fn parse_evaluate_level(name: &str) -> anyhow::Result<(SafetyLevel, ThriftLevel)> {
    if name == "timeline_home_hydration" {
        bail!("timeline_home_hydration is set via `expect`");
    }
    let canonical = if name == "promoted" {
        "timeline_home_promoted_hydration"
    } else {
        name
    };
    parse_level(
        canonical,
        "evaluate_tweets",
        LevelSpec::evaluate_tweets_thrift,
    )
}

fn parse_level_calls<'a, W>(
    case_name: &str,
    rpc_name: &str,
    entries: &'a VerdictMap,
    parse: impl Fn(&str) -> anyhow::Result<(SafetyLevel, W)>,
    rpc: impl Fn(W) -> Rpc,
) -> anyhow::Result<Vec<(String, Rpc, &'a VerdictFields)>> {
    let mut ordered = BTreeMap::new();
    for (key, expect) in &entries.0 {
        let (level, wire) = parse(key)?;
        if ordered
            .insert(level as usize, (level, wire, expect))
            .is_some()
        {
            bail!(
                "{case_name}: duplicate {rpc_name} level {}",
                <&str>::from(level)
            );
        }
    }
    Ok(ordered
        .into_values()
        .map(|(level, wire, expect)| {
            (
                format!("{case_name} on {rpc_name}/{}", <&str>::from(level)),
                rpc(wire),
                expect,
            )
        })
        .collect())
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
enum GateNotificationKind {
    Follow,
    Mention,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GateNotification {
    Follow(Notification),
    Mention(PostNotification),
}

impl GateNotification {
    fn as_batch(&self) -> NotificationBatch<'_> {
        match self {
            Self::Follow(notification) => NotificationBatch::User {
                safety_level: NotificationKind::Follow.level(),
                notifications: slice::from_ref(notification),
            },
            Self::Mention(notification) => NotificationBatch::Post(slice::from_ref(notification)),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Rpc {
    EvaluateTweets(ThriftLevel),
    FilterTweets(vf_pb::SafetyLevel),
    FilterSearch(ThriftLevel),
    FilterNotifications {
        kind: GateNotificationKind,
        recipient_id: u64,
        actor_id: u64,
    },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VerdictFields {
    class: String,
    reason: String,
}

pub struct Case {
    name: String,
    viewer_id: Option<u64>,
    post_id: u64,
    country: String,
    client: Client,
    quoted_in: Option<u64>,
    rpc: Rpc,
    expect: VerdictFields,
}

pub fn parse_cases(json: &str) -> anyhow::Result<Vec<Case>> {
    let file: CaseFile = serde_json::from_str(json)?;
    let id = |alias: &str| {
        file.fixtures
            .get(alias)
            .copied()
            .ok_or_else(|| anyhow!("no fixture {alias}"))
    };
    let hydration_wire = SafetyLevel::TimelineHomeHydration
        .spec()
        .evaluate_tweets_thrift()
        .ok_or_else(|| anyhow!("timeline_home_hydration has no EvaluateTweets Thrift ID"))?;
    let mut calls = Vec::new();
    for case in &file.cases {
        let viewer = case.viewer.as_deref().unwrap_or("logged_out");
        let country = case.country.to_ascii_lowercase();
        let quote_suffix = case
            .quoted_in
            .as_ref()
            .map(|outer| format!(" quoted in {outer}"))
            .unwrap_or_default();
        let origin_suffix = if country == US && case.client == Client::Web {
            String::new()
        } else {
            format!(" from {country} on {:?}", case.client)
        };
        let name = format!("{viewer} x {}{quote_suffix}{origin_suffix}", case.post);
        if case.quoted_in.is_some() && !case.filter_tweets.0.is_empty() {
            bail!("{name}: FilterTweets carries no quote");
        }
        if case.quoted_in.is_some() && !case.filter_search.0.is_empty() {
            bail!("{name}: FilterSearch carries no quote");
        }
        let call = |name: String, rpc, expect: &VerdictFields| {
            anyhow::Ok(Case {
                name,
                viewer_id: case.viewer.as_deref().map(id).transpose()?,
                post_id: id(&case.post)?,
                country: country.clone(),
                client: case.client,
                quoted_in: case.quoted_in.as_deref().map(id).transpose()?,
                rpc,
                expect: expect.clone(),
            })
        };
        calls.push(call(
            name.clone(),
            Rpc::EvaluateTweets(hydration_wire),
            &case.expect,
        )?);

        for (on, rpc, expect) in parse_level_calls(
            &name,
            "evaluate_tweets",
            &case.evaluate_tweets,
            parse_evaluate_level,
            Rpc::EvaluateTweets,
        )?
        .into_iter()
        .chain(parse_level_calls(
            &name,
            "filter_tweets",
            &case.filter_tweets,
            |key| parse_level(key, "filter_tweets", LevelSpec::filter_tweets_proto),
            Rpc::FilterTweets,
        )?)
        .chain(parse_level_calls(
            &name,
            "filter_search",
            &case.filter_search,
            |key| parse_level(key, "filter_search", LevelSpec::filter_search_thrift),
            Rpc::FilterSearch,
        )?) {
            calls.push(call(on, rpc, expect)?);
        }

        match (
            &case.viewer,
            &case.actor,
            case.filter_notifications.is_empty(),
        ) {
            (_, None, true) => {}
            (Some(viewer), Some(actor), false) if case.quoted_in.is_none() => {
                for (&kind, expect) in &case.filter_notifications {
                    let on = format!(
                        "{name} on filter_notifications/{} from {actor}",
                        <&str>::from(kind)
                    );
                    let rpc = Rpc::FilterNotifications {
                        kind,
                        recipient_id: id(viewer)?,
                        actor_id: id(actor)?,
                    };
                    calls.push(call(on, rpc, expect)?);
                }
            }
            _ => bail!("{name}: filter_notifications needs a viewer and an actor, and no quote"),
        }
    }
    Ok(calls)
}

pub enum Answer {
    EvaluateTweets(anyhow::Result<Vec<EvaluationResult>>),
    FilterTweets(anyhow::Result<vf_pb::VisibilityFilterResponse>),
    FilterSearch(anyhow::Result<Vec<SearchOutcome>>),
    FilterNotifications(anyhow::Result<Vec<NotificationOutcome>>),
}

#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "result", rename_all = "snake_case")]
enum CaseResult {
    Pass { got: VerdictFields },
    Wrong { got: VerdictFields },
    CallFailed { error: String },
}

#[derive(Serialize)]
pub struct CaseLine<'a> {
    case: &'a str,
    expect: &'a VerdictFields,
    #[serde(flatten)]
    result: CaseResult,
}

impl Case {
    pub async fn ask(&self, channel: &Channel) -> Answer {
        match self.rpc {
            Rpc::EvaluateTweets(wire) => Answer::EvaluateTweets(
                async {
                    XaiVfClient::from_channel(channel.clone())
                        .with_timeout_ms(CALL_TIMEOUT_MS)
                        .evaluate_tweets(self.request(wire), &self.metadata()?)
                        .await
                }
                .await,
            ),
            Rpc::FilterTweets(wire) => Answer::FilterTweets(
                async {
                    let mut request = Request::new(self.filter_request(wire));
                    *request.metadata_mut() = self.metadata()?;
                    request.set_timeout(Duration::from_millis(CALL_TIMEOUT_MS));
                    let response = VisibilityFilteringServiceClient::new(channel.clone())
                        .filter_tweets(request)
                        .await?;
                    anyhow::Ok(response.into_inner())
                }
                .await,
            ),
            Rpc::FilterSearch(wire) => Answer::FilterSearch(
                async {
                    XaiVfClient::from_channel(channel.clone())
                        .with_timeout_ms(CALL_TIMEOUT_MS)
                        .filter_search(self.search_request(wire), &self.metadata()?)
                        .await
                }
                .await,
            ),
            Rpc::FilterNotifications {
                kind,
                recipient_id,
                actor_id,
            } => Answer::FilterNotifications(
                async {
                    let notification = self.notification(kind, actor_id)?;
                    XaiVfClient::from_channel(channel.clone())
                        .with_timeout_ms(CALL_TIMEOUT_MS)
                        .filter_notifications(recipient_id, notification.as_batch())
                        .await
                }
                .await,
            ),
        }
    }

    fn request(&self, wire: ThriftLevel) -> vf_pb::EvaluateTweetsRequest {
        let post = vf_pb::TweetData {
            tweet_id: self.post_id,
            quote_context: self
                .quoted_in
                .map(|outer_tweet_id| vf_pb::QuoteContext { outer_tweet_id }),
        };
        let outer = self.quoted_in.map(|tweet_id| vf_pb::TweetData {
            tweet_id,
            quote_context: None,
        });
        vf_pb::EvaluateTweetsRequest {
            safety_level: wire.0,
            tweets: std::iter::once(post).chain(outer).collect(),
            viewer_id: self.viewer_id,
        }
    }

    fn filter_request(&self, wire: vf_pb::SafetyLevel) -> vf_pb::VisibilityFilterRequest {
        vf_pb::VisibilityFilterRequest {
            safety_level: wire.into(),
            tweets: vec![vf_pb::TweetInput {
                tweet_id: self.post_id,
                author_id: None,
            }],
            viewer_id: self.viewer_id,
            country_code: Some(self.country.to_ascii_uppercase()),
        }
    }

    fn search_request(&self, wire: ThriftLevel) -> SearchRequest<'_> {
        SearchRequest {
            safety_level: wire,
            viewer_id: self.viewer_id,
            post_ids: slice::from_ref(&self.post_id),
            search_context: SearchContext::default(),
        }
    }

    fn notification(
        &self,
        kind: GateNotificationKind,
        actor_id: u64,
    ) -> anyhow::Result<GateNotification> {
        Ok(match kind {
            GateNotificationKind::Follow => {
                GateNotification::Follow(Notification::Follow { actor_id })
            }
            GateNotificationKind::Mention => GateNotification::Mention(PostNotification {
                kind: PostKind::Mention,
                actor_id,
                post_id: NonZeroU64::new(self.post_id)
                    .ok_or_else(|| anyhow!("mention post_id must be non-zero"))?,
            }),
        })
    }

    fn metadata(&self) -> anyhow::Result<MetadataMap> {
        let context = self.client.context(self.viewer_id, Some(&self.country));
        let mut metadata = MetadataMap::new();
        metadata.insert(
            "twittercontext",
            xai_twittercontext::hydrate_twitter_context(&context)?,
        );
        Ok(metadata)
    }

    pub fn judge(&self, answer: &Answer) -> CaseLine<'_> {
        let verdict = |(class, reason): Label| {
            let got = VerdictFields { class, reason };
            if got == self.expect {
                CaseResult::Pass { got }
            } else {
                CaseResult::Wrong { got }
            }
        };
        let failed = |error: String| CaseResult::CallFailed { error };
        let result = match answer {
            Answer::EvaluateTweets(answer) => {
                match answer.as_ref().map(|results| results.first()) {
                    Ok(Some(EvaluationResult::Evaluated(state))) => verdict(gate_label(state)),
                    Ok(Some(EvaluationResult::NotEvaluated)) => {
                        verdict(("not_evaluated".to_string(), NONE.to_string()))
                    }
                    Ok(Some(EvaluationResult::Failed)) => failed("VF answered failed".to_string()),
                    Ok(None) => failed("no result".to_string()),
                    Err(err) => failed(format!("{err:#}")),
                }
            }
            Answer::FilterTweets(answer) => match answer.as_ref().map(|r| r.results.first()) {
                Ok(Some(result)) => verdict(filter_label(result)),
                Ok(None) => failed("no result".to_string()),
                Err(err) => failed(format!("{err:#}")),
            },
            Answer::FilterSearch(answer) => match answer.as_ref().map(|results| results.first()) {
                Ok(Some(SearchOutcome::Allowed)) => {
                    verdict(("allow".to_string(), NONE.to_string()))
                }
                Ok(Some(SearchOutcome::Dropped { reason })) => verdict((
                    "drop".to_string(),
                    reason.map_or(NONE, search_reason_label).to_string(),
                )),
                Ok(Some(SearchOutcome::NotFound)) => {
                    verdict(("not_found".to_string(), NONE.to_string()))
                }
                Ok(Some(SearchOutcome::Failed)) => failed("VF answered failed".to_string()),
                Ok(None) => failed("no result".to_string()),
                Err(err) => failed(format!("{err:#}")),
            },
            Answer::FilterNotifications(answer) => {
                match answer.as_ref().map(|results| results.first()) {
                    Ok(Some(NotificationOutcome::Allowed)) => {
                        verdict(("allowed".to_string(), NONE.to_string()))
                    }
                    Ok(Some(NotificationOutcome::Dropped { reason })) => verdict((
                        "dropped".to_string(),
                        notification_reason_label(reason.unwrap_or_default()).to_string(),
                    )),
                    Ok(Some(NotificationOutcome::Failed)) => {
                        failed("VF answered failed".to_string())
                    }
                    Ok(None) => failed("no result".to_string()),
                    Err(err) => failed(format!("{err:#}")),
                }
            }
        };
        CaseLine {
            case: &self.name,
            expect: &self.expect,
            result,
        }
    }
}

fn gate_label(state: &TweetFieldsResultState) -> Label {
    let (class, mut reason) = state_label(state);
    let mut append = |suffix: &str| {
        reason = if reason == NONE {
            suffix.to_string()
        } else {
            format!("{reason}/{suffix}")
        };
    };
    if let TweetFieldsResultState::NotFound(not_found) = state {
        for (bit, name) in [
            (not_found.deleted, "deleted"),
            (not_found.bounce_deleted, "bounce_deleted"),
        ] {
            if bit == Some(true) {
                append(name);
            }
        }
    }
    if offers_age_verification(state) {
        reason = format!("{reason}/age_prompt");
    }
    (class, reason)
}

fn offers_age_verification(state: &TweetFieldsResultState) -> bool {
    let TweetFieldsResultState::Found(found) = state else {
        return false;
    };
    let Some(FilteredReason::SafetyResult(result)) = &found.suppress_reason else {
        return false;
    };
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "Action is a generated Thrift union; only these two carry a media blur"
    )]
    let media = match &result.action {
        Action::ComposedMediaVisibilityResults(media) => Some(media),
        Action::TweetInterstitial(interstitial) => {
            interstitial.all_media_visibility_results.as_ref()
        }
        _ => None,
    };
    media
        .and_then(|media| media.media_interstitial.as_deref())
        .is_some_and(|MediaInterstitial::BlurredImageInterstitial(blur)| {
            blur.interstitial_action == Some(InterstitialAction::AGE_VERIFICATION_PROMPT)
        })
}

impl CaseLine<'_> {
    pub fn passed(&self) -> bool {
        matches!(self.result, CaseResult::Pass { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xai_x_thrift::tweet_service::TweetFieldsResultFiltered;

    fn read(path: &str) -> String {
        std::fs::read_to_string(crate::pinned::crate_path(path)).unwrap()
    }

    #[derive(Deserialize)]
    struct Fixtures {
        users: Vec<Fixture>,
        tweets: Vec<Fixture>,
    }

    #[derive(Deserialize)]
    struct Fixture {
        id: u64,
        alias: Option<String>,
    }

    fn fields(class: &str, reason: &str) -> VerdictFields {
        VerdictFields {
            class: class.to_string(),
            reason: reason.to_string(),
        }
    }

    fn case(quoted_in: Option<u64>) -> Case {
        Case {
            name: "viewer x post".to_string(),
            viewer_id: Some(1),
            post_id: 2,
            country: us(),
            client: Client::Web,
            quoted_in,
            rpc: Rpc::EvaluateTweets(ThriftLevel::TIMELINE_HOME_HYDRATION),
            expect: fields("drop", "author_is_suspended"),
        }
    }

    fn evaluated(results: Vec<EvaluationResult>) -> Answer {
        Answer::EvaluateTweets(Ok(results))
    }

    fn filtered(reason: FilteredReason) -> EvaluationResult {
        EvaluationResult::Evaluated(Box::new(TweetFieldsResultState::Filtered(
            TweetFieldsResultFiltered::new(reason),
        )))
    }

    #[test]
    fn each_case_names_fixtures_with_their_fixtures_json_ids() {
        let text = read("tests/e2e/verdict-gate.json");
        let cases: CaseFile = serde_json::from_str(&text).unwrap();
        let fixtures: Fixtures = serde_json::from_str(&read("tests/e2e/fixtures.json")).unwrap();
        let ids: BTreeMap<String, u64> = fixtures
            .users
            .into_iter()
            .chain(fixtures.tweets)
            .filter_map(|fixture| Some((fixture.alias?, fixture.id)))
            .collect();
        for (alias, id) in &cases.fixtures {
            assert_eq!(ids.get(alias), Some(id), "{alias}");
        }
        parse_cases(&text).unwrap();
    }

    #[test]
    fn parse_refuses_an_unknown_alias_and_filter_tweets_on_a_quote() {
        let file = |case: &str| format!(r#"{{"fixtures": {{"v": 1, "p": 2}}, "cases": [{case}]}}"#);
        let expect = r#""expect": {"class": "allow", "reason": "none"}"#;
        let filter = r#""filter_tweets": {"timeline_home": {"class": "allow", "reason": "none"}}"#;
        let known = format!(r#"{{"viewer": "v", "post": "p", {expect}}}"#);
        assert_eq!(parse_cases(&file(&known)).unwrap()[0].name, "v x p");
        for case in [
            format!(r#"{{"viewer": "v", "post": "q", {expect}}}"#),
            format!(r#"{{"viewer": "v", "post": "p", "quoted_in": "q", {expect}}}"#),
            format!(r#"{{"viewer": "v", "post": "p", "quoted_in": "p", {expect}, {filter}}}"#),
            format!(
                r#"{{"viewer": "v", "post": "p", {expect}, "filter_tweets": {{"timeline_home_hydration": {{"class": "allow", "reason": "none"}}}}}}"#
            ),
        ] {
            assert!(parse_cases(&file(&case)).is_err(), "{case}");
        }
    }

    #[test]
    fn parse_adds_a_filter_tweets_call_per_listed_level() {
        let text = r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
            "expect": {"class": "allow", "reason": "none"},
            "filter_tweets": {"timeline_home_recommendations": {"class": "drop", "reason": "contain_nsfw_media"},
                              "timeline_home": {"class": "allow", "reason": "none"}}}]}"#;
        let calls = parse_cases(text).unwrap();
        let named: Vec<_> = calls
            .iter()
            .map(|call| (call.name.as_str(), call.expect.clone()))
            .collect();
        let allow = fields("allow", "none");
        assert_eq!(
            named,
            [
                ("v x p", allow.clone()),
                ("v x p on filter_tweets/timeline_home", allow),
                (
                    "v x p on filter_tweets/timeline_home_recommendations",
                    fields("drop", "contain_nsfw_media")
                ),
            ]
        );
        assert_eq!(
            calls[2].rpc,
            Rpc::FilterTweets(vf_pb::SafetyLevel::TimelineHomeRecommendations)
        );
        let request = calls[2].filter_request(vf_pb::SafetyLevel::TimelineHomeRecommendations);
        assert_eq!(
            (
                request.safety_level,
                request.viewer_id,
                request.tweets[0].tweet_id
            ),
            (
                vf_pb::SafetyLevel::TimelineHomeRecommendations.into(),
                Some(1),
                2
            )
        );
    }

    #[test]
    fn a_promoted_verdict_adds_an_evaluate_tweets_call_at_level_124() {
        let text = r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
            "expect": {"class": "allow", "reason": "none"},
            "promoted": {"class": "limited_engagements", "reason": "blocked_viewer"}}]}"#;
        let sent: Vec<_> = parse_cases(text)
            .unwrap()
            .into_iter()
            .map(|call| (call.rpc, call.name, call.expect))
            .collect();
        assert_eq!(
            sent,
            [
                (
                    Rpc::EvaluateTweets(ThriftLevel::TIMELINE_HOME_HYDRATION),
                    "v x p".to_string(),
                    fields("allow", "none")
                ),
                (
                    Rpc::EvaluateTweets(ThriftLevel::TIMELINE_HOME_PROMOTED_HYDRATION),
                    "v x p on evaluate_tweets/timeline_home_promoted_hydration".to_string(),
                    fields("limited_engagements", "blocked_viewer")
                ),
            ]
        );
        let wires = [
            ThriftLevel::TIMELINE_HOME_HYDRATION,
            ThriftLevel::TIMELINE_HOME_PROMOTED_HYDRATION,
        ];
        assert_eq!(
            wires.map(|wire| case(None).request(wire).safety_level),
            [82, 124]
        );
    }

    #[test]
    fn conversation_levels_162_and_163_work_automatically_and_bad_evaluate_keys_fail() {
        let text = r#"{"fixtures": {"v": 1, "p": 2, "q": 3}, "cases": [{"viewer": "v", "post": "p",
            "quoted_in": "q",
            "expect": {"class": "allow", "reason": "none"},
            "conversation_reply": {"class": "tombstone", "reason": "tombstone_reason_1"},
            "conversation_focal_tweet": {"class": "tombstone", "reason": "tombstone_reason_2"}}]}"#;
        let calls = parse_cases(text).unwrap();
        let sent: Vec<_> = calls
            .iter()
            .map(|call| (call.rpc, call.name.as_str(), call.expect.clone()))
            .collect();
        assert_eq!(
            sent,
            [
                (
                    Rpc::EvaluateTweets(ThriftLevel::TIMELINE_HOME_HYDRATION),
                    "v x p quoted in q",
                    fields("allow", "none"),
                ),
                (
                    Rpc::EvaluateTweets(ThriftLevel::CONVERSATION_FOCAL_TWEET),
                    "v x p quoted in q on evaluate_tweets/conversation_focal_tweet",
                    fields("tombstone", "tombstone_reason_2"),
                ),
                (
                    Rpc::EvaluateTweets(ThriftLevel::CONVERSATION_REPLY),
                    "v x p quoted in q on evaluate_tweets/conversation_reply",
                    fields("tombstone", "tombstone_reason_1"),
                ),
            ]
        );
        let focal_req = calls[1].request(ThriftLevel::CONVERSATION_FOCAL_TWEET);
        assert_eq!(focal_req.safety_level, 162);
        assert_eq!(
            focal_req
                .tweets
                .iter()
                .map(|t| (t.tweet_id, t.quote_context.map(|q| q.outer_tweet_id)))
                .collect::<Vec<_>>(),
            [(2, Some(3)), (3, None)]
        );
        assert_eq!(
            calls[2]
                .request(ThriftLevel::CONVERSATION_REPLY)
                .safety_level,
            163
        );

        for bad in [
            r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                "expect": {"class": "allow", "reason": "none"},
                "unknown_field": "x"}]}"#,
            r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                "expect": {"class": "allow", "reason": "none"},
                "unknown_level": {"class": "allow", "reason": "none"}}]}"#,
            r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                "expect": {"class": "allow", "reason": "none"},
                "search_top": {"class": "allow", "reason": "none"}}]}"#,
            r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                "expect": {"class": "allow", "reason": "none"},
                "timeline_home_hydration": {"class": "allow", "reason": "none"}}]}"#,
            r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                "expect": {"class": "allow", "reason": "none"},
                "promoted": {"class": "allow", "reason": "none"},
                "timeline_home_promoted_hydration": {"class": "allow", "reason": "none"}}]}"#,
        ] {
            assert!(parse_cases(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn parse_rejects_duplicate_level_keys() {
        for (key, bad) in [
            (
                "tweet_detail",
                r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                    "expect": {"class": "allow", "reason": "none"},
                    "tweet_detail": {"class": "allow", "reason": "none"},
                    "tweet_detail": {"class": "drop", "reason": "author_is_suspended"}}]}"#,
            ),
            (
                "timeline_home",
                r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                    "expect": {"class": "allow", "reason": "none"},
                    "filter_tweets": {
                        "timeline_home": {"class": "allow", "reason": "none"},
                        "timeline_home": {"class": "drop", "reason": "author_is_suspended"}
                    }}]}"#,
            ),
            (
                "search_top",
                r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                    "expect": {"class": "allow", "reason": "none"},
                    "filter_search": {
                        "search_top": {"class": "allow", "reason": "none"},
                        "search_top": {"class": "drop", "reason": "spam"}
                    }}]}"#,
            ),
        ] {
            let Err(err) = parse_cases(bad) else {
                panic!("parsed duplicate key `{key}`");
            };
            let msg = err.to_string();
            assert!(msg.contains("duplicate") && msg.contains(key), "{msg}");
        }
    }

    #[test]
    fn parse_adds_a_filter_search_call_per_listed_level_and_refuses_quotes() {
        let text = r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
            "expect": {"class": "allow", "reason": "none"},
            "filter_search": {
                "search_video": {"class": "drop", "reason": "safe_search"},
                "search_photo": {"class": "drop", "reason": "safe_search"},
                "search_latest": {"class": "drop", "reason": "spam"},
                "search_top": {"class": "allow", "reason": "none"}
            }}]}"#;
        let calls = parse_cases(text).unwrap();
        let sent: Vec<_> = calls
            .iter()
            .skip(1)
            .map(|call| {
                let Rpc::FilterSearch(wire) = call.rpc else {
                    panic!("{:?}", call.rpc);
                };
                let req = call.search_request(wire);
                (
                    call.name.as_str(),
                    req.safety_level.0,
                    req.viewer_id,
                    req.post_ids.to_vec(),
                    req.search_context,
                    call.expect.clone(),
                )
            })
            .collect();
        assert_eq!(
            sent,
            [
                (
                    "v x p on filter_search/search_top",
                    6,
                    Some(1),
                    vec![2],
                    SearchContext::default(),
                    fields("allow", "none")
                ),
                (
                    "v x p on filter_search/search_latest",
                    7,
                    Some(1),
                    vec![2],
                    SearchContext::default(),
                    fields("drop", "spam")
                ),
                (
                    "v x p on filter_search/search_photo",
                    93,
                    Some(1),
                    vec![2],
                    SearchContext::default(),
                    fields("drop", "safe_search")
                ),
                (
                    "v x p on filter_search/search_video",
                    94,
                    Some(1),
                    vec![2],
                    SearchContext::default(),
                    fields("drop", "safe_search")
                ),
            ]
        );
        for bad in [
            r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p", "quoted_in": "p",
                "expect": {"class": "allow", "reason": "none"},
                "filter_search": {"search_top": {"class": "allow", "reason": "none"}}}]}"#,
            r#"{"fixtures": {"v": 1, "p": 2}, "cases": [{"viewer": "v", "post": "p",
                "expect": {"class": "allow", "reason": "none"},
                "filter_search": {"timeline_home": {"class": "allow", "reason": "none"}}}]}"#,
        ] {
            assert!(parse_cases(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_case_sends_its_country_and_client_and_no_viewer_when_it_names_none() {
        let text = r#"{"fixtures": {"v": 1, "p": 2}, "cases": [
            {"viewer": "v", "post": "p", "expect": {"class": "allow", "reason": "none"},
             "filter_tweets": {"timeline_home": {"class": "allow", "reason": "none"}}},
            {"post": "p", "country": "GB", "client": "ios_outdated",
             "expect": {"class": "allow", "reason": "none"},
             "filter_tweets": {"timeline_home": {"class": "allow", "reason": "none"}}}]}"#;
        let calls = parse_cases(text).unwrap();
        let sent: Vec<_> = calls
            .iter()
            .map(|call| {
                let filter_country = match call.rpc {
                    Rpc::FilterTweets(wire) => call.filter_request(wire).country_code,
                    Rpc::EvaluateTweets(_)
                    | Rpc::FilterSearch(_)
                    | Rpc::FilterNotifications { .. } => None,
                };
                let metadata = call.metadata().unwrap();
                let ctx = xai_twittercontext::extract_twitter_context(&metadata).unwrap();
                (
                    call.name.as_str(),
                    call.request(ThriftLevel::TIMELINE_HOME_HYDRATION).viewer_id,
                    filter_country,
                    (
                        ctx.request_country_code,
                        ctx.client_application_id,
                        ctx.user_agent,
                        ctx.user_id,
                    ),
                )
            })
            .collect();
        let expected_viewer = |client: Client, viewer_id, country| {
            let ctx = client.context(viewer_id, Some(country));
            (
                ctx.request_country_code,
                ctx.client_application_id,
                ctx.user_agent,
                ctx.user_id,
            )
        };
        let us_web = expected_viewer(Client::Web, Some(1), "us");
        let gb_ios = expected_viewer(Client::IosOutdated, None, "gb");
        assert_eq!(us_web.0, "us");
        assert_eq!(us_web.3, 1);
        assert_eq!(gb_ios.0, "gb");
        assert_eq!(gb_ios.3, 0);
        assert_ne!(us_web.1, gb_ios.1);
        assert_ne!(us_web.2, gb_ios.2);
        let gb_case = "logged_out x p from gb on IosOutdated";
        let gb_filter = format!("{gb_case} on filter_tweets/timeline_home");
        assert_eq!(
            sent,
            [
                ("v x p", Some(1), None, us_web.clone()),
                (
                    "v x p on filter_tweets/timeline_home",
                    Some(1),
                    Some("US".to_string()),
                    us_web
                ),
                (gb_case, None, None, gb_ios.clone()),
                (gb_filter.as_str(), None, Some("GB".to_string()), gb_ios),
            ]
        );
    }

    #[test]
    fn listed_notification_kinds_go_from_the_actor_at_the_level_each_kind_names() {
        let text = r#"{"fixtures": {"v": 1, "p": 2, "a": 3}, "cases": [{"viewer": "v", "post": "p",
            "expect": {"class": "allow", "reason": "none"}, "actor": "a",
            "filter_notifications": {"mention": {"class": "dropped", "reason": "actor_protected"},
                                     "follow": {"class": "allowed", "reason": "none"}}}]}"#;
        let calls = parse_cases(text).unwrap();
        let notifications: Vec<_> = calls[1..]
            .iter()
            .map(|call| {
                let Rpc::FilterNotifications {
                    kind,
                    recipient_id,
                    actor_id,
                } = call.rpc
                else {
                    panic!("{:?}", call.rpc);
                };
                (
                    call.name.as_str(),
                    recipient_id,
                    call.notification(kind, actor_id).unwrap(),
                    call.expect.clone(),
                )
            })
            .collect();
        let sent: Vec<_> = notifications
            .iter()
            .map(|(name, recipient_id, notification, expect)| {
                (
                    *name,
                    *recipient_id,
                    notification.as_batch(),
                    expect.clone(),
                )
            })
            .collect();
        assert_eq!(
            sent,
            [
                (
                    "v x p on filter_notifications/follow from a",
                    1,
                    NotificationBatch::User {
                        safety_level: ThriftLevel::NOTIFICATIONS_FOLLOW,
                        notifications: &[Notification::Follow { actor_id: 3 }],
                    },
                    fields("allowed", "none")
                ),
                (
                    "v x p on filter_notifications/mention from a",
                    1,
                    NotificationBatch::Post(&[PostNotification {
                        kind: PostKind::Mention,
                        actor_id: 3,
                        post_id: NonZeroU64::new(2).unwrap(),
                    }]),
                    fields("dropped", "actor_protected")
                ),
            ]
        );
    }

    #[test]
    fn parse_refuses_notifications_without_a_viewer_or_an_actor_or_on_a_quote() {
        let file = |case: &str| {
            format!(
                r#"{{"fixtures": {{"v": 1, "p": 2, "a": 3}}, "cases": [{{"post": "p",
                "expect": {{"class": "allow", "reason": "none"}}, {case}}}]}}"#
            )
        };
        let follow =
            r#""filter_notifications": {"follow": {"class": "allowed", "reason": "none"}}"#;
        for case in [
            format!(r#""viewer": "v", {follow}"#),
            format!(r#""actor": "a", {follow}"#),
            format!(r#""viewer": "v", "actor": "a", "quoted_in": "p", {follow}"#),
            r#""viewer": "v", "actor": "a""#.to_string(),
        ] {
            let Err(err) = parse_cases(&file(&case)) else {
                panic!("parsed {case}");
            };
            let err = err.to_string();
            assert!(
                err.contains("filter_notifications needs a viewer and an actor"),
                "{err}"
            );
        }
    }

    #[test]
    fn judge_labels_a_notification_outcome_and_its_drop_reason() {
        let answer = |outcome| Answer::FilterNotifications(Ok(vec![outcome]));
        let got = |answer| match case(None).judge(&answer).result {
            CaseResult::Wrong { got } | CaseResult::Pass { got } => got,
            CaseResult::CallFailed { error } => panic!("{error}"),
        };
        assert_eq!(
            got(answer(NotificationOutcome::Allowed)),
            fields("allowed", "none")
        );
        assert_eq!(
            got(answer(NotificationOutcome::Dropped {
                reason: Some(vf_pb::NotificationDropReason::RecipientMutesActor),
            })),
            fields("dropped", "recipient_mutes_actor")
        );
        assert_eq!(
            got(answer(NotificationOutcome::Dropped { reason: None })),
            fields("dropped", "unspecified")
        );
        for failed in [
            answer(NotificationOutcome::Failed),
            Answer::FilterNotifications(Ok(vec![])),
            Answer::FilterNotifications(Err(anyhow!("deadline exceeded"))),
        ] {
            let result = case(None).judge(&failed).result;
            assert!(
                matches!(result, CaseResult::CallFailed { .. }),
                "{result:?}"
            );
        }
    }

    #[test]
    fn request_sends_a_quote_s_outer_after_the_post() {
        let tweets = case(Some(3))
            .request(ThriftLevel::TIMELINE_HOME_HYDRATION)
            .tweets;
        let sent: Vec<_> = tweets
            .iter()
            .map(|tweet| {
                (
                    tweet.tweet_id,
                    tweet.quote_context.map(|q| q.outer_tweet_id),
                )
            })
            .collect();
        assert_eq!(sent, [(2, Some(3)), (3, None)]);
    }

    #[test]
    fn judge_compares_the_verdict_fields_of_the_first_result() {
        let case = case(None);
        let suspended = filtered(FilteredReason::AuthorIsSuspended(true));
        let pass = case.judge(&evaluated(vec![suspended, EvaluationResult::Failed]));
        assert_eq!(
            pass.result,
            CaseResult::Pass {
                got: case.expect.clone()
            }
        );
        for (answer, got) in [
            (
                filtered(FilteredReason::TweetIsBounced(true)),
                fields("drop", "tweet_is_bounced"),
            ),
            (
                EvaluationResult::NotEvaluated,
                fields("not_evaluated", "none"),
            ),
        ] {
            assert_eq!(
                case.judge(&evaluated(vec![answer])).result,
                CaseResult::Wrong { got }
            );
        }
    }

    #[test]
    fn a_blur_offering_age_verification_labels_its_reason_age_prompt() {
        use xai_x_thrift::action::{
            BlurredImageInterstitial, ComposedMediaVisibilityActions, InterstitialReason,
        };
        use xai_x_thrift::safety_result::SafetyResult;
        use xai_x_thrift::tweet_service::TweetFieldsResultFound;
        let blur = |interstitial_action| {
            let media = ComposedMediaVisibilityActions {
                media_interstitial: Some(Box::new(MediaInterstitial::BlurredImageInterstitial(
                    BlurredImageInterstitial {
                        reason: Some(InterstitialReason::Nudity(true)),
                        opacity: None,
                        interstitial_action,
                        available_verification_options: None,
                    },
                ))),
            };
            let result = SafetyResult {
                reason: None,
                action: Action::ComposedMediaVisibilityResults(media),
            };
            EvaluationResult::Evaluated(Box::new(TweetFieldsResultState::Found(
                TweetFieldsResultFound::new(FilteredReason::SafetyResult(result)),
            )))
        };
        let got = |answer| match case(None).judge(&evaluated(vec![answer])).result {
            CaseResult::Wrong { got } | CaseResult::Pass { got } => got,
            CaseResult::CallFailed { error } => panic!("{error}"),
        };
        assert_eq!(
            got(blur(Some(InterstitialAction::AGE_VERIFICATION_PROMPT))),
            fields("composed_media_visibility_results", "nudity/age_prompt")
        );
        assert_eq!(
            got(blur(None)),
            fields("composed_media_visibility_results", "nudity")
        );
    }

    #[test]
    fn a_not_found_labels_its_reason_with_its_set_deletion_bits() {
        use xai_x_thrift::tweet_service::TweetFieldsResultNotFound;
        let label = |deleted, bounce_deleted| {
            gate_label(&TweetFieldsResultState::NotFound(
                TweetFieldsResultNotFound::new(deleted, bounce_deleted, None),
            ))
        };
        let not_found = |reason: &str| ("not_found".to_string(), reason.to_string());
        assert_eq!(label(false, false), not_found("none"));
        assert_eq!(label(true, false), not_found("deleted"));
        assert_eq!(label(true, true), not_found("deleted/bounce_deleted"));
    }

    #[test]
    fn judge_labels_a_filter_tweets_action_and_reason() {
        let case = case(None);
        let answer = |kind, reason: Option<vf_pb::filtered_reason::Reason>| {
            Answer::FilterTweets(Ok(vf_pb::VisibilityFilterResponse {
                results: vec![vf_pb::TweetVisibilityResult {
                    tweet_id: 2,
                    action: Some(vf_pb::Action { kind: Some(kind) }),
                    filtered_reason: reason.map(|reason| vf_pb::FilteredReason {
                        reason: Some(reason),
                    }),
                }],
            }))
        };
        let drop = vf_pb::action::Kind::Drop(vf_pb::DropReason {});
        let suspended = vf_pb::filtered_reason::Reason::AuthorIsSuspended(true);
        assert_eq!(
            case.judge(&answer(drop, Some(suspended))).result,
            CaseResult::Pass {
                got: case.expect.clone()
            }
        );
        assert_eq!(
            case.judge(&answer(vf_pb::action::Kind::Allow(true), None))
                .result,
            CaseResult::Wrong {
                got: fields("allow", "none")
            }
        );
    }

    #[test]
    fn judge_labels_a_filter_search_outcome_and_drop_reason() {
        let answer = |outcome| Answer::FilterSearch(Ok(vec![outcome]));
        let got = |answer| match case(None).judge(&answer).result {
            CaseResult::Wrong { got } | CaseResult::Pass { got } => got,
            CaseResult::CallFailed { error } => panic!("{error}"),
        };
        assert_eq!(got(answer(SearchOutcome::Allowed)), fields("allow", "none"));
        assert_eq!(
            got(answer(SearchOutcome::Dropped {
                reason: Some(vf_pb::SearchDropReason::SafeSearch),
            })),
            fields("drop", "safe_search")
        );
        assert_eq!(
            got(answer(SearchOutcome::Dropped { reason: None })),
            fields("drop", "none")
        );
        assert_eq!(
            got(answer(SearchOutcome::NotFound)),
            fields("not_found", "none")
        );
        for failed in [
            answer(SearchOutcome::Failed),
            Answer::FilterSearch(Ok(vec![])),
            Answer::FilterSearch(Err(anyhow!("deadline exceeded"))),
        ] {
            let result = case(None).judge(&failed).result;
            assert!(
                matches!(result, CaseResult::CallFailed { .. }),
                "{result:?}"
            );
        }
    }

    #[test]
    fn judge_counts_an_error_no_result_or_a_failed_answer_as_a_failed_call() {
        let case = case(None);
        for answer in [
            Answer::EvaluateTweets(Err(anyhow!("deadline exceeded"))),
            evaluated(vec![]),
            evaluated(vec![EvaluationResult::Failed]),
            Answer::FilterTweets(Err(anyhow!("deadline exceeded"))),
            Answer::FilterTweets(Ok(vf_pb::VisibilityFilterResponse { results: vec![] })),
        ] {
            let result = case.judge(&answer).result;
            assert!(
                matches!(result, CaseResult::CallFailed { .. }),
                "{result:?}"
            );
        }
    }
}
