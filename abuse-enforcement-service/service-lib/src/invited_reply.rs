use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::future::{BoxFuture, Shared};
use futures::{FutureExt, StreamExt};
use serde_json::Value;
use tracing::warn;
use xai_abuse_invited_core::tweet_v3_json::{
    parse_note_tweet_entity_set_json, parse_tweet_v3_json, ExpandableNoteTweet,
};
use xai_abuse_invited_core::{
    evaluate_invited_reply, merge_typed_mentions, ParentPostFacts, ReplyTarget, UnknownReason,
};
use xai_abuse_proto::enforcement::{EvidencePost, ScoreResult};
#[allow(deprecated)]
use xai_strato::Strato;

use crate::facts::{InvitedReply, UserInvitedEvidence};
use crate::metrics;

const MAX_EVIDENCE_POSTS: usize = 64;
const EVIDENCE_FETCH_CONCURRENCY: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParentPost {
    pub facts: ParentPostFacts,
    pub in_reply_to_post_id: Option<u64>,
}

impl ParentPost {
    pub fn parse(v: &Value) -> Option<Self> {
        let parsed = parse_tweet_v3_json(v)?;
        Some(Self {
            facts: parsed.facts,
            in_reply_to_post_id: parsed.in_reply_to_post_id,
        })
    }

    pub fn answer(&self, replier: i64) -> InvitedReply {
        let replier_u64 = u64::try_from(replier).unwrap_or(0);
        evaluate_invited_reply(
            ReplyTarget::Reply {
                parent_post_id: Some(1),
            },
            Ok(Some(&self.facts)),
            replier_u64,
        )
        .into()
    }
}

const KNOWN_TTL: Duration = Duration::from_secs(600);
pub const FAILED_READ_TTL: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
enum Read {
    Found(Arc<ParentPost>),
    Missing,
    Failed,
    NoteTweetUnavailable,
}

type InFlightEntry = (u64, Shared<BoxFuture<'static, Read>>);
type InFlight = Arc<Mutex<HashMap<i64, InFlightEntry>>>;

struct InFlightGuard {
    map: InFlight,
    key: i64,
    generation: u64,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if map
            .get(&self.key)
            .is_some_and(|(generation, _)| *generation == self.generation)
        {
            map.remove(&self.key);
        }
    }
}

#[derive(Clone)]
#[allow(deprecated)]
pub struct ReplyParents {
    strato: Arc<Strato>,
    note_tweet_entities: Arc<Strato>,
    known: moka::sync::Cache<i64, Option<Arc<ParentPost>>>,
    failed: moka::sync::Cache<i64, UnknownReason>,
    in_flight: InFlight,
    next_gen: Arc<AtomicU64>,
    timeout: Duration,
}

impl ReplyParents {
    #[allow(deprecated)]
    pub fn new(strato: Arc<Strato>, note_tweet_entities: Arc<Strato>, timeout: Duration) -> Self {
        Self {
            strato,
            note_tweet_entities,
            known: moka::sync::Cache::builder()
                .max_capacity(200_000)
                .time_to_live(KNOWN_TTL)
                .build(),
            failed: moka::sync::Cache::builder()
                .max_capacity(50_000)
                .time_to_live(FAILED_READ_TTL)
                .build(),
            in_flight: InFlight::default(),
            next_gen: Arc::new(AtomicU64::new(1)),
            timeout,
        }
    }

    pub async fn invited(&self, parent_id: i64, replier: i64) -> InvitedReply {
        self.invited_for_post(0, parent_id, 0, replier).await
    }

    pub async fn invited_for_post(
        &self,
        post_id: i64,
        in_reply_to_post_id: i64,
        in_reply_to_user_id: i64,
        replier: i64,
    ) -> InvitedReply {
        if in_reply_to_post_id <= 0 && in_reply_to_user_id <= 0 {
            return InvitedReply::NotAReply;
        }
        let resolved = if in_reply_to_post_id > 0 {
            Ok(in_reply_to_post_id)
        } else {
            self.resolve_reply_parent_id(post_id).await
        };
        let answer = self.evaluate_resolved_parent(resolved, replier).await;
        metrics::INVITED_REPLY_TOTAL
            .with_label_values(&[answer.as_str()])
            .inc();
        answer
    }

    pub async fn verify_user_evidence(
        &self,
        score: &ScoreResult,
        user_id: i64,
        require_evidence: bool,
    ) -> UserInvitedEvidence {
        if score.evidence_posts.is_empty() && !require_evidence {
            return UserInvitedEvidence::default();
        }
        if score.evidence_posts.is_empty() {
            metrics::INVITED_REPLY_TOTAL
                .with_label_values(&[InvitedReply::Unknown.as_str()])
                .inc();
            return UserInvitedEvidence {
                verdict: InvitedReply::Unknown,
                detail: Some("missing_evidence".into()),
                ..Default::default()
            };
        }

        let (deduped, truncated) = dedup_evidence_posts(&score.evidence_posts);
        if truncated {
            metrics::INVITED_REPLY_TOTAL
                .with_label_values(&[InvitedReply::Unknown.as_str()])
                .inc();
            return UserInvitedEvidence {
                verdict: InvitedReply::Unknown,
                checked: deduped.len() as u32,
                detail: Some("evidence_limit_exceeded".into()),
                ..Default::default()
            };
        }
        let checked: Vec<CheckedEvidence> = futures::stream::iter(deduped.into_iter().map(|ev| {
            let parents = self.clone();
            async move {
                let resolved = if ev.in_reply_to_post_id > 0 {
                    Ok(ev.in_reply_to_post_id)
                } else {
                    parents.resolve_reply_parent_id(ev.post_id).await
                };
                let parent_id = resolved.ok();
                let verdict = parents.evaluate_resolved_parent(resolved, user_id).await;
                CheckedEvidence {
                    post_id: ev.post_id,
                    parent_id,
                    is_trigger: ev.is_trigger,
                    verdict,
                }
            }
        }))
        .buffered(EVIDENCE_FETCH_CONCURRENCY)
        .collect()
        .await;

        let summary = evaluate_user_evidence(&checked, score.min_verified_evidence_posts);
        if summary.verdict != InvitedReply::NotAReply {
            metrics::INVITED_REPLY_TOTAL
                .with_label_values(&[summary.verdict.as_str()])
                .inc();
        }
        summary
    }

    async fn evaluate_resolved_parent(
        &self,
        resolved_parent: Result<i64, UnknownReason>,
        replier: i64,
    ) -> InvitedReply {
        let replier_u64 = u64::try_from(replier).unwrap_or(0);
        let verdict = match resolved_parent {
            Ok(parent_id) => {
                let target = ReplyTarget::Reply {
                    parent_post_id: Some(parent_id as u64),
                };
                match self.fetch_parent(parent_id).await {
                    Ok(Some(parent)) => {
                        evaluate_invited_reply(target, Ok(Some(&parent.facts)), replier_u64)
                    }
                    Ok(None) => evaluate_invited_reply(target, Ok(None), replier_u64),
                    Err(reason) => evaluate_invited_reply(target, Err(reason), replier_u64),
                }
            }
            Err(UnknownReason::MissingParentId) => evaluate_invited_reply(
                ReplyTarget::Reply {
                    parent_post_id: None,
                },
                Ok(None),
                replier_u64,
            ),
            Err(reason) => evaluate_invited_reply(
                ReplyTarget::Reply {
                    parent_post_id: Some(1),
                },
                Err(reason),
                replier_u64,
            ),
        };
        InvitedReply::from(verdict)
    }

    async fn resolve_reply_parent_id(&self, post_id: i64) -> Result<i64, UnknownReason> {
        if post_id <= 0 {
            return Err(UnknownReason::MissingParentId);
        }
        if let Some(known) = self.known.get(&post_id) {
            return known
                .and_then(|p| p.in_reply_to_post_id)
                .and_then(|id| i64::try_from(id).ok())
                .filter(|&id| id > 0)
                .ok_or(UnknownReason::MissingParentId);
        }
        let fetched = tokio::time::timeout(
            self.timeout,
            crate::strato::strato_fetch::<i64, (), Value>(
                &self.strato,
                post_id,
                None,
                "reply_parent",
            ),
        )
        .await;
        match fetched {
            Ok(Ok(Some(v))) => {
                let Some(parsed) = parse_tweet_v3_json(&v) else {
                    return Err(UnknownReason::MissingParentId);
                };
                if parsed.expandable_note_tweet == ExpandableNoteTweet::None {
                    self.known.insert(
                        post_id,
                        Some(Arc::new(ParentPost {
                            facts: parsed.facts,
                            in_reply_to_post_id: parsed.in_reply_to_post_id,
                        })),
                    );
                }
                parsed
                    .in_reply_to_post_id
                    .and_then(|id| i64::try_from(id).ok())
                    .filter(|&id| id > 0)
                    .ok_or(UnknownReason::MissingParentId)
            }
            Ok(Ok(None)) => Err(UnknownReason::MissingParentId),
            Ok(Err(e)) => {
                warn!(post_id, "reply post lookup failed: {e:#}");
                Err(UnknownReason::LookupError)
            }
            Err(_) => {
                warn!(post_id, "reply post lookup timed out");
                Err(UnknownReason::LookupError)
            }
        }
    }

    async fn fetch_parent(&self, parent_id: i64) -> Result<Option<Arc<ParentPost>>, UnknownReason> {
        if let Some(known) = self.known.get(&parent_id) {
            return Ok(known);
        }
        if let Some(reason) = self.failed.get(&parent_id) {
            return Err(reason);
        }
        let pending = {
            let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, existing)) = in_flight.get(&parent_id) {
                existing.clone()
            } else {
                let generation = self.next_gen.fetch_add(1, Ordering::Relaxed);
                let strato = self.strato.clone();
                let note_tweet_entities = self.note_tweet_entities.clone();
                let known = self.known.clone();
                let failed = self.failed.clone();
                let map = self.in_flight.clone();
                let timeout = self.timeout;
                let fut = async move {
                    let _guard = InFlightGuard {
                        map,
                        key: parent_id,
                        generation,
                    };
                    let outcome = read(strato, note_tweet_entities, parent_id, timeout).await;
                    match &outcome {
                        Read::Found(parent) => {
                            known.insert(parent_id, Some(parent.clone()));
                        }
                        Read::Missing => {
                            known.insert(parent_id, None);
                        }
                        Read::Failed => {
                            failed.insert(parent_id, UnknownReason::LookupError);
                        }
                        Read::NoteTweetUnavailable => {
                            failed.insert(parent_id, UnknownReason::NoteTweetEntitiesUnavailable);
                        }
                    }
                    outcome
                }
                .boxed()
                .shared();
                in_flight.insert(parent_id, (generation, fut.clone()));
                fut
            }
        };
        match pending.await {
            Read::Found(parent) => Ok(Some(parent)),
            Read::Missing => Ok(None),
            Read::Failed => Err(UnknownReason::LookupError),
            Read::NoteTweetUnavailable => Err(UnknownReason::NoteTweetEntitiesUnavailable),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CheckedEvidence {
    post_id: i64,
    parent_id: Option<i64>,
    is_trigger: bool,
    verdict: InvitedReply,
}

fn dedup_evidence_posts(raw: &[EvidencePost]) -> (Vec<EvidencePost>, bool) {
    let mut ordered: Vec<EvidencePost> = Vec::with_capacity(raw.len().min(MAX_EVIDENCE_POSTS));
    let mut truncated = false;
    for trigger_pass in [true, false] {
        for ev in raw {
            if ev.is_trigger != trigger_pass {
                continue;
            }
            let existing = ordered.iter_mut().find(|seen| {
                if ev.post_id > 0 && seen.post_id > 0 {
                    seen.post_id == ev.post_id
                } else if ev.post_id <= 0 && seen.post_id <= 0 && ev.in_reply_to_post_id > 0 {
                    seen.in_reply_to_post_id == ev.in_reply_to_post_id
                } else {
                    false
                }
            });
            if let Some(seen) = existing {
                seen.is_trigger |= ev.is_trigger;
                if seen.in_reply_to_post_id <= 0 && ev.in_reply_to_post_id > 0 {
                    seen.in_reply_to_post_id = ev.in_reply_to_post_id;
                }
            } else if ordered.len() < MAX_EVIDENCE_POSTS {
                ordered.push(*ev);
            } else {
                truncated = true;
            }
        }
    }
    (ordered, truncated)
}

fn evaluate_user_evidence(
    results: &[CheckedEvidence],
    min_verified_evidence_posts: u32,
) -> UserInvitedEvidence {
    let checked = results.len() as u32;
    let unknown = results
        .iter()
        .filter(|r| r.verdict == InvitedReply::Unknown)
        .count() as u32;
    let verified_parents = results
        .iter()
        .filter(|r| r.verdict == InvitedReply::NotInvited)
        .filter_map(|r| r.parent_id.filter(|&id| id > 0))
        .collect::<HashSet<_>>()
        .len() as u32;

    if let Some(hit) = results.iter().find(|r| r.verdict.is_invited()) {
        return UserInvitedEvidence {
            verdict: hit.verdict,
            checked,
            verified_parents,
            unknown,
            matched_post_id: (hit.post_id > 0).then_some(hit.post_id),
            matched_parent_id: hit.parent_id,
            detail: None,
        };
    }

    let has_trigger = results.iter().any(|r| r.is_trigger);
    let trigger_unknown = if has_trigger {
        results
            .iter()
            .find(|r| r.is_trigger && r.verdict == InvitedReply::Unknown)
    } else {
        results
            .first()
            .filter(|r| r.verdict == InvitedReply::Unknown)
    };
    if let Some(hit) = trigger_unknown {
        return UserInvitedEvidence {
            verdict: InvitedReply::Unknown,
            checked,
            verified_parents,
            unknown,
            matched_post_id: (hit.post_id > 0).then_some(hit.post_id),
            matched_parent_id: hit.parent_id,
            detail: None,
        };
    }

    let quorum_met = if min_verified_evidence_posts > 0 {
        (verified_parents as usize) >= (min_verified_evidence_posts as usize)
    } else {
        !results.is_empty()
            && results
                .iter()
                .all(|r| r.verdict == InvitedReply::NotInvited)
    };
    if !quorum_met {
        let blamed = results.iter().find(|r| r.verdict == InvitedReply::Unknown);
        return UserInvitedEvidence {
            verdict: InvitedReply::Unknown,
            checked,
            verified_parents,
            unknown,
            matched_post_id: blamed.and_then(|r| (r.post_id > 0).then_some(r.post_id)),
            matched_parent_id: blamed.and_then(|r| r.parent_id),
            detail: None,
        };
    }

    UserInvitedEvidence {
        verdict: InvitedReply::NotInvited,
        checked,
        verified_parents,
        unknown,
        matched_post_id: None,
        matched_parent_id: None,
        detail: None,
    }
}

#[allow(deprecated)]
async fn read(
    strato: Arc<Strato>,
    note_tweet_entities: Arc<Strato>,
    parent_id: i64,
    timeout: Duration,
) -> Read {
    let fetched = tokio::time::timeout(
        timeout,
        crate::strato::strato_fetch::<i64, (), Value>(&strato, parent_id, None, "reply_parent"),
    )
    .await;
    let mut parsed = match fetched {
        Ok(Ok(Some(v))) => match parse_tweet_v3_json(&v) {
            Some(p) => p,
            None => return Read::Missing,
        },
        Ok(Ok(None)) => return Read::Missing,
        Ok(Err(e)) => {
            warn!(parent_id, "reply parent read failed: {e:#}");
            return Read::Failed;
        }
        Err(_) => {
            warn!(parent_id, "reply parent read timed out");
            return Read::Failed;
        }
    };

    match parsed.expandable_note_tweet {
        ExpandableNoteTweet::None => {}
        ExpandableNoteTweet::MissingId => {
            warn!(
                parent_id,
                "expandable note tweet missing note_tweet id; failing closed"
            );
            return Read::NoteTweetUnavailable;
        }
        ExpandableNoteTweet::Fetch(note_id) => {
            let Ok(note_id_i64) = i64::try_from(note_id) else {
                return Read::NoteTweetUnavailable;
            };
            let nt_fetched = tokio::time::timeout(
                timeout,
                crate::strato::strato_fetch::<i64, (), Value>(
                    &note_tweet_entities,
                    note_id_i64,
                    None,
                    "note_tweet_entity_set",
                ),
            )
            .await;
            match nt_fetched {
                Ok(Ok(Some(v))) => match parse_note_tweet_entity_set_json(&v) {
                    Some(extra) => merge_typed_mentions(&mut parsed.facts, extra),
                    None => {
                        warn!(
                            parent_id,
                            note_id, "expandable note tweet entitySet malformed; failing closed"
                        );
                        return Read::NoteTweetUnavailable;
                    }
                },
                Ok(Ok(None)) => {
                    warn!(
                        parent_id,
                        note_id, "expandable note tweet entitySet missing; failing closed"
                    );
                    return Read::NoteTweetUnavailable;
                }
                Ok(Err(e)) => {
                    warn!(
                        parent_id,
                        note_id, "expandable note tweet entitySet read failed: {e:#}"
                    );
                    return Read::NoteTweetUnavailable;
                }
                Err(_) => {
                    warn!(
                        parent_id,
                        note_id, "expandable note tweet entitySet read timed out"
                    );
                    return Read::NoteTweetUnavailable;
                }
            }
        }
    }

    Read::Found(Arc::new(ParentPost {
        facts: parsed.facts,
        in_reply_to_post_id: parsed.in_reply_to_post_id,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPLIER: i64 = 1_000_000_001;
    const POSTER: i64 = 1_000_000_002;
    const OTHER: i64 = 1_000_000_003;

    fn record(prefix: &[i64], typed: &[i64], reply_to: Option<i64>) -> Value {
        let mut mentions = Vec::new();
        let mut at = 0;
        for u in prefix {
            mentions.push(
                serde_json::json!({"fromIndex": at, "toIndex": at + 10, "user": u.to_string()}),
            );
            at += 11;
        }
        let visible = at;
        for u in typed {
            at += 5;
            mentions.push(
                serde_json::json!({"fromIndex": at, "toIndex": at + 10, "user": u.to_string()}),
            );
            at += 11;
        }
        let mut core = serde_json::json!({"user": POSTER.to_string(), "text": "x"});
        if let Some(r) = reply_to {
            core["reply"] =
                serde_json::json!({"inReplyToStatus": "7", "inReplyToUser": r.to_string()});
        }
        serde_json::json!({
            "coreData": core,
            "mentions": mentions,
            "visibleTextRange": {"fromIndex": visible, "toIndex": at + 20},
        })
    }

    fn answer(v: &Value) -> InvitedReply {
        ParentPost::parse(v).unwrap().answer(REPLIER)
    }

    #[test]
    fn a_mention_typed_in_the_visible_text_invites() {
        assert_eq!(
            answer(&record(&[], &[REPLIER], None)),
            InvitedReply::Mentioned
        );
        assert_eq!(
            answer(&record(&[OTHER, REPLIER], &[OTHER, REPLIER], Some(OTHER))),
            InvitedReply::Mentioned,
            "named in the prefix and typed again"
        );
        assert_eq!(
            answer(&record(&[OTHER], &[OTHER, REPLIER], Some(OTHER))),
            InvitedReply::Mentioned
        );
    }

    #[test]
    fn a_thank_you_that_tags_the_replier_in_its_text_invites() {
        let v = serde_json::json!({
            "coreData": {
                "user": POSTER.to_string(),
                "reply": {"inReplyToStatus": "5", "inReplyToUser": POSTER.to_string()},
            },
            "mentions": [
                {"fromIndex": 0, "toIndex": 15, "user": REPLIER.to_string()},
                {"fromIndex": 16, "toIndex": 28, "user": OTHER.to_string()},
                {"fromIndex": 39, "toIndex": 54, "user": REPLIER.to_string()},
            ],
            "visibleTextRange": {"fromIndex": 29, "toIndex": 276},
        });
        assert_eq!(answer(&v), InvitedReply::Mentioned);
    }

    fn by(author: i64, mut v: Value) -> Value {
        v["coreData"]["user"] = author.to_string().into();
        v
    }

    #[test]
    fn someone_elses_reply_to_the_replier_invites() {
        assert_eq!(
            answer(&record(&[REPLIER], &[], Some(REPLIER))),
            InvitedReply::RepliedTo
        );
        assert_eq!(
            answer(&record(&[], &[], Some(REPLIER))),
            InvitedReply::RepliedTo
        );
        assert_eq!(
            answer(&record(&[], &[OTHER], Some(REPLIER))),
            InvitedReply::RepliedTo
        );
        assert_eq!(
            answer(&record(&[REPLIER], &[REPLIER], Some(REPLIER))),
            InvitedReply::Mentioned,
            "a typed mention answers first"
        );
    }

    #[test]
    fn the_repliers_own_reply_to_themselves_does_not_invite() {
        assert_eq!(
            answer(&by(REPLIER, record(&[], &[], Some(REPLIER)))),
            InvitedReply::NotInvited
        );
        assert_eq!(
            answer(&by(REPLIER, record(&[REPLIER], &[OTHER], Some(REPLIER)))),
            InvitedReply::NotInvited
        );
        assert_eq!(
            answer(&by(REPLIER, record(&[], &[REPLIER], None))),
            InvitedReply::NotInvited,
            "self-mention never invites"
        );
    }

    #[test]
    fn is_unmentioned_quoted_and_thread_owner_signals_work() {
        let unmentioned = serde_json::json!({
            "coreData": {"user": POSTER.to_string()},
            "mentions": [{"fromIndex": 5, "user": REPLIER.to_string(), "isUnmentioned": true}],
            "visibleTextRange": {"fromIndex": 0, "toIndex": 40},
        });
        assert_eq!(answer(&unmentioned), InvitedReply::NotInvited);

        let quoted = serde_json::json!({
            "coreData": {"user": POSTER.to_string()},
            "quotedTweet": {"tweet": "500", "user": REPLIER.to_string()},
        });
        assert_eq!(answer(&quoted), InvitedReply::Quoted);
        assert_eq!(answer(&by(REPLIER, quoted)), InvitedReply::NotInvited);

        let thread_owner = serde_json::json!({
            "coreData": {"user": POSTER.to_string()},
            "conversationControl": {
                "byInvitation": {"invitedUserIds": [], "conversationTweetAuthorId": REPLIER.to_string()}
            },
        });
        assert_eq!(answer(&thread_owner), InvitedReply::ThreadOwner);
        assert_eq!(answer(&by(REPLIER, thread_owner)), InvitedReply::NotInvited);
    }

    #[test]
    fn a_reply_to_someone_else_does_not_invite() {
        assert_eq!(
            answer(&record(&[OTHER, REPLIER], &[], Some(OTHER))),
            InvitedReply::NotInvited,
            "the replier named only in the prefix of a reply to someone else"
        );
        assert_eq!(
            answer(&record(&[POSTER], &[OTHER], Some(POSTER))),
            InvitedReply::NotInvited
        );
    }

    #[test]
    fn a_mention_only_in_the_automatic_prefix_does_not_invite() {
        assert_eq!(
            answer(&record(&[OTHER, REPLIER], &[], Some(OTHER))),
            InvitedReply::NotInvited
        );
        assert_eq!(
            answer(&record(&[OTHER], &[OTHER], Some(OTHER))),
            InvitedReply::NotInvited
        );
        assert_eq!(answer(&record(&[], &[], None)), InvitedReply::NotInvited);
    }

    #[test]
    fn a_record_without_ranges_counts_every_mention_as_typed() {
        let v = serde_json::json!({
            "coreData": {"user": POSTER},
            "mentions": [{"fromIndex": 0, "user": REPLIER}],
        });
        assert_eq!(answer(&v), InvitedReply::Mentioned);
    }

    #[test]
    fn a_record_without_core_data_is_unreadable() {
        assert_eq!(
            ParentPost::parse(&serde_json::json!({"mentions": []})),
            None
        );
        assert_eq!(ParentPost::parse(&Value::Null), None);
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn concurrent_missing_and_failed_reads_reach_the_column_once() {
        use wiremock::matchers::{body_string_contains, method, path_regex};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        const FOUND: i64 = 7_000_001;
        const MISSING: i64 = 7_000_002;
        const FAILING: i64 = 7_000_003;
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(FOUND.to_string()))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"v": record(&[], &[REPLIER], None)}))
                    .set_delay(Duration::from_millis(200)),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(MISSING.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"v": null})))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(FAILING.to_string()))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let client = Strato::build_default_client(&Default::default()).unwrap();
        let strato = Strato::with_client("reply_parent", server.uri(), client.clone());
        let note_strato = Strato::with_client("note_tweet_entity_set", server.uri(), client);
        let parents = ReplyParents::new(
            Arc::new(strato),
            Arc::new(note_strato),
            Duration::from_millis(500),
        );
        let reads = |id: i64| {
            let server = &server;
            async move {
                server
                    .received_requests()
                    .await
                    .unwrap_or_default()
                    .iter()
                    .filter(|r| String::from_utf8_lossy(&r.body).contains(&id.to_string()))
                    .count()
            }
        };

        let together =
            futures::future::join_all((0..5).map(|_| parents.invited(FOUND, REPLIER))).await;
        assert!(
            together.iter().all(|a| *a == InvitedReply::Mentioned),
            "{together:?}"
        );
        assert_eq!(
            parents.invited(FOUND, OTHER).await,
            InvitedReply::NotInvited
        );
        assert_eq!(reads(FOUND).await, 1);

        for _ in 0..3 {
            assert_eq!(
                parents.invited(MISSING, REPLIER).await,
                InvitedReply::Unknown
            );
        }
        assert_eq!(reads(MISSING).await, 1);

        assert_eq!(
            parents.invited(FAILING, REPLIER).await,
            InvitedReply::Unknown
        );
        let first = reads(FAILING).await;
        assert!(first >= 1);
        for _ in 0..3 {
            assert_eq!(
                parents.invited(FAILING, REPLIER).await,
                InvitedReply::Unknown
            );
        }
        assert_eq!(
            reads(FAILING).await,
            first,
            "a failed parent waits out its retry window"
        );
        assert_eq!(parents.invited(0, REPLIER).await, InvitedReply::NotAReply);
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn expandable_note_tweet_fetches_entity_set_and_fails_closed_on_error() {
        use wiremock::matchers::{body_string_contains, method, path_regex};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        const PARENT_OK: i64 = 7_100_001;
        const NOTE_OK: i64 = 7_100_101;
        const PARENT_ERR: i64 = 7_100_002;
        const NOTE_ERR: i64 = 7_100_102;

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(PARENT_OK.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": {
                    "coreData": {"user": POSTER.to_string()},
                    "mentions": null,
                    "noteTweet": {"note_tweet": NOTE_OK.to_string(), "is_expandable": true},
                }
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/note_tweet_entity_set$"))
            .and(body_string_contains(NOTE_OK.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": {
                    "user_mentions": [
                        {"id_str": REPLIER.to_string(), "user": REPLIER.to_string()},
                        {"id_str": OTHER.to_string(), "user": OTHER.to_string(), "isUnmentioned": true},
                    ]
                }
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(PARENT_ERR.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": {
                    "coreData": {"user": POSTER.to_string()},
                    "mentions": null,
                    "noteTweet": {"note_tweet": NOTE_ERR.to_string(), "is_expandable": true},
                }
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/note_tweet_entity_set$"))
            .and(body_string_contains(NOTE_ERR.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"v": null})))
            .mount(&server)
            .await;

        let client = Strato::build_default_client(&Default::default()).unwrap();
        let parents = ReplyParents::new(
            Arc::new(Strato::with_client(
                "reply_parent",
                server.uri(),
                client.clone(),
            )),
            Arc::new(Strato::with_client(
                "note_tweet_entity_set",
                server.uri(),
                client,
            )),
            Duration::from_millis(500),
        );

        assert_eq!(
            parents.invited(PARENT_OK, REPLIER).await,
            InvitedReply::Mentioned
        );
        assert_eq!(
            parents.invited(PARENT_OK, OTHER).await,
            InvitedReply::NotInvited,
            "isUnmentioned in NoteTweet entitySet does not invite"
        );
        assert_eq!(
            parents.invited(PARENT_ERR, REPLIER).await,
            InvitedReply::Unknown,
            "missing NoteTweet entitySet fails closed"
        );
    }

    #[test]
    fn ids_read_as_strings_or_numbers_and_bad_ones_are_dropped() {
        let v = serde_json::json!({
            "coreData": {"reply": {"inReplyToUser": "not a number"}},
            "mentions": [{"fromIndex": "0", "user": "0"}, {"fromIndex": 3, "user": -4}, {"user": OTHER}],
        });
        let p = ParentPost::parse(&v).unwrap();
        assert_eq!(p.facts.typed_mentions, [OTHER as u64]);
        assert_eq!(
            (p.facts.author_id, p.facts.in_reply_to_user_id),
            (None, None)
        );

        let v = serde_json::json!({
            "coreData": {"user": "0", "reply": {"inReplyToUser": -5}},
        });
        let p = ParentPost::parse(&v).unwrap();
        assert_eq!(
            (p.facts.author_id, p.facts.in_reply_to_user_id),
            (None, None)
        );

        let v = serde_json::json!({
            "coreData": {"user": POSTER, "reply": {"inReplyToUser": REPLIER.to_string()}},
        });
        let p = ParentPost::parse(&v).unwrap();
        assert_eq!(
            (p.facts.author_id, p.facts.in_reply_to_user_id),
            (Some(POSTER as u64), Some(REPLIER as u64))
        );
    }

    #[test]
    fn in_flight_guard_only_removes_its_own_generation() {
        let map = InFlight::default();
        let make_fut = || async { Read::Missing }.boxed().shared();
        {
            let mut locked = map.lock().unwrap();
            locked.insert(42, (2, make_fut()));
        }
        drop(InFlightGuard {
            map: map.clone(),
            key: 42,
            generation: 1,
        });
        assert_eq!(map.lock().unwrap().get(&42).map(|(g, _)| *g), Some(2));
        drop(InFlightGuard {
            map: map.clone(),
            key: 42,
            generation: 2,
        });
        assert!(!map.lock().unwrap().contains_key(&42));
    }

    #[test]
    fn user_evidence_without_is_trigger_checks_first_entry_fail_closed() {
        let checked = vec![
            CheckedEvidence {
                post_id: 1,
                parent_id: Some(10),
                is_trigger: false,
                verdict: InvitedReply::Unknown,
            },
            CheckedEvidence {
                post_id: 2,
                parent_id: Some(20),
                is_trigger: false,
                verdict: InvitedReply::NotInvited,
            },
            CheckedEvidence {
                post_id: 3,
                parent_id: Some(30),
                is_trigger: false,
                verdict: InvitedReply::NotInvited,
            },
        ];
        let summary = evaluate_user_evidence(&checked, 2);
        assert_eq!(summary.verdict, InvitedReply::Unknown);
        assert_eq!(summary.matched_post_id, Some(1));
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn user_evidence_resolves_missing_in_reply_to_post_id_via_strato() {
        use wiremock::matchers::{body_string_contains, method, path_regex};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        const EV_POST: i64 = 7_200_001;
        const EV_PARENT: i64 = 7_200_101;
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(EV_POST.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": {
                    "coreData": {
                        "user": REPLIER.to_string(),
                        "reply": {"inReplyToStatus": EV_PARENT.to_string(), "inReplyToUser": POSTER.to_string()}
                    }
                }
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(EV_PARENT.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": record(&[], &[REPLIER], None)
            })))
            .mount(&server)
            .await;
        let client = Strato::build_default_client(&Default::default()).unwrap();
        let parents = ReplyParents::new(
            Arc::new(Strato::with_client(
                "reply_parent",
                server.uri(),
                client.clone(),
            )),
            Arc::new(Strato::with_client(
                "note_tweet_entity_set",
                server.uri(),
                client,
            )),
            Duration::from_millis(500),
        );
        let score = ScoreResult {
            user_id: REPLIER,
            evidence_posts: vec![EvidencePost {
                post_id: EV_POST,
                in_reply_to_post_id: 0,
                is_trigger: true,
            }],
            min_verified_evidence_posts: 1,
            ..Default::default()
        };
        let summary = parents.verify_user_evidence(&score, REPLIER, false).await;
        assert_eq!(summary.verdict, InvitedReply::Mentioned);
        assert_eq!(summary.matched_post_id, Some(EV_POST));
        assert_eq!(summary.matched_parent_id, Some(EV_PARENT));
    }

    #[test]
    fn default_zero_quorum_allows_shared_parents_when_all_uninvited() {
        let checked = vec![
            CheckedEvidence {
                post_id: 1,
                parent_id: Some(10),
                is_trigger: true,
                verdict: InvitedReply::NotInvited,
            },
            CheckedEvidence {
                post_id: 2,
                parent_id: Some(10),
                is_trigger: false,
                verdict: InvitedReply::NotInvited,
            },
        ];
        let summary = evaluate_user_evidence(&checked, 0);
        assert_eq!(summary.verdict, InvitedReply::NotInvited);
        assert_eq!(summary.verified_parents, 1);

        let summary = evaluate_user_evidence(&checked, 2);
        assert_eq!(summary.verdict, InvitedReply::Unknown);
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn evidence_list_above_limit_fails_closed() {
        use wiremock::MockServer;
        let server = MockServer::start().await;
        let client = Strato::build_default_client(&Default::default()).unwrap();
        let parents = ReplyParents::new(
            Arc::new(Strato::with_client(
                "reply_parent",
                server.uri(),
                client.clone(),
            )),
            Arc::new(Strato::with_client(
                "note_tweet_entity_set",
                server.uri(),
                client,
            )),
            Duration::from_millis(500),
        );
        let evidence_posts = (1..=(MAX_EVIDENCE_POSTS as i64 + 1))
            .map(|i| EvidencePost {
                post_id: i,
                in_reply_to_post_id: 1000 + i,
                is_trigger: i == 1,
            })
            .collect();
        let score = ScoreResult {
            user_id: REPLIER,
            evidence_posts,
            min_verified_evidence_posts: 1,
            ..Default::default()
        };
        let summary = parents.verify_user_evidence(&score, REPLIER, false).await;
        assert_eq!(summary.verdict, InvitedReply::Unknown);
        assert_eq!(summary.detail.as_deref(), Some("evidence_limit_exceeded"));
    }
}
