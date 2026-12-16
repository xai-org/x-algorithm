use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::future::{BoxFuture, Shared};
use futures::{FutureExt, StreamExt};
use serde_json::Value;
use tracing::warn;
use xai_abuse_invited_core::tweet_v3_json::{
    ExpandableNoteTweet, parse_note_tweet_entity_set_json, parse_tweet_v3_json,
};
use xai_abuse_invited_core::{
    ChainPost, DEFAULT_MAX_CHAIN_HOPS, InvitedMatch, InvitedVerdict, ParentPostFacts, ReplyTarget,
    UnknownReason, evaluate_ancestor_post, evaluate_invited_chain, evaluate_invited_reply,
    merge_typed_mentions,
};
use xai_abuse_proto::enforcement::{EvidencePost, ScoreResult};
#[allow(deprecated)]
use xai_strato::Strato;

use crate::facts::{InvitedReply, UserInvitedEvidence};
use crate::metrics;

const MAX_EVIDENCE_POSTS: usize = 64;
const EVIDENCE_FETCH_CONCURRENCY: usize = 8;
const DEFAULT_WALK_TIMEOUT: Duration = Duration::from_millis(2_000);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParentPost {
    pub facts: ParentPostFacts,
        pub in_reply_to_post_id: Option<u64>,
        pub conversation_id: Option<u64>,
}

impl ParentPost {
            pub fn parse(v: &Value) -> Option<Self> {
        let parsed = parse_tweet_v3_json(v)?;
        Some(Self {
            facts: parsed.facts,
            in_reply_to_post_id: parsed.in_reply_to_post_id,
            conversation_id: parsed.conversation_id,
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
    max_chain_hops: usize,
    walk_timeout: Duration,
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
            max_chain_hops: DEFAULT_MAX_CHAIN_HOPS,
            walk_timeout: DEFAULT_WALK_TIMEOUT.min(timeout),
        }
    }

        pub fn with_ancestor_walk(mut self, max_chain_hops: usize, walk_timeout: Duration) -> Self {
        self.max_chain_hops = max_chain_hops.max(1);
        self.walk_timeout = walk_timeout;
        self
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
                self.evaluate_parent_chain(parent_id, replier_u64)
                    .await
                    .verdict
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

    async fn evaluate_parent_chain(&self, parent_id: i64, replier_u64: u64) -> InvitedMatch {
        let parent_u64 = u64::try_from(parent_id).unwrap_or(0);
        let target = ReplyTarget::Reply {
            parent_post_id: Some(parent_u64),
        };
        let hop1 = match self.fetch_parent(parent_id).await {
            Ok(Some(parent)) => parent,
            Ok(None) => {
                return evaluate_invited_chain(
                    target,
                    Ok(None),
                    Some(parent_u64),
                    &[],
                    None,
                    replier_u64,
                );
            }
            Err(reason) => {
                return evaluate_invited_chain(
                    target,
                    Err(reason),
                    Some(parent_u64),
                    &[],
                    None,
                    replier_u64,
                );
            }
        };

        let hop1_match = evaluate_invited_chain(
            target,
            Ok(Some(&hop1.facts)),
            Some(parent_u64),
            &[],
            None,
            replier_u64,
        );
        if hop1_match.verdict != InvitedVerdict::NotInvited
            || hop1.facts.author_id == Some(replier_u64)
        {
            return hop1_match;
        }

        let mut visited = HashSet::new();
        visited.insert(parent_id);
        let mut conversation_id = hop1
            .conversation_id
            .and_then(|c| i64::try_from(c).ok())
            .filter(|&c| c > 0);
        let mut next_id = hop1
            .in_reply_to_post_id
            .and_then(|id| i64::try_from(id).ok())
            .filter(|&id| id > 0);
        let deadline = Instant::now() + self.walk_timeout;

        let mut ancestors: Vec<(u64, Arc<ParentPost>, bool)> = Vec::new();
        let mut hop_count: usize = 1;
        let mut ancestor_lookup_error: Option<UnknownReason> = None;
        let mut found_invite = false;
        let mut walked_any = false;
        let mut invited_via_root_jump = false;

        while hop_count < self.max_chain_hops {
            let Some(aid) = next_id else {
                break;
            };
            if !visited.insert(aid) {
                break;
            }
            walked_any = true;
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                ancestor_lookup_error.get_or_insert(UnknownReason::LookupError);
                break;
            };
            if remaining.is_zero() {
                ancestor_lookup_error.get_or_insert(UnknownReason::LookupError);
                break;
            }
            let fetched = match tokio::time::timeout(remaining, self.fetch_parent(aid)).await {
                Ok(res) => res,
                Err(_) => Err(UnknownReason::LookupError),
            };
            match fetched {
                Ok(Some(anc)) => {
                    if conversation_id.is_none() {
                        conversation_id = anc
                            .conversation_id
                            .and_then(|c| i64::try_from(c).ok())
                            .filter(|&c| c > 0);
                    }
                    let aid_u64 = aid as u64;
                    let is_root = anc.in_reply_to_post_id.is_none()
                        || Some(aid_u64) == anc.conversation_id
                        || conversation_id == Some(aid);
                    let invited =
                        evaluate_ancestor_post(&anc.facts, is_root, replier_u64).is_some();
                    next_id = anc
                        .in_reply_to_post_id
                        .and_then(|id| i64::try_from(id).ok())
                        .filter(|&id| id > 0);
                    ancestors.push((aid_u64, anc, is_root));
                    hop_count += 1;
                    if invited {
                        found_invite = true;
                        break;
                    }
                }
                Ok(None) => {
                    break;
                }
                Err(reason) => {
                    ancestor_lookup_error.get_or_insert(reason);
                    break;
                }
            }
        }

        if !found_invite
            && let Some(root_id) = conversation_id
            && visited.insert(root_id)
        {
            walked_any = true;
            match deadline.checked_duration_since(Instant::now()) {
                Some(remaining) if !remaining.is_zero() => {
                    let fetched =
                        match tokio::time::timeout(remaining, self.fetch_parent(root_id)).await {
                            Ok(res) => res,
                            Err(_) => Err(UnknownReason::LookupError),
                        };
                    match fetched {
                        Ok(Some(root)) => {
                            if evaluate_ancestor_post(&root.facts, true, replier_u64).is_some() {
                                invited_via_root_jump = true;
                            }
                            ancestors.push((root_id as u64, root, true));
                        }
                        Ok(None) => {
                        }
                        Err(reason) => {
                            ancestor_lookup_error.get_or_insert(reason);
                        }
                    }
                }
                _ => {
                    ancestor_lookup_error.get_or_insert(UnknownReason::LookupError);
                }
            }
        }

        let chain_posts: Vec<ChainPost<'_>> = ancestors
            .iter()
            .map(|(post_id, post, is_root)| ChainPost {
                post_id: *post_id,
                facts: &post.facts,
                is_root: *is_root,
            })
            .collect();
        let result = evaluate_invited_chain(
            target,
            Ok(Some(&hop1.facts)),
            Some(parent_u64),
            &chain_posts,
            ancestor_lookup_error,
            replier_u64,
        );

        if walked_any {
            let outcome = match result.verdict {
                InvitedVerdict::Invited(_) if invited_via_root_jump => "invited_root_jump",
                InvitedVerdict::Invited(_) => "invited_ancestor",
                InvitedVerdict::Unknown(_) => "unknown_error",
                InvitedVerdict::NotInvited | InvitedVerdict::NotAReply => "not_invited_walked",
            };
            metrics::INVITED_REPLY_ANCESTOR_TOTAL
                .with_label_values(&[outcome])
                .inc();
        }

        result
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
                            conversation_id: parsed.conversation_id,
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
        conversation_id: parsed.conversation_id,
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

    fn chain_record(
        author: i64,
        in_reply_to_post: Option<i64>,
        in_reply_to_user: Option<i64>,
        conversation_id: Option<i64>,
        prefix: &[i64],
        typed: &[i64],
    ) -> Value {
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
        let mut core = serde_json::json!({"user": author.to_string(), "text": "body"});
        if let Some(cid) = conversation_id {
            core["conversation"] = cid.to_string().into();
        }
        if let Some(pid) = in_reply_to_post {
            let mut reply = serde_json::json!({"inReplyToStatus": pid.to_string()});
            if let Some(uid) = in_reply_to_user {
                reply["inReplyToUser"] = uid.to_string().into();
            }
            core["reply"] = reply;
        }
        serde_json::json!({
            "coreData": core,
            "mentions": mentions,
            "visibleTextRange": {"fromIndex": visible, "toIndex": at + 20},
        })
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn ancestor_walk_handles_self_reply_guard_cycles_hop_cap_root_jump_and_errors() {
        use wiremock::matchers::{body_string_contains, method, path_regex};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;

        let mount = |id: i64, status: u16, body: Value| {
            let server = &server;
            async move {
                Mock::given(method("POST"))
                    .and(path_regex("/reply_parent$"))
                    .and(body_string_contains(id.to_string()))
                    .respond_with(
                        ResponseTemplate::new(status).set_body_json(serde_json::json!({"v": body})),
                    )
                    .mount(server)
                    .await;
            }
        };

        const SELF_H1: i64 = 7_300_101;
        const SELF_ROOT: i64 = 7_300_100;
        mount(
            SELF_H1,
            200,
            chain_record(
                REPLIER,
                Some(SELF_ROOT),
                Some(POSTER),
                Some(SELF_ROOT),
                &[],
                &[],
            ),
        )
        .await;
        mount(
            SELF_ROOT,
            200,
            chain_record(POSTER, None, None, Some(SELF_ROOT), &[], &[REPLIER]),
        )
        .await;

        const CYC_A: i64 = 7_300_201;
        const CYC_B: i64 = 7_300_202;
        mount(
            CYC_A,
            200,
            chain_record(POSTER, Some(CYC_B), Some(OTHER), None, &[], &[]),
        )
        .await;
        mount(
            CYC_B,
            200,
            chain_record(OTHER, Some(CYC_A), Some(POSTER), None, &[], &[]),
        )
        .await;

        const CAP_ROOT: i64 = 7_300_300;
        const CAP_4: i64 = 7_300_304;
        const CAP_3: i64 = 7_300_303;
        const CAP_2: i64 = 7_300_302;
        const CAP_1: i64 = 7_300_301;
        mount(
            CAP_1,
            200,
            chain_record(OTHER, Some(CAP_2), Some(POSTER), Some(CAP_ROOT), &[], &[]),
        )
        .await;
        mount(
            CAP_2,
            200,
            chain_record(POSTER, Some(CAP_3), Some(OTHER), Some(CAP_ROOT), &[], &[]),
        )
        .await;
        mount(
            CAP_3,
            200,
            chain_record(OTHER, Some(CAP_4), Some(POSTER), Some(CAP_ROOT), &[], &[]),
        )
        .await;
        mount(
            CAP_4,
            200,
            chain_record(
                POSTER,
                Some(CAP_ROOT),
                Some(OTHER),
                Some(CAP_ROOT),
                &[],
                &[],
            ),
        )
        .await;
        mount(
            CAP_ROOT,
            200,
            chain_record(POSTER, None, None, Some(CAP_ROOT), &[], &[REPLIER]),
        )
        .await;

        const DEL_LIVE_H1: i64 = 7_300_401;
        const DEL_LIVE_MID: i64 = 7_300_402;
        const DEL_LIVE_ROOT: i64 = 7_300_400;
        mount(
            DEL_LIVE_H1,
            200,
            chain_record(
                OTHER,
                Some(DEL_LIVE_MID),
                Some(POSTER),
                Some(DEL_LIVE_ROOT),
                &[],
                &[],
            ),
        )
        .await;
        mount(DEL_LIVE_MID, 200, Value::Null).await;
        mount(
            DEL_LIVE_ROOT,
            200,
            chain_record(REPLIER, None, None, Some(DEL_LIVE_ROOT), &[], &[]),
        )
        .await;

        const DEL_BOTH_H1: i64 = 7_300_501;
        const DEL_BOTH_MID: i64 = 7_300_502;
        const DEL_BOTH_ROOT: i64 = 7_300_500;
        mount(
            DEL_BOTH_H1,
            200,
            chain_record(
                OTHER,
                Some(DEL_BOTH_MID),
                Some(POSTER),
                Some(DEL_BOTH_ROOT),
                &[],
                &[],
            ),
        )
        .await;
        mount(DEL_BOTH_MID, 200, Value::Null).await;
        mount(DEL_BOTH_ROOT, 200, Value::Null).await;

        const ERR_H1: i64 = 7_300_601;
        const ERR_H2: i64 = 7_300_602;
        mount(
            ERR_H1,
            200,
            chain_record(OTHER, Some(ERR_H2), Some(POSTER), None, &[], &[]),
        )
        .await;
        mount(ERR_H2, 500, Value::Null).await;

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
        )
        .with_ancestor_walk(3, Duration::from_secs(2));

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

        let m = parents.evaluate_parent_chain(SELF_H1, REPLIER as u64).await;
        assert_eq!(m.verdict, InvitedVerdict::NotInvited);
        assert_eq!(reads(SELF_ROOT).await, 0);

        let m = parents.evaluate_parent_chain(CYC_A, REPLIER as u64).await;
        assert_eq!(m.verdict, InvitedVerdict::NotInvited);
        assert_eq!(reads(CYC_A).await, 1);
        assert_eq!(reads(CYC_B).await, 1);

        let m = parents.evaluate_parent_chain(CAP_1, REPLIER as u64).await;
        assert_eq!(
            m,
            InvitedMatch {
                verdict: InvitedVerdict::Invited(
                    xai_abuse_invited_core::InvitedReason::TypedMention
                ),
                hop: 4,
                inviting_post_id: Some(CAP_ROOT as u64),
                inviting_author_id: Some(POSTER as u64),
            }
        );
        assert_eq!(reads(CAP_4).await, 0);
        assert_eq!(reads(CAP_ROOT).await, 1);

        let m = parents
            .evaluate_parent_chain(DEL_LIVE_H1, REPLIER as u64)
            .await;
        assert_eq!(
            m,
            InvitedMatch {
                verdict: InvitedVerdict::Invited(
                    xai_abuse_invited_core::InvitedReason::ThreadOwner
                ),
                hop: 2,
                inviting_post_id: Some(DEL_LIVE_ROOT as u64),
                inviting_author_id: Some(OTHER as u64),
            }
        );

        assert_eq!(
            parents.invited(DEL_BOTH_H1, REPLIER).await,
            InvitedReply::NotInvited
        );

        assert_eq!(
            parents.invited(ERR_H1, REPLIER).await,
            InvitedReply::Unknown
        );
    }

    #[tokio::test]
    #[allow(deprecated)]
    async fn ancestor_walk_timeout_and_ancestor_note_tweet_behave_deterministically() {
        use wiremock::matchers::{body_string_contains, method, path_regex};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;

        const SLOW_H1: i64 = 7_300_701;
        const SLOW_H2: i64 = 7_300_702;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(SLOW_H1.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": chain_record(OTHER, Some(SLOW_H2), Some(POSTER), None, &[], &[])
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(SLOW_H2.to_string()))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({
                        "v": chain_record(POSTER, None, None, Some(SLOW_H2), &[], &[])
                    }))
                    .set_delay(Duration::from_millis(250)),
            )
            .mount(&server)
            .await;

        const NT_OK_H1: i64 = 7_300_801;
        const NT_OK_H2: i64 = 7_300_802;
        const NT_OK_NOTE: i64 = 7_300_850;
        const NT_ERR_H1: i64 = 7_300_901;
        const NT_ERR_H2: i64 = 7_300_902;
        const NT_ERR_NOTE: i64 = 7_300_950;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(NT_OK_H1.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": chain_record(OTHER, Some(NT_OK_H2), Some(POSTER), Some(NT_OK_H2), &[], &[])
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(NT_OK_H2.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": {
                    "coreData": {"user": POSTER.to_string(), "conversation": NT_OK_H2.to_string()},
                    "mentions": null,
                    "noteTweet": {"note_tweet": NT_OK_NOTE.to_string(), "is_expandable": true},
                }
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/note_tweet_entity_set$"))
            .and(body_string_contains(NT_OK_NOTE.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": {"user_mentions": [{"id_str": REPLIER.to_string(), "user": REPLIER.to_string()}]}
            })))
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(NT_ERR_H1.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": chain_record(OTHER, Some(NT_ERR_H2), Some(POSTER), Some(NT_ERR_H2), &[], &[])
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/reply_parent$"))
            .and(body_string_contains(NT_ERR_H2.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "v": {
                    "coreData": {"user": POSTER.to_string(), "conversation": NT_ERR_H2.to_string()},
                    "mentions": null,
                    "noteTweet": {"note_tweet": NT_ERR_NOTE.to_string(), "is_expandable": true},
                }
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path_regex("/note_tweet_entity_set$"))
            .and(body_string_contains(NT_ERR_NOTE.to_string()))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"v": null})))
            .mount(&server)
            .await;

        let client = Strato::build_default_client(&Default::default()).unwrap();
        let fast_timeout_parents = ReplyParents::new(
            Arc::new(Strato::with_client(
                "reply_parent",
                server.uri(),
                client.clone(),
            )),
            Arc::new(Strato::with_client(
                "note_tweet_entity_set",
                server.uri(),
                client.clone(),
            )),
            Duration::from_secs(1),
        )
        .with_ancestor_walk(DEFAULT_MAX_CHAIN_HOPS, Duration::from_millis(60));
        assert_eq!(
            fast_timeout_parents.invited(SLOW_H1, REPLIER).await,
            InvitedReply::Unknown
        );

        let nt_parents = ReplyParents::new(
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
            Duration::from_secs(1),
        );
        assert_eq!(
            nt_parents.invited(NT_OK_H1, REPLIER).await,
            InvitedReply::Mentioned
        );
        assert_eq!(
            nt_parents.invited(NT_ERR_H1, REPLIER).await,
            InvitedReply::Unknown
        );
    }
}
