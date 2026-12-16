#![forbid(unsafe_code)]

#[cfg(feature = "json")]
pub mod tweet_v3_json;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReplyTarget {
    NotAReply,
    Reply { parent_post_id: Option<u64> },
}

impl ReplyTarget {
    pub fn from_ids(in_reply_to_post_id: i64, in_reply_to_user_id: i64, is_reply: bool) -> Self {
        if in_reply_to_post_id > 0 {
            Self::Reply {
                parent_post_id: Some(in_reply_to_post_id as u64),
            }
        } else if is_reply || in_reply_to_user_id > 0 {
            Self::Reply {
                parent_post_id: None,
            }
        } else {
            Self::NotAReply
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawMention {
    pub user_id: u64,
    pub from_index: Option<i64>,
    pub is_unmentioned: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParentPostFacts {
    pub author_id: Option<u64>,
    pub in_reply_to_user_id: Option<u64>,
    pub quoted_user_id: Option<u64>,
    pub root_author_id: Option<u64>,
    pub typed_mentions: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvitedReason {
    TypedMention,
    RepliedTo,
    Quoted,
    ThreadOwner,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnknownReason {
    MissingParentId,
    ParentUnavailable,
    NoteTweetEntitiesUnavailable,
    LookupError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InvitedVerdict {
    NotAReply,
    Invited(InvitedReason),
    NotInvited,
    Unknown(UnknownReason),
}

impl InvitedVerdict {
    pub fn blocks_action(self) -> bool {
        matches!(self, Self::Invited(_) | Self::Unknown(_))
    }

    pub fn allows_action(self) -> bool {
        !self.blocks_action()
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotAReply => "not_a_reply",
            Self::Invited(InvitedReason::TypedMention) => "mentioned",
            Self::Invited(InvitedReason::RepliedTo) => "replied_to",
            Self::Invited(InvitedReason::Quoted) => "quoted",
            Self::Invited(InvitedReason::ThreadOwner) => "thread_owner",
            Self::NotInvited => "not_invited",
            Self::Unknown(_) => "unknown",
        }
    }
}

pub fn filter_visible_mentions(mentions: &[RawMention], visible_from: i64) -> Vec<u64> {
    let floor = visible_from.max(0);
    let mut out = Vec::new();
    for m in mentions {
        if m.user_id == 0 || m.is_unmentioned {
            continue;
        }
        let visible = match m.from_index {
            Some(idx) => idx >= floor,
            None => true,
        };
        if visible && !out.contains(&m.user_id) {
            out.push(m.user_id);
        }
    }
    out
}

pub fn merge_typed_mentions(facts: &mut ParentPostFacts, extra: impl IntoIterator<Item = u64>) {
    for uid in extra {
        if uid > 0 && !facts.typed_mentions.contains(&uid) {
            facts.typed_mentions.push(uid);
        }
    }
}

pub fn evaluate_invited_reply(
    target: ReplyTarget,
    parent: Result<Option<&ParentPostFacts>, UnknownReason>,
    replier_id: u64,
) -> InvitedVerdict {
    match target {
        ReplyTarget::NotAReply => return InvitedVerdict::NotAReply,
        ReplyTarget::Reply {
            parent_post_id: None,
        } => return InvitedVerdict::Unknown(UnknownReason::MissingParentId),
        ReplyTarget::Reply {
            parent_post_id: Some(_),
        } => {}
    }
    let parent = match parent {
        Ok(Some(p)) => p,
        Ok(None) => return InvitedVerdict::Unknown(UnknownReason::ParentUnavailable),
        Err(reason) => return InvitedVerdict::Unknown(reason),
    };
    if replier_id == 0 {
        return InvitedVerdict::Unknown(UnknownReason::LookupError);
    }
    if parent.author_id == Some(replier_id) {
        return InvitedVerdict::NotInvited;
    }
    if parent.typed_mentions.contains(&replier_id) {
        return InvitedVerdict::Invited(InvitedReason::TypedMention);
    }
    if parent.in_reply_to_user_id == Some(replier_id) {
        return InvitedVerdict::Invited(InvitedReason::RepliedTo);
    }
    if parent.quoted_user_id == Some(replier_id) {
        return InvitedVerdict::Invited(InvitedReason::Quoted);
    }
    if parent.root_author_id == Some(replier_id) {
        return InvitedVerdict::Invited(InvitedReason::ThreadOwner);
    }
    InvitedVerdict::NotInvited
}

pub const DEFAULT_MAX_CHAIN_HOPS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChainPost<'a> {
    pub post_id: u64,
    pub facts: &'a ParentPostFacts,
    pub is_root: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InvitedMatch {
    pub verdict: InvitedVerdict,
    pub hop: u8,
    pub inviting_post_id: Option<u64>,
    pub inviting_author_id: Option<u64>,
}

pub fn evaluate_ancestor_post(
    ancestor: &ParentPostFacts,
    is_root: bool,
    replier_id: u64,
) -> Option<InvitedReason> {
    if replier_id == 0 {
        return None;
    }
    if ancestor.author_id == Some(replier_id) {
        return if is_root {
            Some(InvitedReason::ThreadOwner)
        } else {
            None
        };
    }
    if ancestor.typed_mentions.contains(&replier_id) {
        return Some(InvitedReason::TypedMention);
    }
    if ancestor.in_reply_to_user_id == Some(replier_id) {
        return Some(InvitedReason::RepliedTo);
    }
    if ancestor.quoted_user_id == Some(replier_id) {
        return Some(InvitedReason::Quoted);
    }
    if ancestor.root_author_id == Some(replier_id) {
        return Some(InvitedReason::ThreadOwner);
    }
    None
}

pub fn evaluate_invited_chain(
    target: ReplyTarget,
    immediate_parent: Result<Option<&ParentPostFacts>, UnknownReason>,
    immediate_parent_id: Option<u64>,
    ancestors: &[ChainPost<'_>],
    ancestor_lookup_error: Option<UnknownReason>,
    replier_id: u64,
) -> InvitedMatch {
    let hop1 = evaluate_invited_reply(target, immediate_parent, replier_id);
    match hop1 {
        InvitedVerdict::NotAReply => {
            return InvitedMatch {
                verdict: InvitedVerdict::NotAReply,
                hop: 0,
                inviting_post_id: None,
                inviting_author_id: None,
            };
        }
        InvitedVerdict::Unknown(reason) => {
            let resolved_parent_id = match target {
                ReplyTarget::Reply { parent_post_id } => immediate_parent_id.or(parent_post_id),
                ReplyTarget::NotAReply => None,
            };
            return InvitedMatch {
                verdict: InvitedVerdict::Unknown(reason),
                hop: 1,
                inviting_post_id: resolved_parent_id,
                inviting_author_id: None,
            };
        }
        InvitedVerdict::Invited(reason) => {
            let parent_author = immediate_parent.ok().flatten().and_then(|p| p.author_id);
            let resolved_parent_id = match target {
                ReplyTarget::Reply { parent_post_id } => immediate_parent_id.or(parent_post_id),
                ReplyTarget::NotAReply => immediate_parent_id,
            };
            return InvitedMatch {
                verdict: InvitedVerdict::Invited(reason),
                hop: 1,
                inviting_post_id: resolved_parent_id,
                inviting_author_id: parent_author,
            };
        }
        InvitedVerdict::NotInvited => {}
    }

    let Ok(Some(parent)) = immediate_parent else {
        return InvitedMatch {
            verdict: InvitedVerdict::NotInvited,
            hop: 0,
            inviting_post_id: None,
            inviting_author_id: None,
        };
    };

    if parent.author_id == Some(replier_id) {
        return InvitedMatch {
            verdict: InvitedVerdict::NotInvited,
            hop: 0,
            inviting_post_id: None,
            inviting_author_id: None,
        };
    }

    for (idx, ancestor) in ancestors.iter().enumerate() {
        if let Some(reason) = evaluate_ancestor_post(ancestor.facts, ancestor.is_root, replier_id) {
            let hop = (idx + 2).min(u8::MAX as usize) as u8;
            let inviting_author_id = if reason == InvitedReason::ThreadOwner {
                parent.author_id
            } else {
                ancestor.facts.author_id
            };
            return InvitedMatch {
                verdict: InvitedVerdict::Invited(reason),
                hop,
                inviting_post_id: Some(ancestor.post_id),
                inviting_author_id,
            };
        }
    }

    if let Some(err) = ancestor_lookup_error {
        let hop = (ancestors.len() + 2).min(u8::MAX as usize) as u8;
        return InvitedMatch {
            verdict: InvitedVerdict::Unknown(err),
            hop,
            inviting_post_id: None,
            inviting_author_id: None,
        };
    }

    InvitedMatch {
        verdict: InvitedVerdict::NotInvited,
        hop: 0,
        inviting_post_id: None,
        inviting_author_id: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPLIER: u64 = 1001;
    const POSTER: u64 = 1002;
    const OTHER: u64 = 1003;
    const PARENT: u64 = 9001;

    fn reply_target() -> ReplyTarget {
        ReplyTarget::Reply {
            parent_post_id: Some(PARENT),
        }
    }

    #[test]
    fn non_reply_and_missing_parent_behave_deterministically() {
        assert_eq!(
            evaluate_invited_reply(ReplyTarget::NotAReply, Ok(None), REPLIER),
            InvitedVerdict::NotAReply
        );
        assert!(InvitedVerdict::NotAReply.allows_action());
        assert!(!InvitedVerdict::NotAReply.blocks_action());

        let missing = evaluate_invited_reply(
            ReplyTarget::Reply {
                parent_post_id: None,
            },
            Ok(None),
            REPLIER,
        );
        assert_eq!(
            missing,
            InvitedVerdict::Unknown(UnknownReason::MissingParentId)
        );
        assert!(missing.blocks_action());
        assert!(!missing.allows_action());
    }

    #[test]
    fn from_ids_distinguishes_non_reply_from_missing_parent_id() {
        assert_eq!(ReplyTarget::from_ids(0, 0, false), ReplyTarget::NotAReply);
        assert_eq!(
            ReplyTarget::from_ids(0, 42, false),
            ReplyTarget::Reply {
                parent_post_id: None
            }
        );
        assert_eq!(
            ReplyTarget::from_ids(0, 0, true),
            ReplyTarget::Reply {
                parent_post_id: None
            }
        );
        assert_eq!(
            ReplyTarget::from_ids(99, 42, false),
            ReplyTarget::Reply {
                parent_post_id: Some(99)
            }
        );
    }

    #[test]
    fn self_reply_never_invites_even_with_self_mention_quote_or_root() {
        let p = ParentPostFacts {
            author_id: Some(REPLIER),
            in_reply_to_user_id: Some(REPLIER),
            quoted_user_id: Some(REPLIER),
            root_author_id: Some(REPLIER),
            typed_mentions: vec![REPLIER],
        };
        assert_eq!(
            evaluate_invited_reply(reply_target(), Ok(Some(&p)), REPLIER),
            InvitedVerdict::NotInvited
        );
    }

    #[test]
    fn precedence_order_is_typed_mention_replied_to_quoted_thread_owner() {
        let mut p = ParentPostFacts {
            author_id: Some(POSTER),
            in_reply_to_user_id: Some(REPLIER),
            quoted_user_id: Some(REPLIER),
            root_author_id: Some(REPLIER),
            typed_mentions: vec![REPLIER],
        };
        assert_eq!(
            evaluate_invited_reply(reply_target(), Ok(Some(&p)), REPLIER),
            InvitedVerdict::Invited(InvitedReason::TypedMention)
        );
        p.typed_mentions.clear();
        assert_eq!(
            evaluate_invited_reply(reply_target(), Ok(Some(&p)), REPLIER),
            InvitedVerdict::Invited(InvitedReason::RepliedTo)
        );
        p.in_reply_to_user_id = Some(OTHER);
        assert_eq!(
            evaluate_invited_reply(reply_target(), Ok(Some(&p)), REPLIER),
            InvitedVerdict::Invited(InvitedReason::Quoted)
        );
        p.quoted_user_id = Some(OTHER);
        assert_eq!(
            evaluate_invited_reply(reply_target(), Ok(Some(&p)), REPLIER),
            InvitedVerdict::Invited(InvitedReason::ThreadOwner)
        );
        p.root_author_id = Some(OTHER);
        assert_eq!(
            evaluate_invited_reply(reply_target(), Ok(Some(&p)), REPLIER),
            InvitedVerdict::NotInvited
        );
    }

    #[test]
    fn filter_visible_mentions_clamps_negative_floor_skips_unmentioned_and_dedups() {
        let mentions = [
            RawMention {
                user_id: 0,
                from_index: Some(10),
                is_unmentioned: false,
            },
            RawMention {
                user_id: REPLIER,
                from_index: Some(-1),
                is_unmentioned: false,
            },
            RawMention {
                user_id: OTHER,
                from_index: Some(0),
                is_unmentioned: true,
            },
            RawMention {
                user_id: POSTER,
                from_index: Some(0),
                is_unmentioned: false,
            },
            RawMention {
                user_id: POSTER,
                from_index: Some(5),
                is_unmentioned: false,
            },
            RawMention {
                user_id: REPLIER,
                from_index: None,
                is_unmentioned: false,
            },
        ];
        assert_eq!(
            filter_visible_mentions(&mentions, -5),
            vec![POSTER, REPLIER]
        );
    }

    #[test]
    fn ancestor_post_excludes_mid_chain_self_authored_and_allows_root_thread_owner() {
        let self_authored = ParentPostFacts {
            author_id: Some(REPLIER),
            in_reply_to_user_id: Some(REPLIER),
            quoted_user_id: Some(REPLIER),
            root_author_id: Some(REPLIER),
            typed_mentions: vec![REPLIER],
        };
        assert_eq!(evaluate_ancestor_post(&self_authored, false, REPLIER), None);
        assert_eq!(
            evaluate_ancestor_post(&self_authored, true, REPLIER),
            Some(InvitedReason::ThreadOwner)
        );
        assert_eq!(evaluate_ancestor_post(&self_authored, true, 0), None);
    }

    #[test]
    fn evaluate_invited_chain_enforces_hop1_self_reply_guard_and_inviting_author() {
        let self_hop1 = ParentPostFacts {
            author_id: Some(REPLIER),
            in_reply_to_user_id: Some(POSTER),
            ..Default::default()
        };
        let root_mentioning_replier = ParentPostFacts {
            author_id: Some(POSTER),
            typed_mentions: vec![REPLIER],
            ..Default::default()
        };
        let anc = [ChainPost {
            post_id: 9000,
            facts: &root_mentioning_replier,
            is_root: true,
        }];
        let m = evaluate_invited_chain(
            reply_target(),
            Ok(Some(&self_hop1)),
            Some(PARENT),
            &anc,
            None,
            REPLIER,
        );
        assert_eq!(
            m,
            InvitedMatch {
                verdict: InvitedVerdict::NotInvited,
                hop: 0,
                inviting_post_id: None,
                inviting_author_id: None,
            }
        );

        let other_hop1 = ParentPostFacts {
            author_id: Some(OTHER),
            in_reply_to_user_id: Some(POSTER),
            ..Default::default()
        };
        let root_by_replier = ParentPostFacts {
            author_id: Some(REPLIER),
            ..Default::default()
        };
        let root_anc = [ChainPost {
            post_id: 9000,
            facts: &root_by_replier,
            is_root: true,
        }];
        let m = evaluate_invited_chain(
            reply_target(),
            Ok(Some(&other_hop1)),
            Some(PARENT),
            &root_anc,
            None,
            REPLIER,
        );
        assert_eq!(
            m,
            InvitedMatch {
                verdict: InvitedVerdict::Invited(InvitedReason::ThreadOwner),
                hop: 2,
                inviting_post_id: Some(9000),
                inviting_author_id: Some(OTHER),
            }
        );
    }
}
