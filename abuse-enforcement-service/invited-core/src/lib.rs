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
}
