use crate::hydration::inventory::{classify, Answer, Effect, Stake};
use crate::hydration::sources::source;
use crate::hydration::store::{RequestRow, Store};
use crate::hydration::{Hydrator, Hydrators};
use crate::models::{AuthorLabel, ClientSwitch, SafetyLabelType, SearchQueryScope, ViewerProfile};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DemandLeaf {
    ViewerLoggedOut,
    IsQuotedInnerTweet,
    ClientHas(ClientSwitch),
    ViewerOptInSafeSearch,
    ViewerOptInHideBlockedAndMuted,
    SearchQueryScopedToAuthor,
    ViewerIsAuthor,
    AuthorIsProtected,
    AuthorHasLabel(AuthorLabel),
    ViewerHasUqfEnabled,
    ViewerMentionFilterIsFollowing,
    TweetMayMatchNotificationMutedKeywordsFromAnyone,
    TweetMayMatchNotificationMutedKeywordsExcludingFollowed,
    TweetMayMatchReplyMutedKeywordsFromAnyone,
    TweetMayMatchReplyMutedKeywordsExcludingFollowed,
    ViewerBlocksAuthor,
    ViewerMutesAuthor,
    TweetHasLabel(SafetyLabelType),
}

impl DemandLeaf {
    pub(crate) const fn requirements(self) -> Hydrators {
        match self {
            Self::ViewerLoggedOut
            | Self::IsQuotedInnerTweet
            | Self::ClientHas(_)
            | Self::ViewerOptInSafeSearch
            | Self::ViewerOptInHideBlockedAndMuted
            | Self::SearchQueryScopedToAuthor
            | Self::ViewerIsAuthor => Hydrators::empty(),
            Self::AuthorIsProtected => Hydrators::of(Hydrator::AuthorSafety),
            Self::AuthorHasLabel(_) => Hydrators::of(Hydrator::AuthorLabels),
            Self::ViewerHasUqfEnabled => Hydrators::of(Hydrator::ViewerSafety),
            Self::ViewerMentionFilterIsFollowing => Hydrators::of(Hydrator::ViewerAccount),
            Self::TweetMayMatchNotificationMutedKeywordsFromAnyone
            | Self::TweetMayMatchNotificationMutedKeywordsExcludingFollowed
            | Self::TweetMayMatchReplyMutedKeywordsFromAnyone
            | Self::TweetMayMatchReplyMutedKeywordsExcludingFollowed => {
                Hydrators::of(Hydrator::ViewerMutedKeywords)
            }
            Self::ViewerBlocksAuthor => Hydrators::of(Hydrator::Blocks),
            Self::ViewerMutesAuthor => Hydrators::of(Hydrator::Mutes),
            Self::TweetHasLabel(_) => Hydrators::of(Hydrator::TweetSafetyLabels),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Expr {
    Const(bool),
    AlwaysUnknown,
    Leaf(DemandLeaf),
    Not(Box<Expr>),
    All(Box<[Expr]>),
    Any(Box<[Expr]>),
}

impl Expr {
    pub(crate) fn has_always_unknown(&self) -> bool {
        match self {
            Self::Const(_) | Self::Leaf(_) => false,
            Self::AlwaysUnknown => true,
            Self::Not(inner) => inner.has_always_unknown(),
            Self::All(children) | Self::Any(children) => {
                children.iter().any(Self::has_always_unknown)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DemandClause {
    pub(crate) quote_inner_only: bool,
    pub(crate) relevant: Expr,
    pub(crate) reads: Hydrators,
}

#[derive(Clone, Debug)]
pub(crate) struct EdgeDemand {
    clauses: Box<[DemandClause]>,
    input: Option<Hydrator>,
    reads: Hydrators,
    condition_reads: Hydrators,
    base_label: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    False,
    True,
    Unknown,
    Wait,
}

impl From<bool> for Val {
    #[inline]
    fn from(b: bool) -> Self {
        if b {
            Self::True
        } else {
            Self::False
        }
    }
}

impl Val {
    #[inline]
    const fn not(self) -> Self {
        match self {
            Self::False => Self::True,
            Self::True => Self::False,
            Self::Unknown => Self::Unknown,
            Self::Wait => Self::Wait,
        }
    }

    #[inline]
    const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::Wait, _) | (_, Self::Wait) => Self::Wait,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::True, Self::True) => Self::True,
        }
    }

    #[inline]
    const fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::Wait, _) | (_, Self::Wait) => Self::Wait,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::False, Self::False) => Self::False,
        }
    }
}

impl EdgeDemand {
    pub(crate) fn new(
        clauses: Vec<DemandClause>,
        input: Option<Hydrator>,
        reads: Hydrators,
        condition_reads: Hydrators,
        base_label: &'static str,
    ) -> Self {
        Self {
            clauses: clauses.into_boxed_slice(),
            input,
            reads,
            condition_reads,
            base_label,
        }
    }

    pub(crate) const fn input(&self) -> Option<Hydrator> {
        self.input
    }

    pub(crate) const fn reads(&self) -> Hydrators {
        self.reads
    }

    pub(crate) fn has_always_unknown(&self) -> bool {
        self.clauses
            .iter()
            .any(|clause| clause.relevant.has_always_unknown())
    }

    pub(in crate::hydration) fn needed(
        &self,
        store: &Store<'_>,
        row: &RequestRow,
        author_id: u64,
    ) -> bool {
        for clause in &self.clauses {
            if clause.quote_inner_only && !row.tweet_id().is_some_and(|id| store.is_quote_inner(id))
            {
                continue;
            }
            if matches!(
                eval_expr(&clause.relevant, store, row, author_id, self.reads),
                Val::True | Val::Unknown
            ) {
                return true;
            }
        }
        false
    }
}

impl fmt::Display for EdgeDemand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:policy(", self.base_label)?;
        for (index, node) in self.condition_reads.iter().enumerate() {
            if index > 0 {
                f.write_str("|")?;
            }
            f.write_str(node.into())?;
        }
        if self.has_always_unknown() {
            if !self.condition_reads.is_empty() {
                f.write_str("|")?;
            }
            f.write_str("always_unknown")?;
        }
        f.write_str(")")
    }
}

fn eval_expr(
    expr: &Expr,
    store: &Store<'_>,
    row: &RequestRow,
    author_id: u64,
    allowed: Hydrators,
) -> Val {
    match expr {
        Expr::Const(b) => Val::from(*b),
        Expr::AlwaysUnknown => Val::Unknown,
        Expr::Leaf(leaf) => eval_leaf(*leaf, store, row, author_id, allowed),
        Expr::Not(inner) => eval_expr(inner, store, row, author_id, allowed).not(),
        Expr::All(children) => {
            let mut acc = Val::True;
            for child in children {
                acc = acc.and(eval_expr(child, store, row, author_id, allowed));
                if acc == Val::False {
                    return Val::False;
                }
            }
            acc
        }
        Expr::Any(children) => {
            let mut acc = Val::False;
            for child in children {
                acc = acc.or(eval_expr(child, store, row, author_id, allowed));
                if acc == Val::True {
                    return Val::True;
                }
            }
            acc
        }
    }
}

fn answer_val<T>(
    stake: Stake,
    answer: Answer,
    value: Option<T>,
    eval: impl FnOnce(T) -> bool,
) -> Val {
    match answer {
        Answer::Found => Val::from(value.is_some_and(eval)),
        Answer::NotFound => match classify(stake, Answer::NotFound) {
            Effect::Absent => Val::False,
            Effect::Unresolves(_) | Effect::Fails | Effect::Value => Val::Wait,
        },
        Answer::Partial => match classify(stake, Answer::Partial) {
            Effect::Value => Val::from(value.is_some_and(eval)),
            Effect::Fails => Val::Unknown,
            Effect::Absent => Val::False,
            Effect::Unresolves(_) => Val::Wait,
        },
        Answer::Failed | Answer::Unanswered => Val::False,
        Answer::Unclaimed => Val::Wait,
    }
}

fn eval_edge(store: &Store<'_>, node: Hydrator, author_id: u64, allowed: Hydrators) -> Val {
    debug_assert!(allowed.contains(node));
    let Some(answer) = store.answer(node, author_id) else {
        return Val::False;
    };
    answer_val(
        store.stake(node),
        answer,
        store.edge_holds(node, author_id),
        |holds| holds,
    )
}

fn eval_viewer_muted_keywords(
    store: &Store<'_>,
    allowed: Hydrators,
    present: impl FnOnce(&ViewerProfile) -> bool,
) -> Val {
    debug_assert!(allowed.contains(Hydrator::ViewerMutedKeywords));
    let Some(viewer_id) = store.facts().viewer_id() else {
        return Val::False;
    };
    let fetcher = store.request_fetcher::<source::GizmoduckViewer>();
    match answer_val(
        store.stake(Hydrator::ViewerMutedKeywords),
        fetcher.answer(viewer_id),
        fetcher.get(viewer_id),
        |viewer| present(&viewer.profile),
    ) {
        Val::True => Val::Unknown,
        other @ (Val::False | Val::Unknown | Val::Wait) => other,
    }
}

fn eval_leaf(
    leaf: DemandLeaf,
    store: &Store<'_>,
    row: &RequestRow,
    author_id: u64,
    allowed: Hydrators,
) -> Val {
    let facts = store.facts();
    match leaf {
        DemandLeaf::ViewerLoggedOut => Val::from(facts.viewer_id().is_none()),
        DemandLeaf::IsQuotedInnerTweet => {
            Val::from(row.tweet_id().is_some_and(|id| store.is_quote_inner(id)))
        }
        DemandLeaf::ClientHas(switch) => Val::from(facts.client_capability().has(switch)),
        DemandLeaf::ViewerOptInSafeSearch => Val::from(facts.search().preferences.safe_search),
        DemandLeaf::ViewerOptInHideBlockedAndMuted => {
            Val::from(facts.search().preferences.hide_blocked_and_muted)
        }
        DemandLeaf::SearchQueryScopedToAuthor => {
            Val::from(facts.search().query_scope == SearchQueryScope::FromAuthor)
        }
        DemandLeaf::ViewerIsAuthor => Val::from(facts.viewer_id() == Some(author_id)),
        DemandLeaf::AuthorIsProtected => {
            debug_assert!(allowed.contains(Hydrator::AuthorSafety));
            let fetcher = store.request_fetcher::<source::GizmoduckAuthor>();
            answer_val(
                store.stake(Hydrator::AuthorSafety),
                fetcher.answer(author_id),
                fetcher.get(author_id),
                |decoded| decoded.features.is_protected,
            )
        }
        DemandLeaf::AuthorHasLabel(label) => {
            debug_assert!(allowed.contains(Hydrator::AuthorLabels));
            let fetcher = store.request_fetcher::<source::GizmoduckAuthor>();
            answer_val(
                store.stake(Hydrator::AuthorLabels),
                fetcher.answer(author_id),
                fetcher.get(author_id),
                |decoded| decoded.labels.has_label(label),
            )
        }
        DemandLeaf::ViewerHasUqfEnabled | DemandLeaf::ViewerMentionFilterIsFollowing => {
            let node = if leaf == DemandLeaf::ViewerHasUqfEnabled {
                Hydrator::ViewerSafety
            } else {
                Hydrator::ViewerAccount
            };
            debug_assert!(allowed.contains(node));
            let Some(viewer_id) = facts.viewer_id() else {
                return Val::False;
            };
            let fetcher = store.request_fetcher::<source::GizmoduckViewer>();
            answer_val(
                store.stake(node),
                fetcher.answer(viewer_id),
                fetcher.get(viewer_id),
                |viewer| {
                    if leaf == DemandLeaf::ViewerHasUqfEnabled {
                        viewer.profile.has_uqf_enabled
                    } else {
                        viewer.profile.mention_filter_is_following
                    }
                },
            )
        }
        DemandLeaf::TweetMayMatchNotificationMutedKeywordsFromAnyone => {
            eval_viewer_muted_keywords(store, allowed, |profile| {
                profile.notification_muted_keywords.has_from_anyone()
            })
        }
        DemandLeaf::TweetMayMatchNotificationMutedKeywordsExcludingFollowed => {
            eval_viewer_muted_keywords(store, allowed, |profile| {
                profile.notification_muted_keywords.has_excluding_followed()
            })
        }
        DemandLeaf::TweetMayMatchReplyMutedKeywordsFromAnyone => {
            eval_viewer_muted_keywords(store, allowed, |profile| {
                profile.reply_muted_keywords.has_from_anyone()
            })
        }
        DemandLeaf::TweetMayMatchReplyMutedKeywordsExcludingFollowed => {
            eval_viewer_muted_keywords(store, allowed, |profile| {
                profile.reply_muted_keywords.has_excluding_followed()
            })
        }
        DemandLeaf::ViewerBlocksAuthor => eval_edge(store, Hydrator::Blocks, author_id, allowed),
        DemandLeaf::ViewerMutesAuthor => eval_edge(store, Hydrator::Mutes, author_id, allowed),
        DemandLeaf::TweetHasLabel(label) => {
            debug_assert!(allowed.contains(Hydrator::TweetSafetyLabels));
            let Some(tweet_id) = row.tweet_id() else {
                return Val::False;
            };
            let fetcher = store.request_fetcher::<source::SafetyLabels>();
            answer_val(
                store.stake(Hydrator::TweetSafetyLabels),
                fetcher.answer(tweet_id.0),
                fetcher.get(tweet_id.0),
                |map| map.has_label(label),
            )
        }
    }
}
