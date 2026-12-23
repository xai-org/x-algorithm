use super::conditions::{
    VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED,
    VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES,
    VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES,
};
use super::rule::Audience::{NonAuthors, NonFollowers};
use super::rule::{Rule, RuleCond};
use super::*;
use crate::hydration::{Hydrator, Relation};
use crate::models::{
    ClientCapability, ClientSwitch, Evaluation, PostCandidate, RequestFacts, RuleSwitch,
    RuleSwitchSet, SafetyLabelMap, SafetyLabelType, UserCandidate, VerifyBlurSupport,
    ViewerFeatures,
};
use crate::params::{CountryList, CountryLists};
use crate::rules::SafetyLevel;
use crate::rules::fixtures::{VIEWER_ID, candidate, viewer};
use crate::rules::golden_corpus::{Subject, corpus};
use crate::rules::levels::{LevelRules, RuleRow};
use crate::rules::{placed_test_context, test_context, tweet_rules};
use std::iter::once;
use strum::VariantArray;

fn truths() -> Vec<Truth> {
    let a = Hydrators::of(Hydrator::Follows);
    let b = Hydrators::of(Hydrator::Blocks);
    let mut truths = vec![Truth::True, Truth::False];
    for default in [false, true] {
        for failed in [a, b, a.union(b)] {
            truths.push(Truth::Unknown { default, failed });
        }
    }
    truths
}

fn wired_rules() -> Vec<&'static Rule> {
    let mut rules: Vec<&'static Rule> = Vec::new();
    for &level in SafetyLevel::VARIANTS {
        for (_, rows) in level.judged_lists() {
            for row in rows {
                if !rules.contains(&row.rule) {
                    rules.push(row.rule);
                }
            }
        }
    }
    rules
}

fn wired_leaves() -> Vec<Predicate> {
    let mut read = Vec::new();
    for rule in wired_rules() {
        rule.leaves(&mut read);
    }
    let mut leaves = Vec::new();
    for leaf in read {
        if !leaves.contains(&leaf) {
            leaves.push(leaf);
        }
    }
    leaves
}

#[test]
fn kleene_algebra() {
    let truths = truths();
    for &a in &truths {
        assert_eq!(a.and(Truth::True), a, "{a:?}");
        assert_eq!(a.or(Truth::False), a, "{a:?}");
        assert_eq!(a.and(Truth::False), Truth::False, "{a:?}");
        assert_eq!(a.or(Truth::True), Truth::True, "{a:?}");
        assert_eq!(!!a, a, "{a:?}");
        assert_eq!((!a).resolves_true(), !a.resolves_true(), "{a:?}");
        for &b in &truths {
            assert_eq!(a.and(b), b.and(a), "{a:?} {b:?}");
            assert_eq!(a.or(b), b.or(a), "{a:?} {b:?}");
            assert_eq!(!a.and(b), (!a).or(!b), "{a:?} {b:?}");
            assert_eq!(!a.or(b), (!a).and(!b), "{a:?} {b:?}");
            assert_eq!(
                a.and(b).resolves_true(),
                a.resolves_true() && b.resolves_true(),
                "{a:?} {b:?}"
            );
            assert_eq!(
                a.or(b).resolves_true(),
                a.resolves_true() || b.resolves_true(),
                "{a:?} {b:?}"
            );
            for &c in &truths {
                assert_eq!(a.and(b).and(c), a.and(b.and(c)), "{a:?} {b:?} {c:?}");
                assert_eq!(a.or(b).or(c), a.or(b.or(c)), "{a:?} {b:?} {c:?}");
            }
        }
    }
}

const FAILS_THE_NOTIFICATION: &str =
    "FilterNotifications fails a notification whose verdict relied on a failed node";

pub(crate) const ACCEPTED_BEST_EFFORT_READS: &[(&str, Hydrator, &str)] = &[
    (
        "protected_author/drop",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "protected_author/tombstone",
        Hydrator::Follows,
        "the default tombstones the post for real followers",
    ),
    (
        "viewer_mutes_author/interstitial",
        Hydrator::Follows,
        "the default shows the mute interstitial for a muted author the viewer follows",
    ),
    (
        "abusive_high_recall_user_label/drop/unspecified",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "do_not_amplify_user_label/drop/unspecified",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "quoted_viewer_mutes_author_not_following/drop",
        Hydrator::Follows,
        "the default drops the quote of a muted author the viewer really follows",
    ),
    (
        "protected_quoted_author/drop",
        Hydrator::OuterAuthorFollowsAuthor,
        "the default drops the quote of a protected author the quoting author really follows",
    ),
    (
        "do_not_amplify/drop/undesirable",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "malicious_url/drop/undesirable",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "fosnr_abuse_insults_non_follower/drop/undesirable",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "fosnr_abuse_insults_follower/soft_intervention/abuse",
        Hydrator::Follows,
        "the non-follower drop or abusive-quality notice on the same label fires instead",
    ),
    (
        "fosnr_abuse_insults_non_follower/soft_intervention_abusive_quality",
        Hydrator::Follows,
        "the default adds the abusive-quality marker for real followers instead of the follower soft intervention",
    ),
    (
        "fosnr_abuse/label_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower FOSNR interstitial for real followers",
    ),
    (
        "fosnr_civic_integrity/label_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower FOSNR interstitial for real followers",
    ),
    (
        "fosnr_hateful_conduct/label_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower FOSNR interstitial for real followers",
    ),
    (
        "fosnr_violent_speech/label_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower FOSNR interstitial for real followers",
    ),
    (
        "fosnr_abuse/soft_intervention/abuse",
        Hydrator::Follows,
        "the non-follower interstitial on the same label fires instead",
    ),
    (
        "fosnr_civic_integrity/soft_intervention/civic_integrity",
        Hydrator::Follows,
        "the non-follower interstitial on the same label fires instead",
    ),
    (
        "fosnr_hateful_conduct/soft_intervention/hateful_conduct",
        Hydrator::Follows,
        "the non-follower interstitial on the same label fires instead",
    ),
    (
        "fosnr_violent_speech/soft_intervention/violent_speech",
        Hydrator::Follows,
        "the non-follower interstitial on the same label fires instead",
    ),
    (
        "author_blocks_viewer_exclusive_content/drop/unspecified",
        Hydrator::BlockedByAuthor,
        "only a subscriber the author blocked sees the exclusive post",
    ),
    (
        "root_author_blocks_viewer_exclusive_content/drop/unspecified",
        Hydrator::BlockedByReplyRoot,
        "only a viewer blocked by the reply root sees the exclusive reply",
    ),
    (
        "root_author_blocks_viewer_exclusive_content/drop/unspecified",
        Hydrator::BlockedByConversationRoot,
        "only a viewer blocked by the conversation root sees the exclusive reply",
    ),
    (
        "root_author_blocks_viewer_exclusive_content/drop/unspecified",
        Hydrator::BlockedByConversationRootPost,
        "only a viewer blocked by the conversation root post sees the exclusive reply",
    ),
    (
        "fosnr_hateful_conduct/fosnr_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower interstitial for real followers",
    ),
    (
        "fosnr_violent_speech/fosnr_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower interstitial for real followers",
    ),
    (
        "fosnr_abuse/fosnr_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower interstitial for real followers",
    ),
    (
        "fosnr_civic_integrity/fosnr_interstitial",
        Hydrator::Follows,
        "the default shows the non-follower interstitial for real followers",
    ),
    (
        "no_confirmed_email/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "no_confirmed_phone/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "no_default_profile_image/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "no_new_users/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "no_not_followed_by/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "only_people_i_follow/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "only_people_i_follow_outside_community/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "muted_keyword/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "not_graduated_user_label/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "agatha_spam_top_user_user_label/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "engagement_spammer_user_label/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "blink_worst_user_label/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "downrank_spam_reply_user_label/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "duplicate_mention_uqf/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "abusive_uqf/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "untrusted_url_uqf/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "downrank_spam_reply_uqf/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "spam_high_recall_oon/drop/undesirable",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "risky_high_viz_reply_oon/drop/unspecified",
        Hydrator::Follows,
        FAILS_THE_NOTIFICATION,
    ),
    (
        "spammy_user_model_high_precision_user_label/drop/unspecified",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "safe_search_abusive_high_recall_user_label/drop/unspecified",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "safe_search_not_graduated_user_label/drop/unspecified",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "copypasta_spam_non_follower/drop/unspecified",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
    (
        "muted_keyword_tweet_replies/interstitial",
        Hydrator::Follows,
        "the default interstitials a matching reply from a followed author",
    ),
    (
        "high_proactive_tos_score/drop/unspecified",
        Hydrator::Follows,
        "the default drops the post for real followers",
    ),
];

#[test]
fn a_rule_reading_a_best_effort_node_limits_engagement_or_is_accepted() {
    let mut unaccepted = Vec::new();
    let mut accepted = Vec::new();
    for rule in wired_rules() {
        let name = rule.name();
        let limits = matches!(rule.action, ActionSpec::LimitedEngagement(_));
        let requirements = rule.requirements();
        let shown = requirements
            .iter()
            .filter(|node| node.relation() == Some(Relation::ReactedTo))
            .fold(Hydrators::empty(), Hydrators::with);
        for node in requirements.iter().filter(|node| node.is_best_effort()) {
            match ACCEPTED_BEST_EFFORT_READS
                .iter()
                .find(|&&(by, accepted, _)| by == name && accepted == node)
            {
                Some(&(by, node, _)) => accepted.push((by, node)),
                None if limits || shown.contains(node) => {}
                None => unaccepted.push((name.clone(), node)),
            }
        }
    }
    assert!(unaccepted.is_empty(), "{unaccepted:?}");
    for &(by, node, _) in ACCEPTED_BEST_EFFORT_READS {
        assert!(
            accepted.contains(&(by, node)),
            "{by} no longer reads {node:?}"
        );
    }
}

fn holds(condition: RuleCond, context: &RuleContext<'_>) -> bool {
    match condition {
        RuleCond::Leaf(leaf) => truth_of(leaf, context).resolves_true(),
        RuleCond::All(children) => children.iter().all(|&child| holds(child, context)),
        RuleCond::Any(children) => children.iter().any(|&child| holds(child, context)),
        RuleCond::Not(child) => !holds(*child, context),
        RuleCond::Named(named) => holds(named.condition, context),
    }
}

fn eval_three_valued(condition: RuleCond, context: &RuleContext<'_>) -> Truth {
    match condition {
        RuleCond::Leaf(leaf) => truth_of(leaf, context),
        RuleCond::All(children) => children.iter().fold(Truth::True, |acc, &child| {
            acc.and(eval_three_valued(child, context))
        }),
        RuleCond::Any(children) => children.iter().fold(Truth::False, |acc, &child| {
            acc.or(eval_three_valued(child, context))
        }),
        RuleCond::Not(child) => !eval_three_valued(*child, context),
        RuleCond::Named(named) => eval_three_valued(named.condition, context),
    }
}

fn faithful(rules: &[&Rule], context: &RuleContext<'_>, failed: Hydrators) {
    for &rule in rules {
        if rule.requirements().intersection(failed) != failed {
            continue;
        }
        let truth = observed::evaluate_rule(rule, context);
        let unshortcircuited = eval_three_valued(rule.audience.condition(), context)
            .and(eval_three_valued(rule.when, context));
        assert_eq!(
            truth,
            unshortcircuited,
            "{} with {failed:?} failed",
            rule.name()
        );
        assert_eq!(
            truth.resolves_true(),
            holds(rule.audience.condition(), context) && holds(rule.when, context),
            "{} with {failed:?} failed",
            rule.name()
        );
    }
}

#[test]
fn the_rule_evaluator_is_faithful() {
    let rules = wired_rules();
    let user_rules: Vec<&Rule> = rules
        .iter()
        .copied()
        .filter(|rule| rule.is_user_only())
        .collect();
    let country_lists = CountryLists::starting_at_default();
    let failures: Vec<Hydrators> = once(Hydrators::empty())
        .chain(
            Hydrator::VARIANTS
                .iter()
                .map(|&hydrator| Hydrators::of(hydrator)),
        )
        .collect();
    for case in corpus() {
        let (user, post) = match case.subject {
            Subject::Post(post) => (UserCandidate::author_of(&post), Some(post)),
            Subject::User(user) => (user, None),
        };
        for &failed in &failures {
            let user = UserCandidate {
                failed,
                ..user.clone()
            };
            let countries = crate::rules::context::viewer_countries(&case.viewer, &country_lists);
            faithful(
                &user_rules,
                &RuleContext::for_user(&case.viewer, &user, case.placement, countries),
                failed,
            );
            if let Some(post) = &post {
                let candidate = PostCandidate {
                    failed,
                    ..post.clone()
                };
                faithful(
                    &rules,
                    &placed_test_context(&case.viewer, &candidate, case.placement),
                    failed,
                );
            }
        }
    }
}

fn reads_one_definition(rule: &Rule, definitions: &[RuleCond], leaves: &[Predicate]) -> bool {
    fn walk(
        condition: RuleCond,
        definitions: &[RuleCond],
        negated: bool,
        outside: &mut Vec<Predicate>,
        uses: &mut Vec<bool>,
    ) {
        match condition {
            condition if definitions.contains(&condition) => uses.push(negated),
            RuleCond::Leaf(leaf) => outside.push(leaf),
            RuleCond::All(children) | RuleCond::Any(children) => {
                for &child in children {
                    walk(child, definitions, negated, outside, uses);
                }
            }
            RuleCond::Not(child) => walk(*child, definitions, !negated, outside, uses),
            RuleCond::Named(named) => walk(named.condition, definitions, negated, outside, uses),
        }
    }
    let (mut outside, mut uses) = (Vec::new(), Vec::new());
    for root in [rule.audience.condition(), rule.when] {
        walk(root, definitions, false, &mut outside, &mut uses);
    }
    for leaf in leaves {
        assert!(
            !outside.contains(leaf),
            "{} reads {leaf:?} outside its named definition",
            rule.name()
        );
    }
    if !uses.is_empty() {
        assert_eq!(
            uses,
            [false],
            "{} must read one definition once, positively",
            rule.name()
        );
    }
    !uses.is_empty()
}

fn readers_through(definitions: &[RuleCond], leaves: &[Predicate]) -> usize {
    wired_rules()
        .into_iter()
        .filter(|rule| reads_one_definition(rule, definitions, leaves))
        .count()
}

#[test]
fn the_age_gate_is_whole() {
    let in_list = |list| Predicate::User(UserLeaf::RequestCountryIn(list));
    assert_ne!(
        readers_through(
            &[VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES],
            &[in_list(CountryList::AgeVerification)]
        ),
        0
    );
    assert_ne!(
        readers_through(
            &[VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES],
            &[in_list(CountryList::Tombstone)]
        ),
        0
    );
    assert_ne!(
        readers_through(
            &[
                VIEWER_IS_NOT_AGE_VERIFIED_IN_AGE_VERIFICATION_COUNTRIES,
                VIEWER_IS_NOT_AGE_VERIFIED_IN_TOMBSTONE_COUNTRIES
            ],
            &[Predicate::Post(PostLeaf::ViewerAgeVerified)]
        ),
        0
    );
}

#[test]
fn the_conversation_root_exemption_is_whole() {
    assert_ne!(
        readers_through(
            &[VIEWER_IS_NEITHER_ROOT_AUTHOR_NOR_INVITED],
            &[
                Predicate::Post(PostLeaf::ViewerIsConversationRootAuthor),
                Predicate::Post(PostLeaf::ViewerIsInvitedToConversation),
            ],
        ),
        0
    );
}

#[test]
fn every_client_capability_and_rule_switch_is_live() {
    let base = ClientCapability::default();
    let with_client = |client| RequestFacts::default().with_client(client);
    let blur_supports = once(None)
        .chain(VerifyBlurSupport::VARIANTS.iter().copied().map(Some))
        .filter(|&support| support != base.verify_blur_support)
        .map(|support| {
            with_client(ClientCapability {
                verify_blur_support: support,
                ..base
            })
        })
        .collect();
    let toggle = |switch| {
        with_client(if base.has(switch) {
            base.without(switch)
        } else {
            base.with(switch)
        })
    };
    let toggle_rule_switch = |switch: RuleSwitch| {
        let set = RuleSwitchSet::DEFAULT_ON;
        RequestFacts::default().with_rule_switches(if set.contains(switch) {
            set.without(switch)
        } else {
            set.with(switch)
        })
    };
    let toggled: Vec<(&str, Vec<RequestFacts>)> = [("verify_blur_support", blur_supports)]
        .into_iter()
        .chain(
            ClientSwitch::VARIANTS
                .iter()
                .map(|&switch| (<&str>::from(switch), vec![toggle(switch)])),
        )
        .chain(
            RuleSwitch::VARIANTS
                .iter()
                .copied()
                .filter(|switch| *switch != RuleSwitch::TestOn)
                .map(|switch| (<&str>::from(switch), vec![toggle_rule_switch(switch)])),
        )
        .collect();
    let leaves = wired_leaves();
    let fetched = candidate().build();
    let holds = |facts: &RequestFacts, leaf: Predicate| {
        let features = ViewerFeatures {
            facts: facts.clone(),
            ..viewer(VIEWER_ID)
        };
        leaf.holds(&test_context(&features, &fetched))
    };
    let default = RequestFacts::default();
    for (field, variants) in toggled {
        let live = variants.iter().any(|facts| {
            leaves
                .iter()
                .any(|&leaf| holds(facts, leaf) != holds(&default, leaf))
        });
        assert!(
            live,
            "no wired leaf reads the request's {field}: wire a rule that reads it, or delete it"
        );
    }
}

#[test]
fn only_the_quote_pass_reads_the_quote() {
    let mut readers = Vec::new();
    for &level in SafetyLevel::VARIANTS {
        let mut read = Vec::new();
        for row in level.spec().rules().rows() {
            row.rule.when.leaves(&mut read);
        }
        let reads_quote = read.iter().any(|leaf| {
            matches!(
                leaf,
                Predicate::User(
                    UserLeaf::AuthorBlocksOuterAuthor
                        | UserLeaf::OuterAuthorFollowsAuthor
                        | UserLeaf::IsSelfQuote
                )
            )
        });
        if reads_quote && level != SafetyLevel::QuotedTweetRules {
            readers.push(level);
        }
    }
    assert_eq!(
        readers,
        Vec::<SafetyLevel>::new(),
        "a quote is hydrated only for the quote pass's inner-quoted authors"
    );
}

#[test]
fn a_less_severe_action_kind_never_relies_on_an_earlier_defaults_bucket() {
    let mut kinds = ActionKind::VARIANTS.to_vec();
    kinds.sort_by_key(|kind| std::cmp::Reverse(kind.severity()));
    for pair in kinds.windows(2) {
        assert!(pair[0].bucket() <= pair[1].bucket(), "{pair:?}");
    }
}

pub(in crate::rules) const WIRED_DIFFERENTLY: [&str; 6] = [
    "nsfw_high_precision/blur/nudity",
    "nsfw_high_precision/blur/sensitive",
    "gore_and_violence_high_precision/blur",
    "nsfw_card_image/blur/sensitive",
    "nsfw_admin/blur/sensitive",
    "nsfw_user/blur/sensitive_user",
];

#[test]
fn each_rule_name_wires_the_same_rules_at_every_level() {
    let mut first: Vec<(String, SafetyLevel, Vec<&'static Rule>)> = Vec::new();
    for &level in SafetyLevel::VARIANTS {
        let wired = level
            .spec()
            .rules()
            .rows()
            .into_iter()
            .map(|row| (row.rule.name(), row.rule));
        let mut by_name: Vec<(String, Vec<&'static Rule>)> = Vec::new();
        for (name, rule) in wired {
            match by_name.iter_mut().find(|(other, _)| *other == name) {
                Some((_, rules)) => rules.push(rule),
                None => by_name.push((name, vec![rule])),
            }
        }
        for (name, rules) in by_name {
            match first.iter().find(|(other, ..)| *other == name) {
                None => first.push((name, level, rules)),
                Some((_, first_level, wired)) => assert!(
                    *wired == rules || WIRED_DIFFERENTLY.contains(&name.as_str()),
                    "{name} wires other rules at {level:?} than at {first_level:?}: wire the \
                     same rules at every level, or give the {level:?} rules their own RuleId"
                ),
            }
        }
    }
}

#[test]
fn each_rule_of_a_rule_id_names_the_same_labels() {
    fn labels(rule: &Rule) -> (RuleId, String, Vec<String>) {
        let mut labels: Vec<String> = rule
            .when
            .conjuncts()
            .iter()
            .filter_map(|condition| condition.own_tweet_label())
            .collect();
        labels.sort_unstable();
        (rule.id, rule.name(), labels)
    }
    let mut first: Vec<(RuleId, String, Vec<String>)> = Vec::new();
    for (id, name, labels) in wired_rules().into_iter().map(labels) {
        match first.iter().find(|(other, ..)| *other == id) {
            None => first.push((id, name, labels)),
            Some((_, other, read)) => assert!(
                *read == labels,
                "{name} names the labels {labels:?} but {other}, a rule of the same RuleId, \
                 names {read:?}: copy the label conditions of {other}, or give it its own RuleId"
            ),
        }
    }
}

#[test]
fn each_fosnr_violation_has_a_label_drop_and_each_fosnr_label_drop_a_violation() {
    let mut dropped = Vec::new();
    for rule in wired_rules() {
        let id: &str = rule.id.into();
        let RuleCond::All([only]) = rule.when else {
            continue;
        };
        let [label] = only.positive_tweet_labels()[..] else {
            continue;
        };
        if !id.starts_with("fosnr") {
            continue;
        }
        assert!(
            tweet_rules::FOSNR_AUTHOR_VIOLATIONS
                .iter()
                .any(|violation| violation.label == label),
            "{} drops a FOSNR label FOSNR_AUTHOR_VIOLATIONS does not name: add its row to \
             FOSNR_AUTHOR_VIOLATIONS in src/rules/tweet_rules.rs",
            rule.name()
        );
        dropped.push(label);
    }
    for violation in &tweet_rules::FOSNR_AUTHOR_VIOLATIONS {
        assert!(
            dropped.contains(&violation.label),
            "FOSNR_AUTHOR_VIOLATIONS names {:?} but no level drops it: add a `const \
             FOSNR_<LABEL>_DROP_UNDESIRABLE: Rule` reading it and list it in the levels",
            label_meta(violation.label).map(|meta| meta.ident),
        );
    }
}

#[test]
fn a_notice_reads_the_labels_it_names() {
    for rule in wired_rules() {
        let name = rule.name();
        let mut read = rule.when.positive_tweet_labels();
        let mut named: Vec<SafetyLabelType> = match &rule.action {
            ActionSpec::SoftIntervention(FosnrNotice { label, .. })
            | ActionSpec::SoftInterventionAbusiveQuality(FosnrNotice { label, .. })
            | ActionSpec::FosnrInterstitial(FosnrNotice { label, .. }) => vec![*label],
            ActionSpec::Appealable(violations) => {
                violations.iter().map(|violation| violation.label).collect()
            }
            ActionSpec::LabelInterstitial(LabelInterstitialSpec::Fosnr(FosnrNotice {
                label,
                ..
            })) => vec![*label],
            ActionSpec::LabelInterstitial(
                LabelInterstitialSpec::AuthorMediaWarning(_)
                | LabelInterstitialSpec::MutedKeywordTweetReplies,
            ) => continue,
            ActionSpec::LabelInterstitial(spec) => {
                for label in spec.labels() {
                    assert!(
                        SafetyLabelMap::SOURCE_READ_LABELS.contains(label),
                        "{name} reads the source of {} but SafetyLabelMap drops it: add the \
                         label to SafetyLabelMap::SOURCE_READ_LABELS",
                        spelled_label(*label),
                    );
                }
                spec.labels().to_vec()
            }
            ActionSpec::Drop(_)
            | ActionSpec::Tombstone(_)
            | ActionSpec::MediaRestriction(_)
            | ActionSpec::LimitedEngagement(_)
            | ActionSpec::ViewerInterstitial(_) => continue,
        };
        let mut action_labels = Vec::new();
        let mut action_metadata = Vec::new();
        rule.action
            .safety_label_reads(&mut action_labels, &mut action_metadata);
        read.sort_by_key(|label| label.0);
        named.sort_by_key(|label| label.0);
        action_metadata.sort_by_key(|label| label.0);
        assert_eq!(
            action_metadata, named,
            "{name} ActionSpec::safety_label_reads metadata disagrees with notice labels"
        );
        assert!(
            read == named,
            "{name} names {:?} but its conditions read {:?}: make `when` read exactly the labels \
             its action names",
            named.into_iter().map(spelled_label).collect::<Vec<_>>(),
            read.into_iter().map(spelled_label).collect::<Vec<_>>(),
        );
    }
}

#[test]
fn every_golden_corpus_evaluation_round_trips_through_compact_thrift() {
    use crate::rules::{Rpc, RuleEngine};
    use xai_x_thrift::tweet_service::TweetFieldsResultState;

    let engine = RuleEngine::for_tests();
    let switches = crate::params::ClientSwitches::for_tests();
    let mut round_tripped = 0usize;
    for (index, case) in corpus().into_iter().enumerate() {
        let Subject::Post(post) = &case.subject else {
            continue;
        };
        for &level in SafetyLevel::VARIANTS {
            if !level.is_carried_by(Rpc::EvaluateTweets) {
                continue;
            }
            let evaluation = engine.evaluate(level, &case.viewer, post, case.placement);
            let policies = switches.limited_actions_policies(
                case.viewer.facts.viewer(),
                evaluation.verdict().limited_engagement_reasons(),
                &crate::metrics::Metrics::none(),
            );
            let state = crate::treatment::evaluate_tweets_state(
                &evaluation,
                level,
                case.placement,
                &policies,
            );
            match (&evaluation, state) {
                (Evaluation::Complete { .. }, Some(state)) => {
                    let bytes = xai_x_thrift::serialize_compact(&state).expect("compact encode");
                    let decoded: TweetFieldsResultState =
                        xai_x_thrift::deserialize_compact(&bytes).expect("compact decode");
                    assert_eq!(decoded, state, "{level:?} case #{index}");
                    round_tripped += 1;
                }
                (Evaluation::Partial { .. }, None) => {}
                (evaluation, state) => panic!(
                    "unexpected projection for {level:?} case #{index}: {evaluation:?} -> {state:?}"
                ),
            }
        }
    }
    assert!(round_tripped > 0);
}

#[test]
fn default_candidate_restricting_rules_are_listed() {
    use crate::models::Placement;
    use std::collections::BTreeSet;

    let country_lists = CountryLists::starting_at_default();
    let default_post = PostCandidate::default();
    let default_user = UserCandidate::author_of(&default_post);
    let logged_in = viewer(VIEWER_ID);
    let logged_out = ViewerFeatures::default();

    for (label, viewer_features) in [("logged_in", &logged_in), ("logged_out", &logged_out)] {
        let post_ctx = placed_test_context(viewer_features, &default_post, Placement::Standalone);
        let post_firing: BTreeSet<String> = wired_rules()
            .into_iter()
            .filter(|rule| observed::evaluate_rule(rule, &post_ctx).resolves_true())
            .map(|rule| rule.name())
            .collect();
        assert_eq!(
            post_firing,
            BTreeSet::from(["filter_all/drop/unspecified".to_owned()]),
            "{label} PostCandidate::default() restricting rules changed"
        );

        let countries = crate::rules::context::viewer_countries(viewer_features, &country_lists);
        let user_ctx = RuleContext::for_user(
            viewer_features,
            &default_user,
            Placement::Standalone,
            countries,
        );
        let user_firing: BTreeSet<String> = SafetyLevel::VARIANTS
            .iter()
            .filter(|level| matches!(level.spec().rules(), LevelRules::UserOnly(_)))
            .flat_map(|level| level.spec().rules().rows())
            .filter(|row| observed::evaluate_rule(row.rule, &user_ctx).resolves_true())
            .map(|row| row.rule.name())
            .collect();
        assert_eq!(
            user_firing,
            BTreeSet::new(),
            "{label} UserCandidate::default() restricting rules changed"
        );
    }
}

fn partial_eval(cond: RuleCond, assign: &impl Fn(Predicate) -> Option<bool>) -> Option<bool> {
    match cond {
        RuleCond::Leaf(leaf) => assign(leaf),
        RuleCond::Not(child) => partial_eval(*child, assign).map(|value| !value),
        RuleCond::All(children) => {
            let mut all_true = true;
            for &child in children {
                match partial_eval(child, assign) {
                    Some(false) => return Some(false),
                    Some(true) => {}
                    None => all_true = false,
                }
            }
            all_true.then_some(true)
        }
        RuleCond::Any(children) => {
            let mut all_false = true;
            for &child in children {
                match partial_eval(child, assign) {
                    Some(true) => return Some(true),
                    Some(false) => {}
                    None => all_false = false,
                }
            }
            all_false.then_some(false)
        }
        RuleCond::Named(named) => partial_eval(named.condition, assign),
    }
}

fn rule_is_structurally_false_under(
    rule: &Rule,
    assign: &impl Fn(Predicate) -> Option<bool>,
) -> bool {
    partial_eval(rule.audience.condition(), assign) == Some(false)
        || partial_eval(rule.when, assign) == Some(false)
}

#[test]
fn compiled_fold_matches_uncompiled_interpreter_on_every_corpus_case_and_failure() {
    use crate::rules::RuleEngine;
    use rayon::prelude::*;

    let engine = RuleEngine::for_tests();
    let cases = corpus();
    let failures: Vec<Hydrators> = once(Hydrators::empty())
        .chain(Hydrator::VARIANTS.iter().copied().map(Hydrators::of))
        .chain(once(Hydrators::all()))
        .collect();
    let diverged: Vec<String> = cases
        .par_iter()
        .flat_map_iter(|case| {
            let mut diverged = Vec::new();
            for &failed in &failures {
                let (fast, uncompiled) = match &case.subject {
                    Subject::Post(post) => {
                        let candidate = PostCandidate {
                            failed,
                            ..post.clone()
                        };
                        let fast = engine.evaluate_judged(
                            case.level,
                            case.judging,
                            &case.viewer,
                            &candidate,
                            case.placement,
                        );
                        let uncompiled = engine.evaluate_judged_uncompiled(
                            case.level,
                            case.judging,
                            &case.viewer,
                            &candidate,
                            case.placement,
                        );
                        (fast, uncompiled)
                    }
                    Subject::User(user) => {
                        let user = UserCandidate {
                            failed,
                            ..user.clone()
                        };
                        let fast =
                            engine.evaluate_user(case.level, &case.viewer, &user, case.placement);
                        let uncompiled = engine.evaluate_user_uncompiled(
                            case.level,
                            &case.viewer,
                            &user,
                            case.placement,
                        );
                        (fast, uncompiled)
                    }
                };
                if fast != uncompiled {
                    diverged.push(format!(
                        "{:?} {:?} with {:?} failed:\n  compiled   {fast:?}\n  uncompiled {uncompiled:?}",
                        case.level,
                        case.judging,
                        failed.iter().collect::<Vec<Hydrator>>()
                    ));
                }
            }
            diverged
        })
        .collect();
    assert!(
        diverged.is_empty(),
        "{} evaluation(s) diverged between compiled fast fold and uncompiled interpreter:\n{}",
        diverged.len(),
        diverged.join("\n")
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Literal {
    predicate: Predicate,
    positive: bool,
}

fn dnf(condition: RuleCond, positive: bool) -> Vec<Vec<Literal>> {
    match condition {
        RuleCond::Leaf(predicate) => vec![vec![Literal {
            predicate,
            positive,
        }]],
        RuleCond::Not(child) => dnf(*child, !positive),
        RuleCond::Named(named) => dnf(named.condition, positive),
        RuleCond::All(children) if positive => conjoin_dnf(children, true),
        RuleCond::Any(children) if !positive => conjoin_dnf(children, false),
        RuleCond::Any(children) => children
            .iter()
            .flat_map(|&child| dnf(child, true))
            .collect(),
        RuleCond::All(children) => children
            .iter()
            .flat_map(|&child| dnf(child, false))
            .collect(),
    }
}

fn conjoin_dnf(children: &[RuleCond], positive: bool) -> Vec<Vec<Literal>> {
    let mut clauses = vec![Vec::new()];
    for &child in children {
        let child_clauses = dnf(child, positive);
        let mut next = Vec::with_capacity(clauses.len() * child_clauses.len());
        for left in &clauses {
            for right in &child_clauses {
                let mut combined = left.clone();
                combined.extend_from_slice(right);
                next.push(combined);
            }
        }
        clauses = next;
    }
    clauses
}

fn requires_logged_in(predicate: Predicate) -> bool {
    matches!(
        predicate,
        Predicate::User(
            UserLeaf::ViewerIsAuthor
                | UserLeaf::ViewerInHrcj
                | UserLeaf::ViewerRequestAndAccountCountryIs(_)
                | UserLeaf::ViewerUnderage
                | UserLeaf::ViewerNoStatedAge
                | UserLeaf::ViewerAllowsSensitiveMedia
                | UserLeaf::ViewerHasVerifiedBadge
                | UserLeaf::ViewerReadOnly
                | UserLeaf::ViewerIsSuspended
                | UserLeaf::ViewerIsDeactivated
                | UserLeaf::ViewerHasUqfEnabled
                | UserLeaf::ViewerMentionFilterIsFollowing
                | UserLeaf::ViewerHasBlinkLabel
                | UserLeaf::ViewerFiltersNoConfirmedEmail
                | UserLeaf::ViewerFiltersNoConfirmedPhone
                | UserLeaf::ViewerFiltersDefaultProfileImage
                | UserLeaf::ViewerFiltersNewUsers
                | UserLeaf::ViewerFiltersNotFollowedBy
        ) | Predicate::Post(PostLeaf::ViewerAgeVerified)
    )
}

fn mutually_exclusive(a: Predicate, b: Predicate) -> bool {
    match (a, b) {
        (
            Predicate::User(UserLeaf::ClientVerifyBlurSupportIs(x)),
            Predicate::User(UserLeaf::ClientVerifyBlurSupportIs(y)),
        ) => x != y,
        (
            Predicate::Post(PostLeaf::TweetHasConversationControl(x)),
            Predicate::Post(PostLeaf::TweetHasConversationControl(y)),
        ) => x != y,
        (
            Predicate::User(UserLeaf::RequestCountryIs(x)),
            Predicate::User(UserLeaf::RequestCountryIs(y)),
        )
        | (
            Predicate::User(UserLeaf::ViewerRequestAndAccountCountryIs(x)),
            Predicate::User(UserLeaf::ViewerRequestAndAccountCountryIs(y)),
        )
        | (
            Predicate::User(UserLeaf::RequestCountryIs(x)),
            Predicate::User(UserLeaf::ViewerRequestAndAccountCountryIs(y)),
        )
        | (
            Predicate::User(UserLeaf::ViewerRequestAndAccountCountryIs(y)),
            Predicate::User(UserLeaf::RequestCountryIs(x)),
        ) => x != y,
        (
            Predicate::User(UserLeaf::ViewerInHrcj),
            Predicate::User(
                UserLeaf::RequestCountryIs(c) | UserLeaf::ViewerRequestAndAccountCountryIs(c),
            ),
        )
        | (
            Predicate::User(
                UserLeaf::RequestCountryIs(c) | UserLeaf::ViewerRequestAndAccountCountryIs(c),
            ),
            Predicate::User(UserLeaf::ViewerInHrcj),
        ) => !HRCJ_COUNTRIES.contains(&c),
        (
            Predicate::User(UserLeaf::IsQuotedInnerTweet),
            Predicate::User(UserLeaf::IsSourceTweet),
        )
        | (
            Predicate::User(UserLeaf::IsSourceTweet),
            Predicate::User(UserLeaf::IsQuotedInnerTweet),
        )
        | (
            Predicate::User(UserLeaf::ViewerUnderage),
            Predicate::User(UserLeaf::ViewerNoStatedAge),
        )
        | (
            Predicate::User(UserLeaf::ViewerNoStatedAge),
            Predicate::User(UserLeaf::ViewerUnderage),
        ) => true,
        (Predicate::User(UserLeaf::ViewerLoggedOut), other)
        | (other, Predicate::User(UserLeaf::ViewerLoggedOut)) => requires_logged_in(other),
        _ => false,
    }
}

fn is_satisfiable(clause: &[Literal]) -> bool {
    for (i, &a) in clause.iter().enumerate() {
        for &b in &clause[i + 1..] {
            if a.predicate == b.predicate && a.positive != b.positive {
                return false;
            }
            if a.positive && b.positive && mutually_exclusive(a.predicate, b.predicate) {
                return false;
            }
        }
    }
    true
}

fn clause_entails(clause: &[Literal], target: Literal) -> bool {
    clause.contains(&target)
        || (!target.positive
            && clause
                .iter()
                .any(|lit| lit.positive && mutually_exclusive(lit.predicate, target.predicate)))
}

fn rule_dnf(rule: &Rule) -> Vec<Vec<Literal>> {
    let audience = dnf(rule.audience.condition(), true);
    let when = dnf(rule.when, true);
    let mut clauses = Vec::new();
    for left in &audience {
        for right in &when {
            let mut combined = left.clone();
            combined.extend_from_slice(right);
            if is_satisfiable(&combined) {
                clauses.push(combined);
            }
        }
    }
    clauses
}

fn has_duplicate_direct_conjunct(condition: RuleCond) -> bool {
    match condition {
        RuleCond::Leaf(_) => false,
        RuleCond::Not(child) => has_duplicate_direct_conjunct(*child),
        RuleCond::Named(named) => has_duplicate_direct_conjunct(named.condition),
        RuleCond::Any(children) => children.iter().any(|&c| has_duplicate_direct_conjunct(c)),
        RuleCond::All(children) => {
            children
                .iter()
                .enumerate()
                .any(|(i, child)| children[i + 1..].contains(child))
                || children.iter().any(|&c| has_duplicate_direct_conjunct(c))
        }
    }
}

#[test]
fn no_wired_rule_is_statically_unsatisfiable_or_duplicates_a_conjunct() {
    for rule in wired_rules() {
        assert!(
            !rule_dnf(rule).is_empty(),
            "{} has no satisfiable DNF clause",
            rule.name()
        );
        assert!(
            !has_duplicate_direct_conjunct(rule.when),
            "{} repeats a direct conjunct inside all![..]",
            rule.name()
        );
    }
}

#[test]
fn every_statically_shadowed_rule_is_preempted_and_every_preempted_rule_is_statically_shadowed() {
    use crate::rules::golden_corpus::PREEMPTED;
    use std::cmp::Reverse;
    use std::collections::BTreeSet;

    let mut shadowed: BTreeSet<(&'static str, String)> = BTreeSet::new();
    for &level in SafetyLevel::VARIANTS {
        let level_name: &'static str = level.into();
        for (judging, rows) in level.judged_lists() {
            let mut rules: Vec<_> = rows
                .into_iter()
                .map(|row| (row.rule, row.experiment.is_none()))
                .collect();
            rules.sort_by_key(|(rule, _)| Reverse(rule.action.kind().severity()));

            let mut earlier_terminals: Vec<(String, Vec<Vec<Literal>>)> = Vec::new();
            for (rule, always_runs) in rules {
                let name = rule.name();
                let clauses = rule_dnf(rule);
                let covered_by: Vec<Option<&str>> = clauses
                    .iter()
                    .map(|clause| {
                        earlier_terminals.iter().find_map(|(term_name, term_dnf)| {
                            term_dnf
                                .iter()
                                .any(|term_clause| {
                                    term_clause.iter().all(|&lit| clause_entails(clause, lit))
                                })
                                .then_some(term_name.as_str())
                        })
                    })
                    .collect();
                if !clauses.is_empty() && covered_by.iter().all(Option::is_some) {
                    shadowed.insert((level_name, name.clone()));
                    if let Some(entry) = PREEMPTED
                        .iter()
                        .find(|entry| entry.level == level && entry.rule == name)
                    {
                        for &by in entry.preempted_by {
                            assert!(
                                covered_by.contains(&Some(by)),
                                "{level:?} {judging:?}: {name} is preempted by {by}, but static DNF proof did not use {by}: {covered_by:?}"
                            );
                        }
                    }
                }
                if always_runs
                    && matches!(
                        rule.action.kind(),
                        ActionKind::Appealable
                            | ActionKind::Drop
                            | ActionKind::Tombstone
                            | ActionKind::FosnrSoftIntervention
                            | ActionKind::FosnrInterstitial
                    )
                {
                    earlier_terminals.push((name, clauses));
                }
            }
        }
    }
    let expected: BTreeSet<(&'static str, String)> = PREEMPTED
        .iter()
        .map(|entry| (<&'static str>::from(entry.level), entry.rule.to_owned()))
        .collect();
    assert_eq!(
        shadowed, expected,
        "statically shadowed rules diverged from golden_corpus::PREEMPTED"
    );
}

#[test]
fn only_levels_reading_client_leaves_request_client_capability() {
    use crate::rules::{QuoteEntries, Rpc, RuleEngine};

    let list_reads_client = |rows: Vec<RuleRow>| {
        let mut leaves = Vec::new();
        for rule in rows.iter().map(|row| row.rule) {
            if rule
                .requirements()
                .contains(Hydrator::CommunityViewerRemoved)
            {
                return true;
            }
            rule.leaves(&mut leaves);
        }
        leaves.into_iter().any(|leaf| {
            matches!(
                leaf,
                Predicate::User(UserLeaf::ClientHas(_) | UserLeaf::ClientVerifyBlurSupportIs(_))
            )
        })
    };
    let quoted_reads_client = SafetyLevel::QuotedTweetRules
        .judged_lists()
        .any(|(_, lists)| list_reads_client(lists));

    let engine = RuleEngine::for_tests();
    let mut readers = 0usize;
    for &level in SafetyLevel::VARIANTS {
        let quote_reads = matches!(
            level.spec().quote_entries(),
            QuoteEntries::JudgedWithQuotePass { .. }
        ) && quoted_reads_client;
        let expected = quote_reads
            || level
                .judged_lists()
                .any(|(_, lists)| list_reads_client(lists));
        assert_eq!(engine.reads_client_capability(level), expected, "{level:?}");
        if expected {
            readers += 1;
            assert!(
                level.is_carried_by(Rpc::EvaluateTweets)
                    && !level.is_carried_by(Rpc::FilterTweets)
                    && !level.is_carried_by(Rpc::FilterSearch),
                "{level:?} reads client capability but is served on an RPC that does not resolve it"
            );
        }
    }
    assert_ne!(readers, 0);
}

#[test]
fn every_rule_reading_conversation_control_is_false_when_logged_out() {
    let logged_out =
        |leaf: Predicate| (leaf == Predicate::User(UserLeaf::ViewerLoggedOut)).then_some(true);
    let mut checked = 0;
    for rule in wired_rules() {
        if !rule.requirements().contains(Hydrator::ConversationControl) {
            continue;
        }
        checked += 1;
        assert!(
            rule_is_structurally_false_under(rule, &logged_out),
            "{} reads ConversationControl without structurally gating out logged-out viewers",
            rule.name()
        );
    }
    assert_ne!(checked, 0);
}

#[test]
fn every_rule_reading_article_media_requires_an_nsfw_signal() {
    const NSFW_ARTICLE_MEDIA_SIGNALS: [Predicate; 7] = [
        Predicate::Post(PostLeaf::TweetNsfwUserFlag),
        Predicate::Post(PostLeaf::TweetNsfwAdminFlag),
        Predicate::User(UserLeaf::AuthorIsNsfwUser),
        Predicate::User(UserLeaf::AuthorIsNsfwAdmin),
        Predicate::Post(PostLeaf::TweetHasLabel(
            SafetyLabelType::NSFW_HIGH_PRECISION,
        )),
        Predicate::Post(PostLeaf::TweetHasLabel(SafetyLabelType::NSFW_HIGH_RECALL)),
        Predicate::Post(PostLeaf::TweetHasLabel(
            SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION,
        )),
    ];
    let sfw = |leaf: Predicate| NSFW_ARTICLE_MEDIA_SIGNALS.contains(&leaf).then_some(false);
    let mut checked = 0;
    for rule in wired_rules() {
        if !rule.requirements().contains(Hydrator::ArticleMedia) {
            continue;
        }
        checked += 1;
        assert!(
            rule_is_structurally_false_under(rule, &sfw),
            "{} reads ArticleMedia without structurally requiring a tweet/author NSFW flag or NSFW media label",
            rule.name()
        );
    }
    assert_ne!(checked, 0);
}

#[test]
fn author_follows_viewer_gating_covers_every_wired_rule() {
    use crate::hydration::RequestRows;
    use crate::rules::safety_level::Judging;

    fn check(level: SafetyLevel, judging: Judging, rule: &Rule) {
        if !rule.requirements().contains(Hydrator::AuthorFollowsViewer) {
            return;
        }
        let name = rule.name();
        assert!(
            matches!(rule.audience, NonAuthors | NonFollowers),
            "{level:?} {judging:?} {name} reads AuthorFollowsViewer for {:?}",
            rule.audience
        );
        let has_filter = rule.when.conjuncts().iter().any(|child| {
            matches!(
                child,
                RuleCond::Leaf(Predicate::User(UserLeaf::ViewerFiltersNotFollowedBy))
            )
        });
        assert!(
            has_filter,
            "{level:?} {judging:?} {name} reads AuthorFollowsViewer without \
             ViewerFiltersNotFollowedBy"
        );
    }

    for &level in SafetyLevel::VARIANTS {
        for (judging, rows) in level.judged_lists() {
            let rows_kind = match judging {
                Judging::Level => level.spec().rows(),
                Judging::PostKind(_) => RequestRows::ActorPosts,
                Judging::RetweetSource => RequestRows::Posts,
            };
            if !Hydrator::AuthorFollowsViewer.gates_on_viewer_filters_not_followed_by(rows_kind) {
                continue;
            }
            for row in rows {
                check(level, judging, row.rule);
            }
        }
    }
}

#[test]
fn tweet_for_visibility_core_routes_only_non_media_restriction_levels() {
    use crate::hydration::HydrationPlan;
    use crate::rules::RuleEngine;
    use crate::rules::safety_level::{Judging, QuoteEntries};

    let mut base = candidate().build();
    base.post.tweet_features.media.has_media = true;
    base.post.tweet_features.media.has_uploaded_media = true;
    let mut dmca = base.clone();
    dmca.post.tweet_features.media.has_dmca_media = true;
    let mut geo_allow = base.clone();
    geo_allow.post.tweet_features.media.geo_allow_list = vec!["us".to_owned()];
    let mut geo_deny = base.clone();
    geo_deny.post.tweet_features.media.geo_deny_list = vec!["gb".to_owned()];
    let probes = [dmca, geo_allow, geo_deny];
    for leaf in wired_leaves() {
        let Predicate::Post(post_leaf) = leaf else {
            continue;
        };
        let sensitive = probes.iter().any(|restricted| {
            ["us", "gb"].into_iter().any(|country| {
                let viewer_features = ViewerFeatures {
                    facts: RequestFacts::default().with_country(country),
                    ..viewer(VIEWER_ID)
                };
                leaf.holds(&test_context(&viewer_features, restricted))
                    != leaf.holds(&test_context(&viewer_features, &base))
            })
        });
        assert_eq!(
            sensitive,
            post_leaf.reads_media_restrictions(),
            "{post_leaf:?}"
        );
    }

    let list_reads_restrictions = |rows: &[RuleRow]| {
        let mut leaves = Vec::new();
        for row in rows {
            row.rule.leaves(&mut leaves);
        }
        leaves
            .iter()
            .any(|leaf| matches!(leaf, Predicate::Post(p) if p.reads_media_restrictions()))
    };
    let quoted_reads_restrictions = SafetyLevel::QuotedTweetRules
        .judged_lists()
        .any(|(_, rows)| list_reads_restrictions(&rows));

    let off = RuleEngine::for_tests();
    let on = RuleEngine::for_tests_with_tweet_core();
    let (mut saw_full, mut saw_core) = (false, false);
    let mut check = |slot: (&'static str, &'static str),
                     off_plan: &HydrationPlan,
                     on_plan: &HydrationPlan,
                     reads_restrictions: bool| {
        assert!(!off_plan.uses_tweet_core(), "{slot:?} disabled");
        if !on_plan.reads_tweet() {
            return;
        }
        assert!(off_plan.to_string().contains("tes/tweet_for_visibility "));
        assert_eq!(on_plan.uses_tweet_core(), !reads_restrictions, "{slot:?}");
        let call = if reads_restrictions {
            saw_full = true;
            "tes/tweet_for_visibility "
        } else {
            saw_core = true;
            "tes/tweet_for_visibility_core "
        };
        assert!(on_plan.to_string().contains(call), "{slot:?}: {on_plan}");
    };

    for &level in SafetyLevel::VARIANTS {
        let name: &'static str = level.into();
        let (mut has_kinds, mut kinds_restricted) = (false, false);
        let quote_reads = matches!(
            level.spec().quote_entries(),
            QuoteEntries::JudgedWithQuotePass { .. }
        ) && quoted_reads_restrictions;
        for (judging, rows) in level.judged_lists() {
            let reads_restrictions = list_reads_restrictions(&rows);
            match judging {
                Judging::Level => check(
                    (name, "level"),
                    off.plan(level),
                    on.plan(level),
                    reads_restrictions || quote_reads,
                ),
                Judging::RetweetSource => {
                    let off_posts = off.recipient_posts(level).unwrap();
                    let on_posts = on.recipient_posts(level).unwrap();
                    check(
                        (name, "retweet_source"),
                        &off_posts.retweet_sources_plan,
                        &on_posts.retweet_sources_plan,
                        reads_restrictions,
                    );
                }
                Judging::PostKind(_) => {
                    has_kinds = true;
                    kinds_restricted |= reads_restrictions;
                }
            }
        }
        if has_kinds {
            let off_plan = off.post_kinds_plan(level).unwrap();
            let on_plan = on.post_kinds_plan(level).unwrap();
            check((name, "post_kinds"), off_plan, on_plan, kinds_restricted);
        }
    }

    assert!(saw_full, "no level exercises full tweet_for_visibility");
    assert!(saw_core, "no level exercises tweet_for_visibility_core");
}

#[test]
fn each_plan_safety_label_query_matches_its_rules_and_metadata_reads() {
    use crate::hydration::HydrationPlan;
    use crate::rules::engine::compile_safety_label_queries;
    use crate::rules::safety_level::{Judging, QuoteEntries};
    use crate::rules::{Rpc, RuleEngine};

    let mut quoted_rules: Vec<&Rule> = Vec::new();
    for (_, rows) in SafetyLevel::QuotedTweetRules.judged_lists() {
        quoted_rules.extend(rows.into_iter().map(|row| row.rule));
    }
    let engine = RuleEngine::for_tests();
    let mut metadata_slots = 0usize;

    let mut check_plan = |level: SafetyLevel,
                          slot: (&'static str, &'static str),
                          plan: &HydrationPlan,
                          rules: &[&Rule]| {
        let (expected_tweet, expected_reacted) =
            compile_safety_label_queries(rules.iter().copied());
        if let Some(query) = plan.safety_label_query(Hydrator::TweetSafetyLabels) {
            assert_eq!(query, &expected_tweet, "{slot:?} tweet safety_labels");
            if query.metadata_trigger_mask() != 0 {
                assert!(
                    level.is_carried_by(Rpc::EvaluateTweets)
                        && !level.is_carried_by(Rpc::FilterTweets)
                        && !level.is_carried_by(Rpc::FilterSearch),
                    "{slot:?} requests Phase-2 label metadata on a presence-only RPC"
                );
                metadata_slots += 1;
            }
        } else {
            assert!(
                expected_tweet.label_types().is_empty(),
                "{slot:?} missing tweet query"
            );
        }

        if let Some(query) = plan.safety_label_query(Hydrator::ReactedToPostSafetyLabels) {
            assert_eq!(query, &expected_reacted, "{slot:?} reacted safety_labels");
            assert_eq!(
                query.metadata_trigger_mask(),
                0,
                "{slot:?} reacted_to_safety_labels must stay presence-only"
            );
        } else {
            assert!(
                expected_reacted.label_types().is_empty(),
                "{slot:?} missing reacted query"
            );
        }
    };

    for &level in SafetyLevel::VARIANTS {
        let name: &'static str = level.into();
        let has_quote_pass = matches!(
            level.spec().quote_entries(),
            QuoteEntries::JudgedWithQuotePass { .. }
        );
        let mut kind_rules = Vec::new();
        for (judging, rows) in level.judged_lists() {
            match judging {
                Judging::Level => {
                    let mut rules: Vec<&Rule> = rows.into_iter().map(|row| row.rule).collect();
                    if has_quote_pass {
                        rules.extend(&quoted_rules);
                    }
                    check_plan(level, (name, "level"), engine.plan(level), &rules);
                }
                Judging::RetweetSource => {
                    let rules: Vec<&Rule> = rows.into_iter().map(|row| row.rule).collect();
                    let posts = engine.recipient_posts(level).unwrap();
                    check_plan(
                        level,
                        (name, "retweet_source"),
                        &posts.retweet_sources_plan,
                        &rules,
                    );
                }
                Judging::PostKind(_) => kind_rules.extend(rows.into_iter().map(|row| row.rule)),
            }
        }
        if !kind_rules.is_empty() {
            check_plan(
                level,
                (name, "post_kinds"),
                engine.post_kinds_plan(level).unwrap(),
                &kind_rules,
            );
        }
    }

    assert_ne!(metadata_slots, 0);
}

#[test]
fn no_follows_demand_contains_always_unknown() {
    use crate::rules::RuleEngine;

    let engine = RuleEngine::for_tests();
    for &level in SafetyLevel::VARIANTS {
        let slots = [
            ("level", Some(engine.plan(level))),
            ("post_kinds", engine.post_kinds_plan(level)),
            (
                "retweet_source",
                engine
                    .recipient_posts(level)
                    .map(|posts| &posts.retweet_sources_plan),
            ),
        ];
        for (slot, plan) in slots {
            if let Some(plan) = plan
                && let Some(demand) = plan.follows_demand()
            {
                assert!(
                    !demand.has_always_unknown(),
                    "{level:?} ({slot}) follows_on_demand compiled an AlwaysUnknown clause: {demand}"
                );
            }
        }
    }
}

#[test]
fn split_rule_guard_guards_search_hrcj_reply_and_keyword_rules() {
    use super::compiled::RuleGuard;
    use crate::rules::search_rules::{
        HRCJ_GERMANY_UNDERAGE_NSFW_TWEET_DROP_NSFW_MEDIA, HRCJ_NSFW_AUTHOR_DROP_NSFW_MEDIA,
        SAFE_SEARCH_NSFW_HIGH_PRECISION_DROP_NSFW_MEDIA, SEARCH_BLACKLIST_TWEET_DROP_UNSPECIFIED,
        SEARCH_VIEWER_BLOCKS_AUTHOR_DROP,
    };
    use crate::rules::tweet_rules::{
        BRAZIL_ELECTION_LEGAL_DROP_UNDESIRABLE, EXCLUSIVE_REPLY_DROP_EXCLUSIVE_TWEET_LOGGED_OUT,
        MUTED_KEYWORD_DROP_UNSPECIFIED, MUTED_KEYWORD_HOME_TIMELINE_DROP_UNSPECIFIED,
        MUTED_KEYWORD_TWEET_REPLIES_INTERSTITIAL, RESTRICTED_KEYWORD_DROP_UNSPECIFIED,
    };

    let (req, cand, guard) = RuleGuard::compile(&SAFE_SEARCH_NSFW_HIGH_PRECISION_DROP_NSFW_MEDIA);
    assert_ne!(req.expected, 0);
    assert_ne!(cand.expected, 0);
    assert_ne!(cand.mask & !cand.expected, 0);
    assert!(guard.exact);

    let (req, cand, guard) = RuleGuard::compile(&SEARCH_VIEWER_BLOCKS_AUTHOR_DROP);
    assert_ne!(req.expected, 0);
    assert_ne!(req.mask & !req.expected, 0);
    assert_ne!(cand.expected, 0);
    assert!(guard.exact);

    let (req, _, guard) = RuleGuard::compile(&SEARCH_BLACKLIST_TWEET_DROP_UNSPECIFIED);
    assert_ne!(req.mask & !req.expected, 0);
    assert!(guard.exact);

    let (req, cand, _) = RuleGuard::compile(&HRCJ_NSFW_AUTHOR_DROP_NSFW_MEDIA);
    assert_ne!(req.expected, 0);
    assert_ne!(cand.expected, 0);

    let (req, _, _) = RuleGuard::compile(&HRCJ_GERMANY_UNDERAGE_NSFW_TWEET_DROP_NSFW_MEDIA);
    assert_eq!(req.expected.count_ones(), 2);

    let (req, _, guard) = RuleGuard::compile(&BRAZIL_ELECTION_LEGAL_DROP_UNDESIRABLE);
    assert_ne!(req.expected, 0);
    assert!(guard.exact);

    let (req, cand, guard) = RuleGuard::compile(&EXCLUSIVE_REPLY_DROP_EXCLUSIVE_TWEET_LOGGED_OUT);
    assert_ne!(req.expected, 0);
    assert_eq!(cand.expected.count_ones(), 2);
    assert!(guard.exact);

    for keyword_rule in [
        &MUTED_KEYWORD_DROP_UNSPECIFIED,
        &MUTED_KEYWORD_HOME_TIMELINE_DROP_UNSPECIFIED,
        &MUTED_KEYWORD_TWEET_REPLIES_INTERSTITIAL,
        &RESTRICTED_KEYWORD_DROP_UNSPECIFIED,
    ] {
        let (req, _, guard) = RuleGuard::compile(keyword_rule);
        assert_ne!(
            req.expected,
            0,
            "{} must be request-guarded by viewer keyword presence",
            keyword_rule.name()
        );
        assert!(!guard.exact);
    }
}
