use super::*;
use crate::clients::socialgraph_client::{EdgeDirection, EdgeFrom, EdgeQuery, Graph};
use crate::hydration::fetcher::FetcherId;
use crate::hydration::plan::Group;
use crate::hydration::sources::{control, found_user, Fault, InMemorySources, Source};
use crate::hydration::test_harness::{
    article_tweet, call_labels, exclusive_tweet, executor, flock_label, ids, HIDDEN, VIEWER,
};
use crate::hydration::{Hydrator, Hydrators, QuoteEntry, Relation, BEST_EFFORT_HYDRATION_TIMEOUT};
use crate::metrics::Endpoint;
use crate::models::{
    ArticleLifecycle, ClientCapability, ClientSwitch, Evaluation, Placement, RawCandidate,
    RequestFacts, RetweetMerge, SafetyLabelType, TweetFeatures, TweetId, Viewer, ViewerProfile,
};
use crate::rules::{RuleEngine, SafetyLevel};
use crate::scenario::{label_map, protected_user, raw, reaction_to, InRequestOrder};
use std::collections::{BTreeSet, HashSet};
use xai_core_entities::entities::{
    ConversationControlArm, GizmoduckAdvancedFilters, GizmoduckMuteSettings, GizmoduckMutedKeyword,
    GizmoduckUser, GizmoduckUserResult, Label, Labels, MuteOption, MuteSurface, PureCoreData,
    Safety, UniversalQualityFiltering,
};
use xai_x_thrift::user_labels::LabelValue;

#[tokio::test(start_paused = true)]
async fn a_best_effort_call_ends_at_its_ceiling_or_the_callers_budget_whichever_comes_first() {
    let ceiling = BEST_EFFORT_HYDRATION_TIMEOUT;
    for (remaining, ends_at) in [(ceiling * 2, ceiling), (ceiling / 2, ceiling / 2)] {
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .authors(&[10])
            .fault(Source::Flock, Fault::Hangs);
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        let started = tokio::time::Instant::now();
        let hydrated = xai_x_rpc::CallContext {
            deadline: Some(started + remaining),
        }
        .scope(scenario.hydrate(&[raw(1, None)]))
        .await;
        assert_eq!(started.elapsed(), ends_at, "{remaining:?}");
        assert!(hydrated.candidates[0]
            .failed
            .contains(Hydrator::BlockedByAuthor));
    }
}

fn sorted(mut calls: Vec<Source>) -> Vec<String> {
    let mut names: Vec<String> = calls.drain(..).map(|s| format!("{s:?}")).collect();
    names.sort();
    names
}

#[tokio::test]
async fn empty_key_sets_and_logged_out_viewers_send_no_call() {
    let raw = [raw(1, None)];
    let logged_out = InMemorySources::default().tweet(1, 10);
    let scenario = executor(logged_out, SafetyLevel::TimelineHomeHydration, None);
    let logged_out = scenario.sources();
    scenario.hydrate(&raw).await;
    assert_eq!(
        sorted(logged_out.calls()),
        [
            "GizmoduckAuthor",
            "SafetyLabels",
            "TesPureCoreData",
            "TesTweetForVisibility"
        ]
    );

    let logged_in = InMemorySources::default().tweet(1, 10);
    let scenario = executor(logged_in, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
    let logged_in = scenario.sources();
    scenario.hydrate(&raw).await;
    assert!(!logged_in.calls().contains(&Source::ViewerCountry));
    assert!(!logged_in.calls().contains(&Source::UserLocation));
    assert!(!logged_in.calls().contains(&Source::CommunityViewerRemoved));
    for source in [
        (Relation::ReactedTo, Source::SafetyLabels),
        (Relation::ReactedTo, Source::GizmoduckAuthor),
    ] {
        assert!(logged_in.keys(source).is_empty(), "{source:?}");
    }
    assert_eq!(
        logged_in.selects(),
        [vec![EdgeQuery {
            graph: Graph::Blocks,
            direction: EdgeDirection::Reverse,
            from: EdgeFrom::Viewer,
            destination_ids: vec![10],
        }]]
    );
}

#[test]
fn only_an_unverified_adult_or_no_stated_age_viewer_in_a_gated_country_is_prompted() {
    let viewer = |age, label, idv| Viewer::LoggedIn {
        id: VIEWER,
        profile: ViewerProfile {
            viewer_age: age,
            has_idv_premium: idv,
            ..ViewerProfile::default()
        },
        has_age_verified_18_label: label,
    };
    let adult = ViewerAge::Known(30);
    for (viewer, country, prompted) in [
        (
            viewer(adult, false, false),
            Some("gb"),
            Some(("gb", UnverifiedAge::Adult)),
        ),
        (
            viewer(ViewerAge::NotStated, false, false),
            Some("gb"),
            Some(("gb", UnverifiedAge::NotStated)),
        ),
        (viewer(ViewerAge::Known(15), false, false), Some("gb"), None),
        (viewer(ViewerAge::Unknown, false, false), Some("gb"), None),
        (Viewer::LoggedOut, Some("gb"), None),
        (viewer(adult, true, false), Some("gb"), None),
        (viewer(adult, false, true), Some("gb"), None),
        (viewer(adult, false, false), Some("ca"), None),
        (viewer(adult, false, false), None, None),
    ] {
        assert_eq!(
            age_verification_prompted(&viewer, country),
            prompted,
            "{viewer:?} {country:?}"
        );
    }
}

#[tokio::test]
async fn filter_all_calls_pure_core_only_and_keeps_the_request_side_viewer() {
    let sources = InMemorySources::default()
        .tweet(1, 10)
        .tweet_features(1, exclusive_tweet());
    let scenario = executor(sources, SafetyLevel::FilterAll, Some(VIEWER));
    let sources = scenario.sources();
    let hydrated = scenario.hydrate(&[raw(1, None)]).await;
    assert_eq!(sources.calls(), [Source::TesPureCoreData]);
    assert_eq!(
        hydrated.viewer_features.viewer,
        Viewer::LoggedIn {
            id: VIEWER,
            profile: ViewerProfile::default(),
            has_age_verified_18_label: false,
        }
    );
    assert_eq!(hydrated.viewer_features.facts.request_country(), Some("us"));
    assert_eq!(hydrated.candidates[0].author.id, 10);
    assert!(hydrated.safety_labels.is_empty());
    assert!(hydrated.failed_ids.is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_root_select_claiming_the_exclusive_selects_key_runs_to_the_exclusive_selects_ceiling() {
    let ms = Duration::from_millis;
    for (latency, ends_at, answered) in [(ms(500), ms(500), true), (ms(1500), ms(1000), false)] {
        let world = InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .authors(&[10, 20])
            .tweet_features(1, exclusive_tweet())
            .control(2, control(ConversationControlArm::Subscribers, 30, &[]))
            .edge(Graph::SuperFollows, VIEWER, 30)
            .fault(Source::TesTweetForVisibility, Fault::Delays(ms(1)))
            .key_latency(Source::Flock, 30, latency);
        let scenario = executor(world, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        let sources = scenario.sources();
        let started = tokio::time::Instant::now();
        let hydrated = scenario.hydrate(&[raw(1, None), raw(2, None)]).await;
        assert_eq!(started.elapsed(), ends_at, "{latency:?}");
        let super_follows_selects: Vec<Vec<EdgeQuery>> = sources
            .selects()
            .into_iter()
            .filter(|queries| queries.iter().any(|q| q.graph == Graph::SuperFollows))
            .collect();
        assert_eq!(
            super_follows_selects
                .iter()
                .map(|queries| queries.iter().map(|query| query.graph).collect::<Vec<_>>())
                .collect::<Vec<_>>(),
            [vec![
                Graph::Follows,
                Graph::SuperFollows,
                Graph::Follows,
                Graph::Blocks
            ]],
            "only the root select asks: {latency:?}"
        );
        assert_eq!(
            super_follows_selects
                .iter()
                .flatten()
                .filter(|query| query.graph == Graph::SuperFollows)
                .map(|query| query.destination_ids.as_slice())
                .collect::<Vec<_>>(),
            [&[30][..]],
            "{latency:?}"
        );
        let [exclusive, root] = &hydrated.candidates[..] else {
            panic!("two candidates");
        };
        assert_eq!(
            (
                exclusive.edges.contains(Hydrator::SuperFollowsExclusive),
                exclusive.edges.contains(Hydrator::SuperFollowsRoot),
                exclusive.failed.contains(Hydrator::SuperFollowsExclusive),
                root.edges.contains(Hydrator::SuperFollowsRoot),
                root.edges.contains(Hydrator::SuperFollowsExclusive),
                root.failed.contains(Hydrator::SuperFollowsRoot),
            ),
            (answered, false, !answered, answered, false, !answered),
            "{latency:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_root_select_claiming_no_super_follows_key_ends_at_its_own_ceiling() {
    let world = InMemorySources::default()
        .tweet(1, 10)
        .authors(&[10])
        .control(1, control(ConversationControlArm::Followers, 30, &[]))
        .key_latency(Source::Flock, 30, Duration::from_millis(500));
    let scenario = executor(world, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
    let started = tokio::time::Instant::now();
    let hydrated = scenario.hydrate(&[raw(1, None)]).await;
    assert_eq!(started.elapsed(), BEST_EFFORT_HYDRATION_TIMEOUT);
    assert!(hydrated.candidates[0]
        .failed
        .contains(Hydrator::ViewerFollowsRoot));
}

fn root_edges(sources: &InMemorySources) -> Vec<Vec<EdgeQuery>> {
    sources
        .selects()
        .into_iter()
        .filter(|queries| {
            queries.iter().any(|query| {
                query.graph == Graph::Follows && query.direction == EdgeDirection::Reverse
            })
        })
        .collect()
}

#[tokio::test]
async fn one_select_carries_every_root_edge_and_a_failure_fails_every_tweet_it_keyed() {
    use ConversationControlArm::{ByInvitation, Community, Followers, MyNetwork, Subscribers};
    let world = || {
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 10)
            .tweet(3, 10)
            .tweet(4, 10)
            .tweet(5, 10)
            .authors(&[10])
            .control(1, control(Community, 30, &[]))
            .control(2, control(MyNetwork, 30, &[]))
            .control(3, control(Subscribers, 40, &[]))
            .control(4, control(ByInvitation, 40, &[]))
            .control(5, control(Followers, 60, &[]))
            .edge(Graph::Follows, 30, VIEWER)
            .edge(Graph::SuperFollows, VIEWER, 40)
            .edge(Graph::Follows, VIEWER, 60)
    };
    let raw = [
        raw(1, None),
        raw(2, None),
        raw(3, None),
        raw(4, None),
        raw(5, None),
    ];
    let facts = |hydrated: &InRequestOrder| {
        hydrated
            .candidates
            .iter()
            .map(|c| {
                (
                    c.edges.contains(Hydrator::RootFollowsViewer),
                    c.edges.contains(Hydrator::SuperFollowsRoot),
                    c.edges.contains(Hydrator::ViewerFollowsRoot),
                )
            })
            .collect::<Vec<_>>()
    };

    let healthy = world();
    let scenario = executor(healthy, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
    let healthy = scenario.sources();
    let hydrated = scenario.hydrate(&raw).await;
    assert_eq!(
        root_edges(healthy),
        [vec![
            EdgeQuery {
                graph: Graph::Follows,
                direction: EdgeDirection::Reverse,
                from: EdgeFrom::Viewer,
                destination_ids: vec![30],
            },
            EdgeQuery {
                graph: Graph::SuperFollows,
                direction: EdgeDirection::Forward,
                from: EdgeFrom::Viewer,
                destination_ids: vec![40],
            },
            EdgeQuery {
                graph: Graph::Follows,
                direction: EdgeDirection::Forward,
                from: EdgeFrom::Viewer,
                destination_ids: vec![60],
            },
            EdgeQuery {
                graph: Graph::Blocks,
                direction: EdgeDirection::Reverse,
                from: EdgeFrom::Viewer,
                destination_ids: vec![30, 40, 60],
            },
        ]]
    );
    assert_eq!(
        facts(&hydrated),
        [
            (true, false, false),
            (true, false, false),
            (false, true, false),
            (false, false, false),
            (false, false, true),
        ]
    );
    assert!(hydrated.failed_ids.is_empty());

    let failed = world().fail_graph(Graph::SuperFollows);
    let hydrated = executor(failed, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
        .hydrate(&raw)
        .await;
    assert_eq!(facts(&hydrated), [(false, false, false); 5]);
    assert_eq!(hydrated.failed_ids, ids(&[1, 2, 3, 5]));

    let logged_out = world();
    let scenario = executor(logged_out, SafetyLevel::TimelineHomeHydration, None);
    let logged_out = scenario.sources();
    let hydrated = scenario.hydrate(&raw).await;
    assert!(root_edges(logged_out).is_empty());
    assert_eq!(facts(&hydrated), [(false, false, false); 5]);
    assert!(hydrated.failed_ids.is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_timed_out_root_edge_call_fails_its_nodes_but_leaves_the_post_complete_whichever_input_lands_first(
) {
    let level = SafetyLevel::TimelineHomeHydration;
    for delayed in [Source::TesConversationControl, Source::TesPureCoreData] {
        let sources = InMemorySources::default()
            .tweet(1, 10)
            .authors(&[10])
            .control(1, control(ConversationControlArm::Subscribers, 40, &[]))
            .edge(Graph::SuperFollows, VIEWER, 40)
            .fault(delayed, Fault::Delays(BEST_EFFORT_HYDRATION_TIMEOUT / 2))
            .hang_graph(Graph::SuperFollows);
        let hydrated = executor(sources, level, Some(VIEWER))
            .hydrate(&[raw(1, None)])
            .await;
        assert_eq!(
            hydrated.candidates[0].failed,
            Hydrators::of(Hydrator::SuperFollowsRoot),
            "{delayed:?} lands last"
        );
        let engine = RuleEngine::for_tests();
        let evaluation = engine.evaluate(
            level,
            &hydrated.viewer_features,
            &hydrated.candidates[0],
            Placement::Standalone,
        );
        assert!(matches!(evaluation, Evaluation::Complete { .. }));
    }
}

#[tokio::test(start_paused = true)]
async fn a_reaction_posts_reacted_to_lookups_decide_it_when_its_pure_core_lands_last() {
    use crate::rules::fixtures::{blurred, dropped};
    use xai_visibility_filtering::models::FilteredReason;
    use xai_x_thrift::action::InterstitialReason;
    let world = || {
        InMemorySources::default()
            .tweet(1, 10)
            .tweet_features(1, reaction_to(7, 70))
            .key_latency(
                Source::TesPureCoreData,
                1,
                BEST_EFFORT_HYDRATION_TIMEOUT / 10,
            )
            .authors(&[10, 70])
    };
    let rows = [
        (
            "reacted-to author protected",
            world().user(70, protected_user(70)),
            Evaluation::complete(dropped(
                FilteredReason::AuthorIsProtected,
                "protected_original_author/drop",
            )),
        ),
        (
            "reacted-to post labelled nsfw high precision",
            world().labels(7, label_map(SafetyLabelType::NSFW_HIGH_PRECISION)),
            Evaluation::complete(blurred(
                InterstitialReason::Sensitive(true),
                "original_tweet_adult_media_propagation/blur/sensitive",
            )),
        ),
        (
            "reacted-to post labelled gore high precision",
            world().labels(
                7,
                label_map(SafetyLabelType::GORE_AND_VIOLENCE_HIGH_PRECISION),
            ),
            Evaluation::complete(blurred(
                InterstitialReason::Violence(true),
                "original_tweet_gore_media_propagation/blur/violence",
            )),
        ),
    ];
    for (name, sources, expected) in rows {
        let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged);
        let evaluations = scenario.evaluate(&[raw(1, None)]).await.evaluations();
        assert_eq!(evaluations, [expected], "{name}");
        let sources = scenario.sources();
        assert_eq!(
            sources.keys((Relation::ReactedTo, Source::SafetyLabels)),
            [vec![7]],
            "{name}"
        );
        assert_eq!(
            sources.keys((Relation::ReactedTo, Source::GizmoduckAuthor)),
            [vec![70]],
            "{name}"
        );
    }
}

fn every_source_world() -> InMemorySources {
    use ConversationControlArm::{Co, Community, MyNetwork};
    InMemorySources::default()
        .pure_core(
            1,
            PureCoreData {
                author_id: 10,
                conversation_id: Some(100),
                in_reply_to_tweet_id: Some(100),
                in_reply_to_user_id: Some(30),
                ..Default::default()
            },
        )
        .tweet(2, 20)
        .tweet_features(1, exclusive_tweet())
        .control(1, control(Community, 30, &[]))
        .control(2, control(Co, 30, &["us"]))
        .tweet(3, 20)
        .tweet_features(
            3,
            TweetFeatures {
                article_id: article_tweet(70).article_id,
                nsfw: crate::models::NsfwFeature {
                    user: true,
                    admin: false,
                },
                trusted_friends_list_id: Some(7),
                narrowcast_place_id: Some(0xa000_0000_0000_0001),
                ..Default::default()
            },
        )
        .community_post(3, 500)
        .community_moderation(3, HIDDEN)
        .control(3, control(MyNetwork, 40, &[]))
        .lifecycle(70, ArticleLifecycle::Published)
        .pure_core(
            4,
            PureCoreData {
                author_id: 20,
                conversation_id: Some(400),
                in_reply_to_tweet_id: Some(401),
                ..Default::default()
            },
        )
        .tweet(400, 41)
        .tweet_features(2, reaction_to(200, 42))
        .authors(&[10, 42])
        .user(20, protected_user(20))
}

fn call_label(group: &Group) -> String {
    if group.fetcher.source == Source::Flock {
        match group.label().1 {
            "conversation_root_author_blocked_by" => "Flock blocks(root)".to_owned(),
            "quote_follow_edges" => "Flock pair:follows".to_owned(),
            _ => flock_label(group.edges().iter().map(|&(_, graph, ..)| graph)),
        }
    } else {
        format!("{:?}", group.fetcher)
    }
}

fn supplied_by<'p>(plan: &'p HydrationPlan, landed: &'p Group) -> Vec<&'p Group> {
    plan.groups()
        .filter(|group| {
            group
                .input
                .is_some_and(|input| landed.nodes.contains(input))
        })
        .collect()
}

fn closure_under<'p>(
    start: &[&'p Group],
    step: impl Fn(&'p Group) -> Vec<&'p Group>,
) -> BTreeSet<String> {
    let mut seen: HashSet<usize> = HashSet::new();
    let mut reached = BTreeSet::new();
    let mut landed = start.to_vec();
    while let Some(group) = landed.pop() {
        for next in step(group) {
            if seen.insert(next.position) {
                reached.insert(call_label(next));
                landed.push(next);
            }
        }
    }
    reached
}

#[tokio::test(start_paused = true)]
async fn a_hung_source_delays_only_the_calls_waiting_on_it() {
    use SafetyLevel::{TimelineHome, TimelineHomeHydration};
    let raw = [
        raw(1, None),
        raw(2, None),
        raw(3, None),
        raw(4, None),
        raw(5, None),
    ];
    let engine = RuleEngine::for_tests();
    let merged = |sources, level| {
        executor(sources, level, Some(VIEWER))
            .retweet_merge(RetweetMerge::Merged)
            .quotes(vec![
                QuoteEntry {
                    inner: TweetId(2),
                    outer: TweetId(1),
                },
                QuoteEntry {
                    inner: TweetId(5),
                    outer: TweetId(1),
                },
            ])
    };
    for level in [TimelineHome, TimelineHomeHydration] {
        let healthy = every_source_world();
        let scenario = merged(healthy, level);
        let healthy = scenario.sources();
        scenario.hydrate(&raw).await;
        let every_call = call_labels(healthy);
        let plan = engine.plan(level);
        let labels: BTreeSet<String> = plan.groups().map(call_label).collect();
        assert_eq!(labels.len(), plan.groups().count(), "{level:?}: {labels:?}");
        assert!(every_call.iter().eq(&labels), "{level:?}: {every_call:?}");
        let planned =
            FetcherId::all().filter(|&source| plan.groups().any(|group| group.fetcher == source));
        for hung in planned {
            let hung_calls: Vec<&Group> = plan
                .groups()
                .filter(|group| group.fetcher == hung)
                .collect();
            let ceiling = hung_calls
                .iter()
                .map(|group| {
                    plan.call_deadline(group, group.edges().iter().map(|&(edge, ..)| edge))
                })
                .max()
                .unwrap();
            let after_it = closure_under(&hung_calls, |landed| supplied_by(plan, landed));
            let reading_it = closure_under(&hung_calls, |landed| plan.readers(landed).collect());
            let sources = every_source_world().fault(hung, Fault::Hangs);
            let started = tokio::time::Instant::now();
            let scenario = merged(sources, level);
            let sources = scenario.sources();
            let hydration = scenario.hydrate(&raw);
            tokio::pin!(hydration);
            let early =
                tokio::time::timeout(BEST_EFFORT_HYDRATION_TIMEOUT / 2, &mut hydration).await;
            assert!(early.is_err(), "{level:?} {hung:?}");
            let mut waiting = every_call.clone();
            for call in call_labels(sources) {
                let planned = waiting.iter().position(|planned| *planned == call);
                let planned =
                    planned.unwrap_or_else(|| panic!("{level:?} {hung:?} sent unplanned {call}"));
                waiting.remove(planned);
            }
            hydration.await;
            assert_eq!(started.elapsed(), ceiling, "{level:?} {hung:?} ends");
            let waiting: BTreeSet<String> = waiting.into_iter().collect();
            assert!(
                after_it.is_subset(&waiting),
                "{level:?} {hung:?}: a call after the hung source sent; waiting {waiting:?}"
            );
            assert!(
                reading_it.is_superset(&waiting),
                "{level:?} {hung:?}: a call that reads nothing from the hung source waited; waiting {waiting:?}"
            );
            for input in plan
                .groups()
                .filter(|group| waiting.contains(&call_label(group)))
            {
                for next in supplied_by(plan, input) {
                    assert!(
                        waiting.contains(&call_label(next)),
                        "{level:?} {hung:?}: {} sent before {} landed its input",
                        call_label(next),
                        call_label(input)
                    );
                }
            }
        }
    }
}

fn labeled_user(id: u64, label: LabelValue) -> GizmoduckUserResult {
    let mut result = found_user(id);
    result.user.as_mut().unwrap().labels = Labels {
        labels: vec![Label {
            label_value: label.0,
            created_at_msec: 0,
        }],
    };
    result
}

fn raw_ids(ids: &[u64]) -> Vec<RawCandidate> {
    ids.iter().map(|&id| raw(id, None)).collect()
}

const fn quote_entry(inner: u64, outer: u64) -> QuoteEntry {
    QuoteEntry {
        inner: TweetId(inner),
        outer: TweetId(outer),
    }
}

async fn hydrate_quotes(
    engine: &RuleEngine,
    sources: &InMemorySources,
    level: SafetyLevel,
    client: ClientCapability,
    rows: Vec<RawCandidate>,
    quotes: Vec<QuoteEntry>,
) -> Hydration {
    let caches = FallbackCaches::default();
    let metrics = Metrics::none().request(Endpoint::EvaluateTweets, RequestLevel::Named(level));
    let request = HydrationRequest::new(
        RequestFacts::logged_in(VIEWER).with_client(client),
        rows,
        RetweetMerge::Unmerged,
        &caches,
        &metrics,
    )
    .with_quotes(quotes);
    engine.plan(level).hydrate(sources, request).await
}

fn follows_fwd_dests(sources: &InMemorySources) -> Vec<u64> {
    let mut dests: Vec<u64> = sources
        .selects()
        .into_iter()
        .flatten()
        .filter(|q| {
            q.graph == Graph::Follows
                && q.direction == EdgeDirection::Forward
                && q.from == EdgeFrom::Viewer
        })
        .flat_map(|q| q.destination_ids)
        .collect();
    dests.sort_unstable();
    dests
}

#[tokio::test]
async fn demand_driven_follows_skips_unneeded_lookups_across_post_levels_and_fetches_when_triggered(
) {
    use SafetyLevel::{
        ImmersiveExpandedRecommendations, QuotedTweetRules, TimelineHome, TimelineHomeHydration,
        TimelineHomePromotedHydration, TimelineHomeRecommendations,
    };

    let fosnr = ClientCapability::DEFAULT.with(ClientSwitch::FosnrRules);

    let rec_sources = || {
        InMemorySources::default()
            .tweet(1, 10)
            .tweet(2, 20)
            .tweet(3, 30)
            .tweet(4, 40)
            .tweet(5, 51)
            .authors(&[10, 40, 51])
            .user(20, protected_user(20))
            .user(30, labeled_user(30, LabelValue::ABUSIVE_HIGH_RECALL))
            .labels(4, label_map(SafetyLabelType::DO_NOT_AMPLIFY))
            .labels(5, label_map(SafetyLabelType::MALICIOUS_URL))
    };
    struct Case<'a> {
        level: SafetyLevel,
        sources: InMemorySources,
        client: ClientCapability,
        quotes: Vec<QuoteEntry>,
        ids: &'a [u64],
        expected: &'a [u64],
    }
    let cases = [
        Case {
            level: TimelineHome,
            sources: InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .tweet(3, VIEWER)
                .authors(&[10])
                .user(20, protected_user(20))
                .user(VIEWER, protected_user(VIEWER)),
            client: ClientCapability::DEFAULT,
            quotes: vec![],
            ids: &[1, 2, 3],
            expected: &[20],
        },
        Case {
            level: TimelineHomeRecommendations,
            sources: rec_sources(),
            client: ClientCapability::DEFAULT,
            quotes: vec![],
            ids: &[1, 2, 3, 4, 5],
            expected: &[20, 30, 40, 51],
        },
        Case {
            level: ImmersiveExpandedRecommendations,
            sources: rec_sources(),
            client: ClientCapability::DEFAULT,
            quotes: vec![],
            ids: &[1, 2, 3, 4, 5],
            expected: &[20, 30, 40, 51],
        },
        Case {
            level: TimelineHomeHydration,
            sources: InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .tweet(3, 30)
                .tweet(4, 40)
                .tweet(5, 51)
                .authors(&[10, 30, 40, 51])
                .user(20, protected_user(20))
                .labels(3, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS))
                .edge(Graph::Mutes, VIEWER, 51),
            client: fosnr,
            quotes: vec![quote_entry(5, 4)],
            ids: &[1, 2, 3, 4, 5],
            expected: &[20, 30, 51],
        },
        Case {
            level: TimelineHomePromotedHydration,
            sources: InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .user(10, protected_user(10))
                .authors(&[20])
                .labels(2, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS)),
            client: fosnr,
            quotes: vec![],
            ids: &[1, 2],
            expected: &[20],
        },
        Case {
            level: QuotedTweetRules,
            sources: InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .tweet(3, 30)
                .authors(&[10, 20, 30])
                .edge(Graph::Mutes, VIEWER, 20),
            client: ClientCapability::DEFAULT,
            quotes: vec![quote_entry(2, 1), quote_entry(3, 1)],
            ids: &[2, 3],
            expected: &[20],
        },
    ];
    for case in cases {
        let scenario = executor(case.sources, case.level, Some(VIEWER))
            .client(case.client)
            .quotes(case.quotes);
        let sources = scenario.sources();
        let hydrated = scenario.hydrate(&raw_ids(case.ids)).await;
        assert_eq!(
            follows_fwd_dests(sources),
            case.expected,
            "{:?}",
            case.level
        );
        assert!(
            hydrated.candidates.iter().all(|c| c.failed.is_empty()),
            "{:?}",
            case.level
        );
    }

    let l124_label_fail = executor(
        InMemorySources::default()
            .tweet(1, 10)
            .authors(&[10])
            .fault(Source::SafetyLabels, Fault::Fails),
        TimelineHomePromotedHydration,
        Some(VIEWER),
    )
    .client(fosnr);
    let hydrated = l124_label_fail.hydrate(&raw_ids(&[1])).await;
    assert_eq!(
        hydrated.candidates[0].failed,
        Hydrators::of(Hydrator::TweetSafetyLabels)
    );

    let engine = RuleEngine::for_tests();
    let quote = quote_entry(2, 1);
    let sources = InMemorySources::default()
        .tweet(1, 10)
        .tweet(2, 20)
        .authors(&[10, 20])
        .fail_graph(Graph::Mutes);
    let hydrated = hydrate_quotes(
        &engine,
        &sources,
        TimelineHomeHydration,
        ClientCapability::DEFAULT,
        raw_ids(&[1, 2]),
        vec![quote],
    )
    .await;
    assert_eq!(
        hydrated
            .quoted_author(quote, Hydrators::all())
            .unwrap()
            .unwrap()
            .failed,
        Hydrators::of(Hydrator::Blocks)
            .with(Hydrator::Mutes)
            .with(Hydrator::AuthorBlocksOuterAuthor)
    );
}

#[tokio::test(start_paused = true)]
async fn demand_driven_follows_gates_on_viewer_muted_keywords_for_explore_and_conversation_reply() {
    use SafetyLevel::{ConversationReply, ExploreNsfwRecommendations};

    let viewer_with_keywords = |keywords: Vec<GizmoduckMutedKeyword>| GizmoduckUser {
        mute_settings: Some(GizmoduckMuteSettings {
            muted_keywords: keywords,
            advanced_notification_filters: GizmoduckAdvancedFilters::default(),
        }),
        ..Default::default()
    };
    let keyword = |surface: MuteSurface, exclude_followed: bool| GizmoduckMutedKeyword {
        id: 1,
        keyword: "spoiler".to_owned(),
        mute_surfaces: vec![surface],
        mute_options: exclude_followed
            .then_some(MuteOption::ExcludeFollowingAccounts)
            .into_iter()
            .collect(),
    };

    let cases: [(&str, SafetyLevel, Vec<GizmoduckMutedKeyword>, &[u64]); 7] = [
        (
            "explore_no_muted_keywords",
            ExploreNsfwRecommendations,
            vec![],
            &[],
        ),
        (
            "explore_home_timeline_only_muted_keyword",
            ExploreNsfwRecommendations,
            vec![keyword(MuteSurface::HomeTimeline, false)],
            &[],
        ),
        (
            "explore_notifications_from_anyone_only",
            ExploreNsfwRecommendations,
            vec![keyword(MuteSurface::Notifications, false)],
            &[],
        ),
        (
            "explore_notifications_excluding_followed",
            ExploreNsfwRecommendations,
            vec![keyword(MuteSurface::Notifications, true)],
            &[10],
        ),
        (
            "conversation_reply_no_muted_keywords",
            ConversationReply,
            vec![],
            &[],
        ),
        (
            "conversation_reply_from_anyone_only",
            ConversationReply,
            vec![keyword(MuteSurface::TweetReplies, false)],
            &[],
        ),
        (
            "conversation_reply_excluding_followed",
            ConversationReply,
            vec![keyword(MuteSurface::TweetReplies, true)],
            &[10],
        ),
    ];

    let delay = BEST_EFFORT_HYDRATION_TIMEOUT / 10;
    for (name, level, keywords, expected_dests) in cases {
        for delayed in [
            None,
            Some(Source::TesPureCoreData),
            Some(Source::GizmoduckViewer),
        ] {
            let mut sources = InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, VIEWER)
                .authors(&[10, VIEWER])
                .viewer(VIEWER, viewer_with_keywords(keywords.clone()))
                .edge(Graph::Follows, VIEWER, 10);
            if let Some(source) = delayed {
                sources = sources.fault(source, Fault::Delays(delay));
            }
            let scenario = executor(sources, level, Some(VIEWER));
            let sources = scenario.sources();
            let hydrated = scenario.hydrate(&raw_ids(&[1, 2])).await;
            assert_eq!(
                follows_fwd_dests(sources),
                expected_dests,
                "{name} delaying {delayed:?}"
            );
            assert!(
                hydrated.candidates.iter().all(|c| c.failed.is_empty()),
                "{name} delaying {delayed:?}"
            );
            assert_eq!(
                hydrated.candidates[0].edges.contains(Hydrator::Follows),
                !expected_dests.is_empty(),
                "{name} non-author follows edge delaying {delayed:?}"
            );
            assert!(
                !hydrated.candidates[1].edges.contains(Hydrator::Follows),
                "{name} self-author skips follows delaying {delayed:?}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn demand_driven_edges_hydrate_identically_whichever_input_lands_last() {
    use SafetyLevel::{
        NotificationsWriterV2, QuotedTweetRules, TimelineHomeHydration, TimelineHomeRecommendations,
    };

    let delay = BEST_EFFORT_HYDRATION_TIMEOUT / 10;
    let with_delay = |sources: InMemorySources, delayed: Option<Source>| match delayed {
        Some(source) => sources.fault(source, Fault::Delays(delay)),
        None => sources,
    };
    let engine = RuleEngine::for_tests();

    let l82_quotes = [quote_entry(5, 4), quote_entry(6, 7), quote_entry(8, 9)];
    for delayed in [
        None,
        Some(Source::TesPureCoreData),
        Some(Source::GizmoduckAuthor),
        Some(Source::SafetyLabels),
        Some(Source::Flock),
        Some(Source::TesQuotedTweet),
    ] {
        let sources = with_delay(
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .tweet(3, 30)
                .tweet(4, 40)
                .tweet(5, 51)
                .tweet(7, 70)
                .tweet(9, 90)
                .quote(7, 6, 60)
                .quote(9, 8, 80)
                .authors(&[10, 30, 40, 51, 70, 80, 90])
                .user(20, protected_user(20))
                .user(60, protected_user(60))
                .labels(3, label_map(SafetyLabelType::FOSNR_ABUSE_INSULTS))
                .edge(Graph::Mutes, VIEWER, 51)
                .edge(Graph::Mutes, VIEWER, 80)
                .edge(Graph::Follows, VIEWER, 20)
                .edge(Graph::Follows, VIEWER, 30)
                .edge(Graph::Follows, VIEWER, 51)
                .edge(Graph::Follows, VIEWER, 60)
                .edge(Graph::Follows, VIEWER, 80),
            delayed,
        );
        let hydrated = hydrate_quotes(
            &engine,
            &sources,
            TimelineHomeHydration,
            ClientCapability::DEFAULT.with(ClientSwitch::FosnrRules),
            raw_ids(&[1, 2, 3, 4, 5, 6, 7, 8, 9]),
            l82_quotes.to_vec(),
        )
        .await;
        let follows = [1, 2, 3, 4, 5, 7, 9].map(|id| {
            let c = hydrated.tweets[&TweetId(id)].candidate().unwrap();
            assert!(c.failed.is_empty(), "{delayed:?} tweet {id}");
            c.edges.contains(Hydrator::Follows)
        });
        assert_eq!(
            follows,
            [false, true, true, false, true, false, false],
            "level 82 delaying {delayed:?}"
        );
        for quote in l82_quotes {
            let q = hydrated
                .quoted_author(quote, Hydrators::all())
                .unwrap()
                .unwrap();
            assert!(
                q.edges.contains(Hydrator::Follows) && q.failed.is_empty(),
                "level 82 {quote:?} {delayed:?}"
            );
        }
    }

    let l65_quotes = [
        (quote_entry(2, 1), true),
        (quote_entry(3, 1), false),
        (quote_entry(5, 4), true),
    ];
    for delayed in [
        None,
        Some(Source::TesPureCoreData),
        Some(Source::Flock),
        Some(Source::TesQuotedTweet),
    ] {
        let sources = with_delay(
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .tweet(3, 30)
                .tweet(4, 40)
                .quote(4, 5, 51)
                .authors(&[10, 20, 30, 40, 51])
                .edge(Graph::Mutes, VIEWER, 20)
                .edge(Graph::Mutes, VIEWER, 51)
                .edge(Graph::Follows, VIEWER, 20)
                .edge(Graph::Follows, VIEWER, 51),
            delayed,
        );
        let hydrated = hydrate_quotes(
            &engine,
            &sources,
            QuotedTweetRules,
            ClientCapability::DEFAULT,
            raw_ids(&[2, 3, 5]),
            l65_quotes.iter().map(|&(q, _)| q).collect(),
        )
        .await;
        for (quote, expected) in l65_quotes {
            let q = hydrated
                .quoted_author(quote, Hydrators::all())
                .unwrap()
                .unwrap();
            assert_eq!(
                q.edges.contains(Hydrator::Follows),
                expected,
                "level 65 {quote:?} {delayed:?}"
            );
            assert!(q.failed.is_empty(), "level 65 {quote:?} {delayed:?}");
        }
    }

    for delayed in [
        None,
        Some(Source::TesPureCoreData),
        Some(Source::GizmoduckAuthor),
        Some(Source::SafetyLabels),
    ] {
        let sources = with_delay(
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 20)
                .tweet(3, 30)
                .tweet(4, 40)
                .authors(&[10, 40])
                .user(20, protected_user(20))
                .user(30, labeled_user(30, LabelValue::ABUSIVE_HIGH_RECALL))
                .labels(4, label_map(SafetyLabelType::DO_NOT_AMPLIFY))
                .edge(Graph::Follows, VIEWER, 20)
                .edge(Graph::Follows, VIEWER, 30)
                .edge(Graph::Follows, VIEWER, 40),
            delayed,
        );
        let hydrated = executor(sources, TimelineHomeRecommendations, Some(VIEWER))
            .hydrate(&raw_ids(&[1, 2, 3, 4]))
            .await;
        assert_eq!(
            hydrated
                .candidates
                .iter()
                .map(|c| c.edges.contains(Hydrator::Follows))
                .collect::<Vec<_>>(),
            [false, true, true, true],
            "recommendations delaying {delayed:?}"
        );
        assert!(
            hydrated.candidates.iter().all(|c| c.failed.is_empty()),
            "{delayed:?}"
        );
    }

    let uqf_and_filter_viewer = GizmoduckUser {
        safety: Safety {
            universal_quality_filtering: UniversalQualityFiltering::Enabled,
            ..Default::default()
        },
        mute_settings: Some(GizmoduckMuteSettings {
            muted_keywords: vec![],
            advanced_notification_filters: GizmoduckAdvancedFilters {
                filter_not_followed_by: true,
                ..Default::default()
            },
        }),
        ..Default::default()
    };
    let rt_plan = &engine
        .recipient_posts(NotificationsWriterV2)
        .unwrap()
        .retweet_sources_plan;
    let actor_posts_plan = engine.post_kinds_plan(NotificationsWriterV2).unwrap();
    let notif_cases: [(&HydrationPlan, Hydrator, &[Option<Source>], bool); 2] = [
        (
            rt_plan,
            Hydrator::Follows,
            &[
                None,
                Some(Source::TesPureCoreData),
                Some(Source::GizmoduckViewer),
                Some(Source::SafetyLabels),
            ],
            true,
        ),
        (
            actor_posts_plan,
            Hydrator::AuthorFollowsViewer,
            &[
                None,
                Some(Source::TesPureCoreData),
                Some(Source::GizmoduckViewer),
            ],
            false,
        ),
    ];
    for (plan, edge, delays, forward_with_label) in notif_cases {
        for &delayed in delays {
            let mut sources = InMemorySources::default()
                .tweet(1, 10)
                .authors(&[10])
                .viewer(VIEWER, uqf_and_filter_viewer.clone());
            sources = if forward_with_label {
                sources.labels(1, label_map(SafetyLabelType::ABUSIVE)).edge(
                    Graph::Follows,
                    VIEWER,
                    10,
                )
            } else {
                sources.edge(Graph::Follows, 10, VIEWER)
            };
            let hydrated = executor(
                with_delay(sources, delayed),
                NotificationsWriterV2,
                Some(VIEWER),
            )
            .hydrate_with_plan(plan, &raw_ids(&[1]))
            .await;
            assert!(
                hydrated.candidates[0].edges.contains(edge),
                "{edge:?} {delayed:?}"
            );
            assert!(
                hydrated.candidates[0].failed.is_empty(),
                "{edge:?} {delayed:?}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn self_author_invited_retweet_and_non_reply_controls_skip_no_op_lookups() {
    use xai_core_entities::entities::ConversationControl;
    use ConversationControlArm::{Co, Community, Followers, MyNetwork, Subscribers};

    let invited = |arm, root| ConversationControl {
        arm,
        conversation_tweet_author_id: root,
        invited_user_ids: vec![VIEWER],
        invite_via_mention: None,
        allowed_country_codes: if arm == Co {
            vec!["us".to_owned()]
        } else {
            Vec::new()
        },
    };
    let sources = InMemorySources::default()
        .tweet(1, VIEWER)
        .tweet_features(
            1,
            TweetFeatures {
                exclusive_conversation_author_id: Some(VIEWER),
                trusted_friends_list_id: Some(77),
                narrowcast_place_id: Some(0x1234),
                ..Default::default()
            },
        )
        .control(1, control(MyNetwork, VIEWER, &[]))
        .tweet(2, 10)
        .tweet_features(
            2,
            TweetFeatures {
                narrowcast_place_id: Some(0x5678),
                ..Default::default()
            },
        )
        .control(2, invited(Co, 30))
        .tweet(3, 10)
        .control(3, invited(Community, 31))
        .tweet(4, 10)
        .control(4, invited(Followers, 32))
        .tweet(5, 10)
        .control(5, invited(Subscribers, 33))
        .retweet(6, 10, 7, Some(20))
        .control(6, control(Community, 34, &[]))
        .tweet(7, 20)
        .authors(&[VIEWER, 10, 20])
        .fault(
            Source::TesConversationControl,
            Fault::Delays(Duration::from_millis(1)),
        )
        .fault(
            Source::TesTweetForVisibility,
            Fault::Delays(Duration::from_millis(2)),
        );

    let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
    let sources = scenario.sources();
    let hydrated = scenario
        .hydrate(&[1, 2, 3, 4, 5, 6].map(|id| raw(id, None)))
        .await;

    assert!(hydrated.failed_ids.is_empty());
    assert!(sources.keys(Source::TrustedFriends).is_empty());
    assert!(sources.keys(Source::ViewerCountry).is_empty());
    assert!(sources.keys(Source::Wingman).is_empty());
    assert!(sources.keys(Source::UserLocation).is_empty());
    assert_eq!(
        sources.selects(),
        [vec![EdgeQuery::reverse(Graph::Blocks, vec![10])]]
    );
}
