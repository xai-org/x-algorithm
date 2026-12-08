use super::world::{
    evaluate_tweets_levels, post_levels, proto_level_for, thrift_level_for, SwappableSources,
    WorldSpec,
};
use super::{check_async_prop, shrink_vec, Rng, Shrink};
use crate::evaluate_tweets::EvaluateTweetsEndpoint;
use crate::filter_notifications::FilterNotificationsEndpoint;
use crate::filter_tweets::FilterTweetsEndpoint;
use crate::hydration::fallback_cache::FallbackCaches;
use crate::hydration::{author_fallback_cache, tweet_fallback_cache};
use crate::metrics::{Endpoint, Metrics, RequestLevel};
use crate::models::{
    Evaluation, PlacedCandidate, Placement, RawCandidate, RequestViewer, RetweetMerge, TweetId,
};
use crate::params::ClientSwitches;
use crate::post_evaluator::PostEvaluator;
use crate::rules::{NoTrace, RuleEngine, SafetyLevel};
use crate::scenario::tweet_data;
use std::sync::Arc;
use tonic::Request;
use vf_pb::tweet_evaluation::Outcome;
use xai_visibility_filtering_proto as vf_pb;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchItem {
    tweet_id: u64,
    outer_tweet_id: Option<u64>,
}

#[derive(Clone, Debug)]
struct BatchCase {
    world: WorldSpec,
    level: SafetyLevel,
    items: Vec<BatchItem>,
    perm_seed: u64,
}

impl BatchCase {
    fn generate(
        rng: &mut Rng,
        levels: &[SafetyLevel],
        with_faults: bool,
        with_quotes: bool,
    ) -> Self {
        Self::generate_with(rng, levels, with_faults, with_quotes, false)
    }

    fn generate_consistent(
        rng: &mut Rng,
        levels: &[SafetyLevel],
        with_faults: bool,
        with_quotes: bool,
    ) -> Self {
        Self::generate_with(rng, levels, with_faults, with_quotes, true)
    }

    fn generate_with(
        rng: &mut Rng,
        levels: &[SafetyLevel],
        with_faults: bool,
        with_quotes: bool,
        consistent: bool,
    ) -> Self {
        let world = if consistent {
            WorldSpec::generate_consistent(rng, with_faults)
        } else {
            WorldSpec::generate(rng, with_faults)
        };
        let level = *rng.choose(levels);
        let mut pool = world.tweet_ids();
        pool.push(99);
        let len = rng.range_usize(2, 7);
        let mut items = Vec::with_capacity(len);
        for _ in 0..len {
            let tweet_id = *rng.choose(&pool);
            let outer_tweet_id = if with_quotes && rng.weighted(1, 3) {
                Some(*rng.choose(&pool))
            } else {
                None
            };
            items.push(BatchItem {
                tweet_id,
                outer_tweet_id,
            });
        }
        Self {
            world,
            level,
            items,
            perm_seed: rng.next_u64(),
        }
    }

    fn permutation(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.items.len()).collect();
        let mut rng = Rng::new(self.perm_seed);
        rng.shuffle(&mut idx);
        idx
    }
}

impl Shrink for BatchCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for items in shrink_vec(&self.items, 2) {
            out.push(Self {
                items,
                ..self.clone()
            });
        }
        for i in 0..self.items.len() {
            if self.items[i].outer_tweet_id.is_some() {
                let mut items = self.items.clone();
                items[i].outer_tweet_id = None;
                out.push(Self {
                    items,
                    ..self.clone()
                });
            }
        }
        for world in self.world.shrink() {
            out.push(Self {
                world,
                ..self.clone()
            });
        }
        out
    }
}

struct BatchHarness {
    sources: Arc<SwappableSources>,
    switches: ClientSwitches,
    evaluate_tweets: EvaluateTweetsEndpoint,
    filter_tweets: FilterTweetsEndpoint,
}

impl BatchHarness {
    fn new() -> Self {
        let sources = Arc::new(SwappableSources::new());
        let switches = ClientSwitches::for_tests();
        let evaluator = Arc::new(PostEvaluator::new(
            Arc::clone(&sources) as _,
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        ));
        let evaluate_tweets =
            EvaluateTweetsEndpoint::new(Arc::clone(&evaluator), switches.clone(), None);
        let filter_tweets = FilterTweetsEndpoint::new(evaluator, switches.clone());
        Self {
            sources,
            switches,
            evaluate_tweets,
            filter_tweets,
        }
    }

    async fn evaluate_tweets(
        &self,
        world: &WorldSpec,
        level: SafetyLevel,
        items: &[BatchItem],
    ) -> Vec<Outcome> {
        self.sources.set(world.build_sources());
        let req = vf_pb::EvaluateTweetsRequest {
            safety_level: thrift_level_for(level).unwrap(),
            viewer_id: world.viewer.id,
            tweets: items
                .iter()
                .map(|item| tweet_data(item.tweet_id, item.outer_tweet_id))
                .collect(),
        };
        let ctx = world
            .viewer
            .client
            .context(world.viewer.id, world.viewer.country.as_deref());
        let mut request = Request::new(req);
        request.metadata_mut().insert(
            "twittercontext",
            xai_twittercontext::hydrate_twitter_context(&ctx).unwrap(),
        );
        self.evaluate_tweets
            .handle(request)
            .await
            .unwrap()
            .into_inner()
            .results
            .into_iter()
            .map(|r| r.outcome.unwrap())
            .collect()
    }

    async fn filter_tweets(
        &self,
        world: &WorldSpec,
        level: SafetyLevel,
        items: &[BatchItem],
    ) -> Vec<vf_pb::TweetVisibilityResult> {
        self.sources.set(world.build_sources());
        let req = vf_pb::VisibilityFilterRequest {
            safety_level: proto_level_for(level).unwrap().into(),
            viewer_id: world.viewer.id,
            country_code: world.viewer.country.clone(),
            tweets: items
                .iter()
                .map(|item| vf_pb::TweetInput {
                    tweet_id: item.tweet_id,
                    author_id: None,
                })
                .collect(),
        };
        self.filter_tweets
            .handle(Request::new(req))
            .await
            .unwrap()
            .into_inner()
            .results
    }
}

async fn run_post_evaluator(
    sources_slot: &Arc<SwappableSources>,
    evaluator: &PostEvaluator,
    switches: &ClientSwitches,
    world: &WorldSpec,
    level: SafetyLevel,
    items: &[BatchItem],
    retweet_merge: RetweetMerge,
) -> Vec<Evaluation> {
    sources_slot.set(world.build_sources());
    let viewer = match retweet_merge {
        RetweetMerge::Merged => RequestViewer::with_context(
            world.viewer.id,
            Some(
                world
                    .viewer
                    .client
                    .context(world.viewer.id, world.viewer.country.as_deref()),
            ),
        ),
        RetweetMerge::Unmerged => RequestViewer::new(world.viewer.id, world.viewer.country.clone()),
    };
    let candidates: Vec<PlacedCandidate> = items
        .iter()
        .map(|item| PlacedCandidate {
            candidate: RawCandidate {
                tweet_id: TweetId(item.tweet_id),
                request_author_id: None,
            },
            placement: match item.outer_tweet_id {
                Some(outer) => Placement::InnerQuoted {
                    outer: TweetId(outer),
                },
                None => Placement::Standalone,
            },
        })
        .collect();
    let batch = match retweet_merge {
        RetweetMerge::Merged => crate::ingress::evaluate_tweets_batch(
            evaluator.rule_engine(),
            switches,
            viewer,
            level,
            candidates,
        ),
        RetweetMerge::Unmerged => crate::ingress::filter_tweets_batch(
            evaluator.rule_engine(),
            switches,
            viewer,
            level,
            candidates,
        ),
    };
    let endpoint = match retweet_merge {
        RetweetMerge::Merged => Endpoint::EvaluateTweets,
        RetweetMerge::Unmerged => Endpoint::FilterTweets,
    };
    let metrics = Metrics::none().request(endpoint, RequestLevel::Named(level));
    let (_, outcomes, _) = evaluator.run(batch, &metrics, &mut NoTrace).await;
    outcomes.into_iter().map(|o| o.evaluation).collect()
}

#[tokio::test(start_paused = true)]
async fn permutation_invariance_holds_across_post_levels_and_wire_endpoints() {
    let harness = Arc::new(BatchHarness::new());
    check_async_prop(
        "permutation_invariance_holds_across_post_levels_and_wire_endpoints",
        100,
        |rng| BatchCase::generate(rng, &post_levels(), true, true),
        |case| {
            let harness = Arc::clone(&harness);
            async move {
                let perm = case.permutation();
                let permuted: Vec<BatchItem> = perm.iter().map(|&i| case.items[i]).collect();

                if thrift_level_for(case.level).is_some() {
                    let whole = harness
                        .evaluate_tweets(&case.world, case.level, &case.items)
                        .await;
                    let shuffled = harness
                        .evaluate_tweets(&case.world, case.level, &permuted)
                        .await;
                    for (shuffled_pos, &orig_pos) in perm.iter().enumerate() {
                        if whole[orig_pos] != shuffled[shuffled_pos] {
                            return Err(format!(
                                "EvaluateTweets permutation mismatch at orig={orig_pos} (item {:?}) vs shuffled={shuffled_pos}:\n  whole:    {:?}\n  shuffled: {:?}",
                                case.items[orig_pos], whole[orig_pos], shuffled[shuffled_pos]
                            ));
                        }
                    }
                }
                if proto_level_for(case.level).is_some() {
                    let whole = harness
                        .filter_tweets(&case.world, case.level, &case.items)
                        .await;
                    let shuffled = harness
                        .filter_tweets(&case.world, case.level, &permuted)
                        .await;
                    for (shuffled_pos, &orig_pos) in perm.iter().enumerate() {
                        if whole[orig_pos] != shuffled[shuffled_pos] {
                            return Err(format!(
                                "FilterTweets permutation mismatch at orig={orig_pos} (item {:?}) vs shuffled={shuffled_pos}:\n  whole:    {:?}\n  shuffled: {:?}",
                                case.items[orig_pos], whole[orig_pos], shuffled[shuffled_pos]
                            ));
                        }
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn batch_splitting_singleton_invariance_on_healthy_worlds() {
    let harness = Arc::new(BatchHarness::new());
    check_async_prop(
        "batch_splitting_singleton_invariance_on_healthy_worlds",
        100,
        |rng| BatchCase::generate_consistent(rng, &post_levels(), false, true),
        |case| {
            let harness = Arc::clone(&harness);
            async move {
                if thrift_level_for(case.level).is_some() {
                    let whole = harness
                        .evaluate_tweets(&case.world, case.level, &case.items)
                        .await;
                    let standalone_ids: Vec<u64> = case
                        .items
                        .iter()
                        .filter(|item| item.outer_tweet_id.is_none())
                        .map(|item| item.tweet_id)
                        .collect();
                    for (pos, &item) in case.items.iter().enumerate() {
                        let single_outcome = match item.outer_tweet_id {
                            None => harness
                                .evaluate_tweets(&case.world, case.level, &[item])
                                .await
                                .remove(0),
                            Some(outer) if standalone_ids.contains(&outer) => {
                                let pair = [
                                    BatchItem {
                                        tweet_id: outer,
                                        outer_tweet_id: None,
                                    },
                                    item,
                                ];
                                harness
                                    .evaluate_tweets(&case.world, case.level, &pair)
                                    .await
                                    .remove(1)
                            }
                            Some(_) => harness
                                .evaluate_tweets(&case.world, case.level, &[item])
                                .await
                                .remove(0),
                        };
                        if whole[pos] != single_outcome {
                            return Err(format!(
                                "EvaluateTweets batch-split mismatch at pos={pos} (item {item:?}, level={:?}):\n  whole:     {:?}\n  singleton: {:?}",
                                case.level, whole[pos], single_outcome
                            ));
                        }
                    }
                }
                if proto_level_for(case.level).is_some() {
                    let whole = harness
                        .filter_tweets(&case.world, case.level, &case.items)
                        .await;
                    for (pos, &item) in case.items.iter().enumerate() {
                        let single = harness
                            .filter_tweets(&case.world, case.level, &[item])
                            .await
                            .remove(0);
                        if whole[pos] != single {
                            return Err(format!(
                                "FilterTweets batch-split mismatch at pos={pos} (item {item:?}, level={:?}):\n  whole:     {:?}\n  singleton: {:?}",
                                case.level, whole[pos], single
                            ));
                        }
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn pure_core_read_through_cache_matches_cold_evaluation_on_healthy_worlds() {
    let harness = Arc::new(BatchHarness::new());
    let cold_sources = Arc::new(SwappableSources::new());
    let cold_eval = Arc::new(PostEvaluator::new(
        Arc::clone(&cold_sources) as _,
        RuleEngine::for_tests(),
        Arc::default(),
        Metrics::none(),
    ));
    check_async_prop(
        "pure_core_read_through_cache_matches_cold_evaluation_on_healthy_worlds",
        80,
        |rng| BatchCase::generate(rng, &evaluate_tweets_levels(), false, true),
        |case| {
            let switches = harness.switches.clone();
            let cold_sources = Arc::clone(&cold_sources);
            let cold_eval = Arc::clone(&cold_eval);
            async move {
                let cold = run_post_evaluator(
                    &cold_sources,
                    &cold_eval,
                    &switches,
                    &case.world,
                    case.level,
                    &case.items,
                    RetweetMerge::Merged,
                )
                .await;
                let warm_sources = Arc::new(SwappableSources::new());
                let caches = Arc::new(FallbackCaches {
                    tweets: Some(tweet_fallback_cache(64)),
                    authors: Some(author_fallback_cache(64)),
                    pure_core_read_through: true,
                });
                let warm_eval = PostEvaluator::new(
                    Arc::clone(&warm_sources) as _,
                    RuleEngine::for_tests(),
                    caches,
                    Metrics::none(),
                );
                let warm_items = &case.items[..1.max(case.items.len() / 2)];
                let _ = run_post_evaluator(
                    &warm_sources,
                    &warm_eval,
                    &switches,
                    &case.world,
                    case.level,
                    warm_items,
                    RetweetMerge::Merged,
                )
                .await;
                let warm = run_post_evaluator(
                    &warm_sources,
                    &warm_eval,
                    &switches,
                    &case.world,
                    case.level,
                    &case.items,
                    RetweetMerge::Merged,
                )
                .await;
                if cold != warm {
                    return Err(format!(
                        "warm pure-core read-through cache diverged from cold on {:?}:\n  cold: {cold:?}\n  warm: {warm:?}",
                        case.level
                    ));
                }
                Ok(())
            }
        },
    )
    .await;
}

#[derive(Clone, Debug)]
struct NotificationCase {
    world: WorldSpec,
    safety_level: i32,
    recipient_id: u64,
    notifications: Vec<vf_pb::Notification>,
    perm_seed: u64,
}

impl NotificationCase {
    fn generate(rng: &mut Rng, with_faults: bool) -> Self {
        let mut world = WorldSpec::generate_consistent(rng, with_faults);
        let recipient_id = 100;
        world.viewer.id = Some(recipient_id);
        let actor_pool: Vec<u64> = world
            .authors
            .iter()
            .map(|a| a.user_id)
            .chain([999])
            .collect();
        let mut post_pool = world.tweet_ids();
        post_pool.push(99);
        let len = rng.range_usize(2, 6);
        let mode = rng.next_usize(3);
        let (safety_level, notifications) = match mode {
            0 => (
                xai_x_thrift::safety_level::SafetyLevel::NOTIFICATIONS_FOLLOW.0,
                (0..len)
                    .map(|_| vf_pb::Notification {
                        actor_id: *rng.choose(&actor_pool),
                        kind: Some(vf_pb::notification::Kind::Follow(vf_pb::Follow {})),
                    })
                    .collect(),
            ),
            1 => (
                xai_x_thrift::safety_level::SafetyLevel::NOTIFICATIONS_WRITER_V2.0,
                (0..len)
                    .map(|_| {
                        let actor_id = *rng.choose(&actor_pool);
                        let post_id = *rng.choose(&post_pool);
                        let kind = match rng.next_usize(3) {
                            0 => vf_pb::notification::Kind::FollowRequestAccepted(
                                vf_pb::FollowRequestAccepted {},
                            ),
                            1 => vf_pb::notification::Kind::Like(vf_pb::Like { post_id }),
                            _ => vf_pb::notification::Kind::Repost(vf_pb::Repost {
                                source_post_id: post_id,
                            }),
                        };
                        vf_pb::Notification {
                            actor_id,
                            kind: Some(kind),
                        }
                    })
                    .collect(),
            ),
            _ => (
                xai_x_thrift::safety_level::SafetyLevel::NOTIFICATIONS_WRITER_V2.0,
                (0..len)
                    .map(|_| {
                        let actor_id = *rng.choose(&actor_pool);
                        let post_id = *rng.choose(&post_pool);
                        let kind = match rng.next_usize(4) {
                            0 => vf_pb::notification::Kind::Mention(vf_pb::Mention { post_id }),
                            1 => vf_pb::notification::Kind::Reply(vf_pb::Reply { post_id }),
                            2 => vf_pb::notification::Kind::Quote(vf_pb::Quote { post_id }),
                            _ => vf_pb::notification::Kind::MediaTagged(vf_pb::MediaTagged {
                                post_id,
                            }),
                        };
                        vf_pb::Notification {
                            actor_id,
                            kind: Some(kind),
                        }
                    })
                    .collect(),
            ),
        };
        Self {
            world,
            safety_level,
            recipient_id,
            notifications,
            perm_seed: rng.next_u64(),
        }
    }

    fn permutation(&self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.notifications.len()).collect();
        let mut rng = Rng::new(self.perm_seed);
        rng.shuffle(&mut idx);
        idx
    }
}

impl Shrink for NotificationCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        for notifications in shrink_vec(&self.notifications, 2) {
            out.push(Self {
                notifications,
                ..self.clone()
            });
        }
        for world in self.world.shrink() {
            out.push(Self {
                world,
                ..self.clone()
            });
        }
        out
    }
}

#[tokio::test(start_paused = true)]
async fn filter_notifications_permutation_invariance_with_faults() {
    let sources = Arc::new(SwappableSources::new());
    let switches = ClientSwitches::for_tests();
    let evaluator = Arc::new(PostEvaluator::new(
        Arc::clone(&sources) as _,
        RuleEngine::for_tests(),
        Arc::default(),
        Metrics::none(),
    ));
    let endpoint = Arc::new(FilterNotificationsEndpoint::new(evaluator, switches));

    check_async_prop(
        "filter_notifications_permutation_invariance_with_faults",
        100,
        |rng| NotificationCase::generate(rng, true),
        |case| {
            let sources = Arc::clone(&sources);
            let endpoint = Arc::clone(&endpoint);
            async move {
                let run = |notifications: Vec<vf_pb::Notification>| {
                    let sources = Arc::clone(&sources);
                    let endpoint = Arc::clone(&endpoint);
                    let world = case.world.clone();
                    let safety_level = case.safety_level;
                    let recipient_id = case.recipient_id;
                    async move {
                        sources.set(world.build_sources());
                        endpoint
                            .handle(Request::new(vf_pb::FilterNotificationsRequest {
                                safety_level,
                                recipient_id,
                                notifications,
                            }))
                            .await
                            .unwrap()
                            .into_inner()
                            .results
                    }
                };
                let perm = case.permutation();
                let permuted: Vec<_> = perm.iter().map(|&i| case.notifications[i]).collect();
                let whole = run(case.notifications.clone()).await;
                if whole.len() != case.notifications.len() {
                    return Err(format!(
                        "result count mismatch: {} vs {}",
                        whole.len(),
                        case.notifications.len()
                    ));
                }
                let shuffled = run(permuted).await;
                for (shuffled_pos, &orig_pos) in perm.iter().enumerate() {
                    if whole[orig_pos] != shuffled[shuffled_pos] {
                        return Err(format!(
                            "FilterNotifications permutation mismatch at orig={orig_pos} vs shuffled={shuffled_pos}:\n  whole:    {:?}\n  shuffled: {:?}",
                            whole[orig_pos], shuffled[shuffled_pos]
                        ));
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn filter_notifications_batch_splitting_invariance_on_healthy_worlds() {
    let sources = Arc::new(SwappableSources::new());
    let switches = ClientSwitches::for_tests();
    let evaluator = Arc::new(PostEvaluator::new(
        Arc::clone(&sources) as _,
        RuleEngine::for_tests(),
        Arc::default(),
        Metrics::none(),
    ));
    let endpoint = Arc::new(FilterNotificationsEndpoint::new(evaluator, switches));

    check_async_prop(
        "filter_notifications_batch_splitting_invariance_on_healthy_worlds",
        100,
        |rng| NotificationCase::generate(rng, false),
        |case| {
            let sources = Arc::clone(&sources);
            let endpoint = Arc::clone(&endpoint);
            async move {
                let run = |notifications: Vec<vf_pb::Notification>| {
                    let sources = Arc::clone(&sources);
                    let endpoint = Arc::clone(&endpoint);
                    let world = case.world.clone();
                    let safety_level = case.safety_level;
                    let recipient_id = case.recipient_id;
                    async move {
                        sources.set(world.build_sources());
                        endpoint
                            .handle(Request::new(vf_pb::FilterNotificationsRequest {
                                safety_level,
                                recipient_id,
                                notifications,
                            }))
                            .await
                            .unwrap()
                            .into_inner()
                            .results
                    }
                };
                let whole = run(case.notifications.clone()).await;
                for (pos, &notif) in case.notifications.iter().enumerate() {
                    let single = run(vec![notif]).await.remove(0);
                    if whole[pos] != single {
                        return Err(format!(
                            "FilterNotifications batch-split mismatch at pos={pos} ({notif:?}):\n  whole:     {:?}\n  singleton: {single:?}",
                            whole[pos]
                        ));
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}
