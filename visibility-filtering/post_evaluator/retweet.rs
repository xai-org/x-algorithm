use super::{HydratedRequest, PostBatch, PostEvaluation, PostEvaluator, PostObserver};
use crate::hydration::Hydrators;
use crate::metrics::families::RETWEET_SOURCES;
use crate::metrics::RequestMetrics;
use crate::models::{Evaluation, EvaluationKey, RetweetMerge, TweetId, Verdict};
use crate::quote::Passes;
use crate::rules::engine::{AdmittedPost, AdmittedUser};
use crate::rules::PolicyTrace;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum MergeSelection {
    RequestedOnly,
    RequestedIncomplete,
    SourceIncomplete,
    SourceWithheld,
    RequestedWithheld,
    SourceRestrictions,
    RequestedRestrictions,
}

#[derive(Default)]
pub(crate) struct Traced {
    pub(crate) policies: HashMap<EvaluationKey, PolicyTrace>,
    pub(crate) quote_policies: HashMap<EvaluationKey, PolicyTrace>,
    pub(crate) selections: HashMap<EvaluationKey, MergeSelection>,
}

impl PostObserver for Traced {
    fn judge(&mut self, key: EvaluationKey, post: &AdmittedPost<'_>) -> Evaluation {
        let trace = post.trace();
        let evaluation = trace.evaluation.clone();
        self.policies.insert(key, trace);
        evaluation
    }

    fn judge_quote_author(&mut self, key: EvaluationKey, author: &AdmittedUser<'_>) -> Evaluation {
        let trace = author.trace();
        let evaluation = trace.evaluation.clone();
        self.quote_policies.insert(key, trace);
        evaluation
    }

    fn select(&mut self, key: EvaluationKey, selection: MergeSelection) {
        self.selections.insert(key, selection);
    }
}

pub(crate) async fn hydrate_and_trace(
    post_evaluator: &PostEvaluator,
    request: PostBatch,
    metrics: &RequestMetrics,
) -> (HydratedRequest, Vec<PostEvaluation>, Passes, Traced) {
    let retweet_merge = request.retweet_merge;
    let mut traced = Traced::default();
    let (hydrated, evaluations, quote_passes) =
        post_evaluator.run(request, metrics, &mut traced).await;
    if retweet_merge == RetweetMerge::Merged {
        trace_unmerged_sources(post_evaluator, &hydrated, &mut traced);
    }
    (hydrated, evaluations, quote_passes, traced)
}

fn trace_unmerged_sources(
    post_evaluator: &PostEvaluator,
    hydrated: &HydratedRequest,
    traced: &mut Traced,
) {
    let hydration = hydrated.hydration();
    let unmerged: HashSet<EvaluationKey> = hydrated
        .requested_ids()
        .filter_map(|tweet_id| hydration.tweet(tweet_id)?.source_tweet_id())
        .filter(|&source_id| {
            hydration
                .tweet(source_id)
                .is_some_and(|source| source.candidate().is_some())
        })
        .map(EvaluationKey::retweet_source)
        .filter(|key| !traced.policies.contains_key(key))
        .collect();
    if unmerged.is_empty() {
        return;
    }
    let admitted = post_evaluator
        .rule_engine
        .admit(hydrated.safety_level, hydration);
    for key in unmerged {
        PostEvaluator::evaluate_post(hydrated, admitted.as_ref(), key, traced);
    }
}

pub(super) fn merge_sources<O: PostObserver>(
    post_evaluator: &PostEvaluator,
    hydrated: &HydratedRequest,
    observer: &mut O,
) -> Vec<PostEvaluation> {
    let hydration = hydrated.hydration();
    let source_ids: HashSet<TweetId> = hydrated
        .requested_ids()
        .filter_map(|tweet_id| hydration.tweet(tweet_id)?.source_to_merge())
        .collect();
    if source_ids.is_empty() {
        let (evaluations, _) = post_evaluator.evaluate(hydrated, [], false, observer);
        for evaluated in &evaluations {
            observer.select(evaluated.key(), requested_selection(&evaluated.evaluation));
        }
        return evaluations;
    }
    let requested: HashSet<TweetId> = hydrated.requested_ids().collect();
    let in_batch = source_ids
        .iter()
        .filter(|id| requested.contains(id))
        .count();
    let metrics = &hydrated.metrics;
    metrics.count(&RETWEET_SOURCES, ["in_batch"], in_batch as u64);
    metrics.count(
        &RETWEET_SOURCES,
        ["fetched"],
        (source_ids.len() - in_batch) as u64,
    );
    let repeats = requested.len() < hydrated.candidates.len();
    let (evaluations, sources) = post_evaluator.evaluate(hydrated, source_ids, repeats, observer);
    evaluations
        .into_iter()
        .map(|evaluated| {
            let key = evaluated.key();
            let (merged, selection) = merge_source(evaluated, &sources);
            observer.select(key, selection);
            merged
        })
        .collect()
}

fn merge_source(
    evaluated: PostEvaluation,
    sources: &HashMap<TweetId, Evaluation>,
) -> (PostEvaluation, MergeSelection) {
    let (evaluation, selection) = match (evaluated.evaluation, evaluated.source_tweet_id) {
        (
            Evaluation::Complete {
                verdict,
                fail_open_defaults,
            },
            Some(source_id),
        ) => {
            let source = sources.get(&source_id);
            let fail_open_defaults = fail_open_defaults
                .union(source.map_or(Hydrators::empty(), Evaluation::fail_open_defaults));
            match source {
                Some(Evaluation::Complete {
                    verdict: source, ..
                }) => {
                    let (verdict, selection) = merge_verdicts(verdict, source);
                    (
                        Evaluation::Complete {
                            verdict,
                            fail_open_defaults,
                        },
                        selection,
                    )
                }
                Some(
                    Evaluation::Partial { .. }
                    | Evaluation::NotFound(_)
                    | Evaluation::Deleted(_)
                    | Evaluation::Failed(_),
                )
                | None => (
                    Evaluation::Partial {
                        verdict,
                        fail_open_defaults,
                    },
                    MergeSelection::SourceIncomplete,
                ),
            }
        }
        (evaluation, _) => {
            let selection = requested_selection(&evaluation);
            (evaluation, selection)
        }
    };
    (
        PostEvaluation {
            evaluation,
            ..evaluated
        },
        selection,
    )
}

fn requested_selection(evaluation: &Evaluation) -> MergeSelection {
    match evaluation {
        Evaluation::Partial { .. } => MergeSelection::RequestedIncomplete,
        Evaluation::Complete { .. }
        | Evaluation::NotFound(_)
        | Evaluation::Deleted(_)
        | Evaluation::Failed(_) => MergeSelection::RequestedOnly,
    }
}

fn merge_verdicts(retweet: Verdict, source: &Verdict) -> (Verdict, MergeSelection) {
    match (&retweet, source) {
        (Verdict::Withheld(own), Verdict::Withheld(theirs))
            if own.value.kind().severity() > theirs.value.kind().severity() =>
        {
            (retweet, MergeSelection::RequestedWithheld)
        }
        (_, Verdict::Withheld(_)) => (source.clone(), MergeSelection::SourceWithheld),
        (Verdict::Withheld(_), _) => (retweet, MergeSelection::RequestedWithheld),
        (
            Verdict::Shown {
                label_interstitial: None,
                media: None,
                engagement: None,
            },
            _,
        ) => (source.clone(), MergeSelection::SourceRestrictions),
        _ => (retweet, MergeSelection::RequestedRestrictions),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::socialgraph_client::{EdgeDirection, Graph};
    use crate::hydration::sources::Source;
    use crate::hydration::sources::{control, suspended, InMemorySources};
    use crate::hydration::{Hydrator, Lookup, Relation};
    use crate::models::{
        ClientCapability, ClientSwitch, Decided, Deletion, DropReason, LimitedEngagementReason,
        MediaFeature, NsfwFeature, Placement, RawCandidate, SafetyLabelType, TombstoneReason,
        TweetFeatures, Withholding,
    };
    use crate::rules::fixtures::{allow, blurred, fosnr, legacy_interstitial, limited};
    use crate::rules::{RuleEngine, RuleId, SafetyLevel};
    use crate::scenario::{raw, Scenario};
    use std::time::Duration;
    use xai_core_entities::entities::{ConversationControlArm, PureCoreData};
    use xai_visibility_filtering::models::FilteredReason;
    use xai_visibility_filtering_proto as vf_pb;
    use xai_x_thrift::action::InterstitialReason;

    #[test]
    fn merge_source_prefers_the_more_severe_withholding_then_restricted_retweet() {
        let dropped = Verdict::Withheld(Decided {
            value: Withholding::Drop(DropReason::Legacy(FilteredReason::AuthorIsSuspended)),
            id: RuleId::SuspendedAuthor,
            by: "suspended_author/drop",
        });
        let tombstoned = Verdict::Withheld(Decided {
            value: Withholding::Tombstone(TombstoneReason::LocalRegulations),
            id: RuleId::NsfwHighPrecision,
            by: "nsfw_high_precision/tombstone/local_regulations",
        });
        let blurred = blurred(
            InterstitialReason::Sensitive(true),
            "nsfw_user/blur/sensitive_user",
        );
        let limited = limited(
            LimitedEngagementReason::ConversationControl,
            "limit_replies_by_invitation/limited_engagement/conversation_control",
        );
        let unrestricted = allow();
        let fosnr = fosnr(
            true,
            false,
            "fosnr_abuse_insults_follower/soft_intervention/abuse",
        );
        for (retweet, source, merged) in [
            (&Verdict::not_found(), &dropped, &dropped),
            (&dropped, &tombstoned, &dropped),
            (&tombstoned, &dropped, &dropped),
            (&unrestricted, &tombstoned, &tombstoned),
            (&dropped, &limited, &dropped),
            (&unrestricted, &limited, &limited),
            (&blurred, &limited, &blurred),
            (&unrestricted, &fosnr, &fosnr),
            (&limited, &fosnr, &limited),
        ] {
            let retweet = PostEvaluation {
                tweet_id: TweetId(1),
                placement: Placement::Standalone,
                source_tweet_id: Some(TweetId(5)),
                evaluation: Evaluation::complete(retweet.clone()),
                safety_labels: None,
            };
            let sources = HashMap::from([(TweetId(5), Evaluation::complete(source.clone()))]);
            let (outcome, _) = merge_source(retweet, &sources);
            assert_eq!(outcome.evaluation, Evaluation::complete(merged.clone()));
        }
    }

    #[tokio::test]
    async fn a_retweet_has_media_exactly_when_its_source_uploaded_some_in_the_batch_or_fetched() {
        let features = |nsfw_admin, media| TweetFeatures {
            nsfw: NsfwFeature {
                user: false,
                admin: nsfw_admin,
            },
            media,
            ..Default::default()
        };
        let media = |has_media, has_uploaded_media| MediaFeature {
            has_media,
            has_uploaded_media,
            ..Default::default()
        };
        let scenario = evaluate_tweets(
            InMemorySources::default()
                .retweet(4, 40, 6, None)
                .retweet(5, 50, 7, None)
                .tweet(6, 60)
                .tweet(7, 70)
                .authors(&[40, 50, 60, 70])
                .tweet_features(4, features(true, media(false, false)))
                .tweet_features(5, features(true, media(true, true)))
                .tweet_features(6, features(false, media(true, true)))
                .tweet_features(7, features(false, media(true, false))),
        );
        let blurred = Evaluation::complete(legacy_interstitial("nsfw_account/legacy_interstitial"));
        let allowed = Evaluation::complete(allow());
        for tweet_ids in [&[4, 5, 6, 7][..], &[4, 5]] {
            let evaluations = scenario.evaluate(&requested(tweet_ids)).await.evaluations();
            assert_eq!(evaluations[0], blurred, "{tweet_ids:?}");
            assert_eq!(evaluations[1], allowed, "{tweet_ids:?}");
        }
    }

    #[tokio::test]
    async fn a_plain_article_retweet_merges_its_sources_age_drop_or_blur() {
        use crate::hydration::sources::found_user;
        use crate::models::{ArticleLifecycle, NsfwViewerDropReason};
        use crate::rules::fixtures::{blurred, nsfw_viewer_dropped, CLIENT_CLASSES};
        use std::num::NonZeroU64;
        use xai_core_entities::entities::{ExtendedProfile, GizmoduckUser};
        for (age, country, expected) in [
            (
                Some(17),
                "us",
                nsfw_viewer_dropped(
                    NsfwViewerDropReason::IsUnderage,
                    "sensitive_viewer_underage/drop",
                ),
            ),
            (
                None,
                "de",
                nsfw_viewer_dropped(
                    NsfwViewerDropReason::HasNoStatedAge,
                    "sensitive_viewer_no_stated_age/drop",
                ),
            ),
            (
                Some(18),
                "us",
                blurred(
                    InterstitialReason::SensitiveUser(true),
                    "nsfw_user/blur/sensitive_user",
                ),
            ),
        ] {
            for tweet_ids in [&[4, 6][..], &[4]] {
                let mut author = found_user(60);
                author.user.as_mut().unwrap().safety.nsfw_user = true;
                let sources = InMemorySources::default()
                    .retweet(4, 40, 6, Some(60))
                    .tweet(6, 60)
                    .authors(&[40])
                    .user(60, author)
                    .viewer(
                        1,
                        GizmoduckUser {
                            user_id: 1,
                            extended_profile: Some(ExtendedProfile {
                                age_in_years: age,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )
                    .tweet_features(
                        6,
                        TweetFeatures {
                            article_id: NonZeroU64::new(70),
                            nsfw: NsfwFeature {
                                user: true,
                                admin: false,
                            },
                            ..Default::default()
                        },
                    )
                    .lifecycle(70, ArticleLifecycle::Published)
                    .article_media(70, true);
                let scenario = evaluate_tweets(sources)
                    .country(country)
                    .client(CLIENT_CLASSES[0].capability);
                let evaluations = scenario.evaluate(&requested(tweet_ids)).await.evaluations();
                assert_eq!(
                    evaluations[0],
                    Evaluation::complete(expected.clone()),
                    "{age:?} {tweet_ids:?}"
                );
            }
        }
    }

    fn evaluate_tweets(sources: InMemorySources) -> Scenario<InMemorySources> {
        Scenario::new(sources, SafetyLevel::TimelineHomeHydration)
            .viewer(Some(1))
            .retweet_merge(RetweetMerge::Merged)
    }

    fn requested(tweet_ids: &[u64]) -> Vec<RawCandidate> {
        tweet_ids
            .iter()
            .map(|&tweet_id| raw(tweet_id, None))
            .collect()
    }

    fn retweet_world(share_names_author: bool) -> InMemorySources {
        let share = |source_user_id| share_names_author.then_some(source_user_id);
        let community = |root| control(ConversationControlArm::Community, root, &[]);
        InMemorySources::default()
            .retweet(1, 10, 5, share(20))
            .tweet(2, 20)
            .retweet(3, 30, 5, share(20))
            .retweet(4, 40, 6, share(60))
            .tweet(5, 20)
            .pure_core(
                6,
                PureCoreData {
                    author_id: 60,
                    conversation_id: Some(100),
                    in_reply_to_tweet_id: Some(100),
                    in_reply_to_user_id: Some(70),
                    ..Default::default()
                },
            )
            .control(2, community(90))
            .control(5, community(80))
            .authors(&[10, 20, 30, 40, 60])
    }

    const TWEET_KEYED: [Source; 4] = [
        Source::TesPureCoreData,
        Source::TesTweetForVisibility,
        Source::TesConversationControl,
        Source::SafetyLabels,
    ];

    fn batches(sources: &InMemorySources) -> String {
        let mut lines: Vec<String> = TWEET_KEYED
            .into_iter()
            .chain([Source::GizmoduckViewer, Source::GizmoduckAuthor])
            .map(|source| format!("{source:?} {:?}", sources.keys(source)))
            .collect();
        for queries in sources.selects() {
            let queries: Vec<String> = queries
                .iter()
                .map(|q| {
                    let direction = match q.direction {
                        EdgeDirection::Forward => "fwd",
                        EdgeDirection::Reverse => "rev",
                    };
                    format!(
                        "{}-{direction}{:?}",
                        <&str>::from(q.graph),
                        q.destination_ids
                    )
                })
                .collect();
            lines.push(format!("Flock {}", queries.join(" ")));
        }
        lines.join("\n")
    }

    #[tokio::test]
    async fn sources_join_unsent_calls_and_sent_calls_follow_with_only_new_keys() {
        let not_a_reply = || {
            retweet_world(true).pure_core(
                6,
                PureCoreData {
                    author_id: 60,
                    ..Default::default()
                },
            )
        };
        let tweet_keyed = |keys: &str| {
            TWEET_KEYED
                .map(|source| format!("{source:?} {keys}"))
                .join("\n")
        };
        let rows = [
            (
                "a",
                retweet_world(true),
                &[2][..],
                format!(
                    "{}\nGizmoduckViewer [[1]]\nGizmoduckAuthor [[20]]
Flock follows-rev[90] super_follows-fwd[] follows-fwd[] blocks-rev[90]
Flock follows-fwd[20] blocks-rev[20]",
                    tweet_keyed("[[2]]")
                ),
            ),
            (
                "b",
                retweet_world(true),
                &[1, 2, 3, 5][..],
                format!(
                    "{}\nGizmoduckViewer [[1]]\nGizmoduckAuthor [[10, 20, 30]]
Flock follows-rev[80, 90] super_follows-fwd[] follows-fwd[] blocks-rev[80, 90]
Flock follows-fwd[10, 20, 30] blocks-rev[10, 20, 30]",
                    tweet_keyed("[[1, 2, 3, 5]]")
                ),
            ),
            (
                "c",
                retweet_world(true),
                &[1, 2, 3, 4][..],
                format!(
                    "{}\nGizmoduckViewer [[1]]\nGizmoduckAuthor [[10, 20, 30, 40, 60]]
Flock follows-rev[90] super_follows-fwd[] follows-fwd[] blocks-rev[90]
Flock follows-fwd[10, 20, 30, 40, 60] blocks-rev[10, 20, 30, 40, 60]
Flock follows-rev[80] super_follows-fwd[] follows-fwd[] blocks-rev[80]
Flock follows-fwd[] blocks-rev[70]",
                    tweet_keyed("[[1, 2, 3, 4], [5, 6]]")
                ),
            ),
            (
                "c, share without the source author",
                retweet_world(false),
                &[1, 2, 3, 4][..],
                format!(
                    "{}\nGizmoduckViewer [[1]]\nGizmoduckAuthor [[10, 20, 30, 40], [60]]
Flock follows-rev[90] super_follows-fwd[] follows-fwd[] blocks-rev[90]
Flock follows-fwd[10, 20, 30, 40] blocks-rev[10, 20, 30, 40]
Flock follows-rev[80] super_follows-fwd[] follows-fwd[] blocks-rev[80]
Flock follows-fwd[60] blocks-rev[60, 70]",
                    tweet_keyed("[[1, 2, 3, 4], [5, 6]]")
                ),
            ),
            (
                "c, source 6 no reply",
                not_a_reply(),
                &[1, 2, 3, 4][..],
                format!(
                    "{}\nGizmoduckViewer [[1]]\nGizmoduckAuthor [[10, 20, 30, 40, 60]]
Flock follows-rev[90] super_follows-fwd[] follows-fwd[] blocks-rev[90]
Flock follows-fwd[10, 20, 30, 40, 60] blocks-rev[10, 20, 30, 40, 60]
Flock follows-rev[80] super_follows-fwd[] follows-fwd[] blocks-rev[80]",
                    tweet_keyed("[[1, 2, 3, 4], [5, 6]]")
                ),
            ),
        ];
        for (name, world, tweet_ids, expected) in rows {
            let scenario = evaluate_tweets(world);
            let evaluations = scenario.evaluate(&requested(tweet_ids)).await.evaluations();
            assert_eq!(batches(scenario.sources()), expected, "{name}");
            assert_no_key_asked_twice(scenario.sources(), name);
            assert!(
                evaluations
                    .iter()
                    .all(|evaluation| matches!(evaluation, Evaluation::Complete { .. })),
                "{name}"
            );
        }
        for tweet_ids in [&[2][..], &[1, 2, 3, 5]] {
            let plain = evaluate_tweets(retweet_world(true)).retweet_merge(RetweetMerge::Unmerged);
            plain.hydrate(&requested(tweet_ids)).await;
            let merged = evaluate_tweets(retweet_world(true));
            merged.evaluate(&requested(tweet_ids)).await;
            let (merged, plain) = (merged.sources(), plain.sources());
            assert_eq!(merged.calls(), plain.calls(), "{tweet_ids:?}");
            assert_eq!(batches(merged), batches(plain), "{tweet_ids:?}");
        }
    }

    fn assert_no_key_asked_twice(sources: &InMemorySources, name: &str) {
        let mut asked: HashSet<String> = HashSet::new();
        for source in TWEET_KEYED
            .into_iter()
            .chain([Source::GizmoduckViewer, Source::GizmoduckAuthor])
        {
            for key in sources.keys(source).into_iter().flatten() {
                assert!(
                    asked.insert(format!("{source:?} {key}")),
                    "{name}: {source:?} {key}"
                );
            }
        }
        for query in sources.selects().into_iter().flatten() {
            for key in &query.destination_ids {
                let edge = format!("{:?} {:?} {key}", query.graph, query.direction);
                assert!(asked.insert(edge.clone()), "{name}: {edge}");
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Arm {
        Complete,
        Partial,
        NotFound(Lookup),
        Deleted(Deletion),
        Failed(Lookup),
    }

    fn arms(outcomes: &[PostEvaluation]) -> Vec<Arm> {
        outcomes
            .iter()
            .map(|outcome| match outcome.evaluation {
                Evaluation::Complete { .. } => Arm::Complete,
                Evaluation::Partial { .. } => Arm::Partial,
                Evaluation::NotFound(lookup) => Arm::NotFound(lookup),
                Evaluation::Deleted(deletion) => Arm::Deleted(deletion),
                Evaluation::Failed(lookup) => Arm::Failed(lookup),
            })
            .collect()
    }

    fn starts(sources: &InMemorySources, t0: tokio::time::Instant) -> Vec<Vec<Duration>> {
        TWEET_KEYED
            .into_iter()
            .chain([
                Source::GizmoduckViewer,
                Source::GizmoduckAuthor,
                Source::Flock,
            ])
            .map(|source| {
                sources
                    .starts(source)
                    .into_iter()
                    .map(|started| started - t0)
                    .collect()
            })
            .collect()
    }

    fn slow_world(share_names_author: bool) -> InMemorySources {
        let ms = Duration::from_millis;
        retweet_world(share_names_author)
            .latency(Source::TesPureCoreData, ms(10))
            .latency(Source::TesTweetForVisibility, ms(30))
            .latency(Source::TesConversationControl, ms(20))
            .latency(Source::SafetyLabels, ms(15))
            .latency(Source::GizmoduckViewer, ms(5))
            .latency(Source::GizmoduckAuthor, ms(10))
            .latency(Source::Flock, ms(10))
    }

    #[tokio::test(start_paused = true)]
    async fn requested_calls_start_as_they_do_without_sources() {
        let ms = Duration::from_millis;
        for share_names_author in [true, false] {
            let raw = requested(&[1, 2, 3, 4]);
            let alone = evaluate_tweets(slow_world(share_names_author))
                .retweet_merge(RetweetMerge::Unmerged);
            let t0 = tokio::time::Instant::now();
            alone.hydrate(&raw).await;
            let alone = starts(alone.sources(), t0);

            let expanded = evaluate_tweets(slow_world(share_names_author));
            let t0 = tokio::time::Instant::now();
            expanded.evaluate(&raw).await;
            let elapsed = t0.elapsed();
            let expanded = starts(expanded.sources(), t0);

            for (alone, expanded) in alone.iter().zip(&expanded) {
                assert_eq!(alone[..], expanded[..alone.len()], "{share_names_author}");
            }
            for tweet_keyed in &expanded[..4] {
                assert_eq!(tweet_keyed, &[ms(0), ms(10)], "{share_names_author}");
            }
            let authors = if share_names_author {
                vec![ms(10)]
            } else {
                vec![ms(10), ms(20)]
            };
            assert_eq!(expanded[5], authors, "{share_names_author}");
            assert_eq!(
                expanded[6],
                [ms(10), ms(20), ms(20), ms(30)],
                "{share_names_author}"
            );
            assert_eq!(elapsed, ms(40), "{share_names_author}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_source_failure_fails_only_its_retweets() {
        use crate::hydration::{BEST_EFFORT_HYDRATION_TIMEOUT, HYDRATION_TIMEOUT};
        use Arm::{Complete, Partial};
        let rows = [
            (
                "source tweet row",
                retweet_world(true).fail_key(Source::TesTweetForVisibility, 6),
                [
                    Complete,
                    Complete,
                    Complete,
                    Arm::Failed(Lookup::SharedTweet),
                ],
                Duration::ZERO,
            ),
            (
                "source pure core",
                retweet_world(true).fail_key(Source::TesPureCoreData, 6),
                [
                    Complete,
                    Complete,
                    Complete,
                    Arm::Failed(Lookup::SharedTweet),
                ],
                Duration::ZERO,
            ),
            (
                "source-only author in the shared author call",
                retweet_world(true).fail_key(Source::GizmoduckAuthor, 60),
                [
                    Complete,
                    Complete,
                    Complete,
                    Arm::Failed(Lookup::SharedAuthor),
                ],
                Duration::ZERO,
            ),
            (
                "deleted source",
                retweet_world(true).retweet(4, 40, 7, Some(70)),
                [
                    Complete,
                    Complete,
                    Complete,
                    Arm::NotFound(Lookup::SharedTweet),
                ],
                Duration::ZERO,
            ),
            (
                "source reply-root select",
                retweet_world(true).fail_edge(Graph::Blocks, 70),
                [Complete; 4],
                Duration::ZERO,
            ),
            (
                "source root-edge select, the root requested as a Subscribers root",
                retweet_world(true)
                    .control(2, control(ConversationControlArm::Subscribers, 80, &[]))
                    .fail_edge(Graph::Follows, 80),
                [Complete; 4],
                Duration::ZERO,
            ),
            (
                "timed-out source root select",
                retweet_world(true).key_latency(Source::Flock, 80, HYDRATION_TIMEOUT * 2),
                [Complete; 4],
                BEST_EFFORT_HYDRATION_TIMEOUT,
            ),
            (
                "timed-out source controls",
                retweet_world(true).key_latency(
                    Source::TesConversationControl,
                    5,
                    HYDRATION_TIMEOUT * 2,
                ),
                [Complete; 4],
                BEST_EFFORT_HYDRATION_TIMEOUT,
            ),
            (
                "source safety labels",
                retweet_world(true).fail_key(Source::SafetyLabels, 6),
                [Complete, Complete, Complete, Partial],
                Duration::ZERO,
            ),
        ];
        for (name, world, expected, elapsed) in rows {
            let t0 = tokio::time::Instant::now();
            let evaluated = evaluate_tweets(world)
                .evaluate(&requested(&[1, 2, 3, 4]))
                .await;
            assert_eq!(t0.elapsed(), elapsed, "{name}");
            assert_eq!(arms(&evaluated.outcomes), expected, "{name}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_retweet_whose_only_failure_is_best_effort_still_takes_its_sources_drop() {
        use crate::rules::fixtures::dropped;
        let world = || {
            retweet_world(true)
                .user(60, suspended())
                .fail_edge(Graph::Follows, 40)
        };
        assert_eq!(
            evaluate_tweets(world())
                .evaluate(&requested(&[4]))
                .await
                .evaluations(),
            [Evaluation::Complete {
                verdict: dropped(FilteredReason::AuthorIsSuspended, "suspended_author/drop"),
                fail_open_defaults: Hydrators::of(Hydrator::BlockedByAuthor),
            }]
        );
    }

    #[derive(Clone, Copy, Debug)]
    enum Answer {
        Found,
        NotFound,
        Failed,
    }

    fn shared_lookups(
        author: Answer,
        shared_tweet: Answer,
        shared_author: Answer,
        share_names_author: bool,
    ) -> InMemorySources {
        let source_user_id = share_names_author.then_some(20);
        let sources = InMemorySources::default().retweet(1, 10, 5, source_user_id);
        let sources = match shared_tweet {
            Answer::Found => sources.tweet(5, 20),
            Answer::NotFound => sources,
            Answer::Failed => sources.tweet(5, 20).fail_key(Source::TesPureCoreData, 5),
        };
        [(10, author), (20, shared_author)].into_iter().fold(
            sources,
            |sources, (user_id, answer)| match answer {
                Answer::Found => sources.authors(&[user_id]),
                Answer::NotFound => sources,
                Answer::Failed => sources.fail_key(Source::GizmoduckAuthor, user_id),
            },
        )
    }

    async fn retweet_status(sources: InMemorySources, tweet_ids: &[u64]) -> Evaluation {
        let evaluated = evaluate_tweets(sources)
            .evaluate(&requested(tweet_ids))
            .await;
        evaluated.evaluations().remove(0)
    }

    #[tokio::test]
    async fn a_retweet_resolves_only_when_its_shared_tweet_and_shared_author_answer() {
        use Answer::{Failed, Found, NotFound};
        let judged = Evaluation::complete(allow());
        let both = |expected: Evaluation| [expected.clone(), expected];
        let rows = [
            (Found, Found, Found, both(judged.clone())),
            (
                Found,
                Found,
                NotFound,
                both(Evaluation::NotFound(Lookup::SharedAuthor)),
            ),
            (
                Found,
                Found,
                Failed,
                both(Evaluation::Failed(Lookup::SharedAuthor)),
            ),
            (
                Found,
                NotFound,
                Found,
                both(Evaluation::NotFound(Lookup::SharedTweet)),
            ),
            (
                Found,
                NotFound,
                NotFound,
                both(Evaluation::NotFound(Lookup::SharedTweet)),
            ),
            (
                Found,
                NotFound,
                Failed,
                both(Evaluation::NotFound(Lookup::SharedTweet)),
            ),
            (
                Found,
                Failed,
                Found,
                both(Evaluation::Failed(Lookup::SharedTweet)),
            ),
            (
                Found,
                Failed,
                NotFound,
                [
                    Evaluation::NotFound(Lookup::SharedAuthor),
                    Evaluation::Failed(Lookup::SharedTweet),
                ],
            ),
            (
                Found,
                Failed,
                Failed,
                both(Evaluation::Failed(Lookup::SharedTweet)),
            ),
            (
                Failed,
                Found,
                NotFound,
                both(Evaluation::NotFound(Lookup::SharedAuthor)),
            ),
            (
                Failed,
                Found,
                Failed,
                both(Evaluation::Failed(Lookup::Author)),
            ),
            (
                Failed,
                Failed,
                Found,
                both(Evaluation::Failed(Lookup::SharedTweet)),
            ),
            (
                NotFound,
                Failed,
                Found,
                both(Evaluation::NotFound(Lookup::Author)),
            ),
        ];
        for (author, shared_tweet, shared_author, expected) in rows {
            for (tweet_ids, expected) in [&[1][..], &[1, 5]].into_iter().zip(expected) {
                assert_eq!(
                    retweet_status(
                        shared_lookups(author, shared_tweet, shared_author, true),
                        tweet_ids
                    )
                    .await,
                    expected,
                    "{author:?} {shared_tweet:?} {shared_author:?} {tweet_ids:?}"
                );
            }
        }

        let unnamed = [
            (Found, NotFound, Evaluation::NotFound(Lookup::SharedAuthor)),
            (Found, Failed, Evaluation::Failed(Lookup::SharedAuthor)),
            (Failed, NotFound, Evaluation::Failed(Lookup::SharedTweet)),
        ];
        for (shared_tweet, shared_author, expected) in unnamed {
            assert_eq!(
                retweet_status(
                    shared_lookups(Found, shared_tweet, shared_author, false),
                    &[1]
                )
                .await,
                expected,
                "unnamed {shared_tweet:?} {shared_author:?}"
            );
        }

        let evaluated = evaluate_tweets(shared_lookups(Found, NotFound, NotFound, true))
            .retweet_merge(RetweetMerge::Unmerged)
            .evaluate(&requested(&[1]))
            .await;
        assert_eq!(evaluated.evaluations(), [judged]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_requested_key_asked_by_a_source_batch_shares_its_fate() {
        let ms = Duration::from_millis;
        let world = |root_fails: bool| {
            let world = retweet_world(true)
                .control(5, control(ConversationControlArm::Community, 90, &[]))
                .key_latency(Source::TesConversationControl, 2, ms(30));
            if root_fails {
                world.fail_edge(Graph::Follows, 90)
            } else {
                world
            }
        };
        for (root_fails, failed_ids) in [(false, &[][..]), (true, &[2])] {
            let hydrated = evaluate_tweets(world(root_fails))
                .hydrate(&requested(&[1, 2, 3, 4]))
                .await;
            assert_eq!(
                hydrated.failed_ids,
                failed_ids.iter().map(|&id| TweetId(id)).collect()
            );
            let scenario = evaluate_tweets(world(root_fails));
            let t0 = tokio::time::Instant::now();
            let evaluated = scenario.evaluate(&requested(&[1, 2, 3, 4])).await;
            assert_eq!(arms(&evaluated.outcomes), [Arm::Complete; 4]);
            let sources = scenario.sources();
            let root_selects: Vec<(Duration, Vec<u64>)> = sources
                .selects()
                .into_iter()
                .zip(sources.starts(Source::Flock))
                .filter_map(|(queries, started)| {
                    let query = queries.iter().find(|q| q.graph == Graph::Follows)?;
                    (query.direction == EdgeDirection::Reverse)
                        .then(|| (started - t0, query.destination_ids.clone()))
                })
                .collect();
            assert_eq!(root_selects, [(ms(0), vec![90])]);
            assert_eq!(
                sources.keys(Source::TesConversationControl),
                [vec![1, 2, 3, 4], vec![5, 6]]
            );
        }
    }

    #[tokio::test]
    async fn a_repeated_retweet_or_source_is_answered_as_it_is_once_in_request_order() {
        let judged = |tweet_ids: &'static [u64]| async move {
            evaluate_tweets(retweet_world(true))
                .evaluate(&requested(tweet_ids))
                .await
                .evaluations()
        };
        let once = judged(&[1, 5]).await;
        assert_eq!(
            judged(&[1, 5, 1, 5, 1]).await,
            [0, 1, 0, 1, 0].map(|i| once[i].clone())
        );
    }

    #[tokio::test]
    async fn a_repeated_retweet_or_source_is_folded_once() {
        #[derive(Default)]
        struct Folds(HashMap<EvaluationKey, usize>);
        impl PostObserver for Folds {
            fn judge(&mut self, key: EvaluationKey, post: &AdmittedPost<'_>) -> Evaluation {
                *self.0.entry(key).or_default() += 1;
                post.evaluate()
            }
        }
        let mut folds = Folds::default();
        evaluate_tweets(retweet_world(true))
            .evaluate_observed(
                RuleEngine::for_tests(),
                &requested(&[1, 5, 1, 5, 1]),
                &mut folds,
            )
            .await;
        let standalone = |tweet_id| EvaluationKey {
            tweet_id: TweetId(tweet_id),
            placement: Placement::Standalone,
        };
        assert_eq!(
            folds.0,
            HashMap::from([
                (standalone(1), 1),
                (standalone(5), 1),
                (EvaluationKey::retweet_source(TweetId(5)), 1),
            ])
        );
    }

    #[tokio::test]
    async fn the_source_of_a_failed_retweet_changes_no_verdict() {
        let world = || retweet_world(true).fail_key(Source::TesTweetForVisibility, 4);
        let judged = |world: InMemorySources| async move {
            let scenario = evaluate_tweets(world);
            let evaluated = scenario.evaluate(&requested(&[1, 2, 3, 4])).await;
            assert_eq!(
                scenario.sources().keys(Source::TesPureCoreData),
                [vec![1, 2, 3, 4], vec![5, 6]]
            );
            evaluated.evaluations()
        };
        let healthy = judged(world()).await;
        assert_eq!(healthy[3], Evaluation::Failed(Lookup::Tweet));
        for source_side in [
            world().user(60, suspended()),
            world().fail_key(Source::TesPureCoreData, 6),
            world().fail_key(Source::GizmoduckAuthor, 60),
            world().fail_edge(Graph::Blocks, 70),
        ] {
            assert_eq!(judged(source_side).await, healthy);
        }
    }

    #[tokio::test]
    async fn a_follower_of_the_source_author_sees_its_fosnr_notice_on_any_retweet() {
        let fosnr_labels = vf_pb::SafetyLabelMap {
            labels: HashMap::from([(
                SafetyLabelType::FOSNR_ABUSE_INSULTS.0,
                vf_pb::SafetyLabel::default(),
            )]),
        };
        let sources = InMemorySources::default()
            .retweet(1, 10, 5, Some(20))
            .tweet(5, 20)
            .labels(5, fosnr_labels)
            .authors(&[10, 20])
            .edge(Graph::Follows, 1, 20);
        let evaluated = evaluate_tweets(sources).evaluate(&requested(&[1])).await;
        assert_eq!(
            evaluated.evaluations(),
            [Evaluation::complete(fosnr(
                true,
                false,
                "fosnr_abuse_insults_follower/soft_intervention/abuse"
            ))]
        );
    }

    #[tokio::test]
    async fn a_retweet_of_a_reaction_post_carries_the_reactions_blur() {
        use crate::rules::fixtures::blurred;
        use crate::scenario::{label_map, reaction_to};
        let adult = Evaluation::complete(blurred(
            InterstitialReason::Sensitive(true),
            "original_tweet_adult_media_propagation/blur/sensitive",
        ));
        for tweet_ids in [&[1, 5][..], &[1]] {
            let sources = InMemorySources::default()
                .retweet(1, 10, 5, Some(20))
                .tweet(5, 20)
                .tweet_features(5, reaction_to(7, 70))
                .labels(7, label_map(SafetyLabelType::NSFW_HIGH_PRECISION))
                .authors(&[10, 20, 70]);
            let evaluations = evaluate_tweets(sources)
                .evaluate(&requested(tweet_ids))
                .await
                .evaluations();
            assert_eq!(evaluations[0], adult, "{tweet_ids:?}");
        }
    }

    #[tokio::test]
    async fn a_viewer_removed_from_the_community_is_limited_on_any_retweet_of_its_post() {
        let limits = ClientCapability::DEFAULT.with(ClientSwitch::CommunityViewerRemovedLimits);
        let world = || {
            InMemorySources::default()
                .retweet(1, 10, 5, Some(20))
                .tweet(5, 20)
                .community_post(5, 500)
                .authors(&[10, 20])
                .removed_from(500)
        };
        let evaluated = evaluate_tweets(world())
            .client(limits)
            .evaluate(&requested(&[1, 5]))
            .await;
        let removed_limit = Evaluation::complete(limited(
            LimitedEngagementReason::CommunityTweetViewerRemoved,
            "community_tweet_viewer_removed/limited_engagement",
        ));
        assert_eq!(
            evaluated.evaluations(),
            [removed_limit.clone(), removed_limit]
        );

        let unrequested_source = evaluate_tweets(world()).client(limits);
        unrequested_source.evaluate(&requested(&[1])).await;
        assert_eq!(
            unrequested_source
                .sources()
                .keys(Source::CommunityViewerRemoved),
            [vec![500]]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_root_follows_the_viewer_by_the_select_that_asked_it() {
        use ConversationControlArm::{MyNetwork, Subscribers};
        let scenario = evaluate_tweets(
            retweet_world(true)
                .control(2, control(MyNetwork, 90, &[]))
                .control(5, control(Subscribers, 90, &[]))
                .edge(Graph::Follows, 90, 1)
                .key_latency(Source::TesConversationControl, 2, Duration::from_millis(30)),
        );
        let evaluated = scenario.evaluate(&requested(&[1, 2, 3, 4])).await;
        assert!(evaluated
            .evaluations()
            .iter()
            .all(|evaluation| matches!(evaluation, Evaluation::Complete { .. })));
        let sources = scenario.sources();
        let root_selects: Vec<String> = batches(sources)
            .lines()
            .filter(|line| line.contains("super_follows-fwd"))
            .map(str::to_owned)
            .collect();
        assert_eq!(
            root_selects,
            [
                "Flock follows-rev[] super_follows-fwd[90] follows-fwd[] blocks-rev[90]",
                "Flock follows-rev[90] super_follows-fwd[] follows-fwd[] blocks-rev[]",
            ]
        );
        assert!(sources.keys(Source::Wingman).is_empty());
    }

    #[tokio::test]
    async fn a_fetched_source_whose_conversation_root_blocks_the_viewer_limits_its_retweet() {
        let scenario = evaluate_tweets(
            InMemorySources::default()
                .retweet(5, 40, 2, Some(20))
                .pure_core(
                    2,
                    PureCoreData {
                        author_id: 20,
                        conversation_id: Some(100),
                        in_reply_to_tweet_id: Some(101),
                        in_reply_to_user_id: Some(99),
                        ..Default::default()
                    },
                )
                .tweet(100, 30)
                .authors(&[20, 40])
                .edge(Graph::Blocks, 30, 1),
        );
        let evaluated = scenario.evaluate(&requested(&[5])).await;
        assert_eq!(
            evaluated.evaluations(),
            [Evaluation::complete(limited(
                LimitedEngagementReason::RootAuthorBlockedViewer,
                "blocked_viewer/limited_engagement/root_author_blocked_viewer",
            ))]
        );
        let sources = scenario.sources();
        assert_eq!(
            batches(sources),
            "\
TesPureCoreData [[5], [2]]
TesTweetForVisibility [[5], [2]]
TesConversationControl [[5], [2]]
SafetyLabels [[5], [2]]
GizmoduckViewer [[1]]
GizmoduckAuthor [[20, 40]]
Flock follows-fwd[20, 40] blocks-rev[20, 40]
Flock blocks-rev[30]"
        );
        assert_eq!(
            sources.keys((Relation::ConversationRoot, Source::TesPureCoreData)),
            [vec![100]]
        );
    }

    #[tokio::test]
    async fn a_fetched_source_that_names_a_source_joins_it_and_its_miss_makes_the_retweet_partial()
    {
        let world = || {
            InMemorySources::default()
                .retweet(1, 10, 5, Some(20))
                .retweet(5, 20, 7, Some(70))
                .authors(&[10, 20, 70])
        };
        let source_incomplete = Evaluation::Partial {
            verdict: allow(),
            fail_open_defaults: Hydrators::empty(),
        };
        let rows = [
            ("found", world().tweet(7, 70), Evaluation::complete(allow())),
            ("not found", world(), source_incomplete.clone()),
            (
                "fails",
                world().tweet(7, 70).fail_key(Source::TesPureCoreData, 7),
                source_incomplete,
            ),
        ];
        for (name, sources, expected) in rows {
            let scenario = evaluate_tweets(sources);
            let evaluated = scenario.evaluate(&requested(&[1])).await;
            assert_eq!(evaluated.evaluations(), [expected], "{name}");
            assert_eq!(
                scenario.sources().keys(Source::TesPureCoreData),
                [vec![1], vec![5], vec![7]],
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn a_requested_stale_source_is_dropped_standalone_and_kept_as_its_retweets_source() {
        use crate::rules::fixtures::dropped;
        let superseded = TweetFeatures {
            latest_edit_tweet_id: Some(6),
            ..Default::default()
        };
        let scenario = Scenario::new(
            InMemorySources::default()
                .retweet(1, 10, 5, Some(50))
                .tweet(5, 50)
                .tweet_features(5, superseded)
                .authors(&[10, 50]),
            SafetyLevel::TimelineHome,
        )
        .viewer(Some(1))
        .retweet_merge(RetweetMerge::Merged);
        let stale = Evaluation::complete(dropped(
            FilteredReason::UnspecifiedReason,
            "stale_tweet/drop/unspecified",
        ));
        let allowed = Evaluation::complete(allow());
        assert_eq!(
            scenario.evaluate(&requested(&[1, 5])).await.evaluations(),
            [allowed.clone(), stale]
        );
        assert_eq!(
            scenario.evaluate(&requested(&[1])).await.evaluations(),
            [allowed]
        );
    }

    #[tokio::test]
    async fn each_request_kind_labels_its_phase_samples() {
        use crate::metrics::RetweetSources::{Fetched, InBatch, NoSource};
        let scenario = evaluate_tweets(retweet_world(true));
        for (tweet_ids, expected) in [
            (&[2][..], NoSource),
            (&[1, 2, 3, 5], InBatch),
            (&[1, 2, 3, 4], Fetched),
        ] {
            let evaluated = scenario.evaluate(&requested(tweet_ids)).await;
            assert_eq!(evaluated.retweet_sources, expected, "{tweet_ids:?}");
        }
        let plain = scenario.retweet_merge(RetweetMerge::Unmerged);
        let evaluated = plain.evaluate(&requested(&[1, 2, 3, 4])).await;
        assert_eq!(evaluated.retweet_sources, NoSource);
        assert_eq!(<&str>::from(NoSource), "none");
    }

    #[tokio::test(start_paused = true)]
    async fn a_conversation_root_landing_does_not_drop_an_in_flight_retweet_sources_community_moderator_lookup(
    ) {
        use crate::metrics::families::HYDRATOR_UNASKED_KEYS;
        use crate::metrics::Metrics;
        use crate::models::CommunityModeration;
        use crate::rules::fixtures::dropped;
        let ms = Duration::from_millis;
        let nested = PureCoreData {
            author_id: 30,
            conversation_id: Some(100),
            in_reply_to_tweet_id: Some(101),
            in_reply_to_user_id: Some(99),
            ..Default::default()
        };
        let world = || {
            InMemorySources::default()
                .retweet(1, 10, 5, Some(20))
                .tweet(5, 20)
                .community_post(5, 500)
                .community_moderation(
                    5,
                    CommunityModeration {
                        is_hidden: true,
                        is_author_removed: false,
                    },
                )
                .pure_core(2, nested.clone())
                .tweet(100, 40)
                .authors(&[10, 20, 30, 40])
                .key_latency(Source::TesPureCoreData, 5, ms(50))
                .key_latency(Source::TesTweetForVisibility, 5, ms(5))
                .key_latency(Source::CommunityModeration, 5, ms(20))
                .key_latency(
                    (Relation::ConversationRoot, Source::TesPureCoreData),
                    100,
                    ms(15),
                )
        };
        for (is_moderator, expected) in [
            (true, Evaluation::complete(allow())),
            (
                false,
                Evaluation::complete(dropped(
                    FilteredReason::UnspecifiedReason,
                    "hidden_community_tweet/drop/unspecified",
                )),
            ),
        ] {
            let sources = if is_moderator {
                world().moderator_of(500)
            } else {
                world()
            };
            let (metrics, recording) = Metrics::recording();
            let scenario = evaluate_tweets(sources).metrics(metrics);
            let evaluated = scenario.evaluate(&requested(&[1, 2])).await;
            assert_eq!(evaluated.evaluations()[0], expected, "{is_moderator}");
            assert_eq!(
                scenario.sources().keys(Source::CommunityModerator),
                [vec![500]],
                "{is_moderator}"
            );
            assert!(
                recording.take(&HYDRATOR_UNASKED_KEYS.family).is_empty(),
                "{is_moderator}"
            );
        }
    }

    #[tokio::test]
    async fn retweet_with_stale_share_author_resolves_author_from_in_batch_source() {
        let world = InMemorySources::default()
            .tweet(2, 13)
            .retweet(3, 100, 2, Some(10))
            .authors(&[10, 13, 100]);
        let scenario = evaluate_tweets(world);
        let batch = scenario.evaluate(&requested(&[2, 3])).await.evaluations();
        let alone = scenario.evaluate(&requested(&[3])).await.evaluations();
        assert_eq!(batch[1], Evaluation::complete(allow()));
        assert_eq!(batch[1], alone[0]);
    }

    #[tokio::test]
    async fn unauthored_retweet_whose_source_is_also_a_quote_outer_resolves_author_from_pure_core()
    {
        use crate::hydration::fallback_cache::FallbackCaches;
        use crate::metrics::{Endpoint, Metrics, RequestLevel};
        use crate::models::{PlacedCandidate, Placement, RawCandidate, RequestViewer, TweetId};
        use crate::params::ClientSwitches;
        use crate::post_evaluator::PostEvaluator;
        use crate::rules::{NoTrace, RuleEngine};
        use std::sync::Arc;

        let world = || {
            InMemorySources::default()
                .tweet(3, 30)
                .tweet(4, 40)
                .quote(3, 4, 40)
                .retweet(5, 50, 3, None)
                .authors(&[30, 40, 50])
        };
        let caches = Arc::new(FallbackCaches {
            tweets: Some(crate::hydration::tweet_fallback_cache(16)),
            authors: None,
            pure_core_read_through: true,
        });
        let switches = ClientSwitches::for_tests();
        let metrics = Metrics::none().request(
            Endpoint::EvaluateTweets,
            RequestLevel::Named(SafetyLevel::TimelineHomeHydration),
        );
        let eval_items = |items: Vec<PlacedCandidate>| {
            let evaluator = PostEvaluator::new(
                Arc::new(world()),
                RuleEngine::for_tests(),
                Arc::clone(&caches),
                Metrics::none(),
            );
            let switches = &switches;
            let metrics = &metrics;
            async move {
                let batch = crate::ingress::evaluate_tweets_batch(
                    evaluator.rule_engine(),
                    switches,
                    RequestViewer::default(),
                    SafetyLevel::TimelineHomeHydration,
                    items,
                );
                let (_, outcomes, _) = evaluator.run(batch, metrics, &mut NoTrace).await;
                outcomes
                    .into_iter()
                    .map(|o| o.evaluation)
                    .collect::<Vec<_>>()
            }
        };
        let inner_quoted = PlacedCandidate {
            candidate: RawCandidate {
                tweet_id: TweetId(4),
                request_author_id: None,
            },
            placement: Placement::InnerQuoted { outer: TweetId(3) },
        };
        let _ = eval_items(vec![inner_quoted]).await;
        let evals = eval_items(vec![
            inner_quoted,
            PlacedCandidate::standalone(RawCandidate {
                tweet_id: TweetId(5),
                request_author_id: None,
            }),
        ])
        .await;
        assert_eq!(evals[1], Evaluation::complete(allow()));
    }

    #[tokio::test(start_paused = true)]
    async fn quoted_tweet_landing_does_not_wipe_in_flight_retweet_source_author() {
        use crate::hydration::Lookup;
        use crate::metrics::{Endpoint, Metrics, RequestLevel};
        use crate::models::{PlacedCandidate, Placement, RawCandidate, RequestViewer, TweetId};
        use crate::params::ClientSwitches;
        use crate::post_evaluator::PostEvaluator;
        use crate::rules::{NoTrace, RuleEngine};
        use std::sync::Arc;

        let world = InMemorySources::default()
            .tweet(9, 90)
            .tweet(6, 60)
            .quote(9, 4, 40)
            .retweet(5, 50, 6, Some(60))
            .authors(&[40, 50, 90])
            .key_latency(Source::TesPureCoreData, 6, Duration::from_millis(50))
            .fail_key(Source::TesPureCoreData, 6);
        let evaluator = PostEvaluator::new(
            Arc::new(world),
            RuleEngine::for_tests(),
            Arc::default(),
            Metrics::none(),
        );
        let switches = ClientSwitches::for_tests();
        let batch = crate::ingress::evaluate_tweets_batch(
            evaluator.rule_engine(),
            &switches,
            RequestViewer::default(),
            SafetyLevel::TimelineHomeHydration,
            vec![
                PlacedCandidate::standalone(RawCandidate {
                    tweet_id: TweetId(9),
                    request_author_id: None,
                }),
                PlacedCandidate {
                    candidate: RawCandidate {
                        tweet_id: TweetId(4),
                        request_author_id: None,
                    },
                    placement: Placement::InnerQuoted { outer: TweetId(9) },
                },
                PlacedCandidate::standalone(RawCandidate {
                    tweet_id: TweetId(5),
                    request_author_id: None,
                }),
            ],
        );
        let metrics = Metrics::none().request(
            Endpoint::EvaluateTweets,
            RequestLevel::Named(SafetyLevel::TimelineHomeHydration),
        );
        let (_, outcomes, _) = evaluator.run(batch, &metrics, &mut NoTrace).await;
        assert_eq!(
            outcomes[2].evaluation,
            Evaluation::NotFound(Lookup::SharedAuthor)
        );
    }
}
