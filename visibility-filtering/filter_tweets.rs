use crate::ingress;
use crate::metrics::{self as ft_metrics, Endpoint, RequestLevel, RequestMetrics};
use crate::params::ClientSwitches;
use crate::post_evaluator::{NoTrace, PostEvaluator};
use crate::rules::{SafetyLevel, WireLevel};
use crate::treatment;
use prost::bytes::BufMut;
use prost::encoding::{
    encode_key, encode_varint, encoded_len_varint, key_len, message, uint64, WireType,
};
use prost::Message;
use std::sync::Arc;
use tonic::codec::{Codec, EncodeBuf, Encoder};
use tonic::{Request, Response, Status};
use tonic_prost::ProstDecoder;
use xai_visibility_filtering_proto as vf_pb;

pub(crate) struct DirectTweetVisibilityResult {
    pub(crate) tweet_id: u64,
    pub(crate) action: vf_pb::Action,
    pub(crate) filtered_reason: Option<vf_pb::FilteredReason>,
    pub(crate) safety_labels: Option<Arc<vf_pb::SafetyLabelMap>>,
}

impl DirectTweetVisibilityResult {
    pub(crate) fn into_proto(self) -> vf_pb::TweetVisibilityResult {
        vf_pb::TweetVisibilityResult {
            tweet_id: self.tweet_id,
            action: Some(self.action),
            filtered_reason: self.filtered_reason,
            safety_labels: self.safety_labels.map(Arc::unwrap_or_clone),
        }
    }

    fn encode(&self, buf: &mut impl BufMut) {
        let id_len = if self.tweet_id == 0 {
            0
        } else {
            uint64::encoded_len(1, &self.tweet_id)
        };
        let action_len = message::encoded_len(2, &self.action);
        let reason_len = self
            .filtered_reason
            .as_ref()
            .map_or(0, |reason| message::encoded_len(3, reason));
        let labels_msg_len = self
            .safety_labels
            .as_ref()
            .map(|labels| labels.encoded_len());
        let labels_len =
            labels_msg_len.map_or(0, |len| key_len(4) + encoded_len_varint(len as u64) + len);
        let entry_len = id_len + action_len + reason_len + labels_len;

        encode_key(1, WireType::LengthDelimited, buf);
        encode_varint(entry_len as u64, buf);
        if self.tweet_id != 0 {
            uint64::encode(1, &self.tweet_id, buf);
        }
        message::encode(2, &self.action, buf);
        if let Some(reason) = &self.filtered_reason {
            message::encode(3, reason, buf);
        }
        if let (Some(labels), Some(len)) = (&self.safety_labels, labels_msg_len) {
            encode_key(4, WireType::LengthDelimited, buf);
            encode_varint(len as u64, buf);
            labels.encode_raw(buf);
        }
    }
}

pub(crate) struct DirectFilterTweetsResponse {
    pub(crate) results: Vec<DirectTweetVisibilityResult>,
}

impl DirectFilterTweetsResponse {
    fn encode(&self, buf: &mut impl BufMut) {
        for result in &self.results {
            result.encode(buf);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct FilterTweetsCodec;

impl Codec for FilterTweetsCodec {
    type Encode = DirectFilterTweetsResponse;
    type Decode = vf_pb::VisibilityFilterRequest;
    type Encoder = Self;
    type Decoder = ProstDecoder<vf_pb::VisibilityFilterRequest>;

    fn encoder(&mut self) -> Self {
        *self
    }

    fn decoder(&mut self) -> Self::Decoder {
        ProstDecoder::default()
    }
}

impl Encoder for FilterTweetsCodec {
    type Item = DirectFilterTweetsResponse;
    type Error = Status;

    fn encode(
        &mut self,
        response: DirectFilterTweetsResponse,
        buf: &mut EncodeBuf<'_>,
    ) -> Result<(), Status> {
        response.encode(buf);
        Ok(())
    }
}

pub struct FilterTweetsEndpoint {
    post_evaluator: Arc<PostEvaluator>,
    client_switches: ClientSwitches,
}

impl FilterTweetsEndpoint {
    pub(crate) fn new(post_evaluator: Arc<PostEvaluator>, client_switches: ClientSwitches) -> Self {
        Self {
            post_evaluator,
            client_switches,
        }
    }

    pub async fn handle(
        &self,
        request: Request<vf_pb::VisibilityFilterRequest>,
    ) -> Result<Response<vf_pb::VisibilityFilterResponse>, Status> {
        let response = self.handle_direct(request).await?;
        Ok(response.map(|direct| vf_pb::VisibilityFilterResponse {
            results: direct
                .results
                .into_iter()
                .map(DirectTweetVisibilityResult::into_proto)
                .collect(),
        }))
    }

    pub(crate) async fn handle_direct(
        &self,
        request: Request<vf_pb::VisibilityFilterRequest>,
    ) -> Result<Response<DirectFilterTweetsResponse>, Status> {
        let safety_level =
            ingress::level(WireLevel::FilterTweets(request.get_ref().safety_level()));
        ft_metrics::observe_request(
            self.post_evaluator.metrics(),
            Endpoint::FilterTweets,
            RequestLevel::of(safety_level.as_ref().ok().copied()),
            request,
            |request, context, metrics| self.handle_inner(request, context, metrics, safety_level),
        )
        .await
    }

    async fn handle_inner(
        &self,
        request: Request<vf_pb::VisibilityFilterRequest>,
        context: xai_x_rpc::CallContext,
        metrics: RequestMetrics,
        safety_level: Result<SafetyLevel, Status>,
    ) -> Result<Response<DirectFilterTweetsResponse>, Status> {
        let req = request.into_inner();
        ft_metrics::record_batch_size(&metrics, req.tweets.len());
        let safety_level = safety_level?;
        let request = ingress::filter_tweets(req);

        let request = ingress::filter_tweets_batch(
            self.post_evaluator.rule_engine(),
            &self.client_switches,
            request.viewer,
            safety_level,
            request.rows,
        );
        let (hydrated, outcomes) = context
            .scope(self.post_evaluator.run(request, &metrics, &mut NoTrace))
            .await;
        self.client_switches
            .log_exposures(&hydrated.hydration().viewer().facts);
        drop(hydrated);
        ft_metrics::record_sent(
            &metrics,
            outcomes.iter().map(|outcome| &outcome.evaluation),
            0,
        );

        let results = outcomes
            .into_iter()
            .map(treatment::direct_filter_tweets_result)
            .collect();

        Ok(Response::new(DirectFilterTweetsResponse { results }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydration::sources::InMemorySources;
    use crate::hydration::sources::Source;
    use crate::metrics::Metrics;
    use crate::proptest::{check_prop, shrink_vec, Rng, Shrink};
    use crate::rules::RuleEngine;
    use std::collections::HashMap;

    async fn gizmoduck_calls(viewer_id: Option<u64>) -> usize {
        let sources = Arc::new(InMemorySources::default());
        let endpoint = FilterTweetsEndpoint::new(
            Arc::new(PostEvaluator::new(
                Arc::<InMemorySources>::clone(&sources),
                RuleEngine::for_tests(),
                Arc::default(),
                Metrics::none(),
            )),
            ClientSwitches::for_tests(),
        );
        let response = endpoint
            .handle(Request::new(vf_pb::VisibilityFilterRequest {
                safety_level: vf_pb::SafetyLevel::TimelineHome.into(),
                tweets: vec![vf_pb::TweetInput {
                    tweet_id: 2,
                    author_id: Some(20),
                }],
                viewer_id,
                country_code: None,
            }))
            .await
            .unwrap();
        assert_eq!(response.into_inner().results.len(), 1);
        sources
            .calls()
            .into_iter()
            .filter(|source| matches!(source, Source::GizmoduckViewer | Source::GizmoduckAuthor))
            .count()
    }

    #[tokio::test]
    async fn endpoint_treats_zero_viewer_id_as_logged_out() {
        let logged_out = gizmoduck_calls(None).await;
        assert_eq!(gizmoduck_calls(Some(0)).await, logged_out);
        assert_eq!(gizmoduck_calls(Some(u64::MAX)).await, logged_out);
        assert_eq!(gizmoduck_calls(Some(42)).await, logged_out + 1);
    }

    #[test]
    fn direct_response_encodes_the_generated_bytes() {
        let populated_labels = vf_pb::SafetyLabelMap {
            labels: HashMap::from([
                (
                    3,
                    vf_pb::SafetyLabel {
                        score: Some(0.75),
                        source: Some("botmaker".to_owned()),
                        applicable_countries: vec!["us".to_owned(), "gb".to_owned()],
                        ..Default::default()
                    },
                ),
                (17, vf_pb::SafetyLabel::default()),
            ]),
        };
        let rows = vec![
            DirectTweetVisibilityResult {
                tweet_id: 0,
                action: vf_pb::Action {
                    kind: Some(vf_pb::action::Kind::Allow(true)),
                },
                filtered_reason: None,
                safety_labels: None,
            },
            DirectTweetVisibilityResult {
                tweet_id: 42,
                action: vf_pb::Action {
                    kind: Some(vf_pb::action::Kind::Drop(vf_pb::DropReason {})),
                },
                filtered_reason: Some(vf_pb::FilteredReason {
                    reason: Some(vf_pb::filtered_reason::Reason::AuthorIsSuspended(true)),
                }),
                safety_labels: Some(Arc::new(vf_pb::SafetyLabelMap::default())),
            },
            DirectTweetVisibilityResult {
                tweet_id: 999_999,
                action: vf_pb::Action {
                    kind: Some(vf_pb::action::Kind::Interstitial(true)),
                },
                filtered_reason: Some(vf_pb::FilteredReason {
                    reason: Some(vf_pb::filtered_reason::Reason::ContainNsfwMedia(true)),
                }),
                safety_labels: Some(Arc::new(populated_labels)),
            },
        ];
        let mut direct_bytes = Vec::new();
        let direct = DirectFilterTweetsResponse { results: rows };
        direct.encode(&mut direct_bytes);

        let expected = vf_pb::VisibilityFilterResponse {
            results: direct
                .results
                .into_iter()
                .map(DirectTweetVisibilityResult::into_proto)
                .collect(),
        };
        let decoded = vf_pb::VisibilityFilterResponse::decode(direct_bytes.as_slice()).unwrap();
        assert_eq!(decoded, expected);
        assert_eq!(direct_bytes.len(), expected.encode_to_vec().len());
    }

    #[derive(Clone, Debug)]
    struct FilterTweetsRowSpec {
        tweet_id: u64,
        action: vf_pb::Action,
        filtered_reason: Option<vf_pb::FilteredReason>,
        safety_labels: Option<vf_pb::SafetyLabelMap>,
    }

    #[derive(Clone, Debug)]
    struct DirectFilterTweetsCase {
        rows: Vec<FilterTweetsRowSpec>,
    }

    fn gen_action(rng: &mut Rng) -> vf_pb::Action {
        let kind = match rng.next_usize(8) {
            0 => None,
            1 => Some(vf_pb::action::Kind::NotEvaluated(rng.bool())),
            2 => Some(vf_pb::action::Kind::Allow(rng.bool())),
            3 => Some(vf_pb::action::Kind::Drop(vf_pb::DropReason {})),
            4 => Some(vf_pb::action::Kind::Interstitial(rng.bool())),
            5 => Some(vf_pb::action::Kind::Downrank(rng.bool())),
            6 => Some(vf_pb::action::Kind::Tombstone(rng.bool())),
            _ => Some(vf_pb::action::Kind::Avoid(rng.bool())),
        };
        vf_pb::Action { kind }
    }

    impl DirectFilterTweetsCase {
        fn generate(rng: &mut Rng) -> Self {
            use vf_pb::filtered_reason::Reason;

            let len = rng.next_usize(7);
            let rows = (0..len)
                .map(|_| {
                    let tweet_id = match rng.next_usize(5) {
                        0 => 0,
                        1 => u64::MAX,
                        2 => 1,
                        _ => rng.next_u64(),
                    };
                    let filtered_reason = (!rng.weighted(1, 3)).then(|| {
                        let reason = match rng.next_usize(18) {
                            0 => None,
                            1 => Some(Reason::ContainNsfwMedia(true)),
                            2 => Some(Reason::AuthorBlockViewer(true)),
                            3 => Some(Reason::PossiblyUndesirable(true)),
                            4 => Some(Reason::UnspecifiedReason(true)),
                            5 => Some(Reason::AuthorAccountIsInactive(true)),
                            6 => Some(Reason::AuthorIsProtected(true)),
                            7 => Some(Reason::AuthorIsUnsafe(true)),
                            8 => Some(Reason::ReportedTweet(true)),
                            9 => Some(Reason::TweetMatchesViewerMutedKeyword(
                                vf_pb::KeywordMatch {
                                    keyword: rng.string(8),
                                },
                            )),
                            10 => Some(Reason::TweetIsBounced(true)),
                            11 => Some(Reason::SafetyResult(vf_pb::SafetyResult {
                                action: Some(gen_action(rng)),
                            })),
                            12 => Some(Reason::AuthorIsDeactivated(true)),
                            13 => Some(Reason::AuthorIsSuspended(true)),
                            14 => Some(Reason::ViewerMutesAuthor(true)),
                            15 => Some(Reason::TweetIsNullcast(true)),
                            16 => Some(Reason::ExclusiveTweet(true)),
                            _ => Some(Reason::ViewerBlocksAuthor(true)),
                        };
                        vf_pb::FilteredReason { reason }
                    });
                    let safety_labels = match rng.next_usize(3) {
                        0 => None,
                        1 => Some(vf_pb::SafetyLabelMap::default()),
                        _ => {
                            let n = rng.range_usize(1, 3);
                            let mut labels = HashMap::with_capacity(n);
                            for _ in 0..n {
                                let lt = *rng.choose(&[0i32, 1, 5, 19, 42]);
                                labels.insert(
                                    lt,
                                    vf_pb::SafetyLabel {
                                        score: rng.bool().then(|| {
                                            f64::from(u32::try_from(rng.next_usize(100)).unwrap())
                                                / 100.0
                                        }),
                                        source: rng.bool().then(|| rng.string(8)),
                                        applicable_countries: (0..rng.next_usize(3))
                                            .map(|_| rng.string(2))
                                            .collect(),
                                        ..Default::default()
                                    },
                                );
                            }
                            Some(vf_pb::SafetyLabelMap { labels })
                        }
                    };
                    FilterTweetsRowSpec {
                        tweet_id,
                        action: gen_action(rng),
                        filtered_reason,
                        safety_labels,
                    }
                })
                .collect();
            Self { rows }
        }
    }

    impl Shrink for DirectFilterTweetsCase {
        fn shrink(&self) -> Vec<Self> {
            shrink_vec(&self.rows, 0)
                .into_iter()
                .map(|rows| Self { rows })
                .collect()
        }
    }

    #[test]
    fn filter_tweets_direct_encoder_matches_prost_generated_codec() {
        check_prop(
            "filter_tweets_direct_encoder_matches_prost_generated_codec",
            300,
            DirectFilterTweetsCase::generate,
            |case| {
                let direct = DirectFilterTweetsResponse {
                    results: case
                        .rows
                        .iter()
                        .map(|row| DirectTweetVisibilityResult {
                            tweet_id: row.tweet_id,
                            action: row.action,
                            filtered_reason: row.filtered_reason.clone(),
                            safety_labels: row.safety_labels.clone().map(Arc::new),
                        })
                        .collect(),
                };
                let mut direct_bytes = Vec::new();
                direct.encode(&mut direct_bytes);

                let expected = vf_pb::VisibilityFilterResponse {
                    results: direct
                        .results
                        .into_iter()
                        .map(DirectTweetVisibilityResult::into_proto)
                        .collect(),
                };
                let generated_bytes = expected.encode_to_vec();
                if direct_bytes != generated_bytes {
                    return Err(format!(
                        "direct encode bytes ({} B) != prost encode bytes ({} B)",
                        direct_bytes.len(),
                        generated_bytes.len()
                    ));
                }
                let decoded = vf_pb::VisibilityFilterResponse::decode(direct_bytes.as_slice())
                    .map_err(|e| format!("prost decode failed: {e}"))?;
                if decoded != expected {
                    return Err(format!(
                        "decoded VisibilityFilterResponse mismatch:\n  decoded:  {decoded:?}\n  expected: {expected:?}"
                    ));
                }
                Ok(())
            },
        );
    }
}
