use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::Cursor;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::Duration;

use strum::VariantArray;
use thrift::protocol::{
    TBinaryInputProtocol, TBinaryOutputProtocol, TFieldIdentifier, TOutputProtocol,
    TStructIdentifier, TType,
};
use tokio::sync::Notify;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::codec::CompressionEncoding;
use tonic::transport::{Channel, Server};
use tonic::{Code, Request, Response, Status};
use xai_strato::MValCodec;
use xai_visibility_filtering_proto as vf_pb;
use xai_visibility_filtering_proto::visibility_filtering_service_server::{
    VisibilityFilteringService, VisibilityFilteringServiceServer,
};
use xai_x_thrift::action as thrift_action;
use xai_x_thrift::safety_level::SafetyLevel as ThriftSafetyLevel;
use xai_x_thrift::safety_result::{
    FilteredReason as ThriftFilteredReason, SafetyResult as ThriftSafetyResult,
    SafetyResultReason as ThriftSafetyResultReason,
};
use xai_x_thrift::tweet_service::{
    TweetFieldsResultFailed, TweetFieldsResultFiltered, TweetFieldsResultFound,
    TweetFieldsResultNotFound, TweetFieldsResultState,
};

use crate::evaluated::{EvaluationResult, MAX_RESULT_STATE_BYTES};
use crate::graphql_results::{
    COPY, TRANSLATIONS, appealable_policy_slug_link, blurred_image_interstitial_resnames,
    contextual_thrift_interstitial_resname_link, is_drop_exclusive_tweet, is_drop_premium_tweet,
    is_nsfw_logged_out, is_nsfw_viewer_has_no_stated_age, is_nsfw_viewer_is_underage, is_rtl,
    tombstone_resname_and_link, translate,
};
use crate::links;
use crate::models::{
    Action, DropReason, FilteredReason, KeywordMatch, SafetyResult, SafetyResultReason,
};
use crate::notifications::{
    Notification, NotificationKind, NotificationOutcome, NotificationsClient, PostKind,
    PostNotification,
};
use crate::test_support::RecordingReceiver;
use crate::tweet_safety_label::{
    ProdTweetSafetyLabelClient, SafetyLabelFailure, SafetyLabelsBackend, TweetSafetyLabelClient,
    channel_error_to_status, channel_params,
};
use crate::vf_client::{
    SafetyLevel, TweetVisibility, VfClient, XAI_VF_MAX_BATCH_SIZE, XaiVfClient,
    action_from_strato_reason, plan_evaluate_chunks, to_proto_safety_level,
};
use crate::vf_rpc::{
    ClientRpc, RpcCall, VfChannelError, VfDiscovery, env_override, visibility_tls_domain,
};

fn write_empty_struct(proto: &mut dyn TOutputProtocol, name: &str) {
    proto
        .write_struct_begin(&TStructIdentifier::new(name))
        .unwrap();
    proto.write_field_stop().unwrap();
    proto.write_struct_end().unwrap();
}

fn encode_action_field(field_id: i16) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut proto = TBinaryOutputProtocol::new(&mut buf, true);
    proto
        .write_struct_begin(&TStructIdentifier::new("Action"))
        .unwrap();
    proto
        .write_field_begin(&TFieldIdentifier::new("arm", TType::Struct, field_id))
        .unwrap();
    write_empty_struct(&mut proto, "Arm");
    proto.write_field_end().unwrap();
    proto.write_field_stop().unwrap();
    proto.write_struct_end().unwrap();
    buf
}

#[test]
fn thrift_tombstone_action_decodes_as_tombstone_and_does_not_fail_open_to_allow() {
    let bytes = encode_action_field(6);
    let mut cursor = Cursor::new(bytes);
    let mut proto = TBinaryInputProtocol::new(&mut cursor, true);
    let action = Action::from_thrift(&mut proto);
    assert_eq!(
        action,
        Action::Tombstone,
        "Thrift Action arm 6 (Tombstone) must not decode as NotEvaluated"
    );

    let reason = Some(FilteredReason::SafetyResult(SafetyResult {
        reason: None,
        action,
    }));
    assert_eq!(
        action_from_strato_reason(&reason),
        Action::Tombstone,
        "StratoVfClient must not turn Tombstone into Allow"
    );
}

#[test]
fn thrift_safety_result_unknown_reason_decodes_as_none_not_episodic() {
    for raw_reason in [-1i32, 0, 33, i32::MAX] {
        let mut buf = Vec::new();
        let mut proto = TBinaryOutputProtocol::new(&mut buf, true);
        proto
            .write_struct_begin(&TStructIdentifier::new("SafetyResult"))
            .unwrap();
        proto
            .write_field_begin(&TFieldIdentifier::new("reason", TType::I32, 1))
            .unwrap();
        proto.write_i32(raw_reason).unwrap();
        proto.write_field_end().unwrap();
        proto
            .write_field_begin(&TFieldIdentifier::new("action", TType::Struct, 2))
            .unwrap();
        proto
            .write_struct_begin(&TStructIdentifier::new("Action"))
            .unwrap();
        proto
            .write_field_begin(&TFieldIdentifier::new("drop", TType::Struct, 3))
            .unwrap();
        write_empty_struct(&mut proto, "Drop");
        proto.write_field_end().unwrap();
        proto.write_field_stop().unwrap();
        proto.write_struct_end().unwrap();
        proto.write_field_end().unwrap();
        proto.write_field_stop().unwrap();
        proto.write_struct_end().unwrap();

        let mut cursor = Cursor::new(buf);
        let mut input = TBinaryInputProtocol::new(&mut cursor, true);
        let decoded = SafetyResult::from_thrift(&mut input);
        assert_eq!(
            decoded.reason,
            None,
            "unknown SafetyResultReason tag {raw_reason} must not fabricate {:?}",
            SafetyResultReason::Episodic
        );
    }
}

#[test]
fn underscore_regional_locale_tags_match_hyphenated_catalogs() {
    for (resname, hyphen, variants) in [
        ("learn_more_link", "zh-tw", ["zh_tw", "zh_TW", "ZH_TW"]),
        ("learn_more_link", "zh-cn", ["zh_cn", "zh_CN", "ZH_CN"]),
        (
            "add_your_birthdate_link",
            "en-gb",
            ["en_gb", "en_GB", "EN_GB"],
        ),
        (
            "interstitial.blocked",
            "ar-x-fm",
            ["ar_x_fm", "ar_X_FM", "AR_x_fm"],
        ),
    ] {
        let expected = translate(resname, hyphen).expect("hyphenated tag must exist");
        for variant in variants {
            assert_eq!(
                translate(resname, variant),
                Some(expected),
                "translate({resname:?}, {variant:?}) should match {hyphen:?}"
            );
        }
    }
    assert!(is_rtl("ar_x_fm"));
    assert!(is_rtl("AR_X_FM"));
}

async fn serve_vf<S: VisibilityFilteringService>(
    stub: S,
) -> (Channel, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        Server::builder()
            .add_service(
                VisibilityFilteringServiceServer::new(stub)
                    .accept_compressed(CompressionEncoding::Zstd)
                    .send_compressed(CompressionEncoding::Zstd),
            )
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });
    let channel = tonic::transport::Endpoint::from_shared(format!("http://{addr}"))
        .unwrap()
        .connect()
        .await
        .unwrap();
    (channel, handle)
}

#[tokio::test]
async fn get_safety_labels_marks_omitted_ids_failed_and_drops_unsolicited_ids() {
    struct PartialAndUnsolicitedLabels;

    #[tonic::async_trait]
    impl VisibilityFilteringService for PartialAndUnsolicitedLabels {
        async fn get_safety_labels(
            &self,
            _: Request<vf_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
            Ok(Response::new(vf_pb::GetSafetyLabelsResponse {
                results: HashMap::from([
                    (1, vf_pb::SafetyLabelMap::default()),
                    (998, vf_pb::SafetyLabelMap::default()),
                ]),
                failed_ids: vec![999],
            }))
        }
    }

    let (channel, handle) = serve_vf(PartialAndUnsolicitedLabels).await;
    let sr = Arc::new(RecordingReceiver::default());
    let client =
        ProdTweetSafetyLabelClient::from_channel_for_test(SafetyLabelsBackend::Vf, channel)
            .with_timeout_ms(5_000)
            .with_stats(sr.clone());
    let batch = client.get_safety_labels(vec![1, 2, 3]).await.unwrap();
    handle.abort();

    let requested: HashSet<u64> = [1, 2, 3].into_iter().collect();
    let label_keys: HashSet<u64> = batch.labels.keys().copied().collect();
    let failure_keys: HashSet<u64> = batch.failures.keys().copied().collect();

    assert!(
        label_keys.is_disjoint(&failure_keys),
        "labels and failures must be disjoint"
    );
    assert_eq!(
        &label_keys | &failure_keys,
        requested,
        "labels U failures must exactly partition requested IDs"
    );
    assert_eq!(
        batch.failures,
        HashMap::from([
            (2, SafetyLabelFailure::LookupFailed),
            (3, SafetyLabelFailure::LookupFailed),
        ])
    );
    assert_eq!(
        sr.counter("vf_client_get_safety_labels_failed_tweets"),
        2,
        "failed_tweets must count the 2 omitted requested IDs (not unsolicited 999)"
    );
    assert_eq!(
        sr.counter("vf_client_get_safety_labels_requests|outcome=degraded"),
        1
    );

    struct CrossBatchLeak;
    #[tonic::async_trait]
    impl VisibilityFilteringService for CrossBatchLeak {
        async fn get_safety_labels(
            &self,
            req: Request<vf_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
            if req.into_inner().tweet_ids == [2] {
                Err(Status::unavailable("batch 2 failed"))
            } else {
                Ok(Response::new(vf_pb::GetSafetyLabelsResponse {
                    results: HashMap::from([
                        (1, vf_pb::SafetyLabelMap::default()),
                        (2, vf_pb::SafetyLabelMap::default()),
                    ]),
                    failed_ids: vec![],
                }))
            }
        }
    }
    let (channel, handle) = serve_vf(CrossBatchLeak).await;
    let sr = Arc::new(RecordingReceiver::default());
    let client =
        ProdTweetSafetyLabelClient::from_channel_for_test(SafetyLabelsBackend::Vf, channel)
            .with_max_batch_size(2)
            .with_stats(sr);
    let batch = client.get_safety_labels(vec![1, 1, 2]).await.unwrap();
    handle.abort();
    assert_eq!(batch.labels.keys().copied().collect::<Vec<_>>(), vec![1]);
    assert_eq!(
        batch.failures,
        HashMap::from([(2, SafetyLabelFailure::BatchFailed)])
    );
}

#[tokio::test]
async fn filter_tweets_preserves_answered_duplicate_and_counts_distinct_failures() {
    struct FailSmallChunkService;

    #[tonic::async_trait]
    impl VisibilityFilteringService for FailSmallChunkService {
        async fn filter_tweets(
            &self,
            request: Request<vf_pb::VisibilityFilterRequest>,
        ) -> Result<Response<vf_pb::VisibilityFilterResponse>, Status> {
            let tweets = request.into_inner().tweets;
            if tweets.len() < XAI_VF_MAX_BATCH_SIZE {
                return Err(Status::unavailable("trailing chunk failed"));
            }
            let results = tweets
                .iter()
                .map(|t| vf_pb::TweetVisibilityResult {
                    tweet_id: t.tweet_id,
                    action: Some(vf_pb::Action {
                        kind: Some(vf_pb::action::Kind::Allow(true)),
                    }),
                    filtered_reason: None,
                    safety_labels: None,
                })
                .collect();
            Ok(Response::new(vf_pb::VisibilityFilterResponse { results }))
        }
    }

    let (channel, handle) = serve_vf(FailSmallChunkService).await;

    let mut ids: Vec<u64> = (1..=XAI_VF_MAX_BATCH_SIZE as u64).collect();
    ids.push(1);
    let sr = Arc::new(RecordingReceiver::default());
    let client = XaiVfClient::from_channel(channel.clone())
        .with_timeout_ms(5_000)
        .with_stats(sr.clone());
    let out = client
        .get_result(ids, SafetyLevel::TimelineHome, 99, None)
        .await;

    assert!(
        matches!(out.get(&1), Some(Ok(v)) if v.action == Action::Allow),
        "failed duplicate chunk must not clobber an already answered verdict for id 1"
    );
    assert_eq!(
        sr.counter("vf_client_filter_tweets_failed_tweets"),
        0,
        "no distinct tweet id failed"
    );
    assert_eq!(
        sr.counter("vf_client_filter_tweets_requests|outcome=completed"),
        1
    );

    let sr = Arc::new(RecordingReceiver::default());
    let client = XaiVfClient::from_channel(channel)
        .with_timeout_ms(5_000)
        .with_stats(sr.clone());
    let out = client
        .get_result(vec![7, 7], SafetyLevel::TimelineHome, 99, None)
        .await;
    handle.abort();

    assert_eq!(out.len(), 1);
    assert!(out[&7].is_err());
    assert_eq!(
        sr.counter("vf_client_filter_tweets_failed_tweets"),
        1,
        "failed_tweets must match distinct Err entries in returned map"
    );
    assert_eq!(
        sr.counter("vf_client_filter_tweets_requests|outcome=degraded"),
        1
    );
}

#[tokio::test]
async fn filter_tweets_ignores_unsolicited_response_ids() {
    struct UnsolicitedIdService;

    #[tonic::async_trait]
    impl VisibilityFilteringService for UnsolicitedIdService {
        async fn filter_tweets(
            &self,
            _: Request<vf_pb::VisibilityFilterRequest>,
        ) -> Result<Response<vf_pb::VisibilityFilterResponse>, Status> {
            Ok(Response::new(vf_pb::VisibilityFilterResponse {
                results: vec![
                    vf_pb::TweetVisibilityResult {
                        tweet_id: 10,
                        action: Some(vf_pb::Action {
                            kind: Some(vf_pb::action::Kind::Allow(true)),
                        }),
                        filtered_reason: None,
                        safety_labels: None,
                    },
                    vf_pb::TweetVisibilityResult {
                        tweet_id: 999,
                        action: Some(vf_pb::Action {
                            kind: Some(vf_pb::action::Kind::Drop(vf_pb::DropReason {})),
                        }),
                        filtered_reason: None,
                        safety_labels: None,
                    },
                ],
            }))
        }
    }

    let (channel, handle) = serve_vf(UnsolicitedIdService).await;
    let sr = Arc::new(RecordingReceiver::default());
    let client = XaiVfClient::from_channel(channel)
        .with_timeout_ms(5_000)
        .with_stats(sr.clone());
    let out = client
        .get_result(vec![10, 20], SafetyLevel::TimelineHome, 99, None)
        .await;
    handle.abort();

    let keys: HashSet<u64> = out.keys().copied().collect();
    assert_eq!(
        keys,
        HashSet::from([10, 20]),
        "unsolicited id 999 must not leak into FilterTweets output"
    );
    assert_eq!(out[&10].as_ref().unwrap().action, Action::Allow);
    assert_eq!(out[&20].as_ref().unwrap().action, Action::NotEvaluated);
}

#[tokio::test]
async fn filter_notifications_empty_batch_sends_no_rpc_and_emits_no_metrics() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RejectNotifications {
        calls: Arc<AtomicUsize>,
    }

    #[tonic::async_trait]
    impl VisibilityFilteringService for RejectNotifications {
        async fn filter_notifications(
            &self,
            _: Request<vf_pb::FilterNotificationsRequest>,
        ) -> Result<Response<vf_pb::FilterNotificationsResponse>, Status> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(Status::unavailable("must not be called on empty batch"))
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let (channel, handle) = serve_vf(RejectNotifications {
        calls: calls.clone(),
    })
    .await;
    let sr = Arc::new(RecordingReceiver::default());
    let client = NotificationsClient::from_channel_for_test(channel, Duration::from_secs(1))
        .with_stats(sr.clone());
    let out = client
        .filter_notifications(
            xai_x_thrift::safety_level::SafetyLevel::NOTIFICATIONS_FOLLOW,
            7,
            &[],
        )
        .await;
    handle.abort();

    assert_eq!(out.unwrap(), vec![]);
    assert_eq!(
        sr.series(),
        Vec::<String>::new(),
        "empty filter_notifications batch must emit no metrics"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0, "no RPC may be sent");
}

#[tokio::test]
async fn evaluate_tweets_empty_batch_sends_no_rpc_and_emits_no_metrics() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct RejectEvaluate {
        calls: Arc<AtomicUsize>,
    }

    #[tonic::async_trait]
    impl VisibilityFilteringService for RejectEvaluate {
        async fn evaluate_tweets(
            &self,
            _: Request<vf_pb::EvaluateTweetsRequest>,
        ) -> Result<Response<vf_pb::EvaluateTweetsResponse>, Status> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(Status::unavailable("must not be called on empty batch"))
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let (channel, handle) = serve_vf(RejectEvaluate {
        calls: calls.clone(),
    })
    .await;
    let sr = Arc::new(RecordingReceiver::default());
    let client = XaiVfClient::from_channel(channel).with_stats(sr.clone());
    let out = client
        .evaluate_tweets(
            vf_pb::EvaluateTweetsRequest {
                safety_level: 82,
                tweets: vec![],
                viewer_id: Some(7),
            },
            &tonic::metadata::MetadataMap::new(),
        )
        .await;
    handle.abort();

    assert_eq!(out.unwrap(), vec![]);
    assert_eq!(
        sr.series(),
        Vec::<String>::new(),
        "empty evaluate_tweets batch must emit no metrics"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0, "no RPC may be sent");
}

#[test]
fn channel_params_uses_injected_env_for_vf_xds_listener() {
    let custom = "xai-vf-service.staging.visibility:grpc";
    let (backend, params) = channel_params("atla", |name| {
        (name == "VF_CLIENT_XDS_LISTENER").then(|| custom.to_string())
    })
    .unwrap();
    assert_eq!(backend, SafetyLabelsBackend::Vf);
    assert_eq!(
        params.listener, custom,
        "channel_params must honor VF_CLIENT_XDS_LISTENER from its injected env closure"
    );
}


const _: () = {
    assert!(SafetyLevel::FilterNone as i32 == ThriftSafetyLevel::FILTER_NONE.0);
    assert!(SafetyLevel::SearchTop as i32 == ThriftSafetyLevel::SEARCH_TOP.0);
    assert!(SafetyLevel::SearchLatest as i32 == ThriftSafetyLevel::SEARCH_LATEST.0);
    assert!(SafetyLevel::TimelineHome as i32 == ThriftSafetyLevel::TIMELINE_HOME.0);
    assert!(
        SafetyLevel::TimelineHomeRecommendations as i32
            == ThriftSafetyLevel::TIMELINE_HOME_RECOMMENDATIONS.0
    );
    assert!(SafetyLevel::SearchPhoto as i32 == ThriftSafetyLevel::SEARCH_PHOTO.0);
    assert!(SafetyLevel::SearchVideo as i32 == ThriftSafetyLevel::SEARCH_VIDEO.0);
    assert!(SafetyLevel::SearchTopQig as i32 == ThriftSafetyLevel::SEARCH_TOP_QIG.0);
    assert!(
        SafetyLevel::SearchTopSafeSearchEnabled as i32
            == ThriftSafetyLevel::SEARCH_TOP_SAFE_SEARCH_ENABLED.0
    );
    assert!(
        SafetyLevel::ExploreNsfwRecommendations as i32
            == ThriftSafetyLevel::EXPLORE_NSFW_RECOMMENDATIONS.0
    );
    assert!(
        SafetyLevel::ImmersiveExpandedRecommendations as i32
            == ThriftSafetyLevel::IMMERSIVE_EXPANDED_RECOMMENDATIONS.0
    );

    assert!(SafetyResultReason::Episodic as i32 == ThriftSafetyResultReason::EPISODIC.0);
    assert!(
        SafetyResultReason::AbuseEpisodicEncourageSelfHarm as i32
            == ThriftSafetyResultReason::ABUSE_EPISODIC_ENCOURAGE_SELF_HARM.0
    );
    assert!(
        SafetyResultReason::AbuseEpisodicHatefulConduct as i32
            == ThriftSafetyResultReason::ABUSE_EPISODIC_HATEFUL_CONDUCT.0
    );
    assert!(
        SafetyResultReason::AbuseGlorificationOfViolence as i32
            == ThriftSafetyResultReason::ABUSE_GLORIFICATION_OF_VIOLENCE.0
    );
    assert!(
        SafetyResultReason::AbuseGratuitousGore as i32
            == ThriftSafetyResultReason::ABUSE_GRATUITOUS_GORE.0
    );
    assert!(
        SafetyResultReason::AbuseMobHarassment as i32
            == ThriftSafetyResultReason::ABUSE_MOB_HARASSMENT.0
    );
    assert!(
        SafetyResultReason::AbuseMomentOfDeathOrDeceasedUser as i32
            == ThriftSafetyResultReason::ABUSE_MOMENT_OF_DEATH_OR_DECEASED_USER.0
    );
    assert!(
        SafetyResultReason::AbusePrivateInformation as i32
            == ThriftSafetyResultReason::ABUSE_PRIVATE_INFORMATION.0
    );
    assert!(
        SafetyResultReason::AbuseRightToPrivacy as i32
            == ThriftSafetyResultReason::ABUSE_RIGHT_TO_PRIVACY.0
    );
    assert!(
        SafetyResultReason::AbuseThreatToExpose as i32
            == ThriftSafetyResultReason::ABUSE_THREAT_TO_EXPOSE.0
    );
    assert!(
        SafetyResultReason::AbuseViolentSexualConduct as i32
            == ThriftSafetyResultReason::ABUSE_VIOLENT_SEXUAL_CONDUCT.0
    );
    assert!(
        SafetyResultReason::AbuseViolentThreatHatefulConduct as i32
            == ThriftSafetyResultReason::ABUSE_VIOLENT_THREAT_HATEFUL_CONDUCT.0
    );
    assert!(
        SafetyResultReason::AbuseViolentThreatOrBounty as i32
            == ThriftSafetyResultReason::ABUSE_VIOLENT_THREAT_OR_BOUNTY.0
    );
    assert!(SafetyResultReason::OneOff as i32 == ThriftSafetyResultReason::ONE_OFF.0);
    assert!(
        SafetyResultReason::VotingMisinformation as i32
            == ThriftSafetyResultReason::VOTING_MISINFORMATION.0
    );
    assert!(
        SafetyResultReason::HackedMaterials as i32 == ThriftSafetyResultReason::HACKED_MATERIALS.0
    );
    assert!(SafetyResultReason::Scams as i32 == ThriftSafetyResultReason::SCAMS.0);
    assert!(
        SafetyResultReason::PlatformManipulation as i32
            == ThriftSafetyResultReason::PLATFORM_MANIPULATION.0
    );
    assert!(SafetyResultReason::MisinfoCivic as i32 == ThriftSafetyResultReason::MISINFO_CIVIC.0);
    assert!(
        SafetyResultReason::MisinfoCovid19 as i32 == ThriftSafetyResultReason::MISINFO_COVID19.0
    );
    assert!(
        SafetyResultReason::MisinfoGeneric as i32 == ThriftSafetyResultReason::MISINFO_GENERIC.0
    );
    assert!(
        SafetyResultReason::MisinfoMedical as i32 == ThriftSafetyResultReason::MISINFO_MEDICAL.0
    );
    assert!(SafetyResultReason::MisinfoCrisis as i32 == ThriftSafetyResultReason::MISINFO_CRISIS.0);
    assert!(
        SafetyResultReason::DevelopmentOnlyPublicInterest as i32
            == ThriftSafetyResultReason::DEVELOPMENT_ONLY_PUBLIC_INTEREST.0
    );
    assert!(
        SafetyResultReason::FosnrHatefulConduct as i32
            == ThriftSafetyResultReason::FOSNR_HATEFUL_CONDUCT.0
    );
    assert!(SafetyResultReason::FosnrAbuse as i32 == ThriftSafetyResultReason::FOSNR_ABUSE.0);
    assert!(
        SafetyResultReason::FosnrUnspecified as i32
            == ThriftSafetyResultReason::FOSNR_UNSPECIFIED.0
    );
    assert!(
        SafetyResultReason::FosnrViolentSpeech as i32
            == ThriftSafetyResultReason::FOSNR_VIOLENT_SPEECH.0
    );
    assert!(
        SafetyResultReason::FosnrCivicIntegrity as i32
            == ThriftSafetyResultReason::FOSNR_CIVIC_INTEGRITY.0
    );
    assert!(
        SafetyResultReason::FosnrSyntheticAndManipulatedMedia as i32
            == ThriftSafetyResultReason::FOSNR_SYNTHETIC_AND_MANIPULATED_MEDIA.0
    );
    assert!(
        SafetyResultReason::NsfwHighPrecision as i32
            == ThriftSafetyResultReason::NSFW_HIGH_PRECISION.0
    );
    assert!(
        SafetyResultReason::GoreAndViolenceHighPrecision as i32
            == ThriftSafetyResultReason::GORE_AND_VIOLENCE_HIGH_PRECISION.0
    );

    assert!(NotificationKind::VARIANTS.len() == 10);
    assert!(NotificationKind::Follow.level().0 == ThriftSafetyLevel::NOTIFICATIONS_FOLLOW.0);
    assert!(PostKind::Mention.kind().level().0 == ThriftSafetyLevel::NOTIFICATIONS_WRITER_V2.0);
    assert!(PostKind::Reply.kind().level().0 == ThriftSafetyLevel::NOTIFICATIONS_WRITER_V2.0);
    assert!(PostKind::MediaTagged.kind().level().0 == ThriftSafetyLevel::NOTIFICATIONS_WRITER_V2.0);
    assert!(PostKind::Quote.kind().level().0 == ThriftSafetyLevel::NOTIFICATIONS_WRITER_V2.0);
};


#[test]
fn law_models_proto_roundtrip_and_fail_closed_defaults() {
    let all_actions = [
        Action::NotEvaluated,
        Action::Allow,
        Action::Drop(DropReason {}),
        Action::Interstitial,
        Action::Downrank,
        Action::Tombstone,
        Action::Avoid,
    ];
    for action in &all_actions {
        let proto: vf_pb::Action = action.clone().into();
        assert_eq!(Action::from(proto), *action, "Action roundtrip {action:?}");
    }
    assert_eq!(
        Action::from(vf_pb::Action { kind: None }),
        Action::NotEvaluated
    );

    let bare_reasons = [
        FilteredReason::ContainNsfwMedia,
        FilteredReason::AuthorBlockViewer,
        FilteredReason::PossiblyUndesirable,
        FilteredReason::UnspecifiedReason,
        FilteredReason::AuthorAccountIsInactive,
        FilteredReason::AuthorIsProtected,
        FilteredReason::AuthorIsUnsafe,
        FilteredReason::ReportedTweet,
        FilteredReason::TweetMatchesViewerMutedKeyword(KeywordMatch {
            keyword: "spoiler".to_string(),
        }),
        FilteredReason::TweetIsBounced,
        FilteredReason::AuthorIsDeactivated,
        FilteredReason::AuthorIsSuspended,
        FilteredReason::ViewerMutesAuthor,
        FilteredReason::TweetIsNullcast,
        FilteredReason::ExclusiveTweet,
        FilteredReason::ViewerBlocksAuthor,
    ];
    for reason in &bare_reasons {
        let proto: vf_pb::FilteredReason = reason.clone().into();
        assert_eq!(
            FilteredReason::from(proto),
            *reason,
            "FilteredReason roundtrip {reason:?}"
        );
        assert_eq!(
            action_from_strato_reason(&Some(reason.clone())),
            Action::Drop(DropReason {}),
            "Strato bare reason must drop: {reason:?}"
        );
    }
    for action in &all_actions {
        let reason = FilteredReason::SafetyResult(SafetyResult {
            reason: None,
            action: action.clone(),
        });
        let proto: vf_pb::FilteredReason = reason.clone().into();
        assert_eq!(FilteredReason::from(proto), reason);
    }
    assert_eq!(
        FilteredReason::from(vf_pb::FilteredReason { reason: None }),
        FilteredReason::UnspecifiedReason
    );

    for action in &all_actions {
        let sr = FilteredReason::SafetyResult(SafetyResult {
            reason: None,
            action: action.clone(),
        });
        let with_sr = TweetVisibility {
            action: action.clone(),
            reason: Some(sr.clone()),
            safety_labels: Err(SafetyLabelFailure::LookupFailed),
        };
        assert_eq!(
            with_sr.to_visibility_reason(),
            Some(sr),
            "existing SafetyResult must always be preserved"
        );

        let without_reason = TweetVisibility {
            action: action.clone(),
            reason: None,
            safety_labels: Err(SafetyLabelFailure::LookupFailed),
        };
        match action {
            Action::Allow => assert_eq!(without_reason.to_visibility_reason(), None),
            Action::Interstitial => assert_eq!(
                without_reason.to_visibility_reason(),
                Some(FilteredReason::SafetyResult(SafetyResult {
                    reason: None,
                    action: Action::Interstitial,
                }))
            ),
            _ => assert_eq!(
                without_reason.to_visibility_reason(),
                Some(FilteredReason::UnspecifiedReason),
                "non-Allow/non-Interstitial action without reason must not yield None"
            ),
        }
    }
}

#[test]
fn law_evaluation_result_decode_and_into_result_state_truth_table() {
    use vf_pb::tweet_evaluation::Outcome;

    let found_clean = TweetFieldsResultState::Found(TweetFieldsResultFound::new(None));
    let vf_filtered = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
        ThriftFilteredReason::TweetIsBounced(true),
    ));
    let tp_filtered = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
        ThriftFilteredReason::AuthorIsProtected(true),
    ));
    let tp_not_found =
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(false, false, None));
    let tp_failed = TweetFieldsResultState::Failed(TweetFieldsResultFailed::new(false, None));

    assert_eq!(
        EvaluationResult::Evaluated(Box::new(vf_filtered.clone()))
            .into_result_state(found_clean.clone()),
        Some(vf_filtered.clone())
    );
    assert_eq!(
        EvaluationResult::NotEvaluated.into_result_state(found_clean.clone()),
        None
    );
    assert_eq!(
        EvaluationResult::Failed.into_result_state(found_clean),
        None
    );

    for kept in [&tp_filtered, &tp_not_found, &tp_failed] {
        assert_eq!(
            EvaluationResult::Evaluated(Box::new(vf_filtered.clone()))
                .into_result_state(kept.clone()),
            Some(kept.clone()),
            "non-Found Tweetypie state must never be overwritten by VF"
        );
        assert_eq!(
            EvaluationResult::NotEvaluated.into_result_state(kept.clone()),
            Some(kept.clone())
        );
        assert_eq!(
            EvaluationResult::Failed.into_result_state(kept.clone()),
            Some(kept.clone())
        );
    }

    assert!(EvaluationResult::decode(None).is_err());
    assert_eq!(
        EvaluationResult::decode(Some(Outcome::NotEvaluated(vf_pb::NotEvaluated {}))).unwrap(),
        EvaluationResult::NotEvaluated
    );
    assert_eq!(
        EvaluationResult::decode(Some(Outcome::Failed(vf_pb::Failed {}))).unwrap(),
        EvaluationResult::Failed
    );

    let not_evaluated_reason = ThriftFilteredReason::SafetyResult(ThriftSafetyResult::new(
        None,
        thrift_action::Action::NotEvaluated(thrift_action::NotEvaluated::new()),
    ));
    let rejected_states = [
        TweetFieldsResultState::Found(TweetFieldsResultFound::new(Some(
            not_evaluated_reason.clone(),
        ))),
        TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
            not_evaluated_reason.clone(),
        )),
        TweetFieldsResultState::NotFound(TweetFieldsResultNotFound::new(
            false,
            false,
            Some(not_evaluated_reason),
        )),
        tp_failed,
    ];
    for state in rejected_states {
        let bytes = xai_x_thrift::serialize_compact(&state).unwrap();
        assert!(
            EvaluationResult::decode(Some(Outcome::ResultStateThriftCompact(bytes.into())))
                .is_err(),
            "decode must reject {state:?}"
        );
    }

    for bad_bytes in [vec![0x00], vec![0xfc, 0x00, 0x00]] {
        assert!(
            EvaluationResult::decode(Some(Outcome::ResultStateThriftCompact(bad_bytes.into())))
                .is_err()
        );
    }

    let probe = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
        ThriftFilteredReason::TweetMatchesViewerMutedKeyword(
            xai_x_thrift::safety_result::KeywordMatch::new("a".repeat(32_768)),
        ),
    ));
    let overhead = xai_x_thrift::serialize_compact(&probe).unwrap().len() - 32_768;
    let exact_len = MAX_RESULT_STATE_BYTES - overhead;
    let exact_state = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
        ThriftFilteredReason::TweetMatchesViewerMutedKeyword(
            xai_x_thrift::safety_result::KeywordMatch::new("a".repeat(exact_len)),
        ),
    ));
    let exact_bytes = xai_x_thrift::serialize_compact(&exact_state).unwrap();
    assert_eq!(exact_bytes.len(), MAX_RESULT_STATE_BYTES);
    assert_eq!(
        EvaluationResult::decode(Some(Outcome::ResultStateThriftCompact(exact_bytes.into())))
            .unwrap(),
        EvaluationResult::Evaluated(Box::new(exact_state))
    );
    let over_state = TweetFieldsResultState::Filtered(TweetFieldsResultFiltered::new(
        ThriftFilteredReason::TweetMatchesViewerMutedKeyword(
            xai_x_thrift::safety_result::KeywordMatch::new("a".repeat(exact_len + 1)),
        ),
    ));
    let over_bytes = xai_x_thrift::serialize_compact(&over_state).unwrap();
    assert_eq!(over_bytes.len(), MAX_RESULT_STATE_BYTES + 1);
    assert!(
        EvaluationResult::decode(Some(Outcome::ResultStateThriftCompact(over_bytes.into())))
            .is_err()
    );
}

fn extract_placeholders(s: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = s;
    while let Some(start) = rest.find("%{") {
        let after = &rest[start + 2..];
        if let Some(end) = after.find('}') {
            out.insert(format!("%{{{}}}", &after[..end]));
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    out
}

#[test]
fn law_translation_catalogs_and_graphql_resnames_are_closed_and_consistent() {
    let expected_langs: BTreeSet<String> = TRANSLATIONS
        .files()
        .filter_map(|f| f.path().file_stem().and_then(|s| s.to_str()))
        .filter(|&stem| stem != "languages" && stem != "localization_clff")
        .map(str::to_string)
        .collect();
    let loaded_langs: BTreeSet<String> = COPY.keys().cloned().collect();
    assert_eq!(
        loaded_langs, expected_langs,
        "every translation YAML file must parse cleanly into COPY"
    );
    for (lang, entries) in COPY.iter() {
        assert!(!entries.is_empty(), "catalog {lang} must be non-empty");
    }

    let mut resnames: BTreeSet<String> = BTreeSet::new();
    let mut urls: Vec<&'static str> = vec![
        links::NOTICES_ON_TWITTER,
        links::SENSITIVE_MEDIA_APPEAL_PREFIX,
        links::POST_LABEL_PREFIX,
        links::ENFORCEMENT_OPTIONS,
        links::PUBLIC_INTEREST,
        links::TWITTER_RULES,
        links::ELECTION_INTEGRITY,
        links::CRISIS_MISINFORMATION,
        links::MANIPULATED_MEDIA,
        links::HATEFUL_CONDUCT_POLICY,
        links::ABUSIVE_BEHAVIOR,
        links::AGE_ASSURANCE,
        links::COMMUNITIES,
        links::PREMIUM_CONTENT,
        links::APPLE_APP_STORE_UPDATE,
        links::GOOGLE_PLAY_STORE_UPDATE,
        links::PROFILE_SETTINGS,
        links::X_DOT_COM,
        links::BLURRED_MEDIA_TOMBSTONE_IMAGE,
    ];

    use thrift_action::InterstitialReason as IR;
    for reason in [
        IR::ContainsNsfwMedia(true),
        IR::Sensitive(true),
        IR::Nudity(true),
        IR::Violence(true),
        IR::DisturbingOrControversial(true),
        IR::SensitiveUser(true),
    ] {
        let (title, text) = blurred_image_interstitial_resnames(&reason).expect("mapped blur");
        resnames.insert(title.to_string());
        resnames.insert(text.to_string());
    }

    for reason in [
        IR::MatchesMutedKeyword(thrift_action::MutedKeywordReason::new("k".to_string())),
        IR::ViewerReportedTweet(true),
        IR::ViewerReportedAuthor(true),
        IR::ViewerBlocksAuthor(true),
        IR::ViewerMutesAuthor(true),
        IR::DevelopmentOnly(true),
        IR::HatefulConduct(true),
        IR::AbusiveBehavior(true),
    ] {
        let (key, link) =
            contextual_thrift_interstitial_resname_link(&reason).expect("mapped interstitial");
        resnames.insert(key.to_string());
        if let Some(url) = link {
            urls.push(url);
        }
    }

    for &tr in thrift_action::TombstoneReason::ENUM_VALUES {
        if let Some((key, url)) = tombstone_resname_and_link(tr) {
            resnames.insert(key.to_string());
            urls.push(url);
        }
    }

    for (policy, level) in [(2, 1), (2, 3), (3, 1), (3, 3), (4, 3), (5, 3), (6, 1)] {
        let (slug, url) = appealable_policy_slug_link(policy, level).expect("mapped appealable");
        urls.push(url);
        resnames.insert(format!("appealable.{slug}_level{level}_author_message"));
        let audiences: &[&str] = if slug == "civic_integrity" {
            &["viewer"]
        } else {
            &["follower", "non_follower"]
        };
        for audience in audiences {
            resnames.insert(format!("appealable.{slug}_level{level}_{audience}_message"));
            resnames.insert(format!(
                "appealable.{slug}_level{level}_{audience}_no_link_message"
            ));
        }
    }

    for url in urls {
        assert!(
            url.starts_with("https://"),
            "link must use https://: {url:?}"
        );
        assert!(
            !url.chars().any(|c| c.is_whitespace() || c.is_control()),
            "link contains raw whitespace/control char: {url:?}"
        );
    }

    for key in &resnames {
        let en_val =
            translate(key, "en").unwrap_or_else(|| panic!("resname {key:?} missing from en.yml"));
        assert!(!en_val.is_empty(), "resname {key:?} is empty in en.yml");
        let en_phs = extract_placeholders(en_val);
        for lang in &loaded_langs {
            let localized = translate(key, lang)
                .unwrap_or_else(|| panic!("translate({key:?}, {lang:?}) returned None"));
            assert!(!localized.is_empty());
            if lang != "en-xx" && lang != "en-ss" {
                let lang_phs = extract_placeholders(localized);
                assert_eq!(
                    lang_phs, en_phs,
                    "placeholder mismatch for {key:?} in {lang:?}: en={en_phs:?}, {lang}={lang_phs:?}"
                );
            }
        }
    }

    for lang in loaded_langs.iter().filter(|l| l.contains('-')) {
        let upper = lang.to_ascii_uppercase();
        let underscore = lang.replace('-', "_");
        let upper_underscore = underscore.to_ascii_uppercase();
        for key in COPY[lang].keys().take(10) {
            let expected = translate(key, lang);
            assert_eq!(translate(key, &upper), expected, "{key} @ {upper}");
            assert_eq!(
                translate(key, &underscore),
                expected,
                "{key} @ {underscore}"
            );
            assert_eq!(
                translate(key, &upper_underscore),
                expected,
                "{key} @ {upper_underscore}"
            );
        }
    }

    for primary in [
        "ar", "ckb", "dv", "fa", "he", "iw", "ji", "ps", "sd", "ug", "ur", "yi",
    ] {
        for tag in [
            primary.to_string(),
            primary.to_ascii_uppercase(),
            format!("{primary}-EG"),
            format!("{primary}_PK"),
        ] {
            assert!(is_rtl(&tag), "expected RTL for {tag:?}");
        }
    }
    for ltr in [
        "en", "en-GB", "en_GB", "ja", "zh-TW", "zh_CN", "fr", "pt_BR",
    ] {
        assert!(!is_rtl(ltr), "expected LTR for {ltr:?}");
    }

    type DropPred = fn(&ThriftFilteredReason) -> bool;
    let drop_predicates: [(&str, DropPred, thrift_action::DropReason); 5] = [
        (
            "exclusive",
            is_drop_exclusive_tweet,
            thrift_action::DropReason::ExclusiveTweet(true),
        ),
        (
            "underage",
            is_nsfw_viewer_is_underage,
            thrift_action::DropReason::NsfwViewerIsUnderage(true),
        ),
        (
            "no_stated_age",
            is_nsfw_viewer_has_no_stated_age,
            thrift_action::DropReason::NsfwViewerHasNoStatedAge(true),
        ),
        (
            "logged_out",
            is_nsfw_logged_out,
            thrift_action::DropReason::NsfwLoggedOut(true),
        ),
        (
            "premium",
            is_drop_premium_tweet,
            thrift_action::DropReason::PremiumTweet(true),
        ),
    ];
    for (i, (name, _, drop_reason)) in drop_predicates.iter().enumerate() {
        let fr = ThriftFilteredReason::SafetyResult(ThriftSafetyResult::new(
            None,
            thrift_action::Action::Drop(thrift_action::Drop::new(Some(drop_reason.clone()), None)),
        ));
        for (j, (other_name, pred, _)) in drop_predicates.iter().enumerate() {
            assert_eq!(
                pred(&fr),
                i == j,
                "predicate {other_name} on {name} drop must be {}",
                i == j
            );
        }
    }
    for false_reason in [
        thrift_action::DropReason::ExclusiveTweet(false),
        thrift_action::DropReason::NsfwViewerIsUnderage(false),
        thrift_action::DropReason::NsfwViewerHasNoStatedAge(false),
        thrift_action::DropReason::NsfwLoggedOut(false),
        thrift_action::DropReason::PremiumTweet(false),
    ] {
        let fr = ThriftFilteredReason::SafetyResult(ThriftSafetyResult::new(
            None,
            thrift_action::Action::Drop(thrift_action::Drop::new(Some(false_reason), None)),
        ));
        for (name, pred, _) in &drop_predicates {
            assert!(!pred(&fr), "{name} must reject false payload");
        }
    }
}

fn check_plan_invariants(tweets: &[vf_pb::TweetData], label: &str) {
    let plan = plan_evaluate_chunks(tweets);
    if tweets.is_empty() {
        assert!(
            plan.is_empty(),
            "{label}: empty input must yield empty plan"
        );
        return;
    }

    let mut counts = vec![0usize; tweets.len()];
    let first_standalone: HashMap<u64, usize> = {
        let mut map = HashMap::new();
        for (i, t) in tweets.iter().enumerate() {
            if t.quote_context.is_none() {
                map.entry(t.tweet_id).or_insert(i);
            }
        }
        map
    };

    for (chunk_idx, chunk) in plan.iter().enumerate() {
        assert!(
            !chunk.is_empty() && chunk.len() <= XAI_VF_MAX_BATCH_SIZE,
            "{label}: chunk {chunk_idx} size {} outside 1..={XAI_VF_MAX_BATCH_SIZE}",
            chunk.len()
        );
        let chunk_set: HashSet<usize> = chunk.iter().copied().collect();
        assert_eq!(
            chunk_set.len(),
            chunk.len(),
            "{label}: chunk {chunk_idx} contains duplicate request indices"
        );
        for &idx in chunk {
            assert!(
                idx < tweets.len(),
                "{label}: index {idx} out of bounds {}",
                tweets.len()
            );
            counts[idx] += 1;
            if let Some(quote) = tweets[idx].quote_context
                && let Some(&outer_idx) = first_standalone.get(&quote.outer_tweet_id)
            {
                assert!(
                    chunk_set.contains(&outer_idx),
                    "{label}: quote index {idx} (outer {}) missing outer index {outer_idx} in chunk {chunk_idx}",
                    quote.outer_tweet_id
                );
            }
        }
    }

    for (idx, (&count, tweet)) in counts.iter().zip(tweets).enumerate() {
        assert!(
            count >= 1,
            "{label}: request index {idx} was omitted from plan"
        );
        if tweet.quote_context.is_some() {
            assert_eq!(
                count, 1,
                "{label}: quote index {idx} must appear exactly once, saw {count}"
            );
        }
    }
}

#[test]
fn law_plan_evaluate_chunks_covers_all_indices_and_colocates_quotes() {
    let standalone = |tweet_id| vf_pb::TweetData {
        tweet_id,
        quote_context: None,
    };
    let quote = |tweet_id, outer_tweet_id| vf_pb::TweetData {
        tweet_id,
        quote_context: Some(vf_pb::QuoteContext { outer_tweet_id }),
    };

    check_plan_invariants(&[], "empty");
    check_plan_invariants(&[standalone(1)], "single");
    check_plan_invariants(
        &(0..XAI_VF_MAX_BATCH_SIZE as u64)
            .map(standalone)
            .collect::<Vec<_>>(),
        "exact_max_batch",
    );
    check_plan_invariants(
        &(0..=XAI_VF_MAX_BATCH_SIZE as u64)
            .map(standalone)
            .collect::<Vec<_>>(),
        "max_batch_plus_one",
    );

    for quote_count in [
        XAI_VF_MAX_BATCH_SIZE - 1,
        XAI_VF_MAX_BATCH_SIZE,
        XAI_VF_MAX_BATCH_SIZE + 1,
        120,
    ] {
        let mut batch = vec![standalone(99)];
        batch.extend((0..quote_count as u64).map(|i| quote(10_000 + i, 99)));
        check_plan_invariants(&batch, &format!("outer_with_{quote_count}_quotes"));
        batch.rotate_left(1);
        check_plan_invariants(&batch, &format!("quotes_before_outer_{quote_count}"));
    }

    let adversarial = vec![
        quote(10, 10),
        standalone(10),
        standalone(10),
        quote(20, 10),
        standalone(20),
        quote(30, 20),
        quote(40, 999),
        quote(40, 999),
        quote(10, 10),
    ];
    check_plan_invariants(&adversarial, "adversarial_mix");

    let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed >> 32
    };
    for case in 0..40 {
        let len = (next() % 160) as usize;
        let mut batch = Vec::with_capacity(len);
        for _ in 0..len {
            let id = (next() % 25) + 1;
            if next() % 2 == 0 {
                batch.push(standalone(id));
            } else {
                let outer = (next() % 25) + 1;
                batch.push(quote(id, outer));
            }
        }
        check_plan_invariants(&batch, &format!("seeded_case_{case}"));
    }
}

#[test]
fn law_notification_kinds_partition_wire_bijection_and_outcome_decode() {
    let nz = |v| NonZeroU64::new(v).unwrap();

    let user_cases: [(Notification, NotificationKind, Option<u64>); 6] = [
        (
            Notification::Follow { actor_id: 1 },
            NotificationKind::Follow,
            None,
        ),
        (
            Notification::FollowRequestAccepted { actor_id: 2 },
            NotificationKind::FollowRequestAccepted,
            None,
        ),
        (
            Notification::Like {
                actor_id: 3,
                post_id: nz(30),
            },
            NotificationKind::Like,
            Some(30),
        ),
        (
            Notification::Repost {
                actor_id: 4,
                source_post_id: nz(40),
            },
            NotificationKind::Repost,
            Some(40),
        ),
        (
            Notification::ContactJoined { actor_id: 5 },
            NotificationKind::ContactJoined,
            None,
        ),
        (
            Notification::AddedToList { actor_id: 6 },
            NotificationKind::AddedToList,
            None,
        ),
    ];
    let post_cases: [(PostKind, NotificationKind); 4] = [
        (PostKind::Mention, NotificationKind::Mention),
        (PostKind::Reply, NotificationKind::Reply),
        (PostKind::MediaTagged, NotificationKind::MediaTagged),
        (PostKind::Quote, NotificationKind::Quote),
    ];

    let mut seen_kinds = BTreeSet::new();
    for (notif, expected_kind, expected_post) in user_cases {
        let proto = notif.into_proto();
        let (kind, post) = NotificationKind::of_proto(proto.kind.as_ref().unwrap());
        assert_eq!((kind, post), (expected_kind, expected_post));
        assert!(seen_kinds.insert(kind), "duplicate kind {kind:?}");
    }
    for (post_kind, expected_kind) in post_cases {
        assert_eq!(post_kind.kind(), expected_kind);
        let proto = PostNotification {
            kind: post_kind,
            actor_id: 99,
            post_id: nz(777),
        }
        .into_proto();
        assert_eq!(proto.actor_id, 99);
        let (kind, post) = NotificationKind::of_proto(proto.kind.as_ref().unwrap());
        assert_eq!((kind, post), (expected_kind, Some(777)));
        assert!(seen_kinds.insert(kind), "duplicate kind {kind:?}");
    }
    let all_variants: BTreeSet<NotificationKind> =
        NotificationKind::VARIANTS.iter().copied().collect();
    assert_eq!(
        seen_kinds, all_variants,
        "Notification + PostKind must exactly partition NotificationKind::VARIANTS"
    );

    use vf_pb::notification_visibility_result::Outcome;
    assert_eq!(
        NotificationOutcome::decode(Some(Outcome::Allowed(vf_pb::Allowed {}))).unwrap(),
        NotificationOutcome::Allowed
    );
    assert_eq!(
        NotificationOutcome::decode(Some(Outcome::Failed(vf_pb::Failed {}))).unwrap(),
        NotificationOutcome::Failed
    );
    assert_eq!(
        NotificationOutcome::decode(Some(Outcome::Dropped(vf_pb::Dropped { reason: None })))
            .unwrap(),
        NotificationOutcome::Dropped { reason: None }
    );
    for raw in 0..=7i32 {
        let expected = vf_pb::NotificationDropReason::try_from(raw).unwrap();
        assert_eq!(
            NotificationOutcome::decode(Some(Outcome::Dropped(vf_pb::Dropped {
                reason: Some(raw),
            })))
            .unwrap(),
            NotificationOutcome::Dropped {
                reason: Some(expected),
            }
        );
    }
    for unknown in [-1i32, 8, 999, i32::MAX] {
        assert_eq!(
            NotificationOutcome::decode(Some(Outcome::Dropped(vf_pb::Dropped {
                reason: Some(unknown),
            })))
            .unwrap(),
            NotificationOutcome::Dropped {
                reason: Some(vf_pb::NotificationDropReason::Unspecified),
            }
        );
    }
    assert!(NotificationOutcome::decode(None).is_err());
}

#[tokio::test]
async fn law_midflight_cancellation_records_cancelled_and_no_latency_across_all_rpcs() {
    struct BarrierHangService {
        arrived: Arc<Notify>,
    }

    #[tonic::async_trait]
    impl VisibilityFilteringService for BarrierHangService {
        async fn evaluate_tweets(
            &self,
            _: Request<vf_pb::EvaluateTweetsRequest>,
        ) -> Result<Response<vf_pb::EvaluateTweetsResponse>, Status> {
            self.arrived.notify_one();
            std::future::pending().await
        }

        async fn filter_notifications(
            &self,
            _: Request<vf_pb::FilterNotificationsRequest>,
        ) -> Result<Response<vf_pb::FilterNotificationsResponse>, Status> {
            self.arrived.notify_one();
            std::future::pending().await
        }

        async fn filter_tweets(
            &self,
            _: Request<vf_pb::VisibilityFilterRequest>,
        ) -> Result<Response<vf_pb::VisibilityFilterResponse>, Status> {
            self.arrived.notify_one();
            std::future::pending().await
        }

        async fn get_safety_labels(
            &self,
            _: Request<vf_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
            self.arrived.notify_one();
            std::future::pending().await
        }
    }

    async fn cancel_in_flight(
        arrived: &Notify,
        fut: impl std::future::Future<Output = ()> + Send + 'static,
    ) {
        let task = tokio::spawn(fut);
        arrived.notified().await;
        task.abort();
        let _ = task.await;
    }

    let arrived = Arc::new(Notify::new());
    let (channel, server) = serve_vf(BarrierHangService {
        arrived: arrived.clone(),
    })
    .await;

    let sr = Arc::new(RecordingReceiver::default());
    let vf = XaiVfClient::from_channel(channel.clone())
        .with_timeout_ms(10_000)
        .with_stats(sr.clone());
    cancel_in_flight(&arrived, async move {
        let _ = vf
            .evaluate_tweets(
                vf_pb::EvaluateTweetsRequest {
                    safety_level: 82,
                    tweets: vec![vf_pb::TweetData {
                        tweet_id: 1,
                        quote_context: None,
                    }],
                    viewer_id: Some(7),
                },
                &tonic::metadata::MetadataMap::new(),
            )
            .await;
    })
    .await;
    assert_eq!(
        sr.series(),
        ["incr vf_client_evaluate_tweets_requests|outcome=cancelled"]
    );

    let sr = Arc::new(RecordingReceiver::default());
    let notif =
        NotificationsClient::from_channel_for_test(channel.clone(), Duration::from_secs(10))
            .with_stats(sr.clone());
    cancel_in_flight(&arrived, async move {
        let _ = notif
            .filter_notifications(
                ThriftSafetyLevel::NOTIFICATIONS_FOLLOW,
                7,
                &[Notification::Follow { actor_id: 1 }],
            )
            .await;
    })
    .await;
    assert_eq!(
        sr.series(),
        ["incr vf_client_filter_notifications_requests|outcome=cancelled"]
    );

    let sr = Arc::new(RecordingReceiver::default());
    let vf = XaiVfClient::from_channel(channel.clone())
        .with_timeout_ms(10_000)
        .with_stats(sr.clone());
    cancel_in_flight(&arrived, async move {
        let _ = vf
            .get_result(vec![1], SafetyLevel::TimelineHome, 7, None)
            .await;
    })
    .await;
    assert_eq!(
        sr.series(),
        ["incr vf_client_filter_tweets_requests|outcome=cancelled"]
    );

    let sr = Arc::new(RecordingReceiver::default());
    let labels =
        ProdTweetSafetyLabelClient::from_channel_for_test(SafetyLabelsBackend::Vf, channel)
            .with_timeout_ms(10_000)
            .with_stats(sr.clone());
    cancel_in_flight(&arrived, async move {
        let _ = labels.get_safety_labels(vec![1]).await;
    })
    .await;
    assert_eq!(
        sr.series(),
        ["incr vf_client_get_safety_labels_requests|outcome=cancelled"]
    );

    server.abort();
}

#[test]
fn law_discovery_and_error_classification_invariants() {
    for default in [VfDiscovery::Wily, VfDiscovery::Xds] {
        for empty_or_unknown in [None, Some(""), Some("   "), Some("\t\n"), Some("unknown")] {
            assert_eq!(
                VfDiscovery::parse("ENV", empty_or_unknown, default),
                default
            );
        }
        assert_eq!(
            VfDiscovery::parse("ENV", Some(" wIlY "), default),
            VfDiscovery::Wily
        );
        assert_eq!(
            VfDiscovery::parse("ENV", Some(" XdS "), default),
            VfDiscovery::Xds
        );
    }

    assert_eq!(env_override(None, "def".into()), "def");
    assert_eq!(env_override(Some(""), "def".into()), "def");
    assert_eq!(env_override(Some("   "), "def".into()), "def");
    assert_eq!(env_override(Some("  custom  "), "def".into()), "custom");

    assert_eq!(
        visibility_tls_domain("xai-safety-label-store", "pdxa"),
        "visibility.xai-safety-label-store.prod.pdxa.s2s.twttr.net"
    );

    let cfg_status = channel_error_to_status(VfChannelError::Config(anyhow::anyhow!("bad env")));
    assert_eq!(cfg_status.code(), Code::Internal);
    assert!(cfg_status.message().contains("bad env"));

    let conn_status =
        channel_error_to_status(VfChannelError::Connect(anyhow::anyhow!("dial failed")));
    assert_eq!(conn_status.code(), Code::Unavailable);
    assert!(conn_status.message().contains("dial failed"));

    for fail_closed_level in [
        SafetyLevel::FilterNone,
        SafetyLevel::SearchTop,
        SafetyLevel::SearchLatest,
        SafetyLevel::SearchPhoto,
        SafetyLevel::SearchVideo,
        SafetyLevel::SearchTopQig,
        SafetyLevel::SearchTopSafeSearchEnabled,
    ] {
        assert_eq!(
            to_proto_safety_level(fail_closed_level),
            vf_pb::SafetyLevel::FilterAll
        );
    }
}

#[tokio::test]
async fn rpc_call_caps_extreme_timeouts_without_panicking() {
    for timeout_ms in [360_000_000_000_000_u64, u64::MAX] {
        let sr = Arc::new(RecordingReceiver::default());
        let call = RpcCall::with_receiver(
            &ClientRpc::FILTER_TWEETS,
            Some(sr),
            Duration::from_millis(timeout_ms),
        );
        let resp = call
            .send(tonic::Request::new(()), |req| async move {
                assert!(req.metadata().get("grpc-timeout").is_some());
                Ok::<_, Status>(Response::new(42_u32))
            })
            .await
            .expect("capped timeout succeeds");
        assert_eq!(resp, 42);
        call.answered(0);
    }
}
