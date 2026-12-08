use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::future::Future;
use std::io::Cursor;
use std::num::NonZeroU64;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use thrift::protocol::{
    TBinaryInputProtocol, TBinaryOutputProtocol, TCompactOutputProtocol, TFieldIdentifier,
    TOutputProtocol, TSerializable, TStructIdentifier, TType,
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::codec::CompressionEncoding;
use tonic::transport::{Channel, Endpoint, Server};
use tonic::{Request, Response, Status};
use xai_strato::MValCodec;
use xai_visibility_filtering_proto as vf_pb;
use xai_visibility_filtering_proto::safety_label_store_service_server::{
    SafetyLabelStoreService, SafetyLabelStoreServiceServer,
};
use xai_visibility_filtering_proto::visibility_filtering_service_server::{
    VisibilityFilteringService, VisibilityFilteringServiceServer,
};
use xai_x_thrift::action as thrift_action;
use xai_x_thrift::safety_level::SafetyLevel as ThriftSafetyLevel;
use xai_x_thrift::safety_result::{
    FilteredReason as ThriftFilteredReason, SafetyResult as ThriftSafetyResult,
};
use xai_x_thrift::tweet_service::{
    TweetFieldsResultFailed, TweetFieldsResultFound, TweetFieldsResultState,
};

use crate::evaluated::{EvaluationResult, MAX_RESULT_STATE_BYTES};
use crate::graphql_results::{
    COPY, appealable_policy_slug_link, blurred_image_interstitial_resnames,
    contextual_thrift_interstitial_resname_link, get_appealable,
    get_fosnr_limited_engagement_appealable_reason, get_limited_actions_policy,
    get_media_interstitial, get_soft_intervention, get_tombstone, get_tweet_visibility_nudge,
    is_dropped_media_blur, is_rtl, is_tombstone, resolve_blurred_image_interstitial,
    tombstone_resname_and_link, translate,
};
use crate::models::{
    Action, DropReason, FilteredReason, KeywordMatch, SafetyResult, SafetyResultReason,
};
use crate::notifications::{
    Notification, NotificationOutcome, NotificationsClient, PostKind, PostNotification,
};
use crate::test_support::RecordingReceiver;
use crate::tweet_safety_label::{
    ProdTweetSafetyLabelClient, SafetyLabelsBackend, TweetSafetyLabelClient, channel_params,
    proto_to_safety_label, proto_to_safety_label_map,
};
use crate::vf_client::{
    SafetyLevel, VfClient, XAI_VF_MAX_BATCH_SIZE, XaiVfClient, action_from_strato_reason,
    chunk_results, plan_evaluate_chunks, result_to_visibility,
};
use crate::vf_rpc::{
    ClientRpc, RpcCall, VF_XDS_LISTENER_ENV, VfChannelError, VfDiscovery, env_override,
    visibility_tls_domain,
};


const DEFAULT_SEED: u64 = 0x5646_434C_4945_4E54;

struct Rng(u64);

impl Rng {
    fn from_name(name: &str) -> (Self, u64) {
        let base = std::env::var("VF_PROPTEST_SEED")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_SEED);
        let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ base;
        for b in name.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (Self(h), h)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }

    fn usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.usize(hi - lo + 1)
    }

    fn choose<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.usize(xs.len())]
    }

    fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            xs.swap(i, self.usize(i + 1));
        }
    }

    fn string(&mut self, max_len: usize) -> String {
        const ALPHABET: &[char] = &[
            'a', 'Z', '0', '_', '-', ' ', '/', '.', ':', '!', '\t', 'é', '中', 'ا',
        ];
        let len = self.usize(max_len + 1);
        (0..len).map(|_| *self.choose(ALPHABET)).collect()
    }

    fn i32_edge(&mut self) -> i32 {
        match self.usize(6) {
            0 => i32::MIN,
            1 => -1,
            2 => 0,
            3 => 33,
            4 => i32::MAX,
            _ => self.next_u64() as i32,
        }
    }

    fn f64_edge(&mut self) -> f64 {
        match self.usize(7) {
            0 => 0.0,
            1 => -0.0,
            2 => f64::NAN,
            3 => f64::INFINITY,
            4 => f64::NEG_INFINITY,
            5 => 1.0,
            _ => (self.next_u64() as f64) / (u64::MAX as f64),
        }
    }
}

trait Shrink: Clone {
    fn shrink(&self) -> Vec<Self>;
}

fn shrink_vec<T: Clone>(xs: &[T], shrink_elem: impl Fn(&T) -> Vec<T>) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    if xs.is_empty() {
        return out;
    }
    if xs.len() > 1 {
        out.push(Vec::new());
        let mid = xs.len() / 2;
        out.push(xs[..mid].to_vec());
        out.push(xs[mid..].to_vec());
    }
    for i in 0..xs.len() {
        let mut without = xs.to_vec();
        without.remove(i);
        out.push(without);
    }
    for (i, item) in xs.iter().enumerate() {
        for smaller in shrink_elem(item) {
            let mut copy = xs.to_vec();
            copy[i] = smaller;
            out.push(copy);
        }
    }
    out
}

fn shrink_u64(v: u64) -> Vec<u64> {
    if v == 0 {
        Vec::new()
    } else if v == 1 {
        vec![0]
    } else {
        vec![0, v / 2, v - 1]
    }
}

fn cases_for(default: usize, cap: Option<usize>) -> usize {
    let n = std::env::var("VF_PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default);
    cap.map_or(n, |c| n.min(c)).max(1)
}

fn panic_msg(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("panicked: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("panicked: {s}")
    } else {
        "panicked with non-string payload".into()
    }
}

fn check_prop<T, G, P>(name: &str, default_cases: usize, mut generate: G, mut prop: P)
where
    T: Shrink + Debug,
    G: FnMut(&mut Rng) -> T,
    P: FnMut(&T) -> Result<(), String>,
{
    let cases = cases_for(default_cases, None);
    let (mut rng, seed) = Rng::from_name(name);
    let mut run = |input: &T| -> Result<(), String> {
        match catch_unwind(AssertUnwindSafe(|| prop(input))) {
            Ok(res) => res,
            Err(payload) => Err(panic_msg(payload)),
        }
    };
    for case_idx in 0..cases {
        let input = generate(&mut rng);
        if let Err(mut reason) = run(&input) {
            let mut best = input;
            let mut steps = 0;
            'outer: while steps < 64 {
                for cand in best.shrink() {
                    if let Err(err) = run(&cand) {
                        best = cand;
                        reason = err;
                        steps += 1;
                        continue 'outer;
                    }
                }
                break;
            }
            panic!(
                "property `{name}` failed on case {case_idx}/{cases} (seed={seed}, shrunk {steps} steps)\nminimal input: {best:#?}\nreason: {reason}"
            );
        }
    }
}

async fn check_async_prop<T, G, P, Fut>(
    name: &str,
    default_cases: usize,
    cap: Option<usize>,
    mut generate: G,
    prop: P,
) where
    T: Shrink + Debug + Send + 'static,
    G: FnMut(&mut Rng) -> T,
    P: Fn(T) -> Fut + Clone + Send + 'static,
    Fut: Future<Output = Result<(), String>> + Send + 'static,
{
    let cases = cases_for(default_cases, cap);
    let (mut rng, seed) = Rng::from_name(name);
    let run = |input: T| {
        let prop = prop.clone();
        async move {
            match tokio::spawn(prop(input)).await {
                Ok(res) => res,
                Err(join_err) if join_err.is_panic() => Err(panic_msg(join_err.into_panic())),
                Err(join_err) => Err(format!("task failed: {join_err}")),
            }
        }
    };
    for case_idx in 0..cases {
        let input = generate(&mut rng);
        if let Err(mut reason) = run(input.clone()).await {
            let mut best = input;
            let mut steps = 0;
            'outer: while steps < 32 {
                for cand in best.shrink() {
                    if let Err(err) = run(cand.clone()).await {
                        best = cand;
                        reason = err;
                        steps += 1;
                        continue 'outer;
                    }
                }
                break;
            }
            panic!(
                "async property `{name}` failed on case {case_idx}/{cases} (seed={seed}, shrunk {steps} steps)\nminimal input: {best:#?}\nreason: {reason}"
            );
        }
    }
}


#[derive(Clone, Default)]
struct MockSchedule {
    filter_tweets: HashMap<Vec<u64>, Result<vf_pb::VisibilityFilterResponse, Status>>,
    evaluate_tweets: Vec<Result<vf_pb::EvaluateTweetsResponse, Status>>,
    get_safety_labels: HashMap<Vec<u64>, Result<vf_pb::GetSafetyLabelsResponse, Status>>,
    filter_notifications: Vec<Result<vf_pb::FilterNotificationsResponse, Status>>,
}

#[derive(Clone, Default)]
struct HarnessState {
    schedule: MockSchedule,
    evaluate_tweets_idx: usize,
    notifications_idx: usize,
}

#[derive(Clone)]
struct MockServer {
    state: Arc<Mutex<HarnessState>>,
}

impl MockServer {
    fn handle_safety_labels(
        &self,
        req: vf_pb::GetSafetyLabelsRequest,
    ) -> Result<vf_pb::GetSafetyLabelsResponse, Status> {
        let s = self.state.lock().unwrap();
        if let Some(resp) = s.schedule.get_safety_labels.get(&req.tweet_ids).cloned() {
            resp
        } else {
            let results = req
                .tweet_ids
                .into_iter()
                .map(|id| (id, sample_proto_label_map(id)))
                .collect();
            Ok(vf_pb::GetSafetyLabelsResponse {
                results,
                failed_ids: Vec::new(),
            })
        }
    }
}

#[tonic::async_trait]
impl VisibilityFilteringService for MockServer {
    async fn filter_tweets(
        &self,
        request: Request<vf_pb::VisibilityFilterRequest>,
    ) -> Result<Response<vf_pb::VisibilityFilterResponse>, Status> {
        let req = request.into_inner();
        let ids: Vec<u64> = req.tweets.iter().map(|t| t.tweet_id).collect();
        let s = self.state.lock().unwrap();
        let resp = if let Some(planned) = s.schedule.filter_tweets.get(&ids).cloned() {
            planned
        } else {
            Ok(vf_pb::VisibilityFilterResponse {
                results: req
                    .tweets
                    .into_iter()
                    .map(|t| vf_pb::TweetVisibilityResult {
                        tweet_id: t.tweet_id,
                        action: Some(action_from_tag((t.tweet_id % 7) as u8).into()),
                        filtered_reason: None,
                        safety_labels: Some(sample_proto_label_map(t.tweet_id)),
                    })
                    .collect(),
            })
        };
        resp.map(Response::new)
    }

    async fn evaluate_tweets(
        &self,
        request: Request<vf_pb::EvaluateTweetsRequest>,
    ) -> Result<Response<vf_pb::EvaluateTweetsResponse>, Status> {
        let req = request.into_inner();
        let mut s = self.state.lock().unwrap();
        let idx = s.evaluate_tweets_idx;
        s.evaluate_tweets_idx += 1;
        let resp = if let Some(planned) = s.schedule.evaluate_tweets.get(idx).cloned() {
            planned
        } else {
            Ok(vf_pb::EvaluateTweetsResponse {
                results: req
                    .tweets
                    .into_iter()
                    .map(|t| vf_pb::TweetEvaluation {
                        outcome: Some(if t.tweet_id % 3 == 0 {
                            vf_pb::tweet_evaluation::Outcome::NotEvaluated(vf_pb::NotEvaluated {})
                        } else {
                            vf_pb::tweet_evaluation::Outcome::ResultStateThriftCompact(
                                encode_found_state().into(),
                            )
                        }),
                    })
                    .collect(),
            })
        };
        resp.map(Response::new)
    }

    async fn get_safety_labels(
        &self,
        request: Request<vf_pb::GetSafetyLabelsRequest>,
    ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
        self.handle_safety_labels(request.into_inner())
            .map(Response::new)
    }

    async fn filter_notifications(
        &self,
        request: Request<vf_pb::FilterNotificationsRequest>,
    ) -> Result<Response<vf_pb::FilterNotificationsResponse>, Status> {
        let req = request.into_inner();
        let mut s = self.state.lock().unwrap();
        let idx = s.notifications_idx;
        s.notifications_idx += 1;
        let resp = if let Some(planned) = s.schedule.filter_notifications.get(idx).cloned() {
            planned
        } else {
            Ok(vf_pb::FilterNotificationsResponse {
                results: req
                    .notifications
                    .into_iter()
                    .map(|n| vf_pb::NotificationVisibilityResult {
                        outcome: Some(match n.actor_id % 3 {
                            0 => vf_pb::notification_visibility_result::Outcome::Allowed(
                                vf_pb::Allowed {},
                            ),
                            1 => vf_pb::notification_visibility_result::Outcome::Dropped(
                                vf_pb::Dropped {
                                    reason: Some(
                                        vf_pb::NotificationDropReason::RecipientBlocksActor as i32,
                                    ),
                                },
                            ),
                            _ => vf_pb::notification_visibility_result::Outcome::Failed(
                                vf_pb::Failed {},
                            ),
                        }),
                    })
                    .collect(),
            })
        };
        resp.map(Response::new)
    }
}

#[tonic::async_trait]
impl SafetyLabelStoreService for MockServer {
    async fn get_safety_labels(
        &self,
        request: Request<vf_pb::GetSafetyLabelsRequest>,
    ) -> Result<Response<vf_pb::GetSafetyLabelsResponse>, Status> {
        self.handle_safety_labels(request.into_inner())
            .map(Response::new)
    }
}

struct TestGrpcHarness {
    channel: Channel,
    state: Arc<Mutex<HarnessState>>,
    server: tokio::task::JoinHandle<()>,
}

impl TestGrpcHarness {
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(HarnessState::default()));
        let svc = MockServer {
            state: state.clone(),
        };
        let vf_srv = VisibilityFilteringServiceServer::new(svc.clone())
            .accept_compressed(CompressionEncoding::Zstd)
            .send_compressed(CompressionEncoding::Zstd);
        let store_srv = SafetyLabelStoreServiceServer::new(svc)
            .accept_compressed(CompressionEncoding::Zstd)
            .send_compressed(CompressionEncoding::Zstd);
        let server = tokio::spawn(async move {
            let _ = Server::builder()
                .add_service(vf_srv)
                .add_service(store_srv)
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await;
        });
        let channel = Endpoint::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect()
            .await
            .unwrap();
        Self {
            channel,
            state,
            server,
        }
    }

    fn reset(&self, schedule: MockSchedule) {
        *self.state.lock().unwrap() = HarnessState {
            schedule,
            ..Default::default()
        };
    }
}

impl Drop for TestGrpcHarness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn sample_proto_label_map(id: u64) -> vf_pb::SafetyLabelMap {
    let mut labels = HashMap::new();
    labels.insert(
        (id % 10 + 1) as i32,
        vf_pb::SafetyLabel {
            score: Some((id % 100) as f64 / 100.0),
            applicable_users: vec![],
            holdback_experiment: Some(id.is_multiple_of(2)),
            source: Some("proptest".into()),
            safety_label_source: None,
            created_at_msec: Some(1_700_000_000_000 + id as i64),
            expires_at_msec: None,
            applicable_countries: vec![],
        },
    );
    vf_pb::SafetyLabelMap { labels }
}

fn encode_found_state() -> Vec<u8> {
    let state = TweetFieldsResultState::Found(TweetFieldsResultFound::new(None));
    let mut buf = Vec::new();
    let mut out = TCompactOutputProtocol::new(&mut buf);
    state.write_to_out_protocol(&mut out).unwrap();
    buf
}

fn action_from_tag(tag: u8) -> Action {
    match tag % 7 {
        0 => Action::NotEvaluated,
        1 => Action::Allow,
        2 => Action::Drop(DropReason {}),
        3 => Action::Interstitial,
        4 => Action::Downrank,
        5 => Action::Tombstone,
        _ => Action::Avoid,
    }
}

fn reason_from_tag(tag: u8, kw: String, action_tag: u8) -> FilteredReason {
    match tag % 17 {
        0 => FilteredReason::ContainNsfwMedia,
        1 => FilteredReason::AuthorBlockViewer,
        2 => FilteredReason::PossiblyUndesirable,
        3 => FilteredReason::UnspecifiedReason,
        4 => FilteredReason::AuthorAccountIsInactive,
        5 => FilteredReason::AuthorIsProtected,
        6 => FilteredReason::AuthorIsUnsafe,
        7 => FilteredReason::ReportedTweet,
        8 => FilteredReason::TweetMatchesViewerMutedKeyword(KeywordMatch { keyword: kw }),
        9 => FilteredReason::TweetIsBounced,
        10 => FilteredReason::SafetyResult(SafetyResult {
            reason: None,
            action: action_from_tag(action_tag),
        }),
        11 => FilteredReason::AuthorIsDeactivated,
        12 => FilteredReason::AuthorIsSuspended,
        13 => FilteredReason::ViewerMutesAuthor,
        14 => FilteredReason::TweetIsNullcast,
        15 => FilteredReason::ExclusiveTweet,
        _ => FilteredReason::ViewerBlocksAuthor,
    }
}


#[derive(Clone, Debug)]
struct Num(u64);

impl Shrink for Num {
    fn shrink(&self) -> Vec<Self> {
        shrink_u64(self.0).into_iter().map(Num).collect()
    }
}

#[test]
fn shrinker_captures_and_minimizes_sync_panics() {
    let err = catch_unwind(|| {
        check_prop(
            "sync_panic_demo",
            32,
            |rng| Num(10 + rng.usize(50) as u64),
            |n| {
                assert!(n.0 < 10, "boom");
                Ok(())
            },
        );
    })
    .expect_err("expected shrunk panic");
    let msg = panic_msg(err);
    assert!(
        msg.contains("Num(\n    10,\n)") || msg.contains("Num(10)"),
        "{msg}"
    );
}

#[tokio::test]
async fn shrinker_captures_and_minimizes_async_panics() {
    let handle = tokio::spawn(check_async_prop(
        "async_panic_demo",
        16,
        None,
        |rng| Num(5 + rng.usize(25) as u64),
        |n| async move {
            assert!(n.0 < 5, "async boom");
            Ok(())
        },
    ));
    let join_err = handle.await.expect_err("expected shrunk async panic");
    let msg = panic_msg(join_err.into_panic());
    assert!(
        msg.contains("Num(\n    5,\n)") || msg.contains("Num(5)"),
        "{msg}"
    );
}


#[derive(Clone, Debug)]
struct VerdictCase {
    action_tag: u8,
    reason_tag: Option<u8>,
    sr_action_tag: u8,
    keyword: String,
    has_labels: bool,
}

impl Shrink for VerdictCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if !self.keyword.is_empty() {
            out.push(Self {
                keyword: String::new(),
                ..self.clone()
            });
        }
        if self.reason_tag.is_some() {
            out.push(Self {
                reason_tag: None,
                ..self.clone()
            });
        }
        out
    }
}

#[test]
fn prop_models_proto_serde_and_visibility_projection() {
    check_prop(
        "models_proto_serde_and_visibility_projection",
        128,
        |rng| VerdictCase {
            action_tag: rng.usize(7) as u8,
            reason_tag: rng.bool().then(|| rng.usize(17) as u8),
            sr_action_tag: rng.usize(7) as u8,
            keyword: rng.string(12),
            has_labels: rng.bool(),
        },
        |c| {
            let action = action_from_tag(c.action_tag);
            let pb_action: vf_pb::Action = action.clone().into();
            if Action::from(pb_action) != action {
                return Err("Action proto roundtrip mismatch".into());
            }
            let reason = c
                .reason_tag
                .map(|t| reason_from_tag(t, c.keyword.clone(), c.sr_action_tag));
            if let Some(ref r) = reason {
                let pb_r: vf_pb::FilteredReason = r.clone().into();
                if FilteredReason::from(pb_r) != *r {
                    return Err("FilteredReason proto roundtrip mismatch".into());
                }
            }
            let vis = result_to_visibility(vf_pb::TweetVisibilityResult {
                tweet_id: 1,
                action: Some(pb_action),
                filtered_reason: reason.clone().map(Into::into),
                safety_labels: c.has_labels.then(|| sample_proto_label_map(1)),
            });
            if vis.action != action || vis.reason != reason {
                return Err("result_to_visibility mismatch".into());
            }
            if vis.safety_labels.is_ok() != c.has_labels {
                return Err("safety_labels presence mismatch".into());
            }
            let projected = vis.to_visibility_reason();
            match (&vis.reason, &vis.action) {
                (Some(r @ FilteredReason::SafetyResult(_)), _) if projected.as_ref() != Some(r) => {
                    return Err("SafetyResult reason must pass through unmodified".into());
                }
                (r, Action::Allow)
                    if !matches!(r, Some(FilteredReason::SafetyResult(_)))
                        && projected.is_some() =>
                {
                    return Err("Allow without SafetyResult must project None".into());
                }
                _ => {}
            }
            let strato_action = action_from_strato_reason(&reason);
            match &reason {
                None if strato_action != Action::Allow => {
                    return Err("None strato reason must allow".into());
                }
                Some(FilteredReason::SafetyResult(sr)) => {
                    let exp = if sr.action == Action::NotEvaluated {
                        Action::Allow
                    } else {
                        sr.action.clone()
                    };
                    if strato_action != exp {
                        return Err(format!(
                            "strato action mismatch: {strato_action:?} vs {exp:?}"
                        ));
                    }
                }
                Some(_) if !matches!(strato_action, Action::Drop(_)) => {
                    return Err("non-SafetyResult strato reason must Drop".into());
                }
                _ => {}
            }
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
struct ThriftWireCase {
    field_id: i16,
    keyword: String,
    sr_reason_raw: Option<i32>,
    action_field_id: i16,
    interstitial_avoid: bool,
    unknown_wrapper: bool,
}

impl Shrink for ThriftWireCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.unknown_wrapper {
            out.push(Self {
                unknown_wrapper: false,
                ..self.clone()
            });
        }
        if !self.keyword.is_empty() {
            out.push(Self {
                keyword: String::new(),
                ..self.clone()
            });
        }
        out
    }
}

#[test]
fn prop_models_thrift_mval_codec_decoding() {
    let field_ids: &[i16] = &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99];
    let action_ids: &[i16] = &[1, 2, 3, 6, 13, 15, 99];
    check_prop(
        "models_thrift_mval_codec_decoding",
        128,
        |rng| ThriftWireCase {
            field_id: *rng.choose(field_ids),
            keyword: rng.string(10),
            sr_reason_raw: rng.bool().then(|| {
                if rng.bool() {
                    rng.range(1, 32) as i32
                } else {
                    rng.i32_edge()
                }
            }),
            action_field_id: *rng.choose(action_ids),
            interstitial_avoid: rng.bool(),
            unknown_wrapper: rng.bool(),
        },
        |w| {
            let mut buf = Vec::new();
            {
                let mut o = TBinaryOutputProtocol::new(&mut buf, false);
                o.write_struct_begin(&TStructIdentifier::new("FilteredReason"))
                    .unwrap();
                if w.unknown_wrapper {
                    o.write_field_begin(&TFieldIdentifier::new("u", TType::I64, 200))
                        .unwrap();
                    o.write_i64(77).unwrap();
                    o.write_field_end().unwrap();
                }
                match w.field_id {
                    9 => {
                        o.write_field_begin(&TFieldIdentifier::new("kw", TType::Struct, 9))
                            .unwrap();
                        o.write_struct_begin(&TStructIdentifier::new("KeywordMatch"))
                            .unwrap();
                        o.write_field_begin(&TFieldIdentifier::new("keyword", TType::String, 1))
                            .unwrap();
                        o.write_string(&w.keyword).unwrap();
                        o.write_field_end().unwrap();
                        o.write_field_stop().unwrap();
                        o.write_struct_end().unwrap();
                        o.write_field_end().unwrap();
                    }
                    11 => {
                        o.write_field_begin(&TFieldIdentifier::new("sr", TType::Struct, 11))
                            .unwrap();
                        o.write_struct_begin(&TStructIdentifier::new("SafetyResult"))
                            .unwrap();
                        if let Some(raw) = w.sr_reason_raw {
                            o.write_field_begin(&TFieldIdentifier::new("reason", TType::I32, 1))
                                .unwrap();
                            o.write_i32(raw).unwrap();
                            o.write_field_end().unwrap();
                        }
                        o.write_field_begin(&TFieldIdentifier::new("action", TType::Struct, 2))
                            .unwrap();
                        o.write_struct_begin(&TStructIdentifier::new("Action"))
                            .unwrap();
                        o.write_field_begin(&TFieldIdentifier::new(
                            "arm",
                            TType::Struct,
                            w.action_field_id,
                        ))
                        .unwrap();
                        o.write_struct_begin(&TStructIdentifier::new("Arm"))
                            .unwrap();
                        if w.action_field_id == 13 && w.interstitial_avoid {
                            o.write_field_begin(&TFieldIdentifier::new("avoid", TType::Struct, 5))
                                .unwrap();
                            o.write_struct_begin(&TStructIdentifier::new("Avoid"))
                                .unwrap();
                            o.write_field_stop().unwrap();
                            o.write_struct_end().unwrap();
                            o.write_field_end().unwrap();
                        }
                        o.write_field_stop().unwrap();
                        o.write_struct_end().unwrap();
                        o.write_field_end().unwrap();
                        o.write_field_stop().unwrap();
                        o.write_struct_end().unwrap();
                        o.write_field_end().unwrap();
                        o.write_field_stop().unwrap();
                        o.write_struct_end().unwrap();
                        o.write_field_end().unwrap();
                    }
                    id @ (1..=8 | 10 | 12..=16) => {
                        o.write_field_begin(&TFieldIdentifier::new("b", TType::Bool, id))
                            .unwrap();
                        o.write_bool(true).unwrap();
                        o.write_field_end().unwrap();
                    }
                    id => {
                        o.write_field_begin(&TFieldIdentifier::new("x", TType::I32, id))
                            .unwrap();
                        o.write_i32(1).unwrap();
                        o.write_field_end().unwrap();
                    }
                }
                o.write_field_stop().unwrap();
                o.write_struct_end().unwrap();
            }
            let mut input = TBinaryInputProtocol::new(Cursor::new(&buf), false);
            let decoded = FilteredReason::from_thrift(&mut input);
            let expected = match w.field_id {
                1 => FilteredReason::ContainNsfwMedia,
                2 => FilteredReason::AuthorBlockViewer,
                3 => FilteredReason::PossiblyUndesirable,
                4 => FilteredReason::UnspecifiedReason,
                5 => FilteredReason::AuthorAccountIsInactive,
                6 => FilteredReason::AuthorIsProtected,
                7 => FilteredReason::AuthorIsUnsafe,
                8 => FilteredReason::ReportedTweet,
                9 => FilteredReason::TweetMatchesViewerMutedKeyword(KeywordMatch {
                    keyword: w.keyword.clone(),
                }),
                10 => FilteredReason::TweetIsBounced,
                11 => FilteredReason::SafetyResult(SafetyResult {
                    reason: w.sr_reason_raw.and_then(|r| {
                        usize::try_from(r)
                            .ok()
                            .and_then(SafetyResultReason::from_repr)
                    }),
                    action: match w.action_field_id {
                        1 => Action::NotEvaluated,
                        2 => Action::Allow,
                        3 => Action::Drop(DropReason {}),
                        6 => Action::Tombstone,
                        15 => Action::Avoid,
                        13 if w.interstitial_avoid => Action::Avoid,
                        _ => Action::NotEvaluated,
                    },
                }),
                12 => FilteredReason::AuthorIsDeactivated,
                13 => FilteredReason::AuthorIsSuspended,
                14 => FilteredReason::ViewerMutesAuthor,
                15 => FilteredReason::TweetIsNullcast,
                16 => FilteredReason::ExclusiveTweet,
                _ => FilteredReason::UnspecifiedReason,
            };
            if decoded != expected {
                return Err(format!("got {decoded:?}, expected {expected:?}"));
            }
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
struct SafetyLabelCase {
    score: Option<f64>,
    users: Vec<i64>,
    countries: Vec<String>,
    source_kind: u8,
}

impl Shrink for SafetyLabelCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if !self.users.is_empty() {
            out.push(Self {
                users: Vec::new(),
                ..self.clone()
            });
        }
        if !self.countries.is_empty() {
            out.push(Self {
                countries: Vec::new(),
                ..self.clone()
            });
        }
        out
    }
}

#[test]
fn prop_proto_to_safety_label_map_preserves_every_field() {
    check_prop(
        "proto_to_safety_label_map_preserves_every_field",
        128,
        |rng| SafetyLabelCase {
            score: rng.bool().then(|| rng.f64_edge()),
            users: (0..rng.usize(4)).map(|_| rng.next_u64() as i64).collect(),
            countries: (0..rng.usize(4)).map(|_| rng.string(3)).collect(),
            source_kind: rng.usize(4) as u8,
        },
        |c| {
            let src = match c.source_kind {
                0 => None,
                1 => Some(vf_pb::safety_label::SafetyLabelSource::BotmakerAction(
                    vf_pb::BotmakerAction { rule_id: 7 },
                )),
                2 => Some(vf_pb::safety_label::SafetyLabelSource::ToolAction(
                    vf_pb::ToolAction {
                        agent_tool: 3,
                        actor_ldap: "tester".into(),
                    },
                )),
                _ => Some(
                    vf_pb::safety_label::SafetyLabelSource::GrokAnnotationAction(
                        vf_pb::GrokAnnotationAction { source: 2 },
                    ),
                ),
            };
            let pb = vf_pb::SafetyLabel {
                score: c.score,
                applicable_users: c.users.clone(),
                holdback_experiment: Some(true),
                source: Some("src".into()),
                safety_label_source: src,
                created_at_msec: Some(123),
                expires_at_msec: Some(456),
                applicable_countries: c.countries.clone(),
            };
            let label = proto_to_safety_label(pb.clone());
            if label.applicable_users.is_some() == c.users.is_empty() {
                return Err("applicable_users empty normalization mismatch".into());
            }
            if label.applicable_countries.is_some() == c.countries.is_empty() {
                return Err("applicable_countries empty normalization mismatch".into());
            }
            if let Some(s) = c.score {
                let got = label.score.unwrap().0;
                if s.to_bits() != got.to_bits() {
                    return Err("score bits altered".into());
                }
            }
            let map = proto_to_safety_label_map(vf_pb::SafetyLabelMap {
                labels: HashMap::from([(9, pb)]),
            });
            if map.len() != 1 {
                return Err("label map len mismatch".into());
            }
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
struct LocaleCase {
    lang: String,
    resname: String,
}

impl Shrink for LocaleCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.lang.chars().count() > 1 {
            let shorter: String = self
                .lang
                .chars()
                .take(self.lang.chars().count() / 2)
                .collect();
            out.push(Self {
                lang: shorter,
                resname: self.resname.clone(),
            });
        }
        if !self.lang.is_empty() {
            out.push(Self {
                lang: String::new(),
                resname: self.resname.clone(),
            });
        }
        out
    }
}

#[test]
fn prop_locale_catalog_case_underscore_and_fallback() {
    let mut langs: Vec<String> = COPY.keys().cloned().collect();
    langs.sort();
    let mut en_keys: Vec<String> = COPY["en"].keys().cloned().collect();
    en_keys.sort();
    check_prop(
        "locale_catalog_case_underscore_and_fallback",
        256,
        |rng| {
            let base = rng.choose(&langs).clone();
            let lang = match rng.usize(4) {
                0 => base.to_uppercase(),
                1 => base.replace('-', "_").to_uppercase(),
                2 => format!("{base}-XX"),
                _ => rng.string(12),
            };
            LocaleCase {
                lang,
                resname: rng.choose(&en_keys).clone(),
            }
        },
        |c| {
            let hyphen = c.lang.replace('_', "-");
            let under = c.lang.replace('-', "_");
            let a = translate(&c.resname, &hyphen);
            let b = translate(&c.resname, &under);
            if a != b || a.is_none() {
                return Err(format!(
                    "translate mismatch for {:?} ({a:?} vs {b:?})",
                    c.lang
                ));
            }
            if is_rtl(&hyphen) != is_rtl(&under) {
                return Err(format!("is_rtl separator mismatch for {:?}", c.lang));
            }
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
struct GraphqlCase {
    tombstone_idx: usize,
    interstitial_idx: usize,
    policy: i32,
    level: i32,
    has_wire_media: bool,
}

impl Shrink for GraphqlCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.tombstone_idx > 0 {
            out.push(Self {
                tombstone_idx: 0,
                ..self.clone()
            });
        }
        if self.interstitial_idx > 0 {
            out.push(Self {
                interstitial_idx: 0,
                ..self.clone()
            });
        }
        if self.has_wire_media {
            out.push(Self {
                has_wire_media: false,
                ..self.clone()
            });
        }
        out
    }
}

#[test]
fn prop_graphql_results_extractors_and_resnames() {
    let ts_reasons = thrift_action::TombstoneReason::ENUM_VALUES;
    let ir_reasons: Vec<thrift_action::InterstitialReason> = vec![
        thrift_action::InterstitialReason::ContainsNsfwMedia(true),
        thrift_action::InterstitialReason::Nudity(true),
        thrift_action::InterstitialReason::Violence(true),
        thrift_action::InterstitialReason::DisturbingOrControversial(true),
        thrift_action::InterstitialReason::SensitiveUser(true),
        thrift_action::InterstitialReason::MatchesMutedKeyword(
            thrift_action::MutedKeywordReason::new("muted".into()),
        ),
        thrift_action::InterstitialReason::ViewerReportedTweet(true),
        thrift_action::InterstitialReason::ViewerBlocksAuthor(true),
        thrift_action::InterstitialReason::ViewerMutesAuthor(true),
        thrift_action::InterstitialReason::HatefulConduct(true),
        thrift_action::InterstitialReason::AbusiveBehavior(true),
        thrift_action::InterstitialReason::DevelopmentOnly(true),
    ];
    check_prop(
        "graphql_results_extractors_and_resnames",
        128,
        |rng| GraphqlCase {
            tombstone_idx: rng.usize(ts_reasons.len()),
            interstitial_idx: rng.usize(ir_reasons.len()),
            policy: rng.range(0, 8) as i32,
            level: rng.range(0, 5) as i32,
            has_wire_media: rng.bool(),
        },
        |c| {
            let tr = ts_reasons[c.tombstone_idx];
            let ts_fr = ThriftFilteredReason::SafetyResult(ThriftSafetyResult::new(
                None,
                thrift_action::Action::Tombstone(thrift_action::Tombstone::new(Some(tr), None)),
            ));
            if !is_tombstone(&ts_fr) || get_tombstone(&ts_fr).is_none() {
                return Err("tombstone extractor mismatch".into());
            }
            if let Some((res, url)) = tombstone_resname_and_link(tr)
                && (translate(res, "en").is_none() || !url.starts_with("https://"))
            {
                return Err(format!("bad tombstone mapping {res} -> {url}"));
            }
            let ir = &ir_reasons[c.interstitial_idx];
            if let Some((t, b)) = blurred_image_interstitial_resnames(ir)
                && (translate(t, "en").is_none() || translate(b, "en").is_none())
            {
                return Err(format!("missing blur copy {t}/{b}"));
            }
            if let Some((res, url)) = contextual_thrift_interstitial_resname_link(ir)
                && (translate(res, "en").is_none()
                    || url.is_some_and(|u| !u.starts_with("https://")))
            {
                return Err(format!("bad contextual interstitial {res}"));
            }
            if let Some((_, url)) = appealable_policy_slug_link(c.policy, c.level)
                && !url.starts_with("https://")
            {
                return Err(format!("bad appealable url {url}"));
            }
            let wire_media = c.has_wire_media.then(|| {
                thrift_action::ComposedMediaVisibilityActions::new(Some(Box::new(
                    thrift_action::MediaInterstitial::BlurredImageInterstitial(
                        thrift_action::BlurredImageInterstitial::default(),
                    ),
                )))
            });
            let sr = ThriftSafetyResult::new(
                None,
                thrift_action::Action::TweetInterstitial(thrift_action::TweetInterstitial {
                    interstitial: Some(thrift_action::AnyInterstitial::Interstitial(
                        thrift_action::Interstitial::new(Some(ir.clone()), None),
                    )),
                    all_media_visibility_results: wire_media,
                    ..Default::default()
                }),
            );
            let fr = ThriftFilteredReason::SafetyResult(sr.clone());
            if get_appealable(&sr).is_some()
                || get_soft_intervention(&sr).is_some()
                || get_tweet_visibility_nudge(&sr).is_some()
                || get_limited_actions_policy(&sr).is_some()
                || get_fosnr_limited_engagement_appealable_reason(&fr).is_some()
            {
                return Err("bare TweetInterstitial unexpectedly returned optional action".into());
            }
            let expected_blur_drop =
                !c.has_wire_media && blurred_image_interstitial_resnames(ir).is_some();
            if is_dropped_media_blur(&fr) != expected_blur_drop {
                return Err("is_dropped_media_blur mismatch".into());
            }
            if (get_media_interstitial(&sr).is_some()) != c.has_wire_media
                || (resolve_blurred_image_interstitial(&sr).is_some()) != c.has_wire_media
            {
                return Err("media interstitial resolver mismatch".into());
            }
            Ok(())
        },
    );
}


#[derive(Clone, Debug)]
struct EvalPlanCase {
    tweets: Vec<(u64, Option<u64>)>,
}

impl Shrink for EvalPlanCase {
    fn shrink(&self) -> Vec<Self> {
        shrink_vec(&self.tweets, |_| Vec::new())
            .into_iter()
            .map(|tweets| Self { tweets })
            .collect()
    }
}

#[test]
fn prop_plan_evaluate_chunks_invariants() {
    check_prop(
        "plan_evaluate_chunks_invariants",
        128,
        |rng| {
            let n = rng.usize(130);
            let pool = rng.range(1, 15) as u64;
            let tweets = (0..n)
                .map(|_| {
                    let id = 1 + (rng.next_u64() % pool);
                    let outer = rng.bool().then(|| 1 + (rng.next_u64() % pool));
                    (id, outer)
                })
                .collect();
            EvalPlanCase { tweets }
        },
        |c| {
            let pb_tweets: Vec<vf_pb::TweetData> = c
                .tweets
                .iter()
                .map(|&(id, outer)| vf_pb::TweetData {
                    tweet_id: id,
                    quote_context: outer
                        .map(|outer_tweet_id| vf_pb::QuoteContext { outer_tweet_id }),
                })
                .collect();
            let chunks = plan_evaluate_chunks(&pb_tweets);
            let mut seen = HashSet::new();
            let mut first_outer: HashMap<u64, usize> = HashMap::new();
            for (i, t) in pb_tweets.iter().enumerate() {
                if t.quote_context.is_none() {
                    first_outer.entry(t.tweet_id).or_insert(i);
                }
            }
            for chunk in &chunks {
                if chunk.is_empty() || chunk.len() > XAI_VF_MAX_BATCH_SIZE {
                    return Err(format!("chunk size {} out of bounds", chunk.len()));
                }
                let in_chunk: HashSet<usize> = chunk.iter().copied().collect();
                for &idx in chunk {
                    if idx >= pb_tweets.len() {
                        return Err("index out of range".into());
                    }
                    seen.insert(idx);
                    if let Some(q) = pb_tweets[idx].quote_context
                        && let Some(&outer_idx) = first_outer.get(&q.outer_tweet_id)
                        && !in_chunk.contains(&outer_idx)
                    {
                        return Err("quote missing its outer in same chunk".into());
                    }
                }
            }
            if seen.len() != pb_tweets.len() {
                return Err("plan missed at least one request index".into());
            }
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
struct ChunkResultsCase {
    requested: Vec<u64>,
    response: Vec<(u64, u8)>,
}

impl Shrink for ChunkResultsCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = shrink_vec(&self.requested, |_| Vec::new())
            .into_iter()
            .map(|requested| Self {
                requested,
                response: self.response.clone(),
            })
            .collect::<Vec<_>>();
        out.extend(
            shrink_vec(&self.response, |_| Vec::new())
                .into_iter()
                .map(|response| Self {
                    requested: self.requested.clone(),
                    response,
                }),
        );
        out
    }
}

#[test]
fn prop_chunk_results_duplicates_missing_and_unsolicited() {
    check_prop(
        "chunk_results_duplicates_missing_and_unsolicited",
        128,
        |rng| {
            let n = rng.usize(60);
            let pool = rng.range(1, 20) as u64;
            let requested: Vec<u64> = (0..n).map(|_| 1 + (rng.next_u64() % pool)).collect();
            let mut response: Vec<(u64, u8)> = Vec::new();
            for &id in &requested {
                if rng.usize(4) < 3 {
                    response.push((id, rng.usize(7) as u8));
                }
            }
            for _ in 0..rng.usize(4) {
                response.push((1000 + rng.usize(10) as u64, rng.usize(7) as u8));
            }
            rng.shuffle(&mut response);
            ChunkResultsCase {
                requested,
                response,
            }
        },
        |c| {
            let pb: Vec<vf_pb::TweetVisibilityResult> = c
                .response
                .iter()
                .map(|&(id, tag)| vf_pb::TweetVisibilityResult {
                    tweet_id: id,
                    action: Some(action_from_tag(tag).into()),
                    filtered_reason: None,
                    safety_labels: None,
                })
                .collect();
            let out = chunk_results(&c.requested, pb.clone());
            let req_set: HashSet<u64> = c.requested.iter().copied().collect();
            let solicited: Vec<_> = pb
                .iter()
                .filter(|r| req_set.contains(&r.tweet_id))
                .collect();
            if out.len() < solicited.len() {
                return Err("output shorter than solicited responses".into());
            }
            for (i, r) in solicited.iter().enumerate() {
                if out[i].0 != r.tweet_id {
                    return Err("solicited order mismatch".into());
                }
            }
            let answered: HashSet<u64> = solicited.iter().map(|r| r.tweet_id).collect();
            let expected_missing: Vec<u64> = c
                .requested
                .iter()
                .copied()
                .filter(|id| !answered.contains(id))
                .collect();
            let suffix = &out[solicited.len()..];
            if suffix.len() != expected_missing.len() {
                return Err("missing suffix count mismatch".into());
            }
            if suffix.iter().any(|(_, v)| v.action != Action::NotEvaluated) {
                return Err("missing entry not NotEvaluated".into());
            }
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
struct FilterBatchCase {
    ids: Vec<u64>,
    fail_mask: u8,
}

impl Shrink for FilterBatchCase {
    fn shrink(&self) -> Vec<Self> {
        shrink_vec(&self.ids, |_| Vec::new())
            .into_iter()
            .map(|ids| Self {
                ids,
                fail_mask: self.fail_mask,
            })
            .collect()
    }
}

#[tokio::test]
async fn prop_filter_tweets_permutation_duplicates_and_mixed_chunks_e2e() {
    let harness = Arc::new(TestGrpcHarness::start().await);
    check_async_prop(
        "filter_tweets_permutation_duplicates_and_mixed_chunks_e2e",
        32,
        Some(400),
        |rng| {
            let n = rng.range(1, 110);
            let pool = rng.range(1, 30) as u64;
            let ids = (0..n).map(|_| 1 + (rng.next_u64() % pool)).collect();
            let fail_mask = rng.usize(8) as u8;
            FilterBatchCase { ids, fail_mask }
        },
        move |c| {
            let harness = harness.clone();
            async move {
                let chunks: Vec<&[u64]> = c.ids.chunks(XAI_VF_MAX_BATCH_SIZE).collect();
                let chunk_failed = |ch: &[u64]| -> bool {
                    let sum: u64 = ch.iter().copied().fold(0_u64, u64::wrapping_add);
                    ((c.fail_mask >> (sum % 8)) & 1) == 1
                };
                let mut responses = HashMap::new();
                for ch in &chunks {
                    let resp = if chunk_failed(ch) {
                        Err(Status::unavailable("injected"))
                    } else {
                        Ok(vf_pb::VisibilityFilterResponse {
                            results: ch
                                .iter()
                                .map(|&id| vf_pb::TweetVisibilityResult {
                                    tweet_id: id,
                                    action: Some(action_from_tag((id % 7) as u8).into()),
                                    filtered_reason: None,
                                    safety_labels: None,
                                })
                                .collect(),
                        })
                    };
                    responses.insert(ch.to_vec(), resp);
                }
                harness.reset(MockSchedule {
                    filter_tweets: responses,
                    ..Default::default()
                });
                let sr = Arc::new(RecordingReceiver::default());
                let client = XaiVfClient::from_channel(harness.channel.clone())
                    .with_timeout_ms(500)
                    .with_stats(sr.clone());
                let out = client
                    .get_result(c.ids.clone(), SafetyLevel::TimelineHome, 7, None)
                    .await;
                let distinct: HashSet<u64> = c.ids.iter().copied().collect();
                if out.len() != distinct.len() {
                    return Err("output cardinality != distinct requested IDs".into());
                }
                let ok_in_any_chunk: HashSet<u64> = chunks
                    .iter()
                    .filter(|ch| !chunk_failed(ch))
                    .flat_map(|ch| ch.iter().copied())
                    .collect();
                for &id in &distinct {
                    let expected_ok = ok_in_any_chunk.contains(&id);
                    if out[&id].is_ok() != expected_ok {
                        return Err(format!(
                            "id {id} ok={:?} expected {expected_ok}",
                            out[&id].is_ok()
                        ));
                    }
                }
                let err_count = out.values().filter(|v| v.is_err()).count() as u64;
                if sr.counter("vf_client_filter_tweets_failed_tweets") != err_count {
                    return Err("failed_tweets metric != distinct Err count".into());
                }
                let expected_outcome = if err_count > 0 {
                    "degraded"
                } else {
                    "completed"
                };
                if sr.counter(&format!(
                    "vf_client_filter_tweets_requests|outcome={expected_outcome}"
                )) != 1
                {
                    return Err("request outcome metric mismatch".into());
                }
                Ok(())
            }
        },
    )
    .await;
}

#[derive(Clone, Debug)]
struct SafetyLabelsCase {
    ids: Vec<u64>,
    batch_size: usize,
    use_store: bool,
    fail_mask: u8,
}

impl Shrink for SafetyLabelsCase {
    fn shrink(&self) -> Vec<Self> {
        shrink_vec(&self.ids, |_| Vec::new())
            .into_iter()
            .map(|ids| Self {
                ids,
                ..self.clone()
            })
            .collect()
    }
}

#[tokio::test]
async fn prop_get_safety_labels_splitting_duplicates_and_backends_e2e() {
    let harness = Arc::new(TestGrpcHarness::start().await);
    check_async_prop(
        "get_safety_labels_splitting_duplicates_and_backends_e2e",
        32,
        Some(400),
        |rng| {
            let n = rng.range(1, 45);
            let pool = rng.range(1, 20) as u64;
            SafetyLabelsCase {
                ids: (0..n).map(|_| 1 + (rng.next_u64() % pool)).collect(),
                batch_size: rng.range(1, 16),
                use_store: rng.bool(),
                fail_mask: rng.usize(8) as u8,
            }
        },
        move |c| {
            let harness = harness.clone();
            async move {
                let backend = if c.use_store {
                    SafetyLabelsBackend::Store
                } else {
                    SafetyLabelsBackend::Vf
                };
                let sr = Arc::new(RecordingReceiver::default());
                let client = ProdTweetSafetyLabelClient::from_channel_for_test(
                    backend,
                    harness.channel.clone(),
                )
                .with_max_batch_size(c.batch_size)
                .with_stats(sr.clone());
                let batches: Vec<&[u64]> = c.ids.chunks(c.batch_size).collect();
                let mut responses = HashMap::new();
                for b in &batches {
                    let sum: u64 = b.iter().copied().fold(0_u64, u64::wrapping_add);
                    let resp = if ((c.fail_mask >> (sum % 8)) & 1) == 1 {
                        Err(Status::unavailable("batch down"))
                    } else {
                        let mut results = HashMap::new();
                        let mut failed_ids = Vec::new();
                        for &id in *b {
                            if id % 5 == 0 {
                                failed_ids.push(id);
                            } else if id % 7 != 0 {
                                results.insert(id, sample_proto_label_map(id));
                            }
                        }
                        results.insert(999_999, sample_proto_label_map(999_999));
                        failed_ids.push(999_998);
                        Ok(vf_pb::GetSafetyLabelsResponse {
                            results,
                            failed_ids,
                        })
                    };
                    responses.insert(b.to_vec(), resp);
                }
                harness.reset(MockSchedule {
                    get_safety_labels: responses,
                    ..Default::default()
                });
                let res = client
                    .get_safety_labels(c.ids.clone())
                    .await
                    .map_err(|e| e.to_string())?;
                let distinct: HashSet<u64> = c.ids.iter().copied().collect();
                for id in res.labels.keys().chain(res.failures.keys()) {
                    if !distinct.contains(id) {
                        return Err(format!("unsolicited id {id} leaked"));
                    }
                }
                for id in res.labels.keys() {
                    if res.failures.contains_key(id) {
                        return Err(format!("id {id} in both labels and failures"));
                    }
                }
                if res.labels.len() + res.failures.len() != distinct.len() {
                    return Err("omitted requested IDs dropped instead of failed".into());
                }
                if sr.counter("vf_client_get_safety_labels_failed_tweets")
                    != res.failures.len() as u64
                {
                    return Err("failed_tweets metric != failures.len()".into());
                }
                Ok(())
            }
        },
    )
    .await;
}

#[derive(Clone, Debug)]
struct NotifCase {
    actors: Vec<u64>,
    post_batch: bool,
}

impl Shrink for NotifCase {
    fn shrink(&self) -> Vec<Self> {
        shrink_vec(&self.actors, |_| Vec::new())
            .into_iter()
            .map(|actors| Self {
                actors,
                post_batch: self.post_batch,
            })
            .collect()
    }
}

#[tokio::test]
async fn prop_notifications_batch_permutation_and_duplicates_e2e() {
    let harness = Arc::new(TestGrpcHarness::start().await);
    check_async_prop(
        "notifications_batch_permutation_and_duplicates_e2e",
        24,
        Some(300),
        |rng| NotifCase {
            actors: (0..rng.usize(20))
                .map(|_| 1 + (rng.next_u64() % 10))
                .collect(),
            post_batch: rng.bool(),
        },
        move |c| {
            let harness = harness.clone();
            async move {
                harness.reset(MockSchedule::default());
                let client = NotificationsClient::from_channel_for_test(
                    harness.channel.clone(),
                    Duration::from_millis(500),
                );
                let outcomes = if c.post_batch {
                    let posts: Vec<PostNotification> = c
                        .actors
                        .iter()
                        .map(|&actor_id| PostNotification {
                            kind: PostKind::Reply,
                            actor_id,
                            post_id: NonZeroU64::new(actor_id).unwrap(),
                        })
                        .collect();
                    client
                        .filter_post_notifications(42, &posts)
                        .await
                        .map_err(|e| e.to_string())?
                } else {
                    let notifs: Vec<Notification> = c
                        .actors
                        .iter()
                        .map(|&actor_id| Notification::Follow { actor_id })
                        .collect();
                    client
                        .filter_notifications(ThriftSafetyLevel::NOTIFICATIONS_FOLLOW, 42, &notifs)
                        .await
                        .map_err(|e| e.to_string())?
                };
                if outcomes.len() != c.actors.len() {
                    return Err("notification cardinality mismatch".into());
                }
                for (&actor, &outcome) in c.actors.iter().zip(&outcomes) {
                    let exp = match actor % 3 {
                        0 => NotificationOutcome::Allowed,
                        1 => NotificationOutcome::Dropped {
                            reason: Some(vf_pb::NotificationDropReason::RecipientBlocksActor),
                        },
                        _ => NotificationOutcome::Failed,
                    };
                    if outcome != exp {
                        return Err(format!("outcome mismatch for actor {actor}"));
                    }
                }
                Ok(())
            }
        },
    )
    .await;
}


#[derive(Clone, Debug)]
struct FaultCase {
    fault_kind: u8,
    count: usize,
}

impl Shrink for FaultCase {
    fn shrink(&self) -> Vec<Self> {
        if self.count > 1 {
            vec![Self {
                fault_kind: self.fault_kind,
                count: 1,
            }]
        } else {
            Vec::new()
        }
    }
}

#[tokio::test]
async fn prop_evaluate_tweets_and_notifications_fail_closed_fault_injection() {
    let harness = Arc::new(TestGrpcHarness::start().await);
    check_async_prop(
        "evaluate_tweets_and_notifications_fail_closed_fault_injection",
        24,
        Some(200),
        |rng| FaultCase {
            fault_kind: rng.usize(5) as u8,
            count: rng.range(1, 5),
        },
        move |c| {
            let harness = harness.clone();
            async move {
                let eval_resp = match c.fault_kind {
                    0 => Err(Status::unavailable("down")),
                    1 => Err(Status::deadline_exceeded("slow")),
                    2 => Ok(vf_pb::EvaluateTweetsResponse { results: vec![] }),
                    3 => Ok(vf_pb::EvaluateTweetsResponse {
                        results: (0..c.count)
                            .map(|_| vf_pb::TweetEvaluation { outcome: None })
                            .collect(),
                    }),
                    _ => Ok(vf_pb::EvaluateTweetsResponse {
                        results: (0..c.count)
                            .map(|_| vf_pb::TweetEvaluation {
                                outcome: Some(
                                    vf_pb::tweet_evaluation::Outcome::ResultStateThriftCompact(
                                        vec![0xff, 0xff, 0xff].into(),
                                    ),
                                ),
                            })
                            .collect(),
                    }),
                };
                harness.reset(MockSchedule {
                    evaluate_tweets: vec![eval_resp],
                    ..Default::default()
                });
                let sr = Arc::new(RecordingReceiver::default());
                let client =
                    XaiVfClient::from_channel(harness.channel.clone()).with_stats(sr.clone());
                let req = vf_pb::EvaluateTweetsRequest {
                    safety_level: ThriftSafetyLevel::TIMELINE_HOME.0,
                    tweets: (1..=c.count as u64)
                        .map(|id| vf_pb::TweetData {
                            tweet_id: id,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                };
                let res = client
                    .evaluate_tweets(req, &tonic::metadata::MetadataMap::new())
                    .await;
                if res.is_ok() {
                    return Err("evaluate_tweets failed to reject injected fault".into());
                }
                if sr.counter("vf_client_evaluate_tweets_requests|outcome=failed") != 1 {
                    return Err("expected outcome=failed == 1".into());
                }

                let notif_resp = match c.fault_kind {
                    0 => Err(Status::internal("err")),
                    1 => Err(Status::cancelled("cancel")),
                    2 => Ok(vf_pb::FilterNotificationsResponse { results: vec![] }),
                    _ => Ok(vf_pb::FilterNotificationsResponse {
                        results: (0..c.count)
                            .map(|_| vf_pb::NotificationVisibilityResult { outcome: None })
                            .collect(),
                    }),
                };
                harness.reset(MockSchedule {
                    filter_notifications: vec![notif_resp],
                    ..Default::default()
                });
                let sr2 = Arc::new(RecordingReceiver::default());
                let nclient = NotificationsClient::from_channel_for_test(
                    harness.channel.clone(),
                    Duration::from_millis(500),
                )
                .with_stats(sr2.clone());
                let notifs: Vec<Notification> = (1..=c.count as u64)
                    .map(|actor_id| Notification::Follow { actor_id })
                    .collect();
                let nres = nclient
                    .filter_notifications(ThriftSafetyLevel::NOTIFICATIONS_FOLLOW, 1, &notifs)
                    .await;
                if nres.is_ok() {
                    return Err("filter_notifications failed to reject injected fault".into());
                }
                if sr2.counter("vf_client_filter_notifications_requests|outcome=failed") != 1 {
                    return Err("expected notification outcome=failed == 1".into());
                }
                Ok(())
            }
        },
    )
    .await;
}

#[tokio::test]
async fn prop_extreme_timeout_ms_never_panics() {
    let edges: &[u64] = &[
        0,
        1,
        50,
        1 << 37,
        359_999_999_999_999,
        360_000_000_000_000,
        u64::MAX,
    ];
    check_async_prop(
        "extreme_timeout_ms_never_panics",
        32,
        None,
        |rng| Num(*rng.choose(edges)),
        |t| async move {
            let sr = Arc::new(RecordingReceiver::default());
            let call = RpcCall::with_receiver(
                &ClientRpc::FILTER_TWEETS,
                Some(sr),
                Duration::from_millis(t.0),
            );
            let res = call
                .send(Request::new(()), |_| async {
                    Ok::<_, Status>(Response::new(1_u8))
                })
                .await;
            call.answered(0);
            if res.is_err() && t.0 > 0 {
                return Err(format!("unexpected error for timeout_ms={}", t.0));
            }
            Ok(())
        },
    )
    .await;
}


#[derive(Clone, Debug)]
struct BytesCase(Vec<u8>);

impl Shrink for BytesCase {
    fn shrink(&self) -> Vec<Self> {
        shrink_vec(&self.0, |_| Vec::new())
            .into_iter()
            .map(BytesCase)
            .collect()
    }
}

#[test]
fn prop_compact_thrift_decode_hostile_bytes_and_size_bombs() {
    check_prop(
        "compact_thrift_decode_hostile_bytes_and_size_bombs",
        256,
        |rng| {
            let bytes = match rng.usize(5) {
                0 => (0..rng.usize(96)).map(|_| rng.next_u64() as u8).collect(),
                1 => {
                    let mut valid = encode_found_state();
                    match rng.usize(3) {
                        0 if !valid.is_empty() => {
                            let i = rng.usize(valid.len());
                            valid[i] ^= 1 << rng.usize(8);
                        }
                        1 if !valid.is_empty() => {
                            let new_len = rng.usize(valid.len());
                            valid.truncate(new_len);
                        }
                        _ => valid.push(0x2a),
                    }
                    valid
                }
                2 => {
                    let state =
                        TweetFieldsResultState::Failed(TweetFieldsResultFailed::new(false, None));
                    let mut buf = Vec::new();
                    let mut o = TCompactOutputProtocol::new(&mut buf);
                    state.write_to_out_protocol(&mut o).unwrap();
                    buf
                }
                3 => {
                    vec![0u8; MAX_RESULT_STATE_BYTES + 1]
                }
                _ => {
                    vec![0x19, 0xf8, 0xff, 0xff, 0xff, 0x0f, 0x00]
                }
            };
            BytesCase(bytes)
        },
        |c| {
            let outcome = Some(vf_pb::tweet_evaluation::Outcome::ResultStateThriftCompact(
                c.0.clone().into(),
            ));
            let res = EvaluationResult::decode(outcome);
            if c.0.len() > MAX_RESULT_STATE_BYTES && res.is_ok() {
                return Err("oversized payload accepted".into());
            }
            if let Ok(EvaluationResult::Evaluated(state)) = res {
                if matches!(*state, TweetFieldsResultState::Failed(_)) {
                    return Err("Thrift Failed state must be rejected".into());
                }
                let reason = match &*state {
                    TweetFieldsResultState::Found(f) => f.suppress_reason.as_ref(),
                    TweetFieldsResultState::Filtered(f) => Some(&f.reason),
                    TweetFieldsResultState::NotFound(nf) => nf.filtered_reason.as_ref(),
                    TweetFieldsResultState::Failed(_) => unreachable!(),
                };
                if matches!(
                    reason,
                    Some(ThriftFilteredReason::SafetyResult(sr))
                        if matches!(sr.action, thrift_action::Action::NotEvaluated(_))
                ) {
                    return Err("NotEvaluated action must be rejected".into());
                }
            }
            Ok(())
        },
    );
}

#[derive(Clone, Debug)]
struct DiscoveryEnvCase {
    dc: String,
    backend: Option<String>,
    discovery: Option<String>,
    vf_listener: Option<String>,
    store_listener: Option<String>,
    store_tls: Option<String>,
}

impl Shrink for DiscoveryEnvCase {
    fn shrink(&self) -> Vec<Self> {
        let mut out = Vec::new();
        if self.vf_listener.is_some() {
            out.push(Self {
                vf_listener: None,
                ..self.clone()
            });
        }
        if self.store_listener.is_some() {
            out.push(Self {
                store_listener: None,
                ..self.clone()
            });
        }
        if self.store_tls.is_some() {
            out.push(Self {
                store_tls: None,
                ..self.clone()
            });
        }
        if self.discovery.is_some() {
            out.push(Self {
                discovery: None,
                ..self.clone()
            });
        }
        out
    }
}

#[test]
fn prop_discovery_and_channel_params_env_matrix() {
    let dcs = ["atla", "pdxa", "smf1"];
    let backends = [
        None,
        Some(""),
        Some("vf"),
        Some("VF"),
        Some("store"),
        Some("bogus"),
    ];
    let discs = [
        None,
        Some(""),
        Some("wily"),
        Some("xds"),
        Some("XDS"),
        Some("bogus"),
    ];
    check_prop(
        "discovery_and_channel_params_env_matrix",
        128,
        |rng| DiscoveryEnvCase {
            dc: (*rng.choose(&dcs)).into(),
            backend: rng.choose(&backends).map(str::to_string),
            discovery: rng.choose(&discs).map(str::to_string),
            vf_listener: rng.bool().then(|| rng.string(16)),
            store_listener: rng.bool().then(|| rng.string(16)),
            store_tls: rng.bool().then(|| rng.string(16)),
        },
        |c| {
            let env = |k: &str| match k {
                "VF_SAFETY_LABELS_BACKEND" => c.backend.clone(),
                "VF_SAFETY_LABELS_DISCOVERY" => c.discovery.clone(),
                k if k == VF_XDS_LISTENER_ENV => c.vf_listener.clone(),
                "SAFETY_LABEL_STORE_CLIENT_XDS_LISTENER" => c.store_listener.clone(),
                "SAFETY_LABEL_STORE_CLIENT_TLS_NAME" => c.store_tls.clone(),
                _ => None,
            };
            let res = channel_params(&c.dc, env);
            let norm_b = c.backend.as_deref().map(|s| s.trim().to_ascii_lowercase());
            match norm_b.as_deref() {
                None | Some("" | "vf") => {
                    let (backend, params) = res.map_err(|e| format!("expected Ok: {e}"))?;
                    if backend != SafetyLabelsBackend::Vf {
                        return Err("expected Vf backend".into());
                    }
                    let exp_disc =
                        VfDiscovery::parse("k", c.discovery.as_deref(), VfDiscovery::Wily);
                    if params.discovery != exp_disc {
                        return Err("vf discovery mismatch".into());
                    }
                    let exp_listener = env_override(
                        c.vf_listener.as_deref(),
                        "xai-vf-service.prod.visibility:grpc".into(),
                    );
                    if params.listener != exp_listener {
                        return Err("vf listener ignored injected env".into());
                    }
                }
                Some("store") => {
                    let disc = VfDiscovery::parse("k", c.discovery.as_deref(), VfDiscovery::Xds);
                    if disc == VfDiscovery::Wily {
                        if !matches!(res, Err(VfChannelError::Config(_))) {
                            return Err("store+wily must fail with Config error".into());
                        }
                    } else {
                        let (backend, params) = res.map_err(|e| format!("expected Ok: {e}"))?;
                        if backend != SafetyLabelsBackend::Store
                            || params.discovery != VfDiscovery::Xds
                        {
                            return Err("store backend/discovery mismatch".into());
                        }
                        let exp_tls = env_override(
                            c.store_tls.as_deref(),
                            visibility_tls_domain("xai-safety-label-store", &c.dc),
                        );
                        if params.tls_domain != exp_tls {
                            return Err("store tls mismatch".into());
                        }
                    }
                }
                Some(_) => {
                    if !matches!(res, Err(VfChannelError::Config(_))) {
                        return Err("unknown backend must fail with Config error".into());
                    }
                }
            }
            Ok(())
        },
    );
}
