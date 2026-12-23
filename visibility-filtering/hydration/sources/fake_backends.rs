use super::strato::{trusted_friends, user_devices, user_location};
use super::*;
use crate::clients::socialgraph_client::{EdgeDirection, EdgeFrom, EdgeQuery, Graph};
use crate::clients::strato::answer::{found, no_row, strato_error, Thrift};
use crate::hydration::batch::Hydrated;
use crate::hydration::decode::tweet::TweetState;
use crate::hydration::decode::viewer::DecodedViewer;
use crate::hydration::fetcher::Owner;
use crate::hydration::sources::Source;
use crate::metrics::{Endpoint, Metrics, RequestLevel};
use crate::models::NsfwFeature;
use crate::models::{ArticleLifecycle, CommunityModeration, TweetFeatures};
use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU64;
use std::time::Duration;
use thrift::protocol::TType;
use tonic::{Request, Response, Status};
use tower::util::BoxCloneSyncService;
use tower::ServiceExt;
use wingman_client::Exists;
use xai_core_entities::entities::{
    ApiCounts, CashtagAttachments, ConversationControl, ConversationControlArm, EditControl,
    EscherbirdEntityAnnotation, ExclusiveTweetControl, GizmoduckAccount, GizmoduckUser,
    GizmoduckUserResult, MediaEntities, MentionEntities, NoteTweet, PCFLabel, PureCoreData,
    QuotedTweet, ReactionContext, Safety, SelfThreadMetadata, TakedownReason, TextRange,
    TimestampEntity, TrustedFriendsControl, UrlEntities, UserResponseState,
};
use xai_core_entities::gizmoduck_client::{
    GizmoduckClient, LookupContext, MockGizmoduckClient, UserFields, ViewerData,
};
use xai_core_entities::tweet_entity_service_client::{MockTESClient, TESClient};
use xai_safety_label_store_proto as sls_pb;
use xai_safety_label_store_proto::safety_label_store_service_server::SafetyLabelStoreService;
use xai_strato::strato_proto::rpc_server::{Rpc, RpcServer};
use xai_strato::strato_proto::{self, result, Call3, Issue3, ResultList};
use xai_strato::{encode, StratoGrpc};
use xai_x_rpc::WithBudget;
use xai_x_thrift::entities::ApiMediaEntity;
use xai_x_thrift::tweet_safety_label::SafetyLabelType;
use xai_x_thrift::tweets::ApiPerspective;

const VIEWER: u64 = 50;
const AUTHOR: u64 = 10;
const SUSPENDED_AUTHOR: u64 = 11;
const SOURCE_AUTHOR: u64 = 12;
const REPLIED_AUTHOR: u64 = 13;
const INVITED: u64 = 14;
const LABELED: u64 = 15;
const EXCLUSIVE_AUTHOR: u64 = 16;
const TWEET: u64 = 1;
const SOURCE_TWEET: u64 = 2;
const REPLIED_TWEET: u64 = 3;
const CONVERSATION: u64 = 4;
const INITIAL_TWEET: u64 = 5;
const EDIT_TWEET: u64 = 6;
const CIRCLE: u64 = 7;
const ROOT: u64 = 20;
const FOLLOWER: u64 = 30;
const COMMUNITY: u64 = 40;
const ARTICLE: u64 = 60;
const PLACE: u64 = 70;
const MISSING: u64 = 8;
const FAILED: u64 = 9;
const ABSENT: u64 = 17;
const EDGES: [(Graph, EdgeDirection, bool); 3] = [
    (Graph::Follows, EdgeDirection::Forward, false),
    (Graph::Follows, EdgeDirection::Reverse, true),
    (Graph::Blocks, EdgeDirection::Forward, true),
];
const FIELDS: [&[QueryFields]; 2] = [&[QueryFields::SAFETY], &[QueryFields::ACCOUNT]];
const POST: CommunityPost = CommunityPost {
    tweet_id: TWEET,
    author_id: AUTHOR,
    community_id: COMMUNITY,
};

type Users = HashMap<i64, anyhow::Result<Option<GizmoduckUserResult>>>;

struct Gizmoduck(MockGizmoduckClient);

#[tonic::async_trait]
impl GizmoduckClient for Gizmoduck {
    async fn get_users_with_context(
        &self,
        ids: Vec<i64>,
        context: Option<LookupContext>,
        fields: &[QueryFields],
    ) -> Users {
        let mut users = self.0.get_users_with_context(ids, context, fields).await;
        users.remove(&ABSENT.cast_signed());
        if let Some(user) = users.get_mut(&FAILED.cast_signed()) {
            *user = Err(anyhow::anyhow!("{FAILED} fails"));
        }
        users
    }

    async fn get_users(&self, _: Vec<i64>) -> Users {
        unreachable!()
    }

    async fn get_users_with_perspective(&self, _: i64, _: Vec<i64>) -> Users {
        unreachable!()
    }

    async fn get_viewer_roles(&self, _: u64) -> anyhow::Result<Vec<String>> {
        unreachable!()
    }

    async fn get_viewer_data(&self, _: u64) -> anyhow::Result<ViewerData> {
        unreachable!()
    }

    async fn get_viewer_data_with_fields(
        &self,
        _: u64,
        _: &[QueryFields],
    ) -> anyhow::Result<ViewerData> {
        unreachable!()
    }

    async fn get_pcf_labels(&self, _: Vec<i64>) -> HashMap<i64, anyhow::Result<PCFLabel>> {
        unreachable!()
    }

    async fn get_profile_description_languages(
        &self,
        _: Vec<i64>,
    ) -> HashMap<i64, anyhow::Result<Option<String>>> {
        unreachable!()
    }

    async fn get_user_fields(&self, _: Vec<i64>) -> HashMap<i64, anyhow::Result<UserFields>> {
        unreachable!()
    }

    async fn get_by_screen_name(&self, _: &str) -> anyhow::Result<Option<GizmoduckUserResult>> {
        unreachable!()
    }
}

type Answers<V> = HashMap<u64, anyhow::Result<Option<V>>>;
type ConversationControlHandler =
    Box<dyn Fn(Vec<u64>) -> BoxFuture<'static, Answers<ConversationControl>> + Send + Sync>;

struct Tes {
    mock: MockTESClient,
    conversation_controls: Option<ConversationControlHandler>,
}

impl Tes {
    fn new(mock: MockTESClient) -> Self {
        Self {
            mock,
            conversation_controls: None,
        }
    }

    fn with_conversation_controls(
        handler: impl Fn(Vec<u64>) -> BoxFuture<'static, Answers<ConversationControl>>
            + Send
            + Sync
            + 'static,
    ) -> Self {
        Self {
            mock: MockTESClient::default(),
            conversation_controls: Some(Box::new(handler)),
        }
    }

    fn failing<V>(mut answers: Answers<V>) -> Answers<V> {
        answers.remove(&ABSENT);
        if let Some(answer) = answers.get_mut(&FAILED) {
            *answer = Err(anyhow::anyhow!("{FAILED} fails"));
        }
        answers
    }
}

#[tonic::async_trait]
impl TESClient for Tes {
    async fn get_tweet_core_datas(&self, ids: Vec<u64>) -> Answers<PureCoreData> {
        Self::failing(self.mock.get_tweet_core_datas(ids).await)
    }

    async fn get_conversation_controls(&self, ids: Vec<u64>) -> Answers<ConversationControl> {
        if let Some(handler) = &self.conversation_controls {
            return handler(ids).await;
        }
        Self::failing(self.mock.get_conversation_controls(ids).await)
    }

    async fn get_quoted_tweets(&self, ids: Vec<u64>) -> Answers<QuotedTweet> {
        Self::failing(self.mock.get_quoted_tweets(ids).await)
    }

    async fn get_tweet_media_entities(&self, _: Vec<u64>) -> Answers<MediaEntities> {
        unreachable!()
    }

    async fn get_subscription_author_ids(&self, _: Vec<u64>) -> Answers<u64> {
        unreachable!()
    }

    async fn get_reaction_context(&self, _: Vec<u64>) -> Answers<ReactionContext> {
        unreachable!()
    }

    async fn get_media_count(&self, _: Vec<u64>) -> Answers<i64> {
        unreachable!()
    }

    async fn get_nullcast(&self, _: Vec<u64>) -> Answers<bool> {
        unreachable!()
    }

    async fn get_community(&self, _: Vec<u64>) -> Answers<i64> {
        unreachable!()
    }

    async fn get_nsfw_user(&self, _: Vec<u64>) -> Answers<bool> {
        unreachable!()
    }

    async fn get_nsfw_admin(&self, _: Vec<u64>) -> Answers<bool> {
        unreachable!()
    }

    async fn get_has_takedown(&self, _: Vec<u64>) -> Answers<bool> {
        unreachable!()
    }

    async fn get_takedown_country_codes(&self, _: Vec<u64>) -> Answers<Vec<String>> {
        unreachable!()
    }

    async fn get_takedown_reasons(&self, _: Vec<u64>) -> Answers<Vec<TakedownReason>> {
        unreachable!()
    }

    async fn get_language_code(&self, _: Vec<u64>) -> Answers<String> {
        unreachable!()
    }

    async fn get_api_counts(&self, _: Vec<u64>) -> Answers<ApiCounts> {
        unreachable!()
    }

    async fn get_core_data_and_api_counts(
        &self,
        _: u64,
    ) -> (
        anyhow::Result<Option<PureCoreData>>,
        anyhow::Result<Option<ApiCounts>>,
    ) {
        unreachable!()
    }

    async fn get_is_article(&self, _: Vec<u64>) -> Answers<bool> {
        unreachable!()
    }

    async fn get_is_premium(&self, _: Vec<u64>) -> Answers<bool> {
        unreachable!()
    }

    async fn get_urls(&self, _: Vec<u64>) -> Answers<UrlEntities> {
        unreachable!()
    }

    async fn get_mentions(&self, _: Vec<u64>) -> Answers<MentionEntities> {
        unreachable!()
    }

    async fn get_timestamps(&self, _: Vec<u64>) -> Answers<Vec<TimestampEntity>> {
        unreachable!()
    }

    async fn get_visible_text_ranges(&self, _: Vec<u64>) -> Answers<TextRange> {
        unreachable!()
    }

    async fn get_self_thread_metadata(&self, _: Vec<u64>) -> Answers<SelfThreadMetadata> {
        unreachable!()
    }

    async fn get_favorites_counts(&self, _: Vec<u64>) -> Answers<i64> {
        unreachable!()
    }

    async fn get_note_tweets(&self, _: Vec<u64>) -> Answers<NoteTweet> {
        unreachable!()
    }

    async fn get_cashtag_attachments(&self, _: Vec<u64>) -> Answers<CashtagAttachments> {
        unreachable!()
    }

    async fn get_exclusive_controls(&self, _: Vec<u64>) -> Answers<ExclusiveTweetControl> {
        unreachable!()
    }

    async fn get_trusted_friends_controls(&self, _: Vec<u64>) -> Answers<TrustedFriendsControl> {
        unreachable!()
    }

    async fn get_grok_post_ids(&self, _: Vec<u64>) -> Answers<String> {
        unreachable!()
    }

    async fn get_edit_control(&self, _: Vec<u64>) -> Answers<EditControl> {
        unreachable!()
    }

    async fn get_status_perspectives(
        &self,
        _: Vec<u64>,
        _: Option<&MetadataMap>,
    ) -> Answers<ApiPerspective> {
        unreachable!()
    }

    async fn get_api_media_entities(
        &self,
        _: Vec<u64>,
        _: Option<&MetadataMap>,
    ) -> Answers<Vec<ApiMediaEntity>> {
        unreachable!()
    }

    async fn get_escherbird_entity_annotations(
        &self,
        _: Vec<u64>,
    ) -> Answers<Vec<EscherbirdEntityAnnotation>> {
        unreachable!()
    }
}

struct Fake;

#[tonic::async_trait]
impl WingmanClient for Fake {
    async fn batch_exists_intersect(
        &self,
        _: u64,
        ids: &[u64],
    ) -> Result<HashMap<u64, Exists>, Status> {
        let exists = |id| match id {
            MISSING => Exists::NotFound,
            FAILED => Exists::ItemError,
            ABSENT => Exists::Incomplete,
            _ => Exists::Found,
        };
        Ok(ids.iter().map(|&id| (id, exists(id))).collect())
    }
}

#[tonic::async_trait]
impl SocialgraphClient for Fake {
    async fn select_edges(
        &self,
        _: Option<u64>,
        queries: &[EdgeQuery],
    ) -> Result<Vec<Option<rustc_hash::FxHashSet<u64>>>, Status> {
        if queries
            .iter()
            .any(|query| query.destination_ids.contains(&FAILED))
        {
            return Err(Status::unavailable("select failed"));
        }
        let sets = queries.iter().map(|query| {
            let holds = EDGES.contains(&(query.graph, query.direction, true));
            let set = query.destination_ids.iter().copied().filter(|_| holds);
            (query.graph != Graph::Mutes).then(|| set.collect())
        });
        Ok(sets.collect())
    }
}

#[tonic::async_trait]
impl SafetyLabelStoreService for Fake {
    async fn get_safety_labels(
        &self,
        request: Request<sls_pb::GetSafetyLabelsRequest>,
    ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
        let mut results = HashMap::new();
        let mut failed_ids = Vec::new();
        for id in request.into_inner().tweet_ids {
            match id {
                TWEET => {
                    results.insert(id, labels());
                }
                MISSING => {
                    results.insert(id, sls_pb::SafetyLabelMap::default());
                }
                FAILED => failed_ids.push(id),
                _ => {}
            }
        }
        Ok(Response::new(sls_pb::GetSafetyLabelsResponse {
            results,
            failed_ids,
        }))
    }

    async fn get_safety_label_presence(
        &self,
        request: Request<sls_pb::GetSafetyLabelPresenceRequest>,
    ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
        let req = request.into_inner();
        let mut presence_masks = Vec::with_capacity(req.tweet_ids.len());
        let mut failed_ids = Vec::new();
        for id in req.tweet_ids {
            match id {
                TWEET => presence_masks.push(super::safety_labels::presence_mask(
                    &labels(),
                    &req.label_types,
                )),
                MISSING => presence_masks.push(0),
                FAILED => {
                    failed_ids.push(id);
                    presence_masks.push(0);
                }
                _ => presence_masks.push(0),
            }
        }
        Ok(Response::new(sls_pb::GetSafetyLabelPresenceResponse {
            presence_masks,
            failed_ids,
        }))
    }
}

fn labels() -> sls_pb::SafetyLabelMap {
    let label = sls_pb::SafetyLabel {
        applicable_users: vec![LABELED.cast_signed()],
        ..Default::default()
    };
    sls_pb::SafetyLabelMap {
        labels: [(i32::from(SafetyLabelType::SPAM), label)].into(),
    }
}

fn id(id: u64) -> Thrift {
    Thrift::I64(id.cast_signed())
}

fn tweet() -> Thrift {
    use Thrift::{Bool, List, Str, Struct};
    let edit_control_initial = Struct(vec![(1, List(TType::I64, vec![id(EDIT_TWEET)]))]);
    let edit = Struct(vec![(1, id(INITIAL_TWEET)), (2, edit_control_initial)]);
    Struct(vec![
        (1, id(TWEET)),
        (2, Struct(vec![(1, id(AUTHOR)), (9, Bool(true))])),
        (
            11,
            Struct(vec![(1, id(SOURCE_TWEET)), (2, id(SOURCE_AUTHOR))]),
        ),
        (
            125,
            Struct(vec![(1, List(TType::I64, vec![id(COMMUNITY)]))]),
        ),
        (155, Struct(vec![(1, id(EXCLUSIVE_AUTHOR))])),
        (156, Struct(vec![(1, id(CIRCLE))])),
        (157, Struct(vec![(2, edit)])),
        (170, Struct(vec![(1, id(ARTICLE))])),
        (172, Struct(vec![(1, Str(format!("{PLACE:x}")))])),
    ])
}

fn tweet_features() -> TweetFeatures {
    TweetFeatures {
        nsfw: NsfwFeature {
            user: true,
            admin: false,
        },
        community_id: NonZeroU64::new(COMMUNITY),
        exclusive_conversation_author_id: Some(EXCLUSIVE_AUTHOR),
        trusted_friends_list_id: Some(CIRCLE),
        latest_edit_tweet_id: Some(EDIT_TWEET),
        article_id: NonZeroU64::new(ARTICLE),
        narrowcast_place_id: Some(PLACE),
        quoted_tweet_id: NonZeroU64::new(SOURCE_TWEET),
        ..Default::default()
    }
}

fn located() -> Thrift {
    use Thrift::{Map, Set, Struct, I32};
    const CITY: i32 = 3;
    let places = vec![(I32(CITY), Set(TType::I64, vec![id(PLACE)]))];
    let viewer = Struct(vec![
        (1, id(VIEWER)),
        (5, Map(TType::I32, TType::Set, places)),
    ]);
    let found = Map(TType::I64, TType::Struct, vec![(id(VIEWER), viewer)]);
    Struct(vec![(1, found)])
}

fn held_by_author(entry: Thrift) -> Thrift {
    Thrift::Struct(vec![(1, Thrift::List(TType::Struct, vec![entry]))])
}

struct Strato;

#[tonic::async_trait]
impl Rpc for Strato {
    async fn issue3(&self, request: Request<Issue3>) -> Result<Response<ResultList>, Status> {
        use Thrift::{Bool, Set, Str, Struct, I32, I64};
        const SOFT_DELETED: i32 = 2;
        const BOUNCE_DELETED: i32 = 15;
        fn asks(call: &Call3, id: u64) -> bool {
            let key = match call.path.as_str() {
                "trusted-friends/visibility-filtering/isMember.TrustedFriendsList"
                | "trusted-friends/visibility-filtering/isOwner.TrustedFriendsList" => {
                    trusted_friends::key(id, VIEWER)
                }
                "geo/service/userLocation" => user_location::key(id),
                user_devices::CONFIRMED_EMAILS_COLUMN => user_devices::emails_key(&[id]),
                user_devices::VERIFIED_PHONES_COLUMN => user_devices::phones_key(&[id]),
                _ => xai_strato::encode(&(id, ())),
            };
            call.args.first().is_some_and(|asked| *asked == key)
        }
        let results = request
            .get_ref()
            .calls
            .iter()
            .filter(|call| !asks(call, ABSENT))
            .map(|call| {
                if asks(call, FAILED) {
                    return Ok(xai_strato::strato_proto::Result {
                        result_type: Some(result::ResultType::Err(
                            xai_strato::strato_proto::Error {
                                code: 5,
                                message: "fails".to_owned(),
                            },
                        )),
                    });
                }
                let value = match call.path.as_str() {
                    _ if asks(call, MISSING) => None,
                    "tweetypie/federated/tweetForVisibility.Tweet"
                    | "tweetypie/federated/tweetForVisibilityCore.Tweet" => Some(tweet()),
                    "tweetypie/federated/tweetState.Tweet" => Some(I32(BOUNCE_DELETED)),
                    "communities/moderationState.TweetCommunityRelationship"
                    | "communities/moderationState.UserCommunityRelationship" => {
                        Some(Struct(vec![(2, Struct(vec![]))]))
                    }
                    "communities/visibility/visibilityFeatures.Community" => {
                        Some(Struct(vec![(1, Struct(vec![(4, Bool(true))]))]))
                    }
                    "communities/isRemoved.Community" => Some(Bool(true)),
                    "about_this_account/tfe_top_country.User" => {
                        Some(Struct(vec![(2, Struct(vec![(1, Str("us".to_owned()))]))]))
                    }
                    "article/fields/mediaEntities.ArticleEntity" => Some(Set(
                        TType::Struct,
                        vec![Struct(vec![(1, Struct(vec![(1, I64(7)), (2, I64(0))]))])],
                    )),
                    "article/fields/coverMedia.ArticleEntity" => {
                        Some(Struct(vec![(1, Struct(vec![(1, I64(7)), (2, I64(0))]))]))
                    }
                    "article/fields/lifecycleState.ArticleEntity" => {
                        Some(Struct(vec![(1, I32(SOFT_DELETED))]))
                    }
                    "trusted-friends/visibility-filtering/isMember.TrustedFriendsList"
                    | "trusted-friends/visibility-filtering/isOwner.TrustedFriendsList" => {
                        Some(Bool(true))
                    }
                    "geo/service/userLocation" => Some(located()),
                    user_devices::CONFIRMED_EMAILS_COLUMN => Some(held_by_author(Struct(vec![
                        (1, I64(AUTHOR.cast_signed())),
                        (2, Struct(vec![(1, Str("obfuscated".to_owned()))])),
                    ]))),
                    user_devices::VERIFIED_PHONES_COLUMN => Some(held_by_author(Struct(vec![
                        (1, Str("obfuscated".to_owned())),
                        (2, I64(AUTHOR.cast_signed())),
                    ]))),
                    path => return Err(Status::unimplemented(path)),
                };
                let answer = value.map_or_else(no_row, found);
                Ok(xai_strato::strato_proto::Result {
                    result_type: Some(result::ResultType::Ok(answer.into())),
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Response::new(ResultList { results }))
    }
}

fn strato_from(rpc: impl Rpc) -> StratoGrpc {
    StratoGrpc::from_boxed_service(BoxCloneSyncService::new(ServiceExt::<
        tonic::codegen::http::Request<tonic::body::Body>,
    >::map_err(
        RpcServer::new(rpc),
        |never| match never {},
    )))
}

fn strato() -> StratoGrpc {
    strato_from(Strato)
}

fn core() -> PureCoreData {
    PureCoreData {
        author_id: AUTHOR,
        source_tweet_id: Some(SOURCE_TWEET),
        source_user_id: Some(SOURCE_AUTHOR),
        in_reply_to_tweet_id: Some(REPLIED_TWEET),
        in_reply_to_user_id: Some(REPLIED_AUTHOR),
        conversation_id: Some(CONVERSATION),
        ..Default::default()
    }
}

fn conversation_control() -> ConversationControl {
    ConversationControl {
        invited_user_ids: vec![INVITED],
        ..control(ConversationControlArm::ByInvitation, AUTHOR, &[])
    }
}

fn quoted_tweet() -> QuotedTweet {
    QuotedTweet {
        tweet_id: SOURCE_TWEET,
        user_id: SOURCE_AUTHOR,
    }
}

fn viewer() -> GizmoduckUser {
    GizmoduckUser {
        user_id: VIEWER,
        account: GizmoduckAccount {
            nsfw_view: true,
            country_code: Some("US".to_owned()),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn suspended_author() -> GizmoduckUserResult {
    GizmoduckUserResult {
        user: Some(GizmoduckUser {
            user_id: SUSPENDED_AUTHOR,
            safety: Safety {
                suspended: true,
                ..Default::default()
            },
            ..Default::default()
        }),
        response_state: Some(UserResponseState::Found),
    }
}

pub(super) fn prod_sources() -> ProdSources {
    let tes = MockTESClient {
        core_data: HashMap::from([(TWEET, Some(core()))]),
        conversation_controls: HashMap::from([(TWEET, Some(conversation_control()))]),
        quoted_tweets: HashMap::from([(TWEET, Some(quoted_tweet()))]),
        ..Default::default()
    };
    let found = |user| GizmoduckUserResult {
        user: Some(user),
        response_state: Some(UserResponseState::Found),
    };
    let gizmoduck = MockGizmoduckClient {
        users: HashMap::from([
            (VIEWER.cast_signed(), Some(found(viewer()))),
            (AUTHOR.cast_signed(), Some(found_user(AUTHOR))),
            (SUSPENDED_AUTHOR.cast_signed(), Some(suspended_author())),
        ]),
        ..Default::default()
    };
    let fake = Arc::new(Fake);
    ProdSources::new(Backends {
        tes: Arc::new(Tes::new(tes)),
        tes_strato: Arc::new(strato()),
        conversation_control_hedge: HedgePolicy::unfunded(CONVERSATION_CONTROL_HEDGE_DELAY),
        tweet_for_visibility_hedge: HedgePolicy::unfunded(TWEET_FOR_VISIBILITY_HEDGE_DELAY),
        tweet_for_visibility_core_hedge: HedgePolicy::unfunded(
            TWEET_FOR_VISIBILITY_CORE_HEDGE_DELAY,
        ),
        gizmoduck: Arc::new(Gizmoduck(gizmoduck)),
        gizmoduck_viewer_hedge: HedgePolicy::unfunded(GIZMODUCK_VIEWER_HEDGE_DELAY),
        gizmoduck_users_hedge: HedgePolicy::unfunded(GIZMODUCK_USERS_HEDGE_DELAY),
        socialgraph: Arc::clone(&fake) as _,
        socialgraph_hedge: HedgePolicy::unfunded(SOCIALGRAPH_HEDGE_DELAY),
        strato: strato(),
        stratoserver_hedge: HedgePolicy::unfunded(STRATO_HEDGE_DELAY),
        wingman: fake,
        safety_labels: SlsSafetyLabelsClient::loopback(
            Fake,
            HedgePolicy::unfunded(crate::clients::sls_client::SLS_HEDGE_DELAY),
        ),
    })
}

fn failing_keys(mut sources: InMemorySources) -> InMemorySources {
    for fetcher in FetcherId::all() {
        sources = sources.fail_key(fetcher, FAILED).fail_key(fetcher, ABSENT);
    }
    sources
        .fail_edge(Graph::Follows, FAILED)
        .fail_edge(Graph::Blocks, FAILED)
        .miss_graph(Graph::Mutes)
}

fn held() -> InMemorySources {
    failing_keys(
        InMemorySources::default()
            .pure_core(TWEET, core())
            .tweet_features(TWEET, tweet_features())
            .control(TWEET, conversation_control())
            .quote(TWEET, SOURCE_TWEET, SOURCE_AUTHOR)
            .tweet_state(TWEET, TweetState::BounceDeleted)
            .labels(TWEET, labels())
            .labels(MISSING, sls_pb::SafetyLabelMap::default())
            .viewer(VIEWER, viewer())
            .user(AUTHOR, found_user(AUTHOR))
            .user(SUSPENDED_AUTHOR, suspended_author())
            .confirmed_email(AUTHOR)
            .verified_phone(AUTHOR)
            .edge(Graph::Follows, FOLLOWER, VIEWER)
            .edge(Graph::Blocks, VIEWER, FOLLOWER)
            .edge(Graph::Blocks, AUTHOR, FOLLOWER)
            .country(VIEWER, "us")
            .second_degree_path(ROOT, VIEWER)
            .community_moderation(
                TWEET,
                CommunityModeration {
                    is_hidden: true,
                    is_author_removed: true,
                },
            )
            .community_moderation(
                MISSING,
                CommunityModeration {
                    is_hidden: false,
                    is_author_removed: true,
                },
            )
            .moderator_of(COMMUNITY)
            .removed_from(COMMUNITY)
            .article_media(ARTICLE, true)
            .lifecycle(ARTICLE, ArticleLifecycle::SoftDeleted)
            .trusted_friend(CIRCLE, VIEWER)
            .located_in(PLACE),
    )
}

fn defaults() -> InMemorySources {
    let user = || GizmoduckUserResult {
        user: Some(GizmoduckUser::default()),
        response_state: Some(UserResponseState::Found),
    };
    failing_keys(
        InMemorySources::default()
            .pure_core(TWEET, PureCoreData::default())
            .labels(TWEET, sls_pb::SafetyLabelMap::default())
            .viewer(VIEWER, GizmoduckUser::default())
            .user(AUTHOR, user())
            .user(SUSPENDED_AUTHOR, user())
            .country(VIEWER, ""),
    )
}

fn shown<V: fmt::Debug>(
    unanswered: &mut Vec<u64>,
    batches: &impl AsRef<[RawHydrationBatch<V>]>,
    keys: &[u64],
) -> String {
    let shown: Vec<String> = keys
        .iter()
        .map(|&key| {
            let answer = batches
                .as_ref()
                .iter()
                .find_map(|batch| batch.hydrated(&key));
            if matches!(answer, None | Some(Hydrated::Unanswered)) {
                unanswered.push(key);
            }
            match answer {
                Some(Hydrated::Unanswered) => format!("{key}: {:?}", Some(Hydrated::<V>::Failed)),
                answer => format!("{key}: {answer:?}"),
            }
        })
        .collect();
    shown.join(", ")
}

pub(super) fn test_backends() -> Backends {
    prod_sources().backends
}

fn input(fetcher: FetcherId, keys: &[u64]) -> Input<'_> {
    Input {
        keys,
        viewer_id: Some(VIEWER),
        fields: &[],
        queries: &[],
        community_posts: &[],
        safety_labels: crate::hydration::plan::SafetyLabelQuery::empty(),
        label: (fetcher.source.backend_label(), "test"),
        metrics: RequestMetrics::none(),
        fetcher,
    }
}

async fn fetched_by<F: SourceFetch>(
    sources: &(impl Fetches<F> + ?Sized),
    input: Input<'_>,
) -> F::Reply {
    sources.fetch(&input).await.unwrap()
}

async fn fetch_shown(
    sources: &dyn Sources,
    fetcher: FetcherId,
    unanswered: &mut Vec<u64>,
) -> String {
    match fetcher.source {
        Source::TesPureCoreData => {
            let keys = [TWEET, MISSING, FAILED, ABSENT];
            let cores = fetched_by::<source::TesPureCoreData>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &cores, &keys)
        }
        Source::TesTweetForVisibility => {
            let keys = [TWEET, MISSING, FAILED, ABSENT];
            let tweets =
                fetched_by::<source::TesTweetForVisibility>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &tweets, &keys)
        }
        Source::TesTweetForVisibilityCore => {
            let keys = [TWEET, MISSING, FAILED, ABSENT];
            let tweets =
                fetched_by::<source::TesTweetForVisibilityCore>(sources, input(fetcher, &keys))
                    .await;
            shown(unanswered, &tweets, &keys)
        }
        Source::TesConversationControl => {
            let keys = [TWEET, MISSING, FAILED, ABSENT];
            let controls =
                fetched_by::<source::TesConversationControl>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &controls, &keys)
        }
        Source::TesQuotedTweet => {
            let keys = [TWEET, MISSING, FAILED, ABSENT];
            let quoted = fetched_by::<source::TesQuotedTweet>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &quoted, &keys)
        }
        Source::TesTweetState => {
            let keys = [TWEET, MISSING, FAILED, ABSENT];
            let states = fetched_by::<source::TesTweetState>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &states, &keys)
        }
        Source::SafetyLabels => {
            let keys = [TWEET, MISSING, FAILED];
            let query =
                crate::hydration::plan::SafetyLabelQuery::compile([SafetyLabelType::SPAM], []);
            let call_input = Input {
                safety_labels: &query,
                ..input(fetcher, &keys)
            };
            let labels = fetched_by::<source::SafetyLabels>(sources, call_input).await;
            shown(unanswered, &labels, &keys)
        }
        Source::GizmoduckViewer => {
            let inputs = FIELDS
                .map(|fields| (VIEWER, fields))
                .into_iter()
                .chain([MISSING, FAILED].map(|viewer| (viewer, FIELDS[0])));
            let mut answers = vec![];
            for (viewer_id, fields) in inputs {
                let viewer_ids = [viewer_id];
                let call_input = Input {
                    viewer_id: Some(viewer_id),
                    fields,
                    ..input(fetcher, &viewer_ids)
                };
                let viewer = fetched_by::<source::GizmoduckViewer>(sources, call_input).await;
                let viewer = viewer.map(|viewer| {
                    let DecodedViewer {
                        profile,
                        has_age_verified_18_label,
                        found,
                        state,
                    } = viewer;
                    (profile, has_age_verified_18_label, found, state)
                });
                answers.push(shown(unanswered, &viewer, &viewer_ids));
            }
            answers.join(", ")
        }
        Source::GizmoduckAuthor | Source::GizmoduckActor => {
            let users: [&[u64]; 2] = [&[AUTHOR, MISSING, FAILED, ABSENT], &[SUSPENDED_AUTHOR]];
            let mut answers = vec![];
            for (users, fields) in users.into_iter().zip(FIELDS) {
                let call_input = || Input {
                    fields,
                    ..input(fetcher, users)
                };
                answers.push(if fetcher.source == Source::GizmoduckActor {
                    let actors = fetched_by::<source::GizmoduckActor>(sources, call_input()).await;
                    shown(unanswered, &actors, users)
                } else {
                    let authors =
                        fetched_by::<source::GizmoduckAuthor>(sources, call_input()).await;
                    shown(unanswered, &authors, users)
                });
            }
            answers.join(", ")
        }
        Source::ActorEmails => {
            let keys = [AUTHOR, MISSING];
            let held = fetched_by::<source::ActorEmails>(sources, input(fetcher, &keys)).await;
            let failed =
                fetched_by::<source::ActorEmails>(sources, input(fetcher, &[FAILED])).await;
            format!(
                "{}, {}",
                shown(unanswered, &held, &keys),
                shown(unanswered, &failed, &[FAILED])
            )
        }
        Source::ActorPhones => {
            let keys = [AUTHOR, MISSING];
            let held = fetched_by::<source::ActorPhones>(sources, input(fetcher, &keys)).await;
            let failed =
                fetched_by::<source::ActorPhones>(sources, input(fetcher, &[FAILED])).await;
            format!(
                "{}, {}",
                shown(unanswered, &held, &keys),
                shown(unanswered, &failed, &[FAILED])
            )
        }
        Source::Flock => {
            let viewer = |graph, direction, destination| EdgeQuery {
                graph,
                direction,
                from: EdgeFrom::Viewer,
                destination_ids: vec![destination],
            };
            let sourced = |graph, destination| EdgeQuery {
                from: EdgeFrom::User(AUTHOR),
                ..EdgeQuery::forward(graph, vec![destination])
            };
            let mut held = vec![
                sourced(Graph::Blocks, FOLLOWER),
                sourced(Graph::Follows, FOLLOWER),
                sourced(Graph::Mutes, FOLLOWER),
            ];
            let mut failed = vec![sourced(Graph::Blocks, FAILED)];
            let viewer_id = match fetcher.owner {
                Owner::Request => {
                    held.extend(
                        EDGES.map(|(graph, direction, _)| viewer(graph, direction, FOLLOWER)),
                    );
                    held.push(viewer(Graph::Mutes, EdgeDirection::Forward, FOLLOWER));
                    failed.push(viewer(Graph::Follows, EdgeDirection::Forward, FAILED));
                    Some(VIEWER)
                }
                Owner::Related(_) => None,
            };
            let mut answers = vec![];
            for queries in [held, failed] {
                let select = Input {
                    viewer_id,
                    queries: &queries,
                    ..input(fetcher, &[])
                };
                let batches = fetched_by::<source::Flock>(sources, select).await;
                for (query, batch) in queries.iter().zip(&batches) {
                    answers.push(shown(unanswered, batch, &query.destination_ids));
                }
            }
            answers.join(", ")
        }
        Source::ViewerCountry => {
            let mut answers = vec![];
            for viewer in [VIEWER, MISSING, FAILED] {
                let viewers = [viewer];
                let call_input = Input {
                    viewer_id: Some(viewer),
                    ..input(fetcher, &viewers)
                };
                let country = fetched_by::<source::ViewerCountry>(sources, call_input).await;
                answers.push(shown(unanswered, &country, &viewers));
            }
            answers.join(", ")
        }
        Source::Wingman => {
            let keys = [ROOT, MISSING, FAILED, ABSENT];
            let paths = fetched_by::<source::Wingman>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &paths, &keys)
        }
        Source::CommunityModeration => {
            let posts = [TWEET, MISSING, FAILED].map(|tweet_id| CommunityPost { tweet_id, ..POST });
            let call_input = Input {
                community_posts: &posts,
                ..input(fetcher, &[])
            };
            let batch = fetched_by::<source::CommunityModeration>(sources, call_input).await;
            shown(unanswered, &batch, &posts.map(|post| post.tweet_id))
        }
        Source::CommunityModerator => {
            let keys = [COMMUNITY, MISSING, FAILED];
            let moderators =
                fetched_by::<source::CommunityModerator>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &moderators, &keys)
        }
        Source::CommunityViewerRemoved => {
            let keys = [COMMUNITY, MISSING, FAILED];
            let removals =
                fetched_by::<source::CommunityViewerRemoved>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &removals, &keys)
        }
        Source::ArticleMedia => {
            let keys = [ARTICLE, MISSING, FAILED];
            let rows = fetched_by::<source::ArticleMedia>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &rows, &keys)
        }
        Source::ArticleLifecycle => {
            let keys = [ARTICLE, MISSING, FAILED];
            let lifecycles =
                fetched_by::<source::ArticleLifecycle>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &lifecycles, &keys)
        }
        Source::TrustedFriends => {
            let keys = [CIRCLE, MISSING, FAILED];
            let memberships =
                fetched_by::<source::TrustedFriends>(sources, input(fetcher, &keys)).await;
            shown(unanswered, &memberships, &keys)
        }
        Source::UserLocation => {
            let keys = [PLACE, MISSING];
            let located = fetched_by::<source::UserLocation>(sources, input(fetcher, &keys)).await;
            let failed = Input {
                viewer_id: Some(FAILED),
                ..input(fetcher, &[FAILED])
            };
            let failed = fetched_by::<source::UserLocation>(sources, failed).await;
            format!(
                "{}, {}",
                shown(unanswered, &located, &keys),
                shown(unanswered, &failed, &[FAILED])
            )
        }
    }
}

#[tokio::test]
async fn prod_sources_answer_what_their_backends_hold() {
    let (prod, held, defaults) = (prod_sources(), held(), defaults());
    let mut wrong = vec![];
    for fetcher in FetcherId::all() {
        let mut unanswered = vec![];
        let answer = fetch_shown(&prod, fetcher, &mut unanswered).await;
        let expected = fetch_shown(&held, fetcher, &mut vec![]).await;
        if answer != expected || answer == fetch_shown(&defaults, fetcher, &mut vec![]).await {
            wrong.push(format!("{fetcher:?}\n  prod {answer}\n  held {expected}"));
        }
        unanswered.retain(|key| ![FAILED, ABSENT].contains(key));
        if !unanswered.is_empty() {
            wrong.push(format!("{fetcher:?} answered {unanswered:?} unanswered"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[tokio::test]
async fn article_media_batches_both_columns_and_merges_partial_failures() {
    use std::sync::Mutex;
    use Thrift::{Set, Struct, I64};

    const BODY_COL: &str = "article/fields/mediaEntities.ArticleEntity";
    const COVER_COL: &str = "article/fields/coverMedia.ArticleEntity";

    struct RecordedBatch {
        calls: Vec<(String, Vec<u8>)>,
        metadata_len: usize,
    }
    type ArticleAnswers = HashMap<(&'static str, Vec<u8>), Option<Vec<u8>>>;

    struct ArticleMediaStrato {
        batches: Arc<Mutex<Vec<RecordedBatch>>>,
        answers: ArticleAnswers,
    }

    #[tonic::async_trait]
    impl Rpc for ArticleMediaStrato {
        async fn issue3(&self, request: Request<Issue3>) -> Result<Response<ResultList>, Status> {
            let metadata_len = request.metadata().len();
            let calls = request
                .get_ref()
                .calls
                .iter()
                .map(|call| (call.path.clone(), call.args[0].to_vec()))
                .collect();
            self.batches.lock().unwrap().push(RecordedBatch {
                calls,
                metadata_len,
            });
            let results = request
                .get_ref()
                .calls
                .iter()
                .map(|call| {
                    let key = (call.path.as_str(), call.args[0].to_vec());
                    let result_type = match self.answers.get(&key) {
                        Some(Some(bytes)) => result::ResultType::Ok(bytes.clone().into()),
                        Some(None) => result::ResultType::Err(xai_strato::strato_proto::Error {
                            code: 5,
                            message: "fails".to_owned(),
                        }),
                        None => return Err(Status::not_found(call.path.clone())),
                    };
                    Ok(xai_strato::strato_proto::Result {
                        result_type: Some(result_type),
                    })
                })
                .collect::<Result<_, _>>()?;
            Ok(Response::new(ResultList { results }))
        }
    }

    let media_key = || Struct(vec![(1, Struct(vec![(1, I64(7)), (2, I64(0))]))]);
    let body_true = || Some(found(Set(TType::Struct, vec![media_key()])));
    let body_false = || Some(found(Set(TType::Struct, vec![])));
    let cover_true = || Some(found(media_key()));
    let missing = || Some(no_row());
    let fail = || None;
    let encode_id = |id: u64| xai_strato::encode(&(id.cast_signed(), ()));

    let cases = [
        (101, body_true(), fail(), Hydrated::Found(true)),
        (102, fail(), cover_true(), Hydrated::Found(true)),
        (103, body_false(), fail(), Hydrated::Failed),
        (104, fail(), missing(), Hydrated::Failed),
        (105, fail(), fail(), Hydrated::Failed),
        (106, body_false(), missing(), Hydrated::Found(false)),
        (107, missing(), missing(), Hydrated::NotFound),
        (108, body_true(), missing(), Hydrated::Found(true)),
        (109, missing(), cover_true(), Hydrated::Found(true)),
    ];
    let mut answers = HashMap::new();
    for (id, body, cover, _) in &cases {
        let encoded = encode_id(*id);
        answers.insert((BODY_COL, encoded.clone()), body.clone());
        answers.insert((COVER_COL, encoded), cover.clone());
    }
    let batches = Arc::new(Mutex::new(Vec::new()));
    let strato = strato_from(ArticleMediaStrato {
        batches: Arc::clone(&batches),
        answers,
    });
    let prod = ProdSources::new(Backends {
        strato,
        ..prod_sources().backends
    });

    let keys: Vec<u64> = cases.iter().map(|&(id, ..)| id).collect();
    let with_viewer = fetched_by::<source::ArticleMedia>(
        &prod,
        input(FetcherId::from(Source::ArticleMedia), &keys),
    )
    .await;
    for (id, _, _, expected) in &cases {
        assert_eq!(with_viewer.hydrated(id), Some(expected), "article {id}");
    }

    let expected_calls: Vec<(String, Vec<u8>)> = keys
        .iter()
        .flat_map(|&id| {
            let encoded = encode_id(id);
            [
                (BODY_COL.to_owned(), encoded.clone()),
                (COVER_COL.to_owned(), encoded),
            ]
        })
        .collect();
    let without_viewer_input = Input {
        viewer_id: None,
        ..input(FetcherId::from(Source::ArticleMedia), &[101])
    };
    let _ = fetched_by::<source::ArticleMedia>(&prod, without_viewer_input).await;

    let recorded = batches.lock().unwrap();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].calls, expected_calls);
    assert!(recorded[0].metadata_len > recorded[1].metadata_len);
}

#[tokio::test(start_paused = true)]
async fn tweet_for_visibility_and_core_use_isolated_hedge_budgets() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct SlowThenFastTweetStrato {
        calls: Arc<AtomicUsize>,
        paths: Arc<Mutex<Vec<String>>>,
    }

    #[tonic::async_trait]
    impl Rpc for SlowThenFastTweetStrato {
        async fn issue3(&self, request: Request<Issue3>) -> Result<Response<ResultList>, Status> {
            self.paths
                .lock()
                .unwrap()
                .extend(request.get_ref().calls.iter().map(|call| call.path.clone()));
            let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
            let delay = if attempt == 0 { 120 } else { 5 };
            tokio::time::sleep(Duration::from_millis(delay)).await;
            Ok(Response::new(ResultList {
                results: vec![xai_strato::strato_proto::Result {
                    result_type: Some(result::ResultType::Ok(found(tweet()).into())),
                }],
            }))
        }
    }

    async fn check_hedge<
        S: SourceFetch<Key = u64, Reply = RawHydrationBatch<TweetFeatures>> + Registered,
    >(
        expected_ms: u64,
        expected_path: &str,
    ) {
        let calls = Arc::new(AtomicUsize::new(0));
        let paths = Arc::new(Mutex::new(Vec::new()));
        let grpc = strato_from(SlowThenFastTweetStrato {
            calls: Arc::clone(&calls),
            paths: Arc::clone(&paths),
        });
        let (full_hedge, core_hedge) = if S::SOURCE == Source::TesTweetForVisibility {
            (
                HedgePolicy::funded(TWEET_FOR_VISIBILITY_HEDGE_DELAY, 1),
                HedgePolicy::unfunded(TWEET_FOR_VISIBILITY_CORE_HEDGE_DELAY),
            )
        } else {
            (
                HedgePolicy::unfunded(TWEET_FOR_VISIBILITY_HEDGE_DELAY),
                HedgePolicy::funded(TWEET_FOR_VISIBILITY_CORE_HEDGE_DELAY, 1),
            )
        };
        let prod = ProdSources::new(Backends {
            tweet_for_visibility_hedge: full_hedge,
            tweet_for_visibility_core_hedge: core_hedge,
            tes_strato: Arc::new(grpc),
            ..prod_sources().backends
        });
        let start = tokio::time::Instant::now();
        let reply = fetched_by::<S>(&prod, input(FetcherId::from(S::SOURCE), &[TWEET])).await;
        assert_eq!(
            reply.hydrated(&TWEET),
            Some(&Hydrated::Found(tweet_features()))
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(start.elapsed(), Duration::from_millis(expected_ms));
        assert_eq!(*paths.lock().unwrap(), vec![expected_path, expected_path]);
    }

    check_hedge::<source::TesTweetForVisibility>(
        40,
        "tweetypie/federated/tweetForVisibility.Tweet",
    )
    .await;
    check_hedge::<source::TesTweetForVisibilityCore>(
        25,
        "tweetypie/federated/tweetForVisibilityCore.Tweet",
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn strato_budget_exhaustion_expires_and_records_timeout_not_error() {
    use crate::hydration::decode::tweet::tweet_fallback_cache;
    use crate::hydration::fallback_cache::FallbackCaches;
    use crate::hydration::{HydrationPlan, HydrationRequest, Hydrator, Hydrators, RequestRows};
    use crate::metrics::families::HYDRATOR_REQUESTS;
    use crate::models::{RequestFacts, RetweetMerge, TweetId};
    use crate::rules::SafetyLevel;
    use crate::scenario::raw;

    let prod = prod_sources();
    let exhausted = Duration::from_millis(4);

    assert!(Fetches::<source::ArticleLifecycle>::fetch(
        &prod,
        &input(FetcherId::from(Source::ArticleLifecycle), &[ARTICLE]),
    )
    .with_budget(exhausted)
    .await
    .expect("exhausted")
    .is_err());
    assert!(Fetches::<source::ViewerCountry>::fetch(
        &prod,
        &input(FetcherId::from(Source::ViewerCountry), &[VIEWER]),
    )
    .with_budget(exhausted)
    .await
    .expect("exhausted")
    .is_err());

    let level = SafetyLevel::TimelineHomeHydration;
    let plan = HydrationPlan::with_rows(level, RequestRows::Posts, Hydrators::of(Hydrator::Tweet));
    let caches = FallbackCaches {
        tweets: Some(tweet_fallback_cache(8)),
        ..FallbackCaches::default()
    };
    let request = |req| {
        HydrationRequest::new(
            RequestFacts::logged_in(VIEWER),
            vec![raw(TWEET, Some(AUTHOR))],
            RetweetMerge::Unmerged,
            &caches,
            req,
        )
    };
    let warm = Metrics::none().request(Endpoint::EvaluateTweets, RequestLevel::Named(level));
    plan.hydrate(&prod, request(&warm)).await;

    let (metrics, recording) = Metrics::recording();
    let req = metrics.request(Endpoint::EvaluateTweets, RequestLevel::Named(level));
    let hydration = plan
        .hydrate(&prod, request(&req))
        .with_budget(exhausted)
        .await
        .expect("exhausted budget finishes via Expired");

    assert!(
        hydration
            .tweet(TweetId(TWEET))
            .and_then(|tweet| tweet.candidate())
            .is_some()
            && hydration.failed_nodes(TweetId(TWEET)).is_empty(),
        "stale tweet_row fallback must rescue the candidate on Expired"
    );
    assert_eq!(
        recording.take_rendered(&HYDRATOR_REQUESTS.family),
        [
            "vf_hydrator_requests{backend=tes,call=tweet_for_visibility,outcome=timeout,rpc=evaluate_tweets,safety_level=timeline_home_hydration} 1",
            "vf_hydrator_requests{backend=tes,call=tweet_pure_core_data,outcome=success,rpc=evaluate_tweets,safety_level=timeline_home_hydration} 1",
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn hedged_and_wingman_expiry_classification() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SlowErrFastDeadlineStrato {
        calls: Arc<AtomicUsize>,
        primary_delay_ms: u64,
        primary_code: tonic::Code,
    }

    #[tonic::async_trait]
    impl Rpc for SlowErrFastDeadlineStrato {
        async fn issue3(&self, _: Request<Issue3>) -> Result<Response<ResultList>, Status> {
            if self.calls.fetch_add(1, Ordering::SeqCst).is_multiple_of(2) {
                tokio::time::sleep(Duration::from_millis(self.primary_delay_ms)).await;
                Err(Status::new(self.primary_code, "primary"))
            } else {
                Err(Status::deadline_exceeded("hedge"))
            }
        }
    }

    let make_hedged = |primary_delay_ms, primary_code| {
        let calls = Arc::new(AtomicUsize::new(0));
        let grpc = strato_from(SlowErrFastDeadlineStrato {
            calls: Arc::clone(&calls),
            primary_delay_ms,
            primary_code,
        });
        let prod = ProdSources::new(Backends {
            tweet_for_visibility_hedge: HedgePolicy::funded(TWEET_FOR_VISIBILITY_HEDGE_DELAY, 1),
            tes_strato: Arc::new(grpc.clone()),
            strato: grpc,
            stratoserver_hedge: HedgePolicy::funded(STRATO_HEDGE_DELAY, 3),
            ..prod_sources().backends
        });
        (prod, calls)
    };

    for (primary_code, expect_expired) in [
        (tonic::Code::Internal, false),
        (tonic::Code::DeadlineExceeded, true),
    ] {
        let (prod, calls) = make_hedged(40, primary_code);
        let tweet = Fetches::<source::TesTweetForVisibility>::fetch(
            &prod,
            &input(FetcherId::from(Source::TesTweetForVisibility), &[TWEET]),
        )
        .await;
        let article = Fetches::<source::ArticleLifecycle>::fetch(
            &prod,
            &input(FetcherId::from(Source::ArticleLifecycle), &[ARTICLE]),
        )
        .await;
        let community = Fetches::<source::CommunityModeration>::fetch(
            &prod,
            &Input {
                community_posts: &[POST],
                ..input(FetcherId::from(Source::CommunityModeration), &[])
            },
        )
        .await;
        let country = Fetches::<source::ViewerCountry>::fetch(
            &prod,
            &input(FetcherId::from(Source::ViewerCountry), &[VIEWER]),
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 8);
        for (name, is_err) in [
            ("tweet", tweet.is_err()),
            ("article", article.is_err()),
            ("community", community.is_err()),
            ("country", country.is_err()),
        ] {
            assert_eq!(is_err, expect_expired, "{name} {primary_code:?}");
        }
    }

    let (early_prod, early_calls) = make_hedged(3, tonic::Code::DeadlineExceeded);
    assert!(Fetches::<source::ViewerCountry>::fetch(
        &early_prod,
        &input(FetcherId::from(Source::ViewerCountry), &[VIEWER]),
    )
    .await
    .is_err());
    assert_eq!(early_calls.load(Ordering::SeqCst), 1);

    struct FailingWingman(fn() -> Status);

    #[tonic::async_trait]
    impl WingmanClient for FailingWingman {
        async fn batch_exists_intersect(
            &self,
            _: u64,
            _: &[u64],
        ) -> Result<HashMap<u64, Exists>, Status> {
            Err((self.0)())
        }
    }

    for (label, status_fn, expect_expired) in [
        (
            "deadline",
            (|| Status::deadline_exceeded("wingman")) as fn() -> Status,
            true,
        ),
        (
            "client_timer",
            || Status::from_error(Box::new(tonic::TimeoutExpired(()))),
            true,
        ),
        ("unavailable", || Status::unavailable("wingman"), false),
    ] {
        let wingman_prod = ProdSources::new(Backends {
            wingman: Arc::new(FailingWingman(status_fn)),
            ..prod_sources().backends
        });
        let reply = Fetches::<source::Wingman>::fetch(
            &wingman_prod,
            &input(FetcherId::from(Source::Wingman), &[ROOT]),
        )
        .await;
        assert_eq!(reply.is_err(), expect_expired, "{label}");
        if let Ok(batch) = reply {
            assert_eq!(batch.hydrated(&ROOT), Some(&Hydrated::Failed));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn wave_two_strato_columns_share_budget_at_10ms_and_treat_no_row_as_complete() {
    use crate::metrics::families::HEDGE_ATTEMPTS;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct NoRowStrato {
        calls: Arc<AtomicUsize>,
        slow: Arc<AtomicBool>,
    }

    #[tonic::async_trait]
    impl Rpc for NoRowStrato {
        async fn issue3(&self, request: Request<Issue3>) -> Result<Response<ResultList>, Status> {
            let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
            if self.slow.load(Ordering::SeqCst) {
                let delay = if attempt.is_multiple_of(2) { 100 } else { 5 };
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            let results = request
                .get_ref()
                .calls
                .iter()
                .map(|_| xai_strato::strato_proto::Result {
                    result_type: Some(result::ResultType::Ok(no_row().into())),
                })
                .collect();
            Ok(Response::new(ResultList { results }))
        }
    }

    let make_prod = |budget, slow_start| {
        let calls = Arc::new(AtomicUsize::new(0));
        let slow = Arc::new(AtomicBool::new(slow_start));
        let grpc = strato_from(NoRowStrato {
            calls: Arc::clone(&calls),
            slow: Arc::clone(&slow),
        });
        let prod = ProdSources::new(Backends {
            strato: grpc,
            stratoserver_hedge: budget,
            ..prod_sources().backends
        });
        (prod, calls, slow)
    };

    let (metrics, recording) = Metrics::recording();
    let (prod, calls, _) = make_prod(
        HedgePolicy::funded_with(STRATO_HEDGE_DELAY, 4, Arc::new(metrics)),
        true,
    );
    let labeled = |source: Source, keys: &'static [u64], call| Input {
        label: (source.backend_label(), call),
        ..input(FetcherId::from(source), keys)
    };
    async fn timed<F: SourceFetch>(prod: &ProdSources, inp: Input<'_>, ms: u64) -> F::Reply {
        let start = tokio::time::Instant::now();
        let out = fetched_by::<F>(prod, inp).await;
        assert_eq!(start.elapsed(), Duration::from_millis(ms));
        out
    }

    let lifecycle = timed::<source::ArticleLifecycle>(
        &prod,
        labeled(Source::ArticleLifecycle, &[ARTICLE], "article_lifecycle"),
        15,
    )
    .await;
    assert_eq!(lifecycle.hydrated(&ARTICLE), Some(&Hydrated::NotFound));

    let moderation = timed::<source::CommunityModeration>(
        &prod,
        Input {
            community_posts: &[POST],
            ..labeled(Source::CommunityModeration, &[], "community_moderation")
        },
        15,
    )
    .await;
    assert_eq!(
        moderation.hydrated(&TWEET),
        Some(&Hydrated::Found(CommunityModeration::default()))
    );

    let removed = timed::<source::CommunityViewerRemoved>(
        &prod,
        labeled(
            Source::CommunityViewerRemoved,
            &[COMMUNITY],
            "community_viewer_removed",
        ),
        15,
    )
    .await;
    assert_eq!(removed.hydrated(&COMMUNITY), Some(&Hydrated::Found(false)));

    let country_in = || labeled(Source::ViewerCountry, &[VIEWER], "viewer_country");
    assert_eq!(
        timed::<source::ViewerCountry>(&prod, country_in(), 15)
            .await
            .hydrated(&VIEWER),
        Some(&Hydrated::NotFound)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 8);

    assert_eq!(
        timed::<source::ViewerCountry>(&prod, country_in(), 100)
            .await
            .hydrated(&VIEWER),
        Some(&Hydrated::NotFound)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 9);

    assert_eq!(
        recording.take_rendered(&HEDGE_ATTEMPTS.family),
        [
            "vf_hedge_attempts{backend=articles,call=article_lifecycle,outcome=fired} 1",
            "vf_hedge_attempts{backend=articles,call=article_lifecycle,outcome=won} 1",
            "vf_hedge_attempts{backend=communities,call=community_moderation,outcome=fired} 1",
            "vf_hedge_attempts{backend=communities,call=community_moderation,outcome=won} 1",
            "vf_hedge_attempts{backend=communities,call=community_viewer_removed,outcome=fired} 1",
            "vf_hedge_attempts{backend=communities,call=community_viewer_removed,outcome=won} 1",
            "vf_hedge_attempts{backend=about_this_account,call=viewer_country,outcome=fired} 1",
            "vf_hedge_attempts{backend=about_this_account,call=viewer_country,outcome=won} 1",
            "vf_hedge_attempts{backend=about_this_account,call=viewer_country,outcome=exhausted} 1",
        ]
    );

    let (unfunded, dep_calls, slow) = make_prod(HedgePolicy::unfunded(STRATO_HEDGE_DELAY), false);
    let art_in = || input(FetcherId::from(Source::ArticleLifecycle), &[ARTICLE]);
    let ctry_in = || input(FetcherId::from(Source::ViewerCountry), &[VIEWER]);
    for _ in 0..10 {
        fetched_by::<source::ArticleLifecycle>(&unfunded, art_in()).await;
        fetched_by::<source::ViewerCountry>(&unfunded, ctry_in()).await;
    }
    slow.store(true, Ordering::SeqCst);
    timed::<source::ArticleLifecycle>(&unfunded, art_in(), 15).await;
    assert_eq!(dep_calls.load(Ordering::SeqCst), 22);
}

#[tokio::test]
async fn safety_labels_deadline_expiry_propagates_as_expired() {
    struct TimedOutSls;

    #[tonic::async_trait]
    impl SafetyLabelStoreService for TimedOutSls {
        async fn get_safety_labels(
            &self,
            _: Request<sls_pb::GetSafetyLabelsRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelsResponse>, Status> {
            Err(Status::deadline_exceeded("sls timeout"))
        }

        async fn get_safety_label_presence(
            &self,
            _: Request<sls_pb::GetSafetyLabelPresenceRequest>,
        ) -> Result<Response<sls_pb::GetSafetyLabelPresenceResponse>, Status> {
            Err(Status::deadline_exceeded("sls timeout"))
        }
    }

    let prod = ProdSources::new(Backends {
        safety_labels: SlsSafetyLabelsClient::loopback(
            TimedOutSls,
            HedgePolicy::unfunded(crate::clients::sls_client::SLS_HEDGE_DELAY),
        ),
        ..prod_sources().backends
    });
    let query = crate::hydration::plan::SafetyLabelQuery::compile([SafetyLabelType::SPAM], []);
    let call_input = Input {
        safety_labels: &query,
        ..input(FetcherId::from(Source::SafetyLabels), &[TWEET])
    };

    let pre_expired = xai_x_rpc::CallContext {
        deadline: Some(
            tokio::time::Instant::now()
                .checked_sub(Duration::from_millis(1))
                .unwrap_or_else(tokio::time::Instant::now),
        ),
    }
    .scope(Fetches::<source::SafetyLabels>::fetch(&prod, &call_input))
    .await;
    assert_eq!(pre_expired.err(), Some(Expired));

    let timed_out = Fetches::<source::SafetyLabels>::fetch(&prod, &call_input).await;
    assert_eq!(timed_out.err(), Some(Expired));
}

type RecordedChunks = Arc<std::sync::Mutex<Vec<(usize, Vec<u8>)>>>;

struct SlowSecondChunkStrato {
    second_chunk_key: Vec<u8>,
    recorded: RecordedChunks,
    chunk2_attempts: std::sync::atomic::AtomicUsize,
    payload: Vec<u8>,
}

#[tonic::async_trait]
impl Rpc for SlowSecondChunkStrato {
    async fn issue3(&self, request: Request<Issue3>) -> Result<Response<ResultList>, Status> {
        let calls = &request.get_ref().calls;
        let first = calls
            .first()
            .map(|call| call.args[0].to_vec())
            .unwrap_or_default();
        self.recorded
            .lock()
            .unwrap()
            .push((calls.len(), first.clone()));
        let is_chunk2 = first == self.second_chunk_key;
        let attempt = if is_chunk2 {
            self.chunk2_attempts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        } else {
            0
        };
        let ms = if !is_chunk2 || attempt > 0 { 5 } else { 120 };
        tokio::time::sleep(Duration::from_millis(ms)).await;
        let results = (0..calls.len())
            .map(|_| strato_proto::Result {
                result_type: Some(result::ResultType::Ok(self.payload.clone().into())),
            })
            .collect();
        Ok(Response::new(ResultList { results }))
    }
}

#[tokio::test(start_paused = true)]
async fn tes_batches_hedge_per_25_key_chunk() {
    use std::mem;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use tokio::time::{sleep, Instant};

    let fifty: Vec<u64> = (1..=50).collect();
    let chunk1: Vec<u64> = (1..=25).collect();
    let chunk2: Vec<u64> = (26..=50).collect();
    let key_1 = xai_strato::encode(&(1u64, ()));
    let key_26 = xai_strato::encode(&(26u64, ()));

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let grpc = strato_from(SlowSecondChunkStrato {
        second_chunk_key: key_26.clone(),
        recorded: Arc::clone(&recorded),
        chunk2_attempts: AtomicUsize::new(0),
        payload: found(tweet()),
    });
    let prod = ProdSources::new(Backends {
        tes_strato: Arc::new(grpc),
        tweet_for_visibility_hedge: HedgePolicy::funded(TWEET_FOR_VISIBILITY_HEDGE_DELAY, 1),
        ..prod_sources().backends
    });
    let start = Instant::now();
    let reply = fetched_by::<source::TesTweetForVisibility>(
        &prod,
        input(FetcherId::from(Source::TesTweetForVisibility), &fifty),
    )
    .await;
    assert_eq!(
        start.elapsed(),
        TWEET_FOR_VISIBILITY_HEDGE_DELAY + Duration::from_millis(5)
    );
    let calls = mem::take(&mut *recorded.lock().unwrap());
    assert_eq!(calls.len(), 3);
    assert_eq!(
        calls.iter().filter(|c| *c == &(25, key_1.clone())).count(),
        1
    );
    assert_eq!(
        calls.iter().filter(|c| *c == &(25, key_26.clone())).count(),
        2
    );
    assert!((1..=50).all(|id| reply.hydrated(&id) == Some(&Hydrated::Found(tweet_features()))));

    let cc_recorded = Arc::new(Mutex::new(Vec::new()));
    let cc_chunk2_attempts = Arc::new(AtomicUsize::new(0));
    let tes = Tes::with_conversation_controls({
        let cc_recorded = Arc::clone(&cc_recorded);
        move |ids| {
            cc_recorded.lock().unwrap().push(ids.clone());
            let is_chunk2 = ids.first().copied() == Some(26);
            let attempt = if is_chunk2 {
                cc_chunk2_attempts.fetch_add(1, Ordering::SeqCst)
            } else {
                0
            };
            Box::pin(async move {
                let ms = if !is_chunk2 || attempt > 0 { 5 } else { 120 };
                sleep(Duration::from_millis(ms)).await;
                ids.into_iter()
                    .map(|id| (id, Ok(Some(conversation_control()))))
                    .collect()
            })
        }
    });
    let cc_prod = ProdSources::new(Backends {
        tes: Arc::new(tes),
        conversation_control_hedge: HedgePolicy::funded(CONVERSATION_CONTROL_HEDGE_DELAY, 1),
        ..prod_sources().backends
    });
    let start = Instant::now();
    let controls = fetched_by::<source::TesConversationControl>(
        &cc_prod,
        input(FetcherId::from(Source::TesConversationControl), &fifty),
    )
    .await;
    assert_eq!(
        start.elapsed(),
        CONVERSATION_CONTROL_HEDGE_DELAY + Duration::from_millis(5)
    );
    let cc_calls = cc_recorded.lock().unwrap();
    assert_eq!(cc_calls.len(), 3);
    assert_eq!(cc_calls.iter().filter(|c| **c == chunk1).count(), 1);
    assert_eq!(cc_calls.iter().filter(|c| **c == chunk2).count(), 2);
    assert!(
        (1..=50).all(|id| controls.hydrated(&id) == Some(&Hydrated::Found(conversation_control())))
    );
}

#[tokio::test(start_paused = true)]
async fn tes_strato_error_or_corrupt_mval_does_not_cancel_hedge_or_fund_budget() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::time::{sleep, Instant};

    struct BadThenGoodStrato {
        calls: Arc<AtomicUsize>,
        bad_payload: Vec<u8>,
        bad_count: usize,
        primary_delay_ms: u64,
        hedge_delay_ms: u64,
    }

    #[tonic::async_trait]
    impl Rpc for BadThenGoodStrato {
        async fn issue3(&self, request: Request<Issue3>) -> Result<Response<ResultList>, Status> {
            let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
            let (delay_ms, payload) = if attempt < self.bad_count {
                (self.primary_delay_ms, self.bad_payload.clone())
            } else {
                (self.hedge_delay_ms, found(tweet()))
            };
            sleep(Duration::from_millis(delay_ms)).await;
            let results = (0..request.get_ref().calls.len())
                .map(|_| strato_proto::Result {
                    result_type: Some(result::ResultType::Ok(payload.clone().into())),
                })
                .collect();
            Ok(Response::new(ResultList { results }))
        }
    }

    for (name, bad_payload) in [
        ("strato_error", strato_error(5, "failed fetch")),
        ("corrupt_mval", vec![0xff, 0x00]),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let grpc = strato_from(BadThenGoodStrato {
            calls: Arc::clone(&calls),
            bad_payload: bad_payload.clone(),
            bad_count: 1,
            primary_delay_ms: 40,
            hedge_delay_ms: 15,
        });
        let prod = ProdSources::new(Backends {
            tes_strato: Arc::new(grpc),
            tweet_for_visibility_hedge: HedgePolicy::funded(TWEET_FOR_VISIBILITY_HEDGE_DELAY, 1),
            ..prod_sources().backends
        });
        let start = Instant::now();
        let reply = fetched_by::<source::TesTweetForVisibility>(
            &prod,
            input(FetcherId::from(Source::TesTweetForVisibility), &[TWEET]),
        )
        .await;
        assert_eq!(
            reply.hydrated(&TWEET),
            Some(&Hydrated::Found(tweet_features())),
            "{name}: healthy hedge must rescue bad primary"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2, "{name}");
        assert_eq!(
            start.elapsed(),
            TWEET_FOR_VISIBILITY_HEDGE_DELAY + Duration::from_millis(15),
            "{name}"
        );

        let budget_calls = Arc::new(AtomicUsize::new(0));
        let budget_grpc = strato_from(BadThenGoodStrato {
            calls: Arc::clone(&budget_calls),
            bad_payload,
            bad_count: 25,
            primary_delay_ms: 2,
            hedge_delay_ms: 80,
        });
        let unfunded_prod = ProdSources::new(Backends {
            tes_strato: Arc::new(budget_grpc),
            tweet_for_visibility_hedge: HedgePolicy::unfunded(TWEET_FOR_VISIBILITY_HEDGE_DELAY),
            ..prod_sources().backends
        });
        for _ in 0..25 {
            let bad = fetched_by::<source::TesTweetForVisibility>(
                &unfunded_prod,
                input(FetcherId::from(Source::TesTweetForVisibility), &[TWEET]),
            )
            .await;
            assert_eq!(bad.hydrated(&TWEET), Some(&Hydrated::Failed), "{name}");
        }
        let slow_start = Instant::now();
        let slow = fetched_by::<source::TesTweetForVisibility>(
            &unfunded_prod,
            input(FetcherId::from(Source::TesTweetForVisibility), &[TWEET]),
        )
        .await;
        assert_eq!(
            slow.hydrated(&TWEET),
            Some(&Hydrated::Found(tweet_features())),
            "{name}"
        );
        assert_eq!(slow_start.elapsed(), Duration::from_millis(80), "{name}");
        assert_eq!(
            budget_calls.load(Ordering::SeqCst),
            26,
            "{name}: bad payloads must not fund hedge budget"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn strato_batch_sources_chunk_above_hedge_at_stratoserver_limit() {
    use std::mem;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex;
    use tokio::time::Instant;

    let article_ids: Vec<u64> = (1..=(STRATOSERVER_MAX_BATCH_SIZE as u64 + 10)).collect();
    let second_article_key = encode(&((STRATOSERVER_MAX_BATCH_SIZE as i64) + 1, ()));
    let article_recorded = Arc::new(Mutex::new(Vec::new()));
    let article_prod = ProdSources::new(Backends {
        strato: strato_from(SlowSecondChunkStrato {
            second_chunk_key: second_article_key.clone(),
            recorded: Arc::clone(&article_recorded),
            chunk2_attempts: AtomicUsize::new(0),
            payload: found(Thrift::Struct(vec![(1, Thrift::I32(1))])),
        }),
        stratoserver_hedge: HedgePolicy::funded(STRATO_HEDGE_DELAY, 1),
        ..prod_sources().backends
    });
    let start = Instant::now();
    let lifecycles = fetched_by::<source::ArticleLifecycle>(
        &article_prod,
        input(FetcherId::from(Source::ArticleLifecycle), &article_ids),
    )
    .await;
    assert_eq!(
        start.elapsed(),
        STRATO_HEDGE_DELAY + Duration::from_millis(5)
    );
    let article_calls = mem::take(&mut *article_recorded.lock().unwrap());
    let article_chunk1: usize = article_calls
        .iter()
        .filter(|(_, key)| *key != second_article_key)
        .map(|(n, _)| *n)
        .sum();
    let article_chunk2: Vec<usize> = article_calls
        .iter()
        .filter(|(_, key)| *key == second_article_key)
        .map(|(n, _)| *n)
        .collect();
    assert_eq!(article_chunk1, STRATOSERVER_MAX_BATCH_SIZE);
    assert_eq!(article_chunk2, vec![10, 10]);
    assert!(article_ids
        .iter()
        .all(|id| lifecycles.hydrated(id) == Some(&Hydrated::Found(ArticleLifecycle::Published))));

    let posts_per_chunk = STRATOSERVER_MAX_BATCH_SIZE / 2;
    let posts: Vec<CommunityPost> = (1..=(posts_per_chunk as u64 + 5))
        .map(|id| CommunityPost {
            tweet_id: id,
            author_id: 1000 + id,
            community_id: COMMUNITY,
        })
        .collect();
    let second_post_key = encode(&((posts_per_chunk as u64) + 1, ()));
    let mod_recorded = Arc::new(Mutex::new(Vec::new()));
    let mod_prod = ProdSources::new(Backends {
        strato: strato_from(SlowSecondChunkStrato {
            second_chunk_key: second_post_key.clone(),
            recorded: Arc::clone(&mod_recorded),
            chunk2_attempts: AtomicUsize::new(0),
            payload: no_row(),
        }),
        stratoserver_hedge: HedgePolicy::funded(STRATO_HEDGE_DELAY, 1),
        ..prod_sources().backends
    });
    let start = Instant::now();
    let mods = fetched_by::<source::CommunityModeration>(
        &mod_prod,
        Input {
            community_posts: &posts,
            ..input(FetcherId::from(Source::CommunityModeration), &[])
        },
    )
    .await;
    assert_eq!(
        start.elapsed(),
        STRATO_HEDGE_DELAY + Duration::from_millis(5)
    );
    let mod_calls = mem::take(&mut *mod_recorded.lock().unwrap());
    let mod_chunk1: usize = mod_calls
        .iter()
        .filter(|(_, key)| *key != second_post_key)
        .map(|(n, _)| *n)
        .sum();
    let mod_chunk2: Vec<usize> = mod_calls
        .iter()
        .filter(|(_, key)| *key == second_post_key)
        .map(|(n, _)| *n)
        .collect();
    assert_eq!(mod_chunk1, posts_per_chunk * 2);
    assert_eq!(mod_chunk2, vec![10, 10]);
    assert!(posts.iter().all(|post| {
        mods.hydrated(&post.tweet_id) == Some(&Hydrated::Found(CommunityModeration::default()))
    }));
}
