use crate::clients::tweet_entity_service_client::TESClient;
use crate::filters::licensed_gambling_content_filter::licensed_gambling_blocked_user_ids;
use crate::models::query::ScoredPostsQuery;
use rustc_hash::FxHashSet;
use std::sync::Arc;
use tonic::async_trait;
use tracing::warn;
use xai_candidate_pipeline::component_library::clients::{ReplyMixerClient, SocialGraphClientOps};
use xai_candidate_pipeline::source::Source;
use xai_home_mixer_proto::{FeedItem, PushToHomePost, ServedType, feed_item};

const MAX_REPLIERS: usize = 3;

pub struct PushToHomeSource {
    pub tes_client: Arc<dyn TESClient + Send + Sync>,
    pub reply_mixer_client: Arc<dyn ReplyMixerClient>,
    pub socialgraph_client: Arc<dyn SocialGraphClientOps>,
}

#[async_trait]
impl Source<ScoredPostsQuery, FeedItem> for PushToHomeSource {
    fn enable(&self, query: &ScoredPostsQuery) -> bool {
        query.push_to_home_post_id.is_some()
    }

    async fn source(&self, query: &ScoredPostsQuery) -> Result<Vec<FeedItem>, String> {
        let focal_tweet_id = match query.push_to_home_post_id {
            Some(id) => id,
            None => return Ok(vec![]),
        };

        let core_data = self
            .tes_client
            .get_tweet_core_datas(vec![focal_tweet_id])
            .await;

        let core_data = match core_data.get(&focal_tweet_id) {
            Some(Ok(Some(cd))) => cd,
            Some(Ok(None)) => return Ok(vec![]),
            Some(Err(e)) => {
                return Err(format!(
                    "PushToHomeSource: TES error for tweet {focal_tweet_id}: {e}"
                ));
            }
            None => return Ok(vec![]),
        };

        if let Some(blocked) = licensed_gambling_blocked_user_ids(query)
            && self
                .should_drop_for_licensed_gambling(query, focal_tweet_id, core_data, &blocked)
                .await
        {
            return Ok(vec![]);
        }

        let is_root = core_data.in_reply_to_tweet_id.is_none();

        let facepile_ids = if is_root {
            self.fetch_top_repliers(query.user_id, focal_tweet_id, core_data.author_id)
                .await
        } else {
            vec![]
        };

        let pth_post = PushToHomePost {
            tweet_id: focal_tweet_id,
            author_id: core_data.author_id,
            in_reply_to_tweet_id: core_data.in_reply_to_tweet_id.unwrap_or(0),
            conversation_id: core_data.conversation_id.unwrap_or(0),
            facepile_user_ids: facepile_ids,
            served_type: ServedType::ForYouPushToHome as i32,
        };

        Ok(vec![FeedItem {
            position: 0,
            item: Some(feed_item::Item::PushToHome(pth_post)),
        }])
    }
}

impl PushToHomeSource {
                        async fn should_drop_for_licensed_gambling(
        &self,
        query: &ScoredPostsQuery,
        focal_tweet_id: u64,
        core_data: &xai_core_entities::entities::PureCoreData,
        blocked: &FxHashSet<u64>,
    ) -> bool {
        let root_tweet_id = core_data
            .conversation_id
            .filter(|&cid| cid != 0 && cid != focal_tweet_id);
        let source_tweet_id = core_data
            .source_tweet_id
            .filter(|&sid| sid != 0 && sid != focal_tweet_id);

        let mut extra_core_ids = Vec::with_capacity(2);
        if let Some(root_id) = root_tweet_id {
            extra_core_ids.push(root_id);
        }
        if let Some(src_id) = source_tweet_id
            && !extra_core_ids.contains(&src_id)
        {
            extra_core_ids.push(src_id);
        }

        let mut quote_check_ids = Vec::with_capacity(3);
        quote_check_ids.push(focal_tweet_id);
        for &id in &extra_core_ids {
            quote_check_ids.push(id);
        }

        let (extra_core_data, quoted_tweets) = tokio::join!(
            async {
                if extra_core_ids.is_empty() {
                    None
                } else {
                    Some(
                        self.tes_client
                            .get_tweet_core_datas(extra_core_ids.clone())
                            .await,
                    )
                }
            },
            self.tes_client.get_quoted_tweets(quote_check_ids.clone()),
        );

        let mut related_user_ids = Vec::with_capacity(10);
        related_user_ids.push(core_data.author_id);
        if let Some(uid) = core_data.source_user_id {
            related_user_ids.push(uid);
        }
        if let Some(uid) = core_data.in_reply_to_user_id {
            related_user_ids.push(uid);
        }

        let mut source_root_tweet_id = None;
        if let Some(extra_map) = extra_core_data {
            for tid in &extra_core_ids {
                match extra_map.get(tid) {
                    Some(Ok(Some(cd))) => {
                        related_user_ids.push(cd.author_id);
                        if let Some(uid) = cd.source_user_id {
                            related_user_ids.push(uid);
                        }
                        if let Some(uid) = cd.in_reply_to_user_id {
                            related_user_ids.push(uid);
                        }
                        if Some(*tid) == source_tweet_id {
                            source_root_tweet_id = cd.conversation_id.filter(|&cid| {
                                cid != 0 && cid != focal_tweet_id && !extra_core_ids.contains(&cid)
                            });
                        }
                    }
                    Some(Err(e)) => {
                        warn!(
                            error = %e,
                            tweet_id = focal_tweet_id,
                            related_tweet_id = *tid,
                            "PushToHomeSource: TES error fetching related tweet for licensed gambling check; dropping push-to-home post"
                        );
                        return true;
                    }
                    Some(Ok(None)) | None => {}
                }
            }
        }

        for tid in &quote_check_ids {
            match quoted_tweets.get(tid) {
                Some(Ok(Some(qt))) => related_user_ids.push(qt.user_id),
                Some(Err(e)) => {
                    warn!(
                        error = %e,
                        tweet_id = *tid,
                        "PushToHomeSource: TES error fetching quoted tweet for licensed gambling check; dropping push-to-home post"
                    );
                    return true;
                }
                Some(Ok(None)) | None => {}
            }
        }

        if let Some(src_root_id) = source_root_tweet_id {
            let (src_root_core, src_root_quote) = tokio::join!(
                self.tes_client.get_tweet_core_datas(vec![src_root_id]),
                self.tes_client.get_quoted_tweets(vec![src_root_id]),
            );
            match src_root_core.get(&src_root_id) {
                Some(Ok(Some(cd))) => {
                    related_user_ids.push(cd.author_id);
                    if let Some(uid) = cd.source_user_id {
                        related_user_ids.push(uid);
                    }
                }
                Some(Err(e)) => {
                    warn!(
                        error = %e,
                        tweet_id = focal_tweet_id,
                        source_root_tweet_id = src_root_id,
                        "PushToHomeSource: TES error fetching source root tweet for licensed gambling check; dropping push-to-home post"
                    );
                    return true;
                }
                Some(Ok(None)) | None => {}
            }
            match src_root_quote.get(&src_root_id) {
                Some(Ok(Some(qt))) => related_user_ids.push(qt.user_id),
                Some(Err(e)) => {
                    warn!(
                        error = %e,
                        tweet_id = src_root_id,
                        "PushToHomeSource: TES error fetching source root quote for licensed gambling check; dropping push-to-home post"
                    );
                    return true;
                }
                Some(Ok(None)) | None => {}
            }
        }

        let matched: Vec<u64> = related_user_ids
            .into_iter()
            .filter(|uid| blocked.contains(uid))
            .collect();
        if matched.is_empty() {
            return false;
        }

        let followed: Option<FxHashSet<u64>> = if query.followed_user_ids_hydrated {
            Some(
                query
                    .user_features
                    .followed_user_ids
                    .iter()
                    .filter_map(|&id| u64::try_from(id).ok())
                    .collect(),
            )
        } else {
            match self
                .socialgraph_client
                .get_followed_user_ids(query.user_id)
                .await
            {
                Ok(ids) => Some(
                    ids.into_iter()
                        .filter_map(|id| u64::try_from(id).ok())
                        .collect(),
                ),
                Err(e) => {
                    warn!(
                        error = %e,
                        tweet_id = focal_tweet_id,
                        "PushToHomeSource: failed to fetch followed_user_ids for licensed gambling check; dropping push-to-home post"
                    );
                    None
                }
            }
        };

        !followed
            .as_ref()
            .is_some_and(|f| matched.iter().all(|uid| f.contains(uid)))
    }

    async fn fetch_top_repliers(
        &self,
        viewer_id: u64,
        focal_tweet_id: u64,
        author_id: u64,
    ) -> Vec<u64> {
        match self
            .reply_mixer_client
            .get_scored_replies(viewer_id, focal_tweet_id, focal_tweet_id, author_id)
            .await
        {
            Ok(replies) => replies
                .into_iter()
                .filter_map(|r| {
                    r.author_id
                        .map(|id| id as u64)
                        .filter(|&id| id != author_id)
                })
                .take(MAX_REPLIERS)
                .collect(),
            Err(e) => {
                warn!(error = %e, "PushToHomeSource: reply-mixer failed, skipping repliers");
                vec![]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::tweet_entity_service_client::MockTESClient;
    use xai_candidate_pipeline::component_library::clients::{
        MockReplyMixerClient, MockSocialGraphClient,
    };
    use xai_candidate_pipeline::source::Source;
    use xai_core_entities::entities::{PureCoreData, QuotedTweet, RestrictedContentCategory};

    fn make_source(mock: MockTESClient) -> PushToHomeSource {
        PushToHomeSource {
            tes_client: Arc::new(mock),
            reply_mixer_client: Arc::new(MockReplyMixerClient),
            socialgraph_client: Arc::new(MockSocialGraphClient),
        }
    }

    #[test]
    fn enable_returns_false_when_no_push_to_home() {
        let source = make_source(MockTESClient::default());
        let query = ScoredPostsQuery::default();
        assert!(!source.enable(&query));
    }

    #[test]
    fn enable_returns_true_when_push_to_home_set() {
        let source = make_source(MockTESClient::default());
        let query = ScoredPostsQuery {
            push_to_home_post_id: Some(123),
            ..Default::default()
        };
        assert!(source.enable(&query));
    }

    #[tokio::test]
    async fn returns_empty_when_tweet_not_found() {
        let source = make_source(MockTESClient::default());
        let query = ScoredPostsQuery {
            push_to_home_post_id: Some(999),
            ..Default::default()
        };
        let result = source.source(&query).await.unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn returns_focal_tweet_when_found() {
        let mut mock = MockTESClient::default();
        mock.core_data.insert(
            42,
            Some(PureCoreData {
                author_id: 100,
                text: "hello".into(),
                in_reply_to_tweet_id: None,
                ..Default::default()
            }),
        );
        let source = make_source(mock);
        let query = ScoredPostsQuery {
            push_to_home_post_id: Some(42),
            ..Default::default()
        };
        let result = source.source(&query).await.unwrap();
        assert_eq!(result.len(), 1);
        match &result[0].item {
            Some(feed_item::Item::PushToHome(post)) => {
                assert_eq!(post.tweet_id, 42);
                assert_eq!(post.author_id, 100);
            }
            _ => panic!("expected PushToHome item"),
        }
    }

    #[tokio::test]
    async fn sets_conversation_fields_for_reply() {
        let mut mock = MockTESClient::default();
        mock.core_data.insert(
            42,
            Some(PureCoreData {
                author_id: 100,
                text: "reply".into(),
                in_reply_to_tweet_id: Some(20),
                conversation_id: Some(10),
                ..Default::default()
            }),
        );
        let source = make_source(mock);
        let query = ScoredPostsQuery {
            push_to_home_post_id: Some(42),
            ..Default::default()
        };
        let result = source.source(&query).await.unwrap();
        match &result[0].item {
            Some(feed_item::Item::PushToHome(post)) => {
                assert_eq!(post.in_reply_to_tweet_id, 20);
                assert_eq!(post.conversation_id, 10);
            }
            _ => panic!("expected PushToHome item"),
        }
    }

    #[tokio::test]
    async fn drops_unfollowed_gambling_push_to_home_and_keeps_followed() {
        let mut mock = MockTESClient::default();
        mock.core_data.insert(
            42,
            Some(PureCoreData {
                author_id: 500,
                text: "bet now".into(),
                ..Default::default()
            }),
        );
        let source = make_source(mock);

        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "licensed_gambling_for_you_filter_enabled".to_string(),
            "true",
        );
        results.override_fs("licensed_gambling_user_ids".to_string(), "[500]");
        let params: xai_feature_switches::Params = results.into();

        let unfollowed_query = ScoredPostsQuery {
            push_to_home_post_id: Some(42),
            params: params.clone(),
            followed_user_ids_hydrated: true,
            disallowed_restricted_content_categories: vec![
                RestrictedContentCategory::LicensedGambling,
            ],
            ..Default::default()
        };
        assert!(source.source(&unfollowed_query).await.unwrap().is_empty());

        let mut followed_query = unfollowed_query;
        followed_query.user_features.followed_user_ids = vec![500];
        assert_eq!(source.source(&followed_query).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn drops_push_to_home_quote_of_unfollowed_gambling_account() {
        let mut mock = MockTESClient::default();
        mock.core_data.insert(
            42,
            Some(PureCoreData {
                author_id: 100,
                text: "check this out".into(),
                ..Default::default()
            }),
        );
        mock.quoted_tweets.insert(
            42,
            Some(QuotedTweet {
                tweet_id: 99,
                user_id: 500,
            }),
        );
        let source = make_source(mock);

        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "licensed_gambling_for_you_filter_enabled".to_string(),
            "true",
        );
        results.override_fs("licensed_gambling_user_ids".to_string(), "[500]");
        let params: xai_feature_switches::Params = results.into();

        let mut query = ScoredPostsQuery {
            push_to_home_post_id: Some(42),
            params,
            followed_user_ids_hydrated: true,
            disallowed_restricted_content_categories: vec![
                RestrictedContentCategory::LicensedGambling,
            ],
            ..Default::default()
        };
        query.user_features.followed_user_ids = vec![100];
        assert!(source.source(&query).await.unwrap().is_empty());

        query.user_features.followed_user_ids.push(500);
        assert_eq!(source.source(&query).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn drops_push_to_home_reply_whose_root_is_unfollowed_gambling_account() {
        let mut mock = MockTESClient::default();
        mock.core_data.insert(
            10,
            Some(PureCoreData {
                author_id: 500,
                text: "root gambling post".into(),
                ..Default::default()
            }),
        );
        mock.core_data.insert(
            42,
            Some(PureCoreData {
                author_id: 100,
                text: "reply to intermediate tweet".into(),
                in_reply_to_tweet_id: Some(20),
                in_reply_to_user_id: Some(200),
                conversation_id: Some(10),
                ..Default::default()
            }),
        );
        let source = make_source(mock);

        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "licensed_gambling_for_you_filter_enabled".to_string(),
            "true",
        );
        results.override_fs("licensed_gambling_user_ids".to_string(), "[500]");
        let params: xai_feature_switches::Params = results.into();

        let mut query = ScoredPostsQuery {
            push_to_home_post_id: Some(42),
            params,
            followed_user_ids_hydrated: true,
            disallowed_restricted_content_categories: vec![
                RestrictedContentCategory::LicensedGambling,
            ],
            ..Default::default()
        };
        query.user_features.followed_user_ids = vec![100, 200];
        assert!(source.source(&query).await.unwrap().is_empty());

        query.user_features.followed_user_ids.push(500);
        assert_eq!(source.source(&query).await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn drops_push_to_home_retweet_of_reply_with_gambling_root() {
        let mut mock = MockTESClient::default();
        mock.core_data.insert(
            10,
            Some(PureCoreData {
                author_id: 500,
                text: "gambling root".into(),
                ..Default::default()
            }),
        );
        mock.core_data.insert(
            30,
            Some(PureCoreData {
                author_id: 200,
                text: "reply to gambling thread".into(),
                in_reply_to_tweet_id: Some(15),
                in_reply_to_user_id: Some(300),
                conversation_id: Some(10),
                ..Default::default()
            }),
        );
        mock.core_data.insert(
            42,
            Some(PureCoreData {
                author_id: 100,
                source_tweet_id: Some(30),
                source_user_id: Some(200),
                text: "RT".into(),
                ..Default::default()
            }),
        );
        let source = make_source(mock);

        let fs = xai_feature_switches::FeatureSwitches::new(vec![]).unwrap();
        let mut results =
            fs.match_recipient(&xai_feature_switches::RecipientBuilder::new().build());
        results.override_fs(
            "licensed_gambling_for_you_filter_enabled".to_string(),
            "true",
        );
        results.override_fs("licensed_gambling_user_ids".to_string(), "[500]");
        let params: xai_feature_switches::Params = results.into();

        let mut query = ScoredPostsQuery {
            push_to_home_post_id: Some(42),
            params,
            followed_user_ids_hydrated: true,
            disallowed_restricted_content_categories: vec![
                RestrictedContentCategory::LicensedGambling,
            ],
            ..Default::default()
        };
        query.user_features.followed_user_ids = vec![100, 200, 300];
        assert!(source.source(&query).await.unwrap().is_empty());

        query.user_features.followed_user_ids.push(500);
        assert_eq!(source.source(&query).await.unwrap().len(), 1);
    }
}
