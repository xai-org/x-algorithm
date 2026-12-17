use crate::candidate_pipeline::for_you_candidate_pipeline::ForYouCandidatePipeline;
use crate::models::query::ScoredPostsQuery;
use crate::params;
use crate::server::QueryBuilder;
use crate::util::feed_log;
use crate::util::heads_card;
use crate::util::under_the_hood;
use crate::util::urt;
use std::sync::Arc;
use tonic::Status;
use xai_candidate_pipeline::candidate_pipeline::CandidatePipeline;
use xai_candidate_pipeline::component_library::clients::JetfuelClient;
use xai_home_mixer_proto::{feed_item, FeedItem, PipelineTrace};

pub(crate) struct ForYouFeedOutput {
    pub items: Vec<FeedItem>,
    pub pipeline_trace: Option<PipelineTrace>,
}

pub struct ForYouFeedServer {
    pub(crate) query_builder: QueryBuilder,
    pipeline: ForYouCandidatePipeline,
    jetfuel_client: Arc<dyn JetfuelClient>,
}

impl ForYouFeedServer {
    pub fn new(
        query_builder: QueryBuilder,
        pipeline: ForYouCandidatePipeline,
        jetfuel_client: Arc<dyn JetfuelClient>,
    ) -> Self {
        Self {
            query_builder,
            pipeline,
            jetfuel_client,
        }
    }

    pub(crate) async fn get_for_you_feed(
        &self,
        query: ScoredPostsQuery,
    ) -> Result<ForYouFeedOutput, Status> {
        if params::TEST_USER_IDS.contains(&query.user_id) {
            return Ok(ForYouFeedOutput {
                items: vec![],
                pipeline_trace: None,
            });
        }

        let (result, trace) = self.pipeline.execute_traced(query).await;
        feed_log::log_feed_response(&result);

        let show_frame = result.query.params.get(params::EnableUnderTheHoodFrame)
            && result.query.params.get(params::EnableUnderTheHood)
            && (!result.query.params.get(params::EnableUnderTheHoodSetting)
                || result.query.under_the_hood_setting_enabled)
            && !result.query.under_the_hood_trace_limited
            && under_the_hood::is_viewer_visible_request(&result.query);
        let rendered = if show_frame || result.query.is_under_the_hood_request {
            trace.as_ref().map(under_the_hood::pipeline_trace)
        } else {
            None
        };
        let mut items = result.selected_candidates;
        let trace_frame = async {
            let trace = rendered.as_ref().filter(|_| show_frame)?;
            under_the_hood::trace_frame(self.jetfuel_client.as_ref(), &result.query, trace).await
        };
        let heads_cards = async {
            if heads_card::shows(&result.query) {
                heads_card::add_cards(self.jetfuel_client.as_ref(), &result.query, &mut items)
                    .await;
            }
        };
        let (trace_frame, ()) = tokio::join!(trace_frame, heads_cards);
        if let Some(frame) = trace_frame {
            items.insert(
                0,
                FeedItem {
                    position: 0,
                    item: Some(feed_item::Item::Frame(frame)),
                },
            );
        }

        Ok(ForYouFeedOutput {
            pipeline_trace: rendered.filter(|_| result.query.is_under_the_hood_request),
            items,
        })
    }

    pub(crate) async fn get_for_you_feed_urt(
        &self,
        query: ScoredPostsQuery,
    ) -> Result<Vec<u8>, Status> {
        feed_log::log_feed_request(&query);

        let cursor = query.cursor.clone();
        let request_context = query.request_context.clone();
        let client_app_id = query.client_app_id;
        let viewer_id = query.user_id;
        let language_code = query.language_code.clone();
        let country_code = query.country_code.clone();
        let request_type = query.request_type;
        let request_id = query.request_id;
        let entry_id_nonce = query
            .params
            .get(params::EnableEntryIdRandomHash)
            .then_some(query.request_id);
        let video_carousel_header_icon = query.params.get(params::EnableVideoCarouselHeaderIcon);
        let video_carousel_see_less_often =
            query.params.get(params::EnableVideoCarouselSeeLessOften);

        let output = self.get_for_you_feed(query).await?;

        let timeline_response = urt::make_urt_timeline(
            &output.items,
            cursor.as_ref(),
            &request_context,
            client_app_id,
            viewer_id,
            &language_code,
            if country_code.is_empty() {
                None
            } else {
                Some(&country_code)
            },
            entry_id_nonce,
            request_type,
            request_id,
            video_carousel_header_icon,
            video_carousel_see_less_often,
        );

        xai_urt_thrift::serialize_binary(&timeline_response)
            .map_err(|e| Status::internal(format!("failed to serialize URT: {e}")))
    }
}
