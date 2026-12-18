use super::expire_or_warn;
use crate::clients::strato;
use crate::hydration::batch::{HydrationBatch, RawHydrationBatch};
use crate::hydration::sources::{
    error_expired, one_viewer_batch, source, Backends, Expired, Input, SourceFetch,
};
use crate::thrift_read::read_fields;
use std::sync::Arc;
use thrift::protocol::{TInputProtocol, TType};
use xai_strato::strato_thrift::{strato_decode, MValProtocol, StratoRead};
use xai_strato::StratoGrpc;
use xai_x_rpc::retry::is_retryable_error;
#[cfg(test)]
use {crate::hydration::sources::InMemoryCall, std::collections::HashMap};

const TFE_TOP_COUNTRY_COLUMN: &str = "about_this_account/tfe_top_country.User";

impl SourceFetch for source::ViewerCountry {
    const DECIDES_EXISTENCE: bool = false;
    type Key = u64;
    type Reply = RawHydrationBatch<Arc<str>>;

    async fn fetch(backends: &Backends, input: &Input<'_>) -> Result<Self::Reply, Expired> {
        let Some(viewer_id) = input.viewer_id else {
            return Ok(HydrationBatch::default());
        };
        let country = backends
            .stratoserver_hedge
            .run_unary(
                input.label,
                |error: &anyhow::Error| is_retryable_error(error.as_ref()),
                error_expired,
                || tfe_top_country(&backends.strato, viewer_id),
            )
            .await;
        let country = expire_or_warn(country, "tfe_top_country")?;
        Ok(one_viewer_batch(
            viewer_id,
            country.ok_or(()).map(|c| c.map(Arc::from)),
        ))
    }

    #[cfg(test)]
    type World = HashMap<u64, Arc<str>>;

    #[cfg(test)]
    fn in_memory(world: &Self::World, input: &Input<'_>, call: &InMemoryCall<'_>) -> Self::Reply {
        call.keyed(input.viewer_id.as_slice(), world)
    }
}

async fn tfe_top_country(grpc: &StratoGrpc, user_id: u64) -> anyhow::Result<Option<String>> {
    let key = xai_strato::encode(&(user_id.cast_signed(), ()));
    let bytes = strato::fetch(grpc, TFE_TOP_COUNTRY_COLUMN, key).await?;
    Ok(strato::row(strato_decode::<UserTfeTopCountry>(&bytes)?)?
        .and_then(|row| row.weighted_top_country))
}

#[derive(Debug, Default, PartialEq)]
struct UserTfeTopCountry {
    weighted_top_country: Option<String>,
}

const WEIGHTED_TOP_COUNTRY: i16 = 2;
const COUNTRY_ID: i16 = 1;

impl StratoRead for UserTfeTopCountry {
    fn read(i_prot: &mut MValProtocol<'_>) -> thrift::Result<Self> {
        let mut weighted_top_country = None;
        read_fields(i_prot, |i_prot, field| {
            if field.id != Some(WEIGHTED_TOP_COUNTRY) || field.field_type != TType::Struct {
                return Ok(false);
            }
            read_fields(i_prot, |i_prot, field| {
                if field.id != Some(COUNTRY_ID) || field.field_type != TType::String {
                    return Ok(false);
                }
                weighted_top_country = Some(i_prot.read_string()?);
                Ok(true)
            })?;
            Ok(true)
        })?;
        Ok(Self {
            weighted_top_country,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clients::strato::answer::Thrift::{Bool, Str, Struct, I64};
    use crate::hydration::sources::{control, InMemorySources, Source};
    use crate::hydration::test_harness::{executor, VIEWER};
    use crate::rules::SafetyLevel;
    use crate::scenario::{raw, InRequestOrder};
    use std::io::Cursor;
    use xai_core_entities::entities::ConversationControlArm;

    fn decode_row(details: &[(i16, &str)]) -> UserTfeTopCountry {
        let details = details.iter().map(|&(id, country_id)| {
            let country = Struct(vec![(1, Str(country_id.to_owned())), (2, Bool(true))]);
            (id, country)
        });
        let fields = [(1, I64(7))]
            .into_iter()
            .chain(details)
            .chain([(5, I64(1))]);
        let bytes = Struct(fields.collect()).bytes();
        UserTfeTopCountry::read(&mut MValProtocol::new(Cursor::new(&bytes[..]), false)).unwrap()
    }

    #[test]
    fn decodes_only_the_weighted_top_country() {
        let full = decode_row(&[(3, "FR"), (2, "nz"), (4, "DE")]);
        assert_eq!(full.weighted_top_country.as_deref(), Some("nz"));
        assert_eq!(decode_row(&[(3, "FR")]), UserTfeTopCountry::default());
    }

    #[tokio::test]
    async fn one_country_lookup_reaches_every_co_tweet_that_needs_it() {
        use ConversationControlArm::Co;
        let raw = [raw(1, None), raw(2, None)];
        let world = |countries: &[&str]| {
            InMemorySources::default()
                .tweet(1, 10)
                .tweet(2, 10)
                .authors(&[10])
                .control(1, control(Co, 30, countries))
                .control(2, control(Co, 30, countries))
                .country(VIEWER, "us")
        };
        let country = |hydrated: &InRequestOrder| {
            hydrated
                .candidates
                .iter()
                .map(|c| {
                    c.post
                        .conversation_control
                        .as_ref()
                        .and_then(|features| features.viewer_country.as_deref())
                        .map(str::to_owned)
                })
                .collect::<Vec<_>>()
        };

        let listed = world(&["us"]);
        let scenario = executor(listed, SafetyLevel::TimelineHomeHydration, Some(VIEWER));
        let listed = scenario.sources();
        let hydrated = scenario.hydrate(&raw).await;
        assert_eq!(listed.keys(Source::ViewerCountry), [vec![VIEWER]]);
        assert_eq!(
            country(&hydrated),
            [Some("us".to_owned()), Some("us".to_owned())]
        );

        for (sources, viewer_id) in [(world(&[]), Some(VIEWER)), (world(&["us"]), None)] {
            let scenario = executor(sources, SafetyLevel::TimelineHomeHydration, viewer_id);
            let sources = scenario.sources();
            let hydrated = scenario.hydrate(&raw).await;
            assert!(sources.keys(Source::ViewerCountry).is_empty());
            assert_eq!(country(&hydrated), [None, None]);
        }
    }
}
