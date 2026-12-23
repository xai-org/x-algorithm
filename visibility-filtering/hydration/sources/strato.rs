use super::{error_expired, run_chunks, Backends, BatchAttempt, Expired};
use crate::clients::hedge::{HedgeLabel, NotFoundPolicy};
use crate::hydration::batch::RawHydrationBatch;
use std::borrow::Cow;
use std::collections::HashMap;
use std::future::Future;
use tracing::warn;
use xai_strato::StratoGrpc;

mod articles;
mod communities;
pub(super) mod trusted_friends;
pub(super) mod user_devices;
pub(super) mod user_location;
mod viewer_country;

pub(crate) use communities::CommunityPost;

pub(crate) const STRATOSERVER_MAX_BATCH_SIZE: usize = 250;

fn expire_or_warn<T>(result: anyhow::Result<T>, context: &str) -> Result<Option<T>, Expired> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error_expired(&error) => Err(Expired),
        Err(error) => {
            warn!(%error, "{context} lookup failed");
            Ok(None)
        }
    }
}

pub(super) trait StratoKey: Sized {
    fn keys(chunk: &[Self]) -> Cow<'_, [u64]>;
}

impl StratoKey for u64 {
    fn keys(chunk: &[Self]) -> Cow<'_, [u64]> {
        Cow::Borrowed(chunk)
    }
}

impl StratoKey for CommunityPost {
    fn keys(chunk: &[Self]) -> Cow<'_, [u64]> {
        Cow::Owned(chunk.iter().map(|post| post.tweet_id).collect())
    }
}

pub(super) async fn hedge_strato_batch<'a, I, V, Fut>(
    backends: &'a Backends,
    label: HedgeLabel,
    items: &'a [I],
    calls_per_item: usize,
    fetch: impl Fn(&'a StratoGrpc, &'a [I]) -> Fut,
) -> Result<RawHydrationBatch<V>, Expired>
where
    I: StratoKey,
    Fut: Future<Output = HashMap<u64, anyhow::Result<Option<V>>>>,
{
    run_chunks(
        items,
        (STRATOSERVER_MAX_BATCH_SIZE / calls_per_item.max(1)).max(1),
        |chunk| {
            let fetch = &fetch;
            async move {
                let keys = I::keys(chunk);
                backends
                    .stratoserver_hedge
                    .run_batch(label, &keys, NotFoundPolicy::Complete, || async {
                        let rows = fetch(&backends.strato, chunk).await;
                        BatchAttempt::from_results(keys.iter().copied(), rows)
                    })
                    .await
            }
        },
    )
    .await
}
