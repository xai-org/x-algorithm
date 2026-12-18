use super::{error_expired, Expired};
use tracing::warn;

mod articles;
mod communities;
pub(super) mod trusted_friends;
pub(super) mod user_devices;
pub(super) mod user_location;
mod viewer_country;

pub(crate) use communities::CommunityPost;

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
