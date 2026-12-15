#![cfg_attr(not(test), deny(clippy::allow_attributes))]
#![deny(
    clippy::allow_attributes_without_reason,
    clippy::await_holding_lock,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::clone_on_ref_ptr,
    clippy::dbg_macro,
    clippy::exit,
    clippy::expect_used,
    clippy::format_push_string,
    clippy::get_unwrap,
    clippy::indexing_slicing,
    clippy::large_futures,
    clippy::let_underscore_must_use,
    clippy::mem_forget,
    clippy::needless_pass_by_value,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::print_stderr,
    clippy::print_stdout,
    clippy::ref_option,
    clippy::string_slice,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unused_self,
    clippy::unwrap_in_result,
    clippy::unwrap_used,
    clippy::wildcard_enum_match_arm
)]
#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::dbg_macro,
        clippy::expect_used,
        clippy::get_unwrap,
        clippy::indexing_slicing,
        clippy::panic,
        clippy::panic_in_result_fn,
        clippy::print_stderr,
        clippy::print_stdout,
        clippy::unreachable,
        clippy::unwrap_in_result,
        clippy::unwrap_used,
        reason = "fixtures may panic and cast freely"
    )
)]

mod connect;
mod consistency;
mod decode;
mod dragonfly;
mod encoded;
mod metrics;
mod probe;
mod remote;
mod response;
mod source;
mod strato_warm;
pub mod testing;

pub use connect::{ConnectError, LabelClients, LabelSourceConfig, S2sPaths};
pub use dragonfly::{LabelCacheInvalidator, LabelCachePolicy, RampSwitches, ServingMode};
pub use remote::{DEFAULT_OUTAGE_MANHATTAN_KEYS_PER_SEC, FailureKind, LookupError, WarmFetcher};
pub use response::{AccountedMismatch, GetSafetyLabelsBatch, dedup_tweet_ids};
pub use source::{LabelResults, SafetyLabelSource};
pub use strato_warm::StratoWarmFetcher;

#[cfg(test)]
mod proptest;
