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

mod presence;
#[cfg(test)]
mod proptests;
mod thrift_client;

#[doc(hidden)]
pub use presence::{__macro_support, PresenceValue};
pub use presence::{
    LabelPresenceSpec, LabelSchema, LabelSet, Presence, PresenceBatch, PresenceById,
    RawPresenceBatch,
};
pub use thrift_client::{
    InMemoryTweetSafetyLabelClient, MockTweetSafetyLabelClient, ProdTweetSafetyLabelClient,
    SafetyLabelsBatch, TweetSafetyLabelClient, TweetSafetyLabelClientExt,
};
pub use xai_safety_label_store::{
    SafetyLabelFailure, SafetyLabelType, proto_to_safety_label, proto_to_safety_label_map,
};
