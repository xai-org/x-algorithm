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

use std::time::Duration;

use clap::Parser;
use tokio::sync::watch;
use tokio::time::Instant;
use tracing::warn;
use xai_grpc_compression::GrpcZstdLayer;
use xai_safety_label_store_proto as sls_pb;
use xai_safety_label_store_service::config::{store_config, Args, SERVICE_NAME};
use xai_safety_label_store_service::probe;
use xai_safety_label_store_service::server::SafetyLabelStoreServer;
use xai_visibility_common::client_rpc::{
    HTTP2_INITIAL_CONNECTION_WINDOW_SIZE, HTTP2_INITIAL_STREAM_WINDOW_SIZE,
};
use xai_x_service_builder::{TlsMode, XServiceBuilder};

const DRAIN_BUDGET: Duration = Duration::from_secs(5);

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    if std::env::args_os().nth(1).is_some_and(|arg| arg == "probe") {
        return probe::run(probe::ProbeArgs::parse_from(std::env::args_os().skip(1))).await;
    }
    let args = Args::parse();
    let (drain_tx, drain_deadline) = watch::channel(None);
    let service = XServiceBuilder::new(SERVICE_NAME)
        .grpc_port(args.grpc_port)
        .metrics_port(args.metrics_port)
        .datacenter(&args.datacenter)
        .otel_endpoint(&args.otel_endpoint);
    let config = store_config(args, drain_deadline)?;
    service
        .with_tls(TlsMode::server_mtls_from_env()?)
        .with_initial_stream_window_size(HTTP2_INITIAL_STREAM_WINDOW_SIZE)
        .with_initial_connection_window_size(HTTP2_INITIAL_CONNECTION_WINDOW_SIZE)
        .with_http2_adaptive_window(false)
        .with_reflection(sls_pb::FILE_DESCRIPTOR_SET)
        .with_layer(GrpcZstdLayer)
        .http_routes(xai_profiling::profiling_router())
        .with_drain_fn(move || async move {
            let deadline = Instant::now() + DRAIN_BUDGET;
            drain_tx.send_replace(Some(deadline));
            if tokio::time::timeout_at(deadline, drain_tx.closed())
                .await
                .is_err()
            {
                warn!(
                    budget_secs = DRAIN_BUDGET.as_secs(),
                    "L1 invalidator did not stop in time"
                );
            }
        })
        .run::<SafetyLabelStoreServer>(config)
        .await
}
