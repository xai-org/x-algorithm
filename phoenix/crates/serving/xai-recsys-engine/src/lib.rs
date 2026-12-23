// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 X.AI Corp.
pub mod adler32;
#[cfg(target_os = "linux")]
pub mod checkpoint_gateway;
pub mod checkpoint_policy;
#[cfg(target_os = "linux")]
pub mod checkpoint_proxy;
#[cfg(target_os = "linux")]
pub mod checkpoint_proxy_metrics;
pub mod checkpoint_store;
pub mod r#const;
#[cfg(target_os = "linux")]
pub mod copy;
pub mod copy_manifest;
pub mod copy_port_client;
pub mod emb_table;
pub mod emb_table_o2;
pub mod grpc_util;
pub mod host_buffer;
#[cfg(target_os = "linux")]
pub mod ibverbs_util;
pub mod mem_util;
pub mod multimodal_retrieval;
pub mod ocdbt_index;
pub mod proto_parser;
pub mod request_metrics;
pub mod request_queue;
pub mod sid_client;
pub mod storage_util;
pub mod tls;
pub mod util;

pub mod python;

pub use xai_recsys_grpc_middleware::admission;
pub use xai_recsys_grpc_middleware::compression as grpc_compression;
pub use xai_recsys_grpc_middleware::latency as grpc_server_latency;
