# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import os


KAFKA_CLUSTER: str = os.environ.get("XREX_KAFKA_CLUSTER", "phoenix")

KAFKA_RUST_BOOTSTRAP: str = os.environ.get("XREX_KAFKA_RUST_BOOTSTRAP", "phoenix")

KAFKA_DISPATCHER_HOST_TEMPLATE: str = os.environ.get("XREX_KAFKA_DISPATCHER_HOST_TEMPLATE", "")

OTEL_ENDPOINT: str = os.environ.get("XREX_OTEL_ENDPOINT", "")

RANKING_KAFKA_TOPIC: str = os.environ.get("XREX_RANKING_KAFKA_TOPIC", "recsys_ranking_training")
RANKING_RUST_KAFKA_TOPIC: str = os.environ.get(
    "XREX_RANKING_RUST_KAFKA_TOPIC", "recsys_ranking_training"
)
RANKING_DISPATCHER_KAFKA_TOPIC: str = os.environ.get(
    "XREX_RANKING_DISPATCHER_KAFKA_TOPIC", "recsys_ranking_training"
)

RETRIEVAL_KAFKA_TOPIC: str = os.environ.get(
    "XREX_RETRIEVAL_KAFKA_TOPIC", "recsys_retrieval_training"
)
RETRIEVAL_RUST_KAFKA_TOPIC: str = os.environ.get(
    "XREX_RETRIEVAL_RUST_KAFKA_TOPIC", "recsys_retrieval_training"
)
HOME_RETRIEVAL_RUST_KAFKA_TOPIC: str = os.environ.get(
    "XREX_HOME_RETRIEVAL_RUST_KAFKA_TOPIC", "recsys_retrieval_training"
)

KAFKA_BOOTSTRAP_SERVERS: str = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "")
KAFKA_SASL_USERNAME: str = os.environ.get("KAFKA_SASL_USERNAME", "")


RANKING_DUMP_PATH: str = os.environ.get("XREX_RANKING_DUMP_PATH", "/path/to/offline_kafka_dump")
RETRIEVAL_DUMP_PATH: str = os.environ.get("XREX_RETRIEVAL_DUMP_PATH", "/path/to/offline_kafka_dump")

SID_GLOBAL_IDS_SNAPSHOT: str = os.environ.get("XREX_SID_GLOBAL_IDS_SNAPSHOT", "")
SID_VIDEO_GLOBAL_IDS_SNAPSHOT: str = os.environ.get("XREX_SID_VIDEO_GLOBAL_IDS_SNAPSHOT", "")

SID_DECODER_PATH: str = os.environ.get("XREX_SID_DECODER_PATH", "")


OBJECT_STORE_ENDPOINT: str = os.environ.get(
    "XREX_OBJECT_STORE_ENDPOINT", "http://object-store.example.invalid"
)
OBJECT_STORE_CREDENTIALS_DIR: str = os.environ.get(
    "XREX_OBJECT_STORE_CREDENTIALS_DIR", ".credentials/object_store"
)

DATASET_OBJECT_STORE_ENDPOINT: str = os.environ.get(
    "XREX_DATASET_OBJECT_STORE_ENDPOINT", "http://object-store.example.invalid"
)

CHECKPOINT_OBJECT_STORE_ENDPOINT: str = os.environ.get(
    "XREX_CHECKPOINT_OBJECT_STORE_ENDPOINT", "http://object-store.example.invalid"
)
ICEBERG_CATALOGS: str = os.environ.get("XREX_ICEBERG_CATALOGS", "")
GCS_CREDENTIALS_DIR: str = os.environ.get("XREX_GCS_CREDENTIALS_DIR", ".credentials/gcs")

GCS_MIRROR_BUCKET: str = os.environ.get("XREX_GCS_MIRROR_BUCKET", "")
GCS_MIRROR_PREFIX: str = os.environ.get("GCS_PREFIX", "")

O2_ENV_PREFIX: str = os.environ.get("XREX_O2_ENV_PREFIX", "")

PHOENIX_INDEX_BASE: str = os.environ.get("PHOENIX_INDEX_BASE", "phoenix_index")

AI_VIDEO_MODEL_DIR: str = os.environ.get("XREX_AI_VIDEO_MODEL_DIR", "ai_video_model")

ADS_INDEX_URI: str = os.environ.get("ADS_INDEX_URI", "")
DPA_INDEX_URI: str = os.environ.get("DPA_INDEX_URI", "")


AOT_CACHE_DIR: str = os.environ.get("XREX_AOT_CACHE_DIR", "")

HISTORY_URL_EMBEDDING_XDS_BOOTSTRAP: str = os.environ.get(
    "XREX_HISTORY_URL_EMBEDDING_XDS_BOOTSTRAP", ""
)


REPL_SOCKET_PATH: str = os.environ.get("XREX_REPL_SOCKET", "/tmp/driver.sock")


CLICKHOUSE_HOST: str = os.environ.get("XREX_CLICKHOUSE_HOST", "")

CLICKHOUSE_USER: str = os.environ.get("RL2_CLICKHOUSE_USERNAME_V2", "")

CLICKHOUSE_RUN_URL: str = os.environ.get("XREX_CLICKHOUSE_RUN_URL", "")


RUN_TRACKER_URL: str = os.environ.get("XAI_RUN_TRACKER_URL", "")
CHECKPOINT_PATH_PREFIX: str = os.environ.get("XAI_CHECKPOINT_PATH_PREFIX", "")


ROCE_FABRIC_CLOUD: str = os.environ.get("XREX_ROCE_FABRIC_CLOUD", "")


RETRIEVAL_DATASET_PATHS: dict[str, tuple[str, str | None]] = {}
