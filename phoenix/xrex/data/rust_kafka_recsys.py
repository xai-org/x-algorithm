# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import zip_longest
from typing import Iterator

import pyarrow as pa

from xai_configlib import configclass
from xrex import settings
from xrex.data import rust_ext
from xrex.data.parquet_recsys import DataPosition, load_global_ids_from_parquet_file
from xrex.data.recsys import iceberg_layout
from xrex.data.recsys import teacher_ad_table as teacher_ad
from xrex.data.recsys.recsys_batch import RecsysFeaturesBatch
from xrex.data.streaming.kafkaconsumer import ConsumerMode, _check_reset_sentinel
from xrex.data.streaming.kafkaloader import (
    PhoenixKafkaDataset,
    _rearm_catchup_request,
    _take_catchup_request,
    auto_detect_auth,
    platform_ca_bundle_path,
    system_ca_bundle_path,
)

rank_logger = logging.getLogger("rank")

_SIZED_COLUMNS = ("actionNameMultiHotSeqSeq", "continuousActionValuesSeqSeq")


_mixed_batches_skipped = [0]
_mixed_batches_lock = threading.Lock()


class MixedLayoutBatch(ValueError):
    pass


_QSIZE_LOG_INTERVAL_SECS = 1.0


@configclass
class RustKafkaDataset(PhoenixKafkaDataset):
    reader_count: int | None = None
    """Kafka readers: None selects automatically; zero forces local readers."""
    reader_port: int = 19200
    """First source-reader port on each host."""
    max_redistribution_bytes: int = 256 << 20
    """Maximum encoded size of one redistributed Arrow batch."""
    kafka_column_whitelist: bool = True
    """Give the reader the columns ``kafka_to_training_batch`` keeps, so it drops the rest before
    batching and redistribution; False carries every upstream column to conversion."""

    iceberg_table: str | None = None
    """Read the topic from its Iceberg dump table instead of the brokers: ``catalog.namespace.table``,
    a table the Kafka Iceberg dumps write with one Kafka partition per file
    (``prod/recsys/kafka-iceberg-dump``), in a catalog of ``settings.ICEBERG_CATALOGS``. Readers,
    redistribution, batching and the per-partition offsets a checkpoint keeps are the Kafka path's:
    a partition is read in offset order, a resume continues at its checkpointed offset, and a fresh
    start takes the table's first offset (``auto_offset_reset="earliest"``) or only what later
    commits bring (``"latest"``, ``reset_to_latest``). Records arrive a commit at a time. No broker
    is asked for the partition count, so set ``num_kafka_partitions``. Sampling, drop mode and
    ``seek_to_timestamp_ms`` are refused: they would thin or seek a topic, not a table. A table
    stores fixed-size lists as lists and a column the records lack as nulls; every batch is put
    back in the messages' layout before it is converted (``iceberg_layout.dump_layout``)."""
    iceberg_refuse_mixed_batches: bool = False
    """What happens to a batch from the table whose records are not of one layout (a producer changed a list length;
    see ``_check_one_layout``). False skips the batch, counts it and trains on: the reader already drops the odd
    records one by one, so this is the one batch in which the old and the new layout meet, and a resume would only
    read it again. True ends the run there, as the Kafka reader ends on messages whose schemas do not merge."""
    iceberg_poll_secs: float = 30.0
    """How often the table is listed for new commits."""

    queue_size: int = 1000
    """Rust reader channel capacity in decoded RecordBatches; a hint, since the reader enforces a
    per-partition floor."""

    num_converter_threads: int = 1
    """Threads running ``kafka_to_training_batch`` on the reader's Arrow batches. The consumer
    thread keeps pulling and logging; results are enqueued in reader order. Conversion is
    numpy-bound and releases the GIL, so a second thread nearly doubles rows/s per rank."""

    max_partition_fetch_bytes: int = 50 << 20
    """librdkafka ``max.partition.fetch.bytes``; the default matches the Rust reader's. Lower it for
    wide records when seeking into a backlog."""

    keep_per_factor: float = 1.0
    """DDA sampling numerator: keep ``keep_per_factor`` of every ``sampling_factor`` messages,
    evenly spread. At 1 the kept set matches the Python consumer's
    ``count % sampling_factor == 0`` rule. A fractional value thins at that rate; with
    ``sampling_factor=1`` it is the keep rate (``0.37`` keeps 37%)."""

    drop_catchup_window_secs: float = 7200.0
    """Target time (seconds) to clear the staleness backlog once drop mode engages. The
    per-partition keep rate is derived from the observed drain rate to hit this window."""

    drop_min_staleness_secs: float = 10.0
    """Lower edge of the deadband (seconds): messages at or below this staleness are never
    dropped. Drop allowance fades to zero approaching it, so the keep rate eases back to 1.0."""

    drop_staleness_band_secs: float = 30.0
    """Width (seconds) of the band above the deadband over which drop allowance ramps 0→1
    (smoothstep), so a job that cannot keep up settles in the band instead of oscillating
    across a hard threshold. ``0`` makes it a hard cutoff."""

    drop_min_keep_rate: float = 0.2
    """Floor on the keep fraction. A partition pinned here cannot catch up even at max drop;
    escalation is manual via ``POST /catchup-kafka`` or ``POST /reset-kafka`` (seek to latest)."""

    drop_update_window_secs: float = 30.0
    """How often (seconds) each partition re-estimates its drain rate and keep rate. 30 s spans
    many training steps so step burstiness averages out; larger is smoother but laggier."""

    python_otel_on_last_shard_only: bool = False
    """Start the Python OTel exporter only on the last shard, whose process reports the training
    metrics. Each Python export stalls its process for 1-3 s, and every other process waits for it.
    The other shards stop exporting ``recsys_kafka_queue_size``, which alerts join on per pod, and
    ``recsys_kafka_batch_processing_seconds``. The Rust reader's ``recsys_kafka_*`` series stay."""

    def ensure_partition_count(self) -> None:
        if self.iceberg_table is None:
            super().ensure_partition_count()
        else:
            self._check_iceberg_table()

    def _check_iceberg_table(self) -> None:
        table = self.iceberg_table
        problems = [
            problem
            for refused, problem in (
                (self.num_kafka_partitions is None, "set num_kafka_partitions: no broker is asked"),
                (
                    self.sampling_factor != 1 or self.keep_per_factor != 1.0,
                    "sampling_factor and keep_per_factor are not applied",
                ),
                (self.enable_drop_on_high_qps, "enable_drop_on_high_qps thins by staleness"),
                (self.seek_to_timestamp_ms is not None, "seek_to_timestamp_ms is not supported"),
                (self.is_eval, "an eval dataset is not supported"),
            )
            if refused
        ]
        if problems:
            raise ValueError(f"iceberg_table={table!r}: " + "; ".join(problems))

    def kafka_to_training_batch(
        self, batch: list[pa.RecordBatch], batch_size: int, shard_index: int = 0
    ) -> RecsysFeaturesBatch:
        if self.iceberg_table is not None:
            batch = [iceberg_layout.dump_layout(record_batch) for record_batch in batch]
            for record_batch in batch:
                self._check_one_layout(record_batch)
        return super().kafka_to_training_batch(batch, batch_size, shard_index)

    def _check_one_layout(self, record_batch: pa.RecordBatch) -> None:
        ragged = iceberg_layout.ragged_lengths(record_batch, list(_SIZED_COLUMNS))
        if not ragged:
            return
        found = "; ".join(
            f"{column} holds lists of "
            + ", then of ".join(f"{low} to {high}" for low, high in lengths)
            for column, lengths in ragged.items()
        )
        raise MixedLayoutBatch(
            f"iceberg_table={self.iceberg_table!r}: a batch of {record_batch.num_rows} records is not of one layout: "
            f"{found} (outermost lists first). A producer changed a list length and the table holds records of both "
            "layouts; as on Kafka, where such messages do not merge, they cannot be trained in one batch."
        )

    def _skip_mixed_batch(self, mixed: MixedLayoutBatch) -> None:
        if self.iceberg_refuse_mixed_batches:
            raise mixed
        with _mixed_batches_lock:
            skipped = _mixed_batches_skipped[0] = _mixed_batches_skipped[0] + 1
        if skipped & (skipped - 1) == 0:
            rank_logger.warning(
                "skipped %d batches of mixed layout so far; the last: %s", skipped, mixed
            )

    def _warn_ignored_inherited_fields(self) -> None:
        problems: list[tuple[str, object, str]] = []

        if self.consumer_mode is not ConsumerMode.PER_PARTITION:
            problems.append(
                (
                    "consumer_mode",
                    self.consumer_mode,
                    "the Rust path is PER_PARTITION-only by design "
                    "(static membership + assign + split_partition_queue); "
                    "LEGACY mode requires group-protocol rebalancing which "
                    "the Rust path explicitly avoids",
                )
            )

        if self.per_partition_poll is not True:
            problems.append(
                (
                    "per_partition_poll",
                    self.per_partition_poll,
                    "applies only to the Python LEGACY consumer mode; "
                    "the Rust path uses split_partition_queue + N tokio "
                    "tasks instead",
                )
            )

        _DROP_KNOB_REASON = (
            "the Rust drop mode is staleness-based and computes its own "
            "drop rate; use drop_catchup_window_secs / "
            "drop_min_staleness_secs / drop_min_keep_rate instead"
        )
        for field_name in (
            "partition_high_watermark_offset_lag",
            "partition_low_watermark_offset_lag",
            "drop_max_drop_rate",
            "drop_increasing_duration_secs",
        ):
            value = getattr(self, field_name)
            if value != getattr(PhoenixKafkaDataset, field_name):
                problems.append((field_name, value, _DROP_KNOB_REASON))

        if not problems:
            return
        lines = [f"  - {name}={value!r}  ({reason})" for name, value, reason in problems]
        rank_logger.warning(
            "RustKafkaDataset: the following inherited PhoenixKafkaDataset config "
            "fields were set to non-default values but the Rust path does not "
            "honor them — they will have no effect on this run:\n%s",
            "\n".join(lines),
        )

    def _async_kafka_consumer_arrow(
        self,
        example_queue: queue.Queue[tuple[RecsysFeaturesBatch, dict[int, int]] | Exception],
        batch_size: int,
        shard_index: int,
        num_shards: int,
        run_server: bool,
        stop_event: threading.Event | None = None,
        reset_event: threading.Event | None = None,
    ) -> None:
        del run_server

        reader_count = 0
        routed = self.reader_count != 0
        provider = None
        control_watcher: threading.Thread | None = None
        reload_thread: threading.Thread | None = None
        converters: ThreadPoolExecutor | None = None
        try:
            reader_count = self.redistribution_reader_count(num_shards)
            routed = bool(reader_count)
            rank_logger.info("[rust-kafka] Starting consumer thread")

            self._warn_ignored_inherited_fields()

            if self.num_kafka_partitions is None:
                raise ValueError(
                    "RustKafkaDataset requires num_kafka_partitions to be set. "
                    "In normal trainer use this is auto-discovered by "
                    "PhoenixKafkaDataset.ensure_partition_count() during trainer "
                    "init; if you are calling make() directly, either call "
                    "self.ensure_partition_count() first or set "
                    "num_kafka_partitions explicitly."
                )

            if self.num_global_negatives_per_example > 0:
                (
                    self.global_post_ids,
                    self.global_author_ids,
                    _,
                    self.global_post_sids,
                ) = load_global_ids_from_parquet_file(
                    self.global_ids_file_path,
                    read_post_sid=self.use_post_sid,
                    sid_num_levels=self.sid_num_levels,
                )

            reload_thread = self._start_global_ids_reload_thread(stop_event)

            RecordBatchProvider = rust_ext.load("xai_recsys_kafka_reader").RecordBatchProvider

            if self.iceberg_table is not None:
                self._check_iceberg_table()
                source = {
                    "bootstrap_servers": "",
                    "sasl_username": "",
                    "sasl_password": "",
                    "iceberg_table": self.iceberg_table,
                    "iceberg_catalogs": settings.ICEBERG_CATALOGS or None,
                    "iceberg_poll_secs": self.iceberg_poll_secs,
                    "iceberg_one_layout_columns": ",".join(_SIZED_COLUMNS),
                }
            else:
                auth = auto_detect_auth(
                    self.bootstrap_servers,
                    self.sasl_mechanism,
                    self.sasl_plain_username,
                )
                source = {
                    "bootstrap_servers": (
                        self._resolve_bootstrap_servers(auth)
                        if auth.mode == "mtls"
                        else self.bootstrap_servers
                    ),
                    "sasl_username": auth.sasl_username or self.sasl_plain_username,
                    "sasl_password": auth.sasl_password or "",
                    "security_protocol": "SSL" if auth.mode == "mtls" else "SASL_SSL",
                    "ssl_ca_location": (
                        auth.ca_path
                        if auth.mode != "mtls" or auth.ca_path
                        else (platform_ca_bundle_path() or system_ca_bundle_path())
                    ),
                    "ssl_certificate_location": auth.cert_path,
                    "ssl_key_location": auth.key_path,
                }

            required_columns: list[str] | None = None
            optional_columns: list[str] | None = None
            if self.kafka_column_whitelist and self.iceberg_table is None:
                required_columns, optional_columns = self.kafka_columns(
                    candidate_mm_column=True,
                    history_url_columns=self.history_url_embedding_dim > 0,
                )

            provider = RecordBatchProvider(
                topic=self.topic_name,
                group_id=self.group_id,
                batch_size=batch_size,
                num_shards=num_shards,
                shard_index=self._reader_rank if reader_count else shard_index,
                num_partitions=self.num_kafka_partitions,
                sasl_mechanism=self.sasl_mechanism,
                **source,
                auto_offset_reset=self.auto_offset_reset,
                max_partition_fetch_bytes=self.max_partition_fetch_bytes,
                queue_size=self.queue_size,
                reset_to_latest=self.reset_to_latest,
                seek_to_offsets=(None if self.reset_to_latest else self.seek_to_offset),
                seek_to_timestamp_ms=(None if self.reset_to_latest else self.seek_to_timestamp_ms),
                sampling_factor=self.sampling_factor,
                keep_per_factor=self.keep_per_factor,
                required_columns=required_columns,
                optional_columns=optional_columns,
                **(
                    {"kafka_timestamp_column": teacher_ad.RECORD_TIME_COLUMN}
                    if self.teacher_ad_emb_dim
                    else {}
                ),
                negative_downsample_rate=self.negative_downsample_rate,
                negative_downsample_positive_action_indices=(
                    self.negative_downsample_positive_action_indices
                ),
                expected_inner_list_widths=",".join(
                    f"{column}={width}"
                    for column, width in self.expected_inner_list_widths().items()
                ),
                enable_drop_on_high_qps=self.enable_drop_on_high_qps,
                drop_catchup_window_secs=self.drop_catchup_window_secs,
                drop_min_staleness_secs=self.drop_min_staleness_secs,
                drop_staleness_band_secs=self.drop_staleness_band_secs,
                drop_min_keep_rate=self.drop_min_keep_rate,
                drop_update_window_secs=self.drop_update_window_secs,
                otel_endpoint=(self.otel_endpoint if self.export_metrics else None),
                otel_export_interval_ms=self.metrics_export_interval_ms,
                worker_rank=shard_index,
                training_name=self.name,
                ranker_index=str(shard_index),
                **(
                    {
                        "reader_count": reader_count,
                        "reader_addresses": self._reader_addresses,
                        "redistribution_token": os.environ.get("XREX_KAFKA_REDISTRIBUTION_TOKEN"),
                        "max_redistribution_bytes": self.max_redistribution_bytes,
                    }
                    if reader_count
                    else {}
                ),
            )

            in_rebaseline = threading.Event()
            control_watcher = self._start_control_watcher(
                provider,
                stop_event,
                reset_event,
                in_rebaseline,
                close_on_stop=bool(reader_count),
            )

            rust_queue_cap = provider.queue_capacity()
            python_queue_cap = example_queue.maxsize
            last_qsize_log = time.monotonic()
            batches_since_log = 0
            last_offsets: dict[int, int] | None = None

            def enqueue(payload) -> bool:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        return False
                    try:
                        example_queue.put(payload, timeout=1.0)
                        return True
                    except queue.Full:
                        continue

            forwarded = 0
            forwarded_at_log = 0
            forward_error: list[Exception] = []
            in_flight: queue.Queue[tuple[Future[RecsysFeaturesBatch], dict[int, int]] | None]
            if self.num_converter_threads > 1:
                converters = ThreadPoolExecutor(
                    max_workers=self.num_converter_threads, thread_name_prefix="kafka-convert"
                )
                in_flight = queue.Queue(maxsize=self.num_converter_threads)

                def forward_results() -> None:
                    nonlocal forwarded
                    while True:
                        try:
                            item = in_flight.get(timeout=1.0)
                        except queue.Empty:
                            if stop_event is not None and stop_event.is_set():
                                return
                            continue
                        if item is None:
                            return
                        future, batch_offsets = item
                        try:
                            payload = (future.result(), batch_offsets)
                        except MixedLayoutBatch as mixed:
                            try:
                                self._skip_mixed_batch(mixed)
                            except MixedLayoutBatch as refused:
                                forward_error.append(refused)
                                enqueue(refused)
                                return
                            continue
                        except Exception as error:
                            forward_error.append(error)
                            enqueue(error)
                            return
                        if not enqueue(payload):
                            return
                        forwarded += 1

                forwarder = threading.Thread(
                    target=forward_results, name="kafka-forward", daemon=True
                )
                forwarder.start()

            def hand_off(item) -> bool:
                while True:
                    if forward_error:
                        raise forward_error[0]
                    if stop_event is not None and stop_event.is_set():
                        return False
                    try:
                        in_flight.put(item, timeout=1.0)
                        return True
                    except queue.Full:
                        continue

            for record_batch, offsets in provider:
                if stop_event is not None and stop_event.is_set():
                    break
                if record_batch.num_rows == 0:
                    continue

                if converters is None:
                    try:
                        example = self.kafka_to_training_batch(
                            [record_batch], batch_size, shard_index
                        )
                    except MixedLayoutBatch as mixed:
                        self._skip_mixed_batch(mixed)
                        continue
                    if not enqueue((example, offsets)):
                        return
                    batches_since_log += 1
                else:
                    future = converters.submit(
                        self.kafka_to_training_batch, [record_batch], batch_size, shard_index
                    )
                    if not hand_off((future, offsets)):
                        return

                now = time.monotonic()
                if now - last_qsize_log >= _QSIZE_LOG_INTERVAL_SECS:
                    elapsed = now - last_qsize_log
                    if converters is not None:
                        batches_since_log = forwarded - forwarded_at_log
                        forwarded_at_log = forwarded
                    batches_per_s = batches_since_log / elapsed if elapsed > 0 else 0.0
                    rows_per_s = batches_per_s * batch_size
                    if in_rebaseline.is_set():
                        in_rebaseline.clear()
                        last_offsets = None
                    if last_offsets is not None and elapsed > 0:
                        in_msgs_per_s = (
                            sum(
                                off - last_offsets[p]
                                for p, off in offsets.items()
                                if p in last_offsets
                            )
                            / elapsed
                        )
                    else:
                        in_msgs_per_s = 0.0
                    last_offsets = offsets
                    last_qsize_log = now
                    batches_since_log = 0
                    line = (
                        f"rust_channel.qsize()={provider.queue_depth()}/{rust_queue_cap} "
                        f"| example_queue.qsize()={example_queue.qsize()}/{python_queue_cap} "
                        + (f"| in={in_msgs_per_s:.0f} msg/s " if not reader_count else "")
                        + f"| out={batches_per_s:.1f} batch/s ({rows_per_s:.0f} rows/s)"
                    )
                    drop_status = provider.drop_mode_status()
                    if drop_status is not None:
                        line += f" | {drop_status}"
                    rank_logger.info("%s", line)
            if converters is not None:
                if not hand_off(None):
                    return
                forwarder.join()
                if forward_error:
                    raise forward_error[0]
            if reader_count and not (stop_event is not None and stop_event.is_set()):
                raise RuntimeError("Redistributed Kafka reader ended unexpectedly")
        except Exception as error:
            if routed and stop_event is not None and stop_event.is_set():
                return
            if routed:
                while stop_event is None or not stop_event.is_set():
                    try:
                        example_queue.put(error, timeout=1.0)
                        break
                    except queue.Full:
                        continue
            raise
        finally:
            if converters is not None:
                converters.shutdown(wait=False, cancel_futures=True)
            if routed:
                if stop_event is not None:
                    stop_event.set()
                if provider is not None:
                    provider.close()
            if control_watcher is not None:
                control_watcher.join(timeout=2.0)
            if reload_thread is not None:
                reload_thread.join(timeout=5.0)

    def _start_global_ids_reload_thread(
        self, stop_event: threading.Event | None
    ) -> threading.Thread | None:
        if (
            self.num_global_negatives_per_example <= 0
            or self.global_ids_reload_interval_seconds <= 0
        ):
            return None

        interval = self.global_ids_reload_interval_seconds

        def reload_loop() -> None:
            last_reload_time = time.time()
            while not (stop_event is not None and stop_event.is_set()):
                try:
                    if time.time() - last_reload_time >= interval:
                        rank_logger.info("Start to reload global ids...")
                        new_post_ids, new_author_ids, _, new_post_sids = (
                            load_global_ids_from_parquet_file(
                                self.global_ids_file_path,
                                read_post_sid=self.use_post_sid,
                                sid_num_levels=self.sid_num_levels,
                            )
                        )
                        if new_post_ids is not None and new_author_ids is not None:
                            self.global_post_ids = new_post_ids
                            self.global_author_ids = new_author_ids
                            self.global_post_sids = new_post_sids
                            last_reload_time = time.time()
                        else:
                            rank_logger.warning(
                                "Failed to reload global ids, keeping existing values"
                            )
                    if stop_event is not None:
                        stop_event.wait(timeout=max(1.0, interval / 2))
                    else:
                        time.sleep(max(1.0, interval / 2))
                except Exception as e:
                    rank_logger.error(f"Error in global ids reload task: {e}")
                    if stop_event is not None:
                        stop_event.wait(timeout=max(1.0, interval / 2))
                    else:
                        time.sleep(max(1.0, interval / 2))

        thread = threading.Thread(
            target=reload_loop, name="rust-kafka-global-ids-reload", daemon=True
        )
        thread.start()
        return thread

    def _start_control_watcher(
        self,
        provider,
        stop_event: threading.Event | None,
        reset_event: threading.Event | None,
        in_rebaseline: threading.Event | None = None,
        *,
        close_on_stop: bool = False,
    ) -> threading.Thread | None:
        def watcher() -> None:
            last_reset_ts = time.time()
            while not (stop_event is not None and stop_event.is_set()):
                if reset_event is not None:
                    http_hit = reset_event.wait(timeout=1.0)
                    if http_hit:
                        reset_event.clear()
                else:
                    http_hit = False
                    time.sleep(1.0)
                catchup_request = _take_catchup_request()
                if catchup_request is not None:
                    catchup_generation, catchup_window_secs = catchup_request
                    try:
                        deadline_epoch_secs = provider.request_catchup(catchup_window_secs)
                        rank_logger.info(
                            "RustKafkaDataset: live catch-up via HTTP endpoint — "
                            "temporarily engaging drop mode with T=%.0fs "
                            "(request expires at epoch %.0f)",
                            catchup_window_secs,
                            deadline_epoch_secs,
                        )
                    except Exception as e:
                        _rearm_catchup_request(catchup_generation)
                        rank_logger.error(
                            "Failed to forward live catch-up request to Rust "
                            "reader (will retry next tick): %s",
                            e,
                        )
                sentinel_mtime = _check_reset_sentinel(last_reset_ts)
                if sentinel_mtime is not None:
                    last_reset_ts = sentinel_mtime
                if not http_hit and sentinel_mtime is None:
                    continue
                trigger = "HTTP endpoint" if http_hit else "sentinel file"
                rank_logger.info(
                    "RustKafkaDataset: live reset via %s — signaling Rust "
                    "reader to seek all partitions to latest",
                    trigger,
                )
                try:
                    provider.request_seek_to_latest()
                    if in_rebaseline is not None:
                        in_rebaseline.set()
                except Exception as e:
                    if trigger == "HTTP endpoint" and reset_event is not None:
                        reset_event.set()
                    else:
                        last_reset_ts -= 1.0
                    rank_logger.error(
                        "Failed to forward live-reset signal to Rust reader "
                        "(will retry next tick): %s",
                        e,
                    )
            if close_on_stop:
                provider.close()

        thread = threading.Thread(target=watcher, name="rust-kafka-control-watcher", daemon=True)
        thread.start()
        return thread

    def exports_python_otel(self, shard_index: int, num_shards: int) -> bool:
        return not self.python_otel_on_last_shard_only or shard_index == num_shards - 1

    def redistribution_reader_count(self, num_shards: int) -> int:
        if num_shards < 1 or (
            self.reader_count is not None and not 0 <= self.reader_count <= num_shards
        ):
            raise ValueError("reader_count must fit the positive trainer process count")
        if self.reader_count is not None:
            return self.reader_count
        self.ensure_partition_count()
        partitions = self.num_kafka_partitions
        if partitions is None or partitions < 1:
            raise ValueError("Automatic reader_count requires a positive partition count")
        readers = next(
            count for count in range(min(partitions, num_shards), 0, -1) if partitions % count == 0
        )
        return 0 if readers == num_shards else readers

    def make(
        self,
        *,
        batch_size: int,
        shard_index: int,
        num_shards: int,
        run_server: bool,
        server_hosts: list[str],
        server_port: int = 8898,
        skip_rows: int = 0,
        keep_and_pad_partial_batch: bool | None = None,
        prefetch_factor: int = 2,
        resume_position: DataPosition | None = None,
    ) -> Iterator[tuple[RecsysFeaturesBatch, dict[int, int] | None]]:
        reader_count = self.redistribution_reader_count(num_shards)
        rank_logger.info(
            "Kafka readers: %d for %d training processes", reader_count or num_shards, num_shards
        )
        self._reader_addresses: list[str] = []
        self._reader_rank = shard_index
        if reader_count:
            if len(server_hosts) != num_shards:
                raise ValueError("reader_count must fit the trainer host list")
            if self.is_eval:
                raise ValueError("Redistribution requires one training iterator per rank")
            ranks_by_host: dict[str, list[int]] = {}
            for rank, host in enumerate(server_hosts):
                ranks_by_host.setdefault(host, []).append(rank)
            ranks = [
                rank
                for group in zip_longest(*ranks_by_host.values())
                for rank in group
                if rank is not None
            ]
            if reader_count < num_shards:
                self._reader_rank = ranks.index(shard_index)
            else:
                ranks = list(range(num_shards))
            counts: dict[str, int] = {}
            for rank in ranks[:reader_count]:
                host = server_hosts[rank]
                port = self.reader_port + counts.get(host, 0)
                self._reader_addresses.append(f"{host}:{port}")
                counts[host] = counts.get(host, 0) + 1
        return super().make(
            batch_size=batch_size,
            shard_index=shard_index,
            num_shards=num_shards,
            run_server=run_server,
            server_hosts=server_hosts,
            server_port=server_port,
            skip_rows=skip_rows,
            keep_and_pad_partial_batch=keep_and_pad_partial_batch,
            prefetch_factor=prefetch_factor,
            resume_position=resume_position,
        )
