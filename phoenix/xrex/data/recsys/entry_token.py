# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from xai_proto import recsys_pb2

ENTRY_ROLE_KEY = "entry_role"
ENTRY_WATCH_LABEL_KEY = "entry_watch_label"
ENTRY_ROLE_NONE = 0
ENTRY_ROLE_ENTRY = 1
ENTRY_ROLE_HELD_OUT = 2
ENTRY_WATCH_NO_LABEL = -1.0

ENTRY_POST_ID_COLUMN = "entryPostId"
ENTRY_SESSION_SERVED_COUNT_COLUMN = "entrySessionServedCount"
ENTRY_PRE_CLICK_ACTIONS_COLUMN = "entryPreClickActionMultiHot"
ENTRY_PRE_CLICK_DWELL_MS_COLUMN = "entryPreClickDwellMs"
ENTRY_PRE_CLICK_SURFACE_COLUMN = "entryPreClickProductSurface"
ENTRY_POST_CLICK_WATCH_MS_COLUMN = "entryPostClickWatchMs"

_DWELL_SLOT = recsys_pb2.ContinuousActionName.DWELL_TIME


def _int_column(
    record_batch: pa.RecordBatch, name: str, fill: int, dtype: type
) -> npt.NDArray[np.int64]:
    if name not in record_batch.schema.names:
        return np.full(record_batch.num_rows, fill, dtype=dtype)
    return record_batch.column(name).fill_null(fill).to_numpy(zero_copy_only=False).astype(dtype)


def _multi_hot_column(record_batch: pa.RecordBatch, name: str, width: int) -> npt.NDArray[np.bool_]:
    out = np.zeros((record_batch.num_rows, width), dtype=np.bool_)
    if name not in record_batch.schema.names:
        return out
    col = record_batch.column(name)
    valid = col.is_valid().to_numpy(zero_copy_only=False)
    if not valid.any():
        return out
    list_size = col.type.list_size
    values = col.flatten().fill_null(False).to_numpy(zero_copy_only=False).astype(np.bool_)
    rows = values.reshape(record_batch.num_rows, list_size)
    w = min(width, list_size)
    out[:, :w] = np.where(valid[:, None], rows[:, :w], False)
    return out


def empty_entry_arrays(batch_size: int, seq_len: int, enabled: bool) -> dict[str, np.ndarray]:
    if not enabled:
        return {}
    return {
        ENTRY_ROLE_KEY: np.full((batch_size, seq_len), ENTRY_ROLE_NONE, dtype=np.int8),
        ENTRY_WATCH_LABEL_KEY: np.full(
            (batch_size, seq_len), ENTRY_WATCH_NO_LABEL, dtype=np.float32
        ),
    }


def dropout_keep(user_ids: np.ndarray, entry_post_ids: np.ndarray, rate: float) -> np.ndarray:
    if rate <= 0.0:
        return np.ones(user_ids.shape, dtype=np.bool_)
    with np.errstate(over="ignore"):
        h = user_ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        h ^= entry_post_ids.astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(31)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(29)
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53) >= rate


def apply_entry_token(
    record_batch: pa.RecordBatch,
    user_ids: np.ndarray,
    history_post_ids: np.ndarray,
    history_actions: np.ndarray,
    history_continuous_actions: np.ndarray,
    history_product_surface: np.ndarray,
    *,
    initial_request_only: bool,
    dropout: float,
) -> dict[str, np.ndarray]:
    batch_size, seq_len = history_post_ids.shape
    out = empty_entry_arrays(batch_size, seq_len, enabled=True)
    entry_role, watch_label = out[ENTRY_ROLE_KEY], out[ENTRY_WATCH_LABEL_KEY]
    if ENTRY_POST_ID_COLUMN not in record_batch.schema.names:
        return out

    entry_post = _int_column(record_batch, ENTRY_POST_ID_COLUMN, 0, np.int64)
    eligible = entry_post != 0
    if initial_request_only:
        served = _int_column(record_batch, ENTRY_SESSION_SERVED_COUNT_COLUMN, -1, np.int64)
        eligible &= served == 0

    match = (history_post_ids == entry_post[:, None]) & eligible[:, None]
    eligible_rows = np.flatnonzero(match.any(axis=1))
    if eligible_rows.size == 0:
        return out
    eligible_slots = seq_len - 1 - np.argmax(match[eligible_rows, ::-1], axis=1)
    kept = dropout_keep(user_ids[eligible_rows], entry_post[eligible_rows], dropout)
    entry_role[eligible_rows[~kept], eligible_slots[~kept]] = ENTRY_ROLE_HELD_OUT
    rows, slots = eligible_rows[kept], eligible_slots[kept]
    if rows.size == 0:
        return out

    actions = _multi_hot_column(
        record_batch, ENTRY_PRE_CLICK_ACTIONS_COLUMN, history_actions.shape[-1]
    )
    dwell_ms = _int_column(record_batch, ENTRY_PRE_CLICK_DWELL_MS_COLUMN, 0, np.int64)
    surface = _int_column(record_batch, ENTRY_PRE_CLICK_SURFACE_COLUMN, 0, np.int64)
    watch_ms = _int_column(record_batch, ENTRY_POST_CLICK_WATCH_MS_COLUMN, -1, np.int64)

    history_actions[rows, slots] = actions[rows]
    history_continuous_actions[rows, slots, _DWELL_SLOT] = np.maximum(dwell_ms[rows], 0) / 1000.0
    history_product_surface[rows, slots] = np.where(
        surface[rows] > 0, surface[rows], history_product_surface[rows, slots]
    )
    entry_role[rows, slots] = ENTRY_ROLE_ENTRY
    watch_label[rows, slots] = np.where(
        watch_ms[rows] >= 0, watch_ms[rows] / 1000.0, ENTRY_WATCH_NO_LABEL
    )
    return out
