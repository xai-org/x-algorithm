# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import logging
import threading
import typing

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from xrex.data.recsys.feature_config import (
    ADS_PRODUCT_KEY_HASH_BIAS,
    ADS_PRODUCT_KEY_HASH_BIAS_2,
    ADS_PRODUCT_KEY_HASH_MODULUS,
    ADS_PRODUCT_KEY_HASH_SCALE,
    ADS_PRODUCT_KEY_HASH_SCALE_2,
    ADS_PRODUCT_KEY_TABLE_SIZE,
)

rank_logger = logging.getLogger(__name__)

_INT32_MAX: int = 2**31 - 1

_RUST_BATCH_GATHER: typing.Any = None
_RUST_BATCH_GATHER_CHECKED: bool = False
_RUST_BATCH_GATHER_LOCK = threading.Lock()
_RUST_BATCH_GATHER_LOCAL = threading.local()


def get_rust_batch_gather() -> typing.Any:
    global _RUST_BATCH_GATHER, _RUST_BATCH_GATHER_CHECKED
    if not getattr(_RUST_BATCH_GATHER_LOCAL, "use_rust", True):
        return None
    if not _RUST_BATCH_GATHER_CHECKED:
        with _RUST_BATCH_GATHER_LOCK:
            if not _RUST_BATCH_GATHER_CHECKED:
                try:
                    import xai_recsys_kafka_reader as _mod

                    if hasattr(_mod, "stack_features_i64") and hasattr(
                        _mod, "compute_local_time_features_rs"
                    ):
                        _RUST_BATCH_GATHER = _mod
                        rank_logger.info(
                            "recsys_batch: using Rust batch_gather kernels from xai_recsys_kafka_reader"
                        )
                    else:
                        _RUST_BATCH_GATHER = None
                        rank_logger.warning(
                            "recsys_batch: batch_gather_mode='rust' requested, but "
                            "xai_recsys_kafka_reader lacks batch_gather kernels; falling back to NumPy"
                        )
                except ImportError:
                    _RUST_BATCH_GATHER = None
                    rank_logger.warning(
                        "recsys_batch: batch_gather_mode='rust' requested, but "
                        "xai_recsys_kafka_reader is not installed; falling back to NumPy"
                    )
                _RUST_BATCH_GATHER_CHECKED = True
    return _RUST_BATCH_GATHER


def rust_can_read(arr: npt.NDArray) -> bool:
    return arr.flags.c_contiguous and arr.flags.aligned


class GatherPlan(typing.NamedTuple):
    slice_start: int | None
    src_idx: npt.NDArray[np.intp] | None
    valid: npt.NDArray[np.bool_]
    all_valid: bool
    row_arange: npt.NDArray[np.intp]
    max_src_idx: int | None


def compute_max_src_idx(
    slice_start: int | None,
    src_idx: npt.NDArray[np.intp] | None,
    valid: npt.NDArray[np.bool_],
    all_valid: bool,
) -> int | None:
    if valid.size == 0:
        return None
    if slice_start is not None:
        if all_valid:
            return slice_start + valid.shape[1] - 1
        used = np.flatnonzero(valid.any(axis=0))
        return None if used.size == 0 else slice_start + int(used[-1])
    assert src_idx is not None
    last = int(src_idx.max(initial=-1, where=valid))
    return None if last < 0 else last


def build_history_plan(hist_mask: npt.NDArray[np.bool_], max_len: int) -> GatherPlan:
    batch_size, seq_len = hist_mask.shape
    row_arange = np.arange(batch_size, dtype=np.intp)[:, None]
    if max_len == 0:
        return GatherPlan(
            0, None, np.zeros((batch_size, 0), dtype=np.bool_), True, row_arange, None
        )

    if seq_len >= max_len:
        tail_any = bool(hist_mask[:, max_len:].any()) if seq_len > max_len else False
        if not tail_any:
            prefix = hist_mask[:, :max_len]
            if max_len <= 1 or not (prefix[:, 1:] & ~prefix[:, :-1]).any():
                all_valid = bool(prefix.all())
                return GatherPlan(
                    0,
                    None,
                    prefix,
                    all_valid,
                    row_arange,
                    compute_max_src_idx(0, None, prefix, all_valid),
                )

    hist_counts = hist_mask.sum(axis=1)
    skip = np.maximum(hist_counts - max_len, 0)
    hist_ord = np.cumsum(hist_mask, axis=1) - 1
    keep = hist_mask & (hist_ord >= skip[:, None])
    rows, cols = np.nonzero(keep)
    dst_cols = hist_ord[rows, cols] - skip[rows]

    src_idx = np.zeros((batch_size, max_len), dtype=np.intp)
    valid = np.zeros((batch_size, max_len), dtype=np.bool_)
    if len(rows) > 0:
        src_idx[rows, dst_cols] = cols
        valid[rows, dst_cols] = True
        max_src_idx: int | None = int(cols.max())
    else:
        max_src_idx = None
    return GatherPlan(None, src_idx, valid, bool(valid.all()), row_arange, max_src_idx)


def build_candidate_plan_simple(
    cand_mask: npt.NDArray[np.bool_], max_len: int
) -> tuple[GatherPlan, int, int]:
    batch_size, seq_len = cand_mask.shape
    row_arange = np.arange(batch_size, dtype=np.intp)[:, None]
    cand_counts = cand_mask.sum(axis=1)
    excess = np.maximum(cand_counts - max_len, 0)
    truncated_rows = int((excess > 0).sum())
    truncated_candidates = int(excess.sum())

    if max_len == 0:
        return (
            GatherPlan(0, None, np.zeros((batch_size, 0), dtype=np.bool_), True, row_arange, None),
            truncated_rows,
            truncated_candidates,
        )

    if truncated_rows == 0 and seq_len >= max_len:
        start = seq_len - max_len
        if not cand_mask[:, :start].any():
            window = cand_mask[:, start : start + max_len]
            if max_len <= 1 or not (window[:, 1:] & ~window[:, :-1]).any():
                all_valid = bool(window.all())
                return (
                    GatherPlan(
                        start,
                        None,
                        window,
                        all_valid,
                        row_arange,
                        compute_max_src_idx(start, None, window, all_valid),
                    ),
                    0,
                    0,
                )

    cand_ord = np.cumsum(cand_mask, axis=1) - 1
    keep = cand_mask & (cand_ord < max_len)
    rows, cols = np.nonzero(keep)
    dst_cols = cand_ord[rows, cols]

    src_idx = np.zeros((batch_size, max_len), dtype=np.intp)
    valid = np.zeros((batch_size, max_len), dtype=np.bool_)
    if len(rows) > 0:
        src_idx[rows, dst_cols] = cols
        valid[rows, dst_cols] = True
        max_src_idx: int | None = int(cols.max())
    else:
        max_src_idx = None
    return (
        GatherPlan(None, src_idx, valid, bool(valid.all()), row_arange, max_src_idx),
        truncated_rows,
        truncated_candidates,
    )


def _source_window(src: npt.NDArray, plan: GatherPlan, width: int) -> npt.NDArray | None:
    if plan.max_src_idx is not None and src.shape[1] <= plan.max_src_idx:
        raise IndexError(
            f"index {plan.max_src_idx} is out of bounds for axis 1 with size {src.shape[1]}"
        )
    if plan.slice_start is None:
        return None
    return src[:, plan.slice_start : plan.slice_start + width]


def gather_2d(
    src: npt.NDArray, dst: npt.NDArray, plan: GatherPlan, fill_value: typing.Any = 0
) -> None:
    width = dst.shape[1]
    if width == 0:
        return
    window = _source_window(src, plan, width)
    if window is not None:
        np.copyto(dst[:, : window.shape[1]], window)
    elif plan.max_src_idx is not None:
        assert plan.src_idx is not None
        dst[...] = np.take_along_axis(src, plan.src_idx, axis=1)
    if not plan.all_valid:
        dst[~plan.valid] = fill_value


def gather_3d(
    src: npt.NDArray, dst: npt.NDArray, plan: GatherPlan, fill_value: typing.Any = 0
) -> None:
    width = dst.shape[1]
    if width == 0:
        return
    window = _source_window(src, plan, width)
    if window is not None:
        np.copyto(dst[:, : window.shape[1]], window)
    elif plan.max_src_idx is not None:
        assert plan.src_idx is not None
        dst[...] = src[plan.row_arange, plan.src_idx, :]
    if not plan.all_valid:
        dst[~plan.valid] = fill_value


def gather_post_sids(
    semantic_ids_raw: npt.NDArray, dst: npt.NDArray[np.uint16], plan: GatherPlan
) -> None:
    width = dst.shape[1]
    if width == 0:
        return
    cols = min(semantic_ids_raw.shape[-1], dst.shape[-1])
    src = _source_window(semantic_ids_raw, plan, width)
    if src is None and plan.max_src_idx is not None:
        assert plan.src_idx is not None
        src = semantic_ids_raw[plan.row_arange, plan.src_idx, :cols]
    if src is not None:
        dst[:, : src.shape[1], :cols] = (src[:, :, :cols] + 1).astype(np.uint16)
    if not plan.all_valid:
        dst[~plan.valid] = 0


def gather_timestamps_ms_to_sec(
    timestamps_ms: npt.NDArray[np.int64], dst_sec: npt.NDArray[np.int32], plan: GatherPlan
) -> None:
    if dst_sec.shape[1] == 0:
        return
    tmp_ms = np.empty(dst_sec.shape, dtype=np.int64)
    gather_2d(timestamps_ms, tmp_ms, plan)
    ts_sec = np.trunc(tmp_ms / 1000.0)
    np.clip(ts_sec, -2147483648.0, 2147483647.0, out=ts_sec)
    np.copyto(dst_sec, ts_sec, casting="unsafe")
    if not plan.all_valid:
        dst_sec[~plan.valid] = 0


def regather_relative_3d(
    src: npt.NDArray,
    dst: npt.NDArray,
    plan: GatherPlan,
    rel_pos: npt.NDArray[np.intp],
    limit: int,
    *,
    preserve_invalid: bool = False,
) -> None:
    if preserve_invalid:
        if not plan.valid.any():
            return
        if limit <= 0:
            dst[plan.valid] = 0
            return
        in_range = plan.valid & (rel_pos >= 0) & (rel_pos < limit)
        out_of_range = plan.valid & ~in_range
        if out_of_range.any():
            dst[out_of_range] = 0
        if in_range.any():
            rows, cols = np.nonzero(in_range)
            dst[rows, cols, :] = src[rows, rel_pos[rows, cols], :]
        return
    if limit <= 0:
        dst.fill(0)
        return
    valid = plan.valid & (rel_pos >= 0) & (rel_pos < limit)
    safe_pos = np.where(valid, rel_pos, 0)
    dst[...] = src[plan.row_arange, safe_pos, :]
    if not valid.all():
        dst[~valid] = 0


class ActionBitmapReader:
    def __init__(
        self,
        flat_action_arr: pa.Array,
        batch_size: int,
        raw_seq_len: int,
        output_vocab_size: int,
        alloc: typing.Any,
        rs: typing.Any,
    ) -> None:
        self._flat = flat_action_arr
        self._batch_size = batch_size
        self._raw_seq_len = raw_seq_len
        self._vocab = output_vocab_size
        self._alloc = alloc
        self._rs = rs
        self._dense: npt.NDArray[np.bool_] | None = None
        self._bitmap: npt.NDArray[np.uint8] | None = None
        self._bit_offset: int = 0

        if (
            rs is not None
            and hasattr(rs, "unpack_gather_bool_bitmap")
            and flat_action_arr.null_count == 0
            and pa.types.is_boolean(flat_action_arr.type)
            and len(flat_action_arr) == batch_size * raw_seq_len * output_vocab_size
        ):
            buf = flat_action_arr.buffers()[1]
            if buf is not None:
                self._bitmap = np.frombuffer(buf, dtype=np.uint8)
                self._bit_offset = flat_action_arr.offset

    def dense(self, *, mutate: bool = False) -> npt.NDArray[np.bool_]:
        if self._dense is None:
            if self._bitmap is not None and self._rs is not None:
                arr = self._alloc.empty(
                    (self._batch_size, self._raw_seq_len, self._vocab), np.bool_
                )
                self._rs.unpack_gather_bool_bitmap(
                    self._bitmap,
                    self._bit_offset,
                    self._raw_seq_len,
                    arr.view(np.uint8),
                    None,
                    None,
                    0,
                )
                self._dense = arr
            else:
                flat_np = self._flat.to_numpy(zero_copy_only=False)
                view = flat_np.reshape(self._batch_size, -1, self._vocab)
                if mutate:
                    self._dense = typing.cast(
                        npt.NDArray[np.bool_], self._alloc.copy(view, np.bool_)
                    )
                elif view.dtype == np.bool_:
                    self._dense = view
                else:
                    self._dense = view.astype(np.bool_)
        elif mutate and not self._dense.flags.writeable:
            self._dense = typing.cast(
                npt.NDArray[np.bool_], self._alloc.copy(self._dense, np.bool_)
            )

        if mutate:
            self._bitmap = None
            return self._dense
        readonly = self._dense.view()
        readonly.flags.writeable = False
        return readonly

    def gather(self, dst: npt.NDArray[np.bool_], plan: GatherPlan) -> None:
        if plan.slice_start is None:
            last = plan.max_src_idx
        else:
            last = plan.slice_start + dst.shape[1] - 1
        if (
            self._bitmap is not None
            and dst.flags.c_contiguous
            and (last is None or last < self._raw_seq_len)
        ):
            assert self._rs is not None
            idx = (
                None
                if plan.slice_start is not None
                else np.ascontiguousarray(plan.src_idx, dtype=np.int64)
            )
            valid = None if plan.all_valid else np.ascontiguousarray(plan.valid, dtype=np.uint8)
            self._rs.unpack_gather_bool_bitmap(
                self._bitmap,
                self._bit_offset,
                self._raw_seq_len,
                dst.view(np.uint8),
                idx,
                valid,
                plan.slice_start,
            )
        else:
            gather_3d(self.dense(), dst, plan)


def hash_dpa_keys(keys: npt.NDArray[np.int64], scale: int, bias: int) -> npt.NDArray[np.int64]:
    hashed = (
        (keys * scale + bias) % ADS_PRODUCT_KEY_HASH_MODULUS % (ADS_PRODUCT_KEY_TABLE_SIZE - 1)
    ) + 1
    return np.where(keys == 0, 0, hashed)


def apply_ads_int64_postproc(
    int64_features: npt.NDArray[np.int64],
    saturate_slots: tuple[int, ...],
    dpa_slot1: int,
    dpa_slot2: int,
    *,
    did_saturate: bool,
    did_dpa_hash: bool,
) -> None:
    if not did_saturate:
        for slot in saturate_slots:
            np.clip(
                int64_features[:, :, slot],
                0,
                _INT32_MAX,
                out=int64_features[:, :, slot],
            )
    if not did_dpa_hash:
        dpa_keys = int64_features[:, :, dpa_slot1].copy()
        int64_features[:, :, dpa_slot2] = hash_dpa_keys(
            dpa_keys, ADS_PRODUCT_KEY_HASH_SCALE_2, ADS_PRODUCT_KEY_HASH_BIAS_2
        )
        int64_features[:, :, dpa_slot1] = hash_dpa_keys(
            dpa_keys, ADS_PRODUCT_KEY_HASH_SCALE, ADS_PRODUCT_KEY_HASH_BIAS
        )


def stack_features_vec(
    raw_cols: dict[str, npt.NDArray],
    feature_items: tuple[tuple[str, int], ...],
    dest: npt.NDArray,
    plan: GatherPlan,
    *,
    saturate_slots: tuple[int, ...] | None = None,
    dpa_slot1: int | None = None,
    dpa_slot2: int | None = None,
) -> tuple[bool, bool]:
    width = dest.shape[1]
    dpa_hash = dpa_slot1 is not None and dpa_slot2 is not None
    if width == 0:
        return saturate_slots is not None, dpa_hash

    rs = get_rust_batch_gather()
    dest_f = dest.shape[2]

    max_needed = plan.max_src_idx
    if max_needed is not None:
        for name, slot in feature_items:
            if slot >= dest_f:
                continue
            arr = raw_cols.get(name)
            if arr is not None and arr.shape[1] <= max_needed:
                raise IndexError(
                    f"index {max_needed} is out of bounds for axis 1 with size {arr.shape[1]}"
                )

    if rs is not None and rust_can_read(dest):
        srcs: list[npt.NDArray] = []
        slots: list[int] = []
        seq_len: int | None = None
        uniform_width = True
        for name, slot in feature_items:
            if slot >= dest_f:
                continue
            arr = raw_cols.get(name)
            if arr is not None:
                if seq_len is None:
                    seq_len = arr.shape[1]
                elif arr.shape[1] != seq_len:
                    uniform_width = False
                    break
                srcs.append(arr if rust_can_read(arr) else arr.copy())
                slots.append(slot)
        if uniform_width and (
            plan.slice_start is None
            or (seq_len is not None and plan.slice_start + width <= seq_len)
        ):
            if seq_len is None or seq_len == 0:
                dest.fill(0)
                return saturate_slots is not None, dpa_hash
            src_idx = (
                None
                if plan.slice_start is not None
                else (
                    plan.src_idx
                    if plan.src_idx is not None
                    and plan.src_idx.dtype == np.int64
                    and plan.src_idx.flags.c_contiguous
                    else np.ascontiguousarray(plan.src_idx, dtype=np.int64)
                )
            )
            valid = None if plan.all_valid else np.ascontiguousarray(plan.valid, dtype=np.uint8)
            dtype = dest.dtype
            if dtype == np.int64:
                rs.stack_features_i64(
                    srcs,
                    slots,
                    dest,
                    seq_len,
                    src_idx,
                    valid,
                    plan.slice_start,
                    list(saturate_slots) if saturate_slots is not None else None,
                    dpa_slot1 if dpa_hash else None,
                    dpa_slot2 if dpa_hash else None,
                    ADS_PRODUCT_KEY_HASH_SCALE,
                    ADS_PRODUCT_KEY_HASH_BIAS,
                    ADS_PRODUCT_KEY_HASH_SCALE_2,
                    ADS_PRODUCT_KEY_HASH_BIAS_2,
                    ADS_PRODUCT_KEY_HASH_MODULUS,
                    ADS_PRODUCT_KEY_TABLE_SIZE,
                )
                return saturate_slots is not None, dpa_hash
            if dtype == np.int16:
                rs.stack_features_i16(srcs, slots, dest, seq_len, src_idx, valid, plan.slice_start)
                return False, False
            if dtype == np.float32:
                rs.stack_features_f32(srcs, slots, dest, seq_len, src_idx, valid, plan.slice_start)
                return False, False
            if dtype == np.bool_:
                rs.stack_features_bool(
                    [a.view(np.uint8) for a in srcs],
                    slots,
                    dest.view(np.uint8),
                    seq_len,
                    src_idx,
                    valid,
                    plan.slice_start,
                )
                return False, False

    written_slots: set[int] = set()
    if plan.slice_start is not None:
        s0 = plan.slice_start
        s1 = s0 + width
        for name, slot in feature_items:
            if slot >= dest_f:
                continue
            arr = raw_cols.get(name)
            if arr is not None:
                avail = max(0, min(arr.shape[1], s1) - s0)
                if avail == width:
                    dest[:, :, slot] = arr[:, s0:s1]
                else:
                    if avail > 0:
                        dest[:, :avail, slot] = arr[:, s0 : s0 + avail]
                    dest[:, avail:, slot] = 0
                written_slots.add(slot)
            else:
                dest[:, :, slot] = 0
                written_slots.add(slot)
    else:
        assert plan.src_idx is not None
        src_idx = plan.src_idx
        for name, slot in feature_items:
            if slot >= dest_f:
                continue
            arr = raw_cols.get(name)
            if arr is not None and arr.shape[1] > 0:
                dest[:, :, slot] = np.take_along_axis(arr, src_idx, axis=1)
                written_slots.add(slot)
            else:
                dest[:, :, slot] = 0
                written_slots.add(slot)

    for slot in range(dest_f):
        if slot not in written_slots:
            dest[:, :, slot] = 0
    if not plan.all_valid:
        dest[~plan.valid] = 0
    return False, False
