# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import dataclasses
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from xrex.data.recsys.array_allocator import ArrayAllocator

rank_logger = logging.getLogger("rank")

EMB_KEY = "teacher_ad_emb"
SRC_KEY = "teacher_ad_src"
SRC_NONE = 0
SRC_EXACT = 1
SRC_PER_AD = 2
NUM_SOURCES = 3
EXACT_DIMS = (32, 64)
QUANT_SCALE = 127.0
DEFAULT_COLUMN = "vec_overarch"
DEFAULT_LAG_MS = 35 * 60_000
STALE_WARN_MS = 3 * 3_600_000
RECORD_TIME_COLUMN = "kafka_timestamp_ms"
HIST_EXACT_COLUMN = "historyTeacherEmbSeq"
PLACEHOLDER_POST_ID = 4
HOUR_MS = 3_600_000
_HOUR_BITS = 20
_HOUR_MASK = (1 << _HOUR_BITS) - 1


def _read_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _fixed_size_lists(col: pa.ChunkedArray, dim: int) -> np.ndarray:
    parts = [
        np.asarray(chunk.flatten().to_numpy(zero_copy_only=False), np.int8).reshape(len(chunk), dim)
        for chunk in col.chunks
    ]
    return np.concatenate(parts) if parts else np.zeros((0, dim), np.int8)


def _manifest_segments(root: str) -> list[str]:
    return [s["name"] for s in _read_json(os.path.join(root, "_manifest.json"))["segments"]]


def _read_segments(
    dirs: list[str], column: str, threads: int, dim: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    metas = []
    for d in dirs:
        if not os.path.exists(os.path.join(d, "_SUCCESS")):
            raise FileNotFoundError(f"{d}/_SUCCESS missing (table incomplete)")
        meta = _read_json(os.path.join(d, "_meta.json"))
        if column not in meta["vec_types"]:
            raise ValueError(f"teacher ad table {d} lacks column {column!r}")
        metas.append(meta)
    dims = {m["dim"] for m in metas} | ({dim} if dim is not None else set())
    if len(dims) != 1:
        raise ValueError(f"teacher ad table segments differ in dim: {sorted(dims)} in {dirs}")
    (width,) = dims

    def read(job: tuple[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d, p = job
        t = pq.read_table(
            os.path.join(d, f"part-{p:05d}.parquet"),
            columns=["post_id", "hour_end_ms", column],
            use_threads=False,
        )
        return (
            t.column("post_id").to_numpy(),
            t.column("hour_end_ms").to_numpy(),
            _fixed_size_lists(t.column(column), width),
        )

    jobs = [(d, p) for d, m in zip(dirs, metas) for p in range(m["n_parts"])]
    with ThreadPoolExecutor(max(1, threads)) as pool:
        parts = list(pool.map(read, jobs))
    if not parts:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, width), np.int8)
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


class TeacherAdTable:
    def __init__(
        self,
        post_id: npt.ArrayLike,
        hour_end_ms: npt.ArrayLike,
        emb: npt.ArrayLike,
        *,
        time_ordered: bool = False,
    ):
        post_id = np.asarray(post_id, dtype=np.int64)
        hour_end_ms = np.asarray(hour_end_ms, dtype=np.int64)
        emb = np.asarray(emb, dtype=np.int8)
        if emb.ndim != 2 or not len(post_id) == len(hour_end_ms) == len(emb):
            raise ValueError("post_id, hour_end_ms and emb [N, D] must have the same rows")
        if len(hour_end_ms) and (
            np.any(hour_end_ms % HOUR_MS)
            or hour_end_ms.min() <= 0
            or hour_end_ms.max() > HOUR_MS * _HOUR_MASK
        ):
            raise ValueError("hour_end_ms must be UTC hour boundaries between 1970 and 2089")
        if time_ordered:
            order = np.argsort(post_id, kind="stable")
        else:
            order = np.lexsort((hour_end_ms, post_id))
        post_id, hour_end_ms = post_id[order], hour_end_ms[order]
        new = np.ones(len(post_id), dtype=bool)
        new[1:] = post_id[1:] != post_id[:-1]
        self.posts: np.ndarray = post_id[new]
        self._keys: np.ndarray = ((np.cumsum(new) - 1).astype(np.int64) << _HOUR_BITS) | (
            hour_end_ms // HOUR_MS
        )
        if len(self._keys) > 1 and not np.all(self._keys[1:] > self._keys[:-1]):
            raise ValueError("duplicate (post_id, hour_end_ms) snapshots, or rows out of order")
        self.emb: np.ndarray = np.ascontiguousarray(emb[order])
        self.dim: int = emb.shape[1]
        self.newest_hour_end_ms: int = int(hour_end_ms.max()) if len(hour_end_ms) else 0

    def __len__(self) -> int:
        return len(self._keys)

    @property
    def post_id(self) -> np.ndarray:
        return self.posts[self._keys >> _HOUR_BITS]

    @property
    def hour_end_ms(self) -> np.ndarray:
        return (self._keys & _HOUR_MASK) * HOUR_MS

    @property
    def nbytes(self) -> int:
        return self._keys.nbytes + self.posts.nbytes + self.emb.nbytes

    @classmethod
    def load(cls, path: str, column: str = DEFAULT_COLUMN, threads: int = 8) -> TeacherAdTable:
        if os.path.exists(os.path.join(path, "_manifest.json")):
            dirs = [os.path.join(path, name) for name in _manifest_segments(path)]
        else:
            dirs = [path]
        if not dirs:
            raise ValueError(f"teacher ad table {path} has no segments")
        return cls(*_read_segments(dirs, column, threads), time_ordered=True)

    def merged(
        self, post_id: np.ndarray, hour_end_ms: np.ndarray, emb: np.ndarray
    ) -> TeacherAdTable:
        if not len(post_id):
            return self
        later = not len(self) or int(hour_end_ms.min()) > self.newest_hour_end_ms
        return TeacherAdTable(
            np.concatenate([self.post_id, post_id]),
            np.concatenate([self.hour_end_ms, hour_end_ms]),
            np.concatenate([self.emb, emb]),
            time_ordered=later,
        )

    def find(self, post_ids: npt.ArrayLike, t_ms: npt.ArrayLike) -> np.ndarray:
        q = np.asarray(post_ids, dtype=np.int64)
        t = np.broadcast_to(np.asarray(t_ms, dtype=np.int64), q.shape)
        if len(self.posts) == 0 or q.size == 0:
            return np.full(q.shape, -1, dtype=np.int64)
        i = np.minimum(np.searchsorted(self.posts, q), len(self.posts) - 1)
        hour = np.clip(np.floor_divide(t, HOUR_MS), -1, _HOUR_MASK)
        key = (i.astype(np.int64) << _HOUR_BITS) | np.maximum(hour, 0)
        j = np.searchsorted(self._keys, key, side="right") - 1
        same_post = (self._keys[np.maximum(j, 0)] >> _HOUR_BITS) == i
        return np.where((self.posts[i] == q) & (j >= 0) & same_post & (hour >= 0), j, -1)

    def lookup(self, post_ids: npt.ArrayLike, t_ms: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        j = self.find(post_ids, t_ms)
        found = j >= 0
        if not len(self.emb):
            return np.zeros((*j.shape, self.dim), np.int8), found
        emb = self.emb[np.maximum(j, 0)]
        emb[~found] = 0
        return emb, found


_LOADED: dict[tuple[str, str], TeacherAdTable] = {}
_LOAD_LOCK = threading.Lock()


def load_cached(path: str, column: str = DEFAULT_COLUMN) -> TeacherAdTable:
    with _LOAD_LOCK:
        if (path, column) not in _LOADED:
            start = time.time()
            table = TeacherAdTable.load(path, column)
            rank_logger.info(
                f"teacher ad table {path!r} ({column}): {len(table):,} snapshots of "
                f"{len(table.posts):,} posts, D={table.dim}, {table.nbytes / 2**30:.2f} GiB, "
                f"loaded in {time.time() - start:.1f}s"
            )
            _LOADED[(path, column)] = table
        return _LOADED[(path, column)]


def _utc(ms: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(ms / 1000))


class TeacherAdChain:
    def __init__(self, root: str, column: str = DEFAULT_COLUMN, *, threads: int = 8):
        if not os.path.exists(os.path.join(root, "_manifest.json")):
            raise ValueError(
                f"teacher ad table {root!r} has no _manifest.json, so it cannot be refreshed: "
                "set teacher_ad_table_refresh_s=0 to load a single table dir once"
            )
        self.root: str = root
        self.column: str = column
        self.threads: int = threads
        self._segments: list[str] = []
        self._refresh_lock: threading.Lock = threading.Lock()
        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread | None = None
        start = time.time()
        names, waiting = self._new_segments()
        if not names:
            raise FileNotFoundError(
                f"teacher ad table {root!r} has no complete segment"
                + (f" ({waiting} has no _SUCCESS)" if waiting else "")
            )
        self._table: TeacherAdTable = TeacherAdTable(*self._read(names), time_ordered=True)
        self._segments = names
        self._report(f"loaded {len(names)} segments in {time.time() - start:.1f}s", waiting)

    @property
    def table(self) -> TeacherAdTable:
        return self._table

    @property
    def segments(self) -> list[str]:
        return list(self._segments)

    def _new_segments(self) -> tuple[list[str], str | None]:
        loaded = set(self._segments)
        new: list[str] = []
        for name in _manifest_segments(self.root):
            if name in loaded:
                continue
            if not os.path.exists(os.path.join(self.root, name, "_SUCCESS")):
                return new, name
            new.append(name)
        return new, None

    def _read(
        self, names: list[str], dim: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dirs = [os.path.join(self.root, name) for name in names]
        return _read_segments(dirs, self.column, self.threads, dim)

    def refresh(self) -> bool:
        with self._refresh_lock:
            start = time.time()
            try:
                names, waiting = self._new_segments()
                table = self._table
                if names:
                    table = table.merged(*self._read(names, table.dim))
            except Exception as error:
                rank_logger.warning(
                    f"teacher ad table {self.root!r}: refresh failed, keeping the table as of "
                    f"{_utc(self._table.newest_hour_end_ms)} until the next refresh: {error!r}"
                )
                return False
            if not names:
                self._report("no new segment", waiting)
                return False
            added = len(table) - len(self._table)
            self._table = table
            self._segments = [*self._segments, *names]
            self._report(
                f"+{len(names)} segments ({names[0]}..{names[-1]}), +{added:,} snapshots in "
                f"{time.time() - start:.1f}s",
                waiting,
            )
            return True

    def _report(self, what: str, waiting: str | None) -> None:
        table = self._table
        age_ms = time.time() * 1000 - table.newest_hour_end_ms
        message = (
            f"teacher ad table {self.root!r} ({self.column}): {what}; newest snapshot ends "
            f"{_utc(table.newest_hour_end_ms)}, {age_ms / 60_000:.0f} min ago; {len(table):,} "
            f"snapshots of {len(table.posts):,} posts in {len(self._segments)} segments, D="
            f"{table.dim}, {table.nbytes / 2**30:.2f} GiB"
        )
        if waiting is not None:
            message += f"; {waiting} has no _SUCCESS yet, so it and later segments wait"
        stale = waiting is not None or age_ms > STALE_WARN_MS
        rank_logger.log(logging.WARNING if stale else logging.INFO, message)

    def start(self, refresh_s: float) -> None:
        if self._thread is not None and self._thread.is_alive() and not self._stop.is_set():
            return
        stop = self._stop = threading.Event()

        def run() -> None:
            while not stop.wait(refresh_s):
                self.refresh()

        self._thread = threading.Thread(target=run, name="teacher-ad-table-refresh", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


_CHAINS: dict[tuple[str, str], TeacherAdChain] = {}


def load_chain(root: str, column: str = DEFAULT_COLUMN, refresh_s: float = 0.0) -> TeacherAdChain:
    with _LOAD_LOCK:
        chain = _CHAINS.get((root, column))
        if chain is None:
            chain = _CHAINS[(root, column)] = TeacherAdChain(root, column)
        if refresh_s > 0:
            chain.start(refresh_s)
        return chain


def current(table: TeacherAdTable | TeacherAdChain | None) -> TeacherAdTable | None:
    return table.table if isinstance(table, TeacherAdChain) else table


def _lookup_unique(
    table: TeacherAdTable, post: np.ndarray, when_ms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    hour = when_ms // HOUR_MS
    order = np.lexsort((hour, post))
    post_s, hour_s = post[order], hour[order]
    first = np.ones(post_s.shape, dtype=bool)
    first[1:] = (post_s[1:] != post_s[:-1]) | (hour_s[1:] != hour_s[:-1])
    group = np.cumsum(first) - 1
    emb_u, found_u = table.lookup(post_s[first], hour_s[first] * HOUR_MS)
    inverse = np.empty_like(group)
    inverse[order] = group
    return emb_u[inverse], found_u[inverse]


def per_ad_slots(
    table: TeacherAdTable | None,
    record_batch: pa.RecordBatch,
    dim: int,
    lag_ms: int,
    tweet_ids: np.ndarray,
    promoted_ids: np.ndarray,
    positions: np.ndarray,
    *,
    ad_rows_only: bool,
    alloc: ArrayAllocator,
    zero_pad: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if table is None:
        raise ValueError("teacher_ad_emb_dim > 0 needs the dataset's teacher_ad_table")
    if table.dim != dim and not (zero_pad and table.dim < dim):
        raise ValueError(f"the teacher ad table has D={table.dim}, teacher_ad_emb_dim is {dim}")
    if RECORD_TIME_COLUMN not in record_batch.schema.names:
        raise ValueError(f"record batch lacks {RECORD_TIME_COLUMN} for teacher ad table lookups")
    record_ms = record_batch.column(RECORD_TIME_COLUMN)
    if record_ms.null_count:
        raise ValueError(f"{RECORD_TIME_COLUMN} has null rows")
    cut_ms = record_ms.to_numpy(zero_copy_only=False).astype(np.int64) - lag_ms
    rows, seq_len = tweet_ids.shape
    pos = np.clip(positions, 0, seq_len - 1)
    post = np.take_along_axis(tweet_ids, pos, axis=1)
    use = positions >= 0
    if ad_rows_only:
        promoted = np.take_along_axis(promoted_ids, pos, axis=1)
        use &= (promoted != 0) & (post != PLACEHOLDER_POST_ID)
    emb = alloc.zeros((rows, positions.shape[1], dim), np.int8)
    src = alloc.zeros((rows, positions.shape[1]), np.int8)
    r, c = np.nonzero(use)
    found_emb, found = _lookup_unique(table, post[r, c], cut_ms[r])
    emb[r[found], c[found], : table.dim] = found_emb[found]
    src[r[found], c[found]] = SRC_PER_AD
    return emb, src


@dataclasses.dataclass
class ExactCounts:
    batches: int = 0
    batches_without_column: int = 0
    rows: int = 0
    exact: int = 0
    per_ad: int = 0
    invalid: int = 0

    def add(self, other: ExactCounts) -> None:
        for field in dataclasses.fields(self):
            setattr(self, field.name, getattr(self, field.name) + getattr(other, field.name))


class ExactLog:
    def __init__(self) -> None:
        self.total: ExactCounts = ExactCounts()
        self._batches_with_invalid: int = 0
        self._lock: threading.Lock = threading.Lock()

    def note(self, counts: ExactCounts, invalid_detail: str) -> None:
        with self._lock:
            first_without = bool(counts.batches_without_column) and not (
                self.total.batches_without_column
            )
            self.total.add(counts)
            total = dataclasses.replace(self.total)
            self._batches_with_invalid += bool(counts.invalid)
            with_invalid = self._batches_with_invalid
        if first_without:
            rank_logger.warning(
                f"a record batch without {HIST_EXACT_COLUMN} (records written before the joiner "
                "emitted it): its history rows read no exact teacher embedding"
            )
        if counts.invalid and with_invalid & (with_invalid - 1) == 0:
            rank_logger.warning(
                f"{counts.invalid:,} history rows read source 0 for an invalid {HIST_EXACT_COLUMN} "
                f"entry ({invalid_detail}); {total.invalid:,} in {with_invalid:,} batches so far"
            )
        if total.batches & (total.batches - 1) == 0:
            rank_logger.info(
                f"teacher ad exact embeddings after {total.batches:,} batches: {total.exact:,} of "
                f"{total.rows:,} history rows with an impression id exact "
                f"({total.exact / max(total.rows, 1):.1%}), {total.per_ad:,} per-ad, "
                f"{total.invalid:,} invalid; "
                f"{total.batches_without_column:,} batches without {HIST_EXACT_COLUMN}"
            )


EXACT_LOG = ExactLog()


def _entries(
    column: pa.Array, rows: np.ndarray, positions: np.ndarray, seq_len: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    list_type = column.type
    if pa.types.is_fixed_size_list(list_type):
        width = np.full(len(rows), list_type.list_size, np.int64)
        first = (column.offset + rows) * list_type.list_size
    elif pa.types.is_list(list_type) or pa.types.is_large_list(list_type):
        offsets = np.asarray(column.offsets.to_numpy(zero_copy_only=False), np.int64)
        first = offsets[rows]
        width = offsets[rows + 1] - first
    else:
        raise ValueError(f"{HIST_EXACT_COLUMN} must be a list of binary, not {list_type}")
    values = column.values
    value_type = values.type
    if not (
        pa.types.is_binary(value_type)
        or pa.types.is_large_binary(value_type)
        or pa.types.is_fixed_size_binary(value_type)
    ):
        raise ValueError(f"{HIST_EXACT_COLUMN} must be a list of binary, not {list_type}")
    if column.null_count:
        row_valid = np.asarray(column.is_valid().to_numpy(zero_copy_only=False), bool)[rows]
    else:
        row_valid = np.ones(len(rows), bool)
    wrong_width = row_valid & (width != seq_len)
    start = np.zeros(len(rows), np.int64)
    length = np.zeros(len(rows), np.int64)
    k = np.flatnonzero(row_valid & ~wrong_width)
    if len(k):
        index = first[k] + positions[k]
        if pa.types.is_fixed_size_binary(value_type):
            start[k] = (values.offset + index) * value_type.byte_width
            length[k] = value_type.byte_width
        else:
            offset_type = np.int64 if pa.types.is_large_binary(value_type) else np.int32
            ends = np.frombuffer(values.buffers()[1], offset_type)
            ends = ends[values.offset : values.offset + len(values) + 1]
            start[k] = ends[index]
            length[k] = ends[index + 1] - start[k]
        if values.null_count:
            valid = np.asarray(values.is_valid().to_numpy(zero_copy_only=False), bool)[index]
            length[k[~valid]] = 0
    buffer = values.buffers()[-1]
    data = np.zeros(0, np.int8) if buffer is None else np.frombuffer(buffer, np.int8)
    return start, length, data, wrong_width, width


def exact_hist_slots(
    record_batch: pa.RecordBatch,
    dim: int,
    promoted_ids: np.ndarray,
    positions: np.ndarray,
    *,
    alloc: ArrayAllocator,
    per_ad: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rows, seq_len = promoted_ids.shape
    if per_ad is None:
        emb = alloc.zeros((rows, positions.shape[1], dim), np.int8)
        src = alloc.zeros((rows, positions.shape[1]), np.int8)
    else:
        emb, src = per_ad
    promoted = np.take_along_axis(promoted_ids, np.clip(positions, 0, seq_len - 1), axis=1)
    r, c = np.nonzero((positions >= 0) & (promoted != 0) & (promoted != PLACEHOLDER_POST_ID))
    counts = ExactCounts(batches=1, rows=len(r))
    detail = ""
    if HIST_EXACT_COLUMN not in record_batch.schema.names:
        counts.batches_without_column = 1
    else:
        start, length, data, wrong_width, width = _entries(
            record_batch.column(HIST_EXACT_COLUMN), r, positions[r, c].astype(np.int64), seq_len
        )
        for entry_width in EXACT_DIMS:
            k = np.flatnonzero(length == entry_width)
            if len(k):
                n = min(entry_width, dim)
                windows = np.lib.stride_tricks.sliding_window_view(data, n)
                if n < dim:
                    emb[r[k], c[k]] = 0
                emb[r[k], c[k], :n] = windows[start[k]]
                src[r[k], c[k]] = SRC_EXACT
        exact = np.isin(length, EXACT_DIMS)
        bad_length = (length != 0) & ~exact
        invalid = bad_length | wrong_width
        if invalid.any():
            emb[r[invalid], c[invalid]] = 0
            src[r[invalid], c[invalid]] = SRC_NONE
            found: list[str] = []
            if bad_length.any():
                sizes, seen = np.unique(length[bad_length], return_counts=True)
                found.append(
                    "entries of "
                    + ", ".join(
                        f"{size} bytes ({m:,})" for size, m in zip(sizes.tolist(), seen.tolist())
                    )
                )
            if wrong_width.any():
                widths = sorted(set(width[wrong_width].tolist()))
                found.append(
                    f"{len(np.unique(r[wrong_width])):,} records whose lists have {widths} "
                    f"entries for {seq_len} positions"
                )
            if RECORD_TIME_COLUMN in record_batch.schema.names:
                bad_rows = pa.array(np.unique(r[invalid]))
                t = pc.min_max(record_batch.column(RECORD_TIME_COLUMN).take(bad_rows)).as_py()
                if t["min"] is not None:
                    found.append(
                        f"their records' {RECORD_TIME_COLUMN} {t['min']} to {t['max']} "
                        f"({_utc(t['min'])} to {_utc(t['max'])})"
                    )
            widths_wanted = " or ".join(str(w) for w in EXACT_DIMS)
            detail = f"{'; '.join(found)}; want {widths_wanted} bytes, one per record position"
        counts.exact = int(exact.sum())
        counts.invalid = int(invalid.sum())
    counts.per_ad = int(np.count_nonzero(src[r, c] == SRC_PER_AD))
    EXACT_LOG.note(counts, detail)
    return emb, src
