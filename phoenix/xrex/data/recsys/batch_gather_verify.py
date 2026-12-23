# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import functools
import inspect
import logging
import threading
import typing

import numpy as np

from xrex.data.recsys import batch_gather_ops as _ops
from xrex.data.recsys import teacher_ad_table as teacher_ad

rank_logger = logging.getLogger(__name__)

VALID_BATCH_GATHER_MODES: tuple[str, ...] = ("rust", "numpy", "legacy")
BatchGatherMode = typing.Literal["rust", "numpy", "legacy"]
DEFAULT_BATCH_GATHER_MODE: BatchGatherMode = "legacy"

_VERIFY_LOCK = threading.Lock()
_VERIFY_RNG_LOCK = threading.Lock()
_VERIFY_COUNT: int = 0
_VERIFY_DONE_COUNT: int = 0
_VERIFY_MISMATCH_COUNT: int = 0
_VERIFY_MISMATCH_REPORTED: int = 0
_VERIFY_TRIPPED_LEGACY: bool = False
_MODE_LOGGED: set[str] = set()


def reset_verify_state() -> None:
    global _VERIFY_COUNT, _VERIFY_DONE_COUNT
    global _VERIFY_MISMATCH_COUNT, _VERIFY_MISMATCH_REPORTED, _VERIFY_TRIPPED_LEGACY
    with _VERIFY_LOCK:
        _VERIFY_COUNT = 0
        _VERIFY_DONE_COUNT = 0
        _VERIFY_MISMATCH_COUNT = 0
        _VERIFY_MISMATCH_REPORTED = 0
        _VERIFY_TRIPPED_LEGACY = False


def take_batch_gather_verify_mismatches() -> int:
    global _VERIFY_MISMATCH_REPORTED
    with _VERIFY_LOCK:
        delta = _VERIFY_MISMATCH_COUNT - _VERIFY_MISMATCH_REPORTED
        _VERIFY_MISMATCH_REPORTED = _VERIFY_MISMATCH_COUNT
        return delta


def _claim_verify_slot(limit: int) -> tuple[int, int] | None:
    if limit <= 0:
        return None
    global _VERIFY_COUNT
    with _VERIFY_LOCK:
        if _VERIFY_COUNT >= limit:
            return None
        _VERIFY_COUNT += 1
        return _VERIFY_COUNT, limit


def _log_batch_gather_mode_once(mode: str) -> None:
    if mode not in _MODE_LOGGED:
        with _VERIFY_LOCK:
            if mode not in _MODE_LOGGED:
                _MODE_LOGGED.add(mode)
                rank_logger.info("recsys_batch: batch_gather_mode=%s", mode)


def assert_batch_parity(a: typing.Any, b: typing.Any, path: str = "batch") -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            raise AssertionError(
                f"verify_batch_gather_batches key mismatch at {path}: {set(a.keys()) ^ set(b.keys())}"
            )
        for k in a:
            assert_batch_parity(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(
                f"verify_batch_gather_batches shape/dtype mismatch at {path}: "
                f"{a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
            )
        if not np.array_equal(a, b, equal_nan=a.dtype.kind in ("f", "c")):
            raise AssertionError(f"verify_batch_gather_batches value mismatch at {path}")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        raise AssertionError(
            f"verify_batch_gather_batches type mismatch at {path}: "
            f"{type(a).__name__} vs {type(b).__name__}"
        )
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(
                f"verify_batch_gather_batches length mismatch at {path}: {len(a)} != {len(b)}"
            )
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            assert_batch_parity(x, y, f"{path}[{i}]")
    elif a != b:
        raise AssertionError(f"verify_batch_gather_batches mismatch at {path}: {a!r} != {b!r}")


def _memoize_embedding_lookup(fn: typing.Any, enabled: bool) -> typing.Any:
    if fn is None or not enabled:
        return fn
    cache: dict[tuple[bytes, tuple[int, ...], bytes, tuple[int, ...], str], np.ndarray] = {}

    def _wrapped(ids: np.ndarray, valid: np.ndarray, out: np.ndarray) -> None:
        key = (
            np.ascontiguousarray(ids).tobytes(),
            ids.shape,
            np.ascontiguousarray(valid).tobytes(),
            out.shape,
            str(out.dtype),
        )
        cached = cache.get(key)
        if cached is not None:
            out[...] = cached
            return
        fn(ids, valid, out)
        cache[key] = out.copy()

    return _wrapped


@functools.lru_cache(maxsize=8)
def _legacy_option_plan(
    fast_fn: typing.Callable[..., typing.Any], legacy_fn: typing.Callable[..., typing.Any]
) -> tuple[frozenset[str] | None, dict[str, typing.Any]]:
    known = inspect.signature(legacy_fn).parameters
    if any(option.kind is option.VAR_KEYWORD for option in known.values()):
        return None, {}
    options = inspect.signature(fast_fn).parameters
    defaults = {name: option.default for name, option in options.items() if name not in known}
    return frozenset(known), defaults


def _legacy_kwargs(
    fast_fn: typing.Callable[..., typing.Any],
    legacy_fn: typing.Callable[..., typing.Any],
    call_kwargs: dict[str, typing.Any],
) -> dict[str, typing.Any]:
    known, defaults = _legacy_option_plan(fast_fn, legacy_fn)
    if known is None:
        return call_kwargs
    unknown = [name for name in call_kwargs if name not in known]
    if not unknown:
        return call_kwargs
    on = [
        name
        for name in unknown
        if name not in defaults or not _equals(call_kwargs[name], defaults[name])
    ]
    if on:
        raise NotImplementedError(
            f"the legacy conversion does not have {', '.join(on)}: set batch_gather_mode to 'rust' "
            "or 'numpy', and verify_batch_gather_batches=0"
        )
    return {name: value for name, value in call_kwargs.items() if name in known}


def _equals(value: typing.Any, default: typing.Any) -> bool:
    if value is default:
        return True
    try:
        equal = value == default
    except (TypeError, ValueError):
        return False
    return isinstance(equal, (bool, np.bool_)) and bool(equal)


def dispatch_from_record_batch(
    fast_fn: typing.Callable[..., typing.Any],
    legacy_fn: typing.Callable[..., typing.Any],
    call_kwargs: dict[str, typing.Any],
    *,
    batch_gather_mode: str | None,
    verify_batch_gather_batches: int,
) -> typing.Any:
    mode = DEFAULT_BATCH_GATHER_MODE if batch_gather_mode is None else batch_gather_mode
    if mode not in VALID_BATCH_GATHER_MODES:
        raise ValueError(
            f"batch_gather_mode must be one of {VALID_BATCH_GATHER_MODES}, got {mode!r}"
        )
    _log_batch_gather_mode_once(mode)

    if mode == "legacy" or _VERIFY_TRIPPED_LEGACY:
        return legacy_fn(**_legacy_kwargs(fast_fn, legacy_fn, call_kwargs))

    may_verify = (
        verify_batch_gather_batches > 0 and _VERIFY_DONE_COUNT < verify_batch_gather_batches
    )

    def _run_fast_and_maybe_verify() -> typing.Any:
        global _VERIFY_DONE_COUNT, _VERIFY_MISMATCH_COUNT, _VERIFY_TRIPPED_LEGACY
        hist_url_fn = _memoize_embedding_lookup(call_kwargs["history_url_embedding_fn"], may_verify)
        cand_emb_fn = _memoize_embedding_lookup(call_kwargs["candidate_embedding_fn"], may_verify)
        fast_kwargs = {
            **call_kwargs,
            "history_url_embedding_fn": hist_url_fn,
            "candidate_embedding_fn": cand_emb_fn,
        }
        if may_verify and fast_kwargs.get("teacher_ad_table") is not None:
            fast_kwargs["teacher_ad_table"] = teacher_ad.current(fast_kwargs["teacher_ad_table"])
        replay_kwargs = _legacy_kwargs(fast_fn, legacy_fn, fast_kwargs) if may_verify else {}
        rng_state = np.random.get_state() if may_verify else None

        prev_use_rust = getattr(_ops._RUST_BATCH_GATHER_LOCAL, "use_rust", True)
        _ops._RUST_BATCH_GATHER_LOCAL.use_rust = mode == "rust"
        try:
            actual_backend = "rust" if _ops.get_rust_batch_gather() is not None else "numpy"
            batch = fast_fn(**fast_kwargs)
        finally:
            _ops._RUST_BATCH_GATHER_LOCAL.use_rust = prev_use_rust

        verify_slot = _claim_verify_slot(verify_batch_gather_batches) if may_verify else None
        if verify_slot is not None:
            idx, limit = verify_slot
            try:
                if rng_state is not None:
                    np.random.set_state(rng_state)
                legacy_kwargs = {
                    **replay_kwargs,
                    "drop_counts": None,
                    "truncation_counts": None,
                }
                legacy_batch = legacy_fn(**legacy_kwargs)
                try:
                    assert_batch_parity(batch, legacy_batch, "from_record_batch")
                except AssertionError as exc:
                    with _VERIFY_LOCK:
                        _VERIFY_MISMATCH_COUNT += 1
                        _VERIFY_TRIPPED_LEGACY = True
                        mismatches = _VERIFY_MISMATCH_COUNT
                    rank_logger.error(
                        "verify_batch_gather_batches: mismatch #%d on batch %d/%d "
                        "(requested=%s, actual=%s): %s — switching this process stickily to legacy",
                        mismatches,
                        idx,
                        limit,
                        mode,
                        actual_backend,
                        exc,
                    )
                    return legacy_batch
                if idx == limit:
                    with _VERIFY_LOCK:
                        mismatches = _VERIFY_MISMATCH_COUNT
                    rank_logger.info(
                        "verify_batch_gather_batches: checked %d/%d whole batches against legacy "
                        "(mismatches=%d, requested=%s, actual=%s)",
                        idx,
                        limit,
                        mismatches,
                        mode,
                        actual_backend,
                    )
            finally:
                with _VERIFY_LOCK:
                    _VERIFY_DONE_COUNT += 1
        return batch

    if may_verify:
        with _VERIFY_RNG_LOCK:
            if _VERIFY_TRIPPED_LEGACY:
                return legacy_fn(**_legacy_kwargs(fast_fn, legacy_fn, call_kwargs))
            may_verify = (
                verify_batch_gather_batches > 0 and _VERIFY_DONE_COUNT < verify_batch_gather_batches
            )
            return _run_fast_and_maybe_verify()
    return _run_fast_and_maybe_verify()


def with_batch_gather_mode[**P, R](convert: typing.Callable[P, R]) -> typing.Callable[P, R]:
    signature = inspect.signature(convert)

    @functools.wraps(convert)
    def dispatching(*args: P.args, **kwargs: P.kwargs) -> R:
        from xrex.data.recsys._recsys_batch_legacy import from_record_batch_legacy

        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        call_kwargs = bound.arguments
        mode = call_kwargs.pop("batch_gather_mode")
        check = call_kwargs.pop("verify_batch_gather_batches")
        return dispatch_from_record_batch(
            convert,
            from_record_batch_legacy,
            call_kwargs,
            batch_gather_mode=mode,
            verify_batch_gather_batches=check,
        )

    return dispatching
