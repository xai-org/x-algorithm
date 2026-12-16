# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import json
import logging
import math
import threading
from dataclasses import asdict, dataclass
from typing import Callable, Protocol, final

logger = logging.getLogger("rank")

WINDOW_UNKNOWN = 1 << 62

COORDINATION_TIMEOUT_MS = 2 * 60 * 60 * 1000

MAX_FAILED_COUNTS = 3

EXTEND_WITHIN_CHECKS = 5

LAST_CHECK_WAIT_SECONDS = 10 * 60


_MAX_CATCHUP_SECONDS = 10 * 365 * 86400.0


@dataclass(frozen=True)
class DataEnd:
    end_batch_id: int
    max_steps: int
    start_batch_id: int | None = None
    end_batch_timestamp_ms: int | None = None
    realtime_samples_per_sec: float | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class CatchupEstimate:
    speedup_over_realtime: float
    offline_samples_per_sec: float
    realtime_samples_per_sec: float
    backlog_samples: float
    seconds_to_catchup: float | None
    estimated_finish_unix_seconds: float | None

    @property
    def total_samples_to_catchup(self) -> float | None:
        if self.seconds_to_catchup is None:
            return None
        return self.offline_samples_per_sec * self.seconds_to_catchup


@final
class CatchupEtaTracker:
    def __init__(
        self,
        *,
        global_batch_size: int,
        step_time_warmup_steps: int = 10,
        min_calibration_steps: int = 50,
        step_time_ema_decay: float = 0.998,
    ):
        if global_batch_size <= 0:
            raise ValueError(f"global_batch_size must be positive, got {global_batch_size}")
        if step_time_warmup_steps < 0:
            raise ValueError(
                f"step_time_warmup_steps must be non-negative, got {step_time_warmup_steps}"
            )
        if min_calibration_steps <= 0:
            raise ValueError(f"min_calibration_steps must be positive, got {min_calibration_steps}")
        if not (0.0 <= step_time_ema_decay < 1.0):
            raise ValueError(f"step_time_ema_decay must be in [0, 1), got {step_time_ema_decay}")

        self._global_batch_size = global_batch_size
        self._step_time_warmup_steps = step_time_warmup_steps
        self._min_calibration_steps = min_calibration_steps
        self._step_time_ema_decay = step_time_ema_decay
        self._step_time_ema_seconds: float = 0.0
        self._num_recorded_steps: int = 0
        self._data_end_observed_unix_seconds: float | None = None
        self._realtime_samples_per_sec: float | None = None

    def update_data_end(self, data_end: DataEnd, *, now_unix_seconds: float) -> None:
        self._data_end_observed_unix_seconds = (
            data_end.end_batch_timestamp_ms / 1000.0
            if data_end.end_batch_timestamp_ms is not None
            else now_unix_seconds
        )
        if data_end.realtime_samples_per_sec is not None:
            self._realtime_samples_per_sec = data_end.realtime_samples_per_sec

    def record_step(
        self,
        *,
        soft_step: int,
        current_step: int,
        max_steps: int,
        step_time_seconds: float,
        now_unix_seconds: float,
        is_data_end_frozen: bool = False,
    ) -> CatchupEstimate | None:
        if (
            soft_step < self._step_time_warmup_steps
            or not math.isfinite(step_time_seconds)
            or step_time_seconds <= 0
        ):
            return None

        decay = self._step_time_ema_decay
        self._step_time_ema_seconds = (
            decay * self._step_time_ema_seconds + (1.0 - decay) * step_time_seconds
        )
        self._num_recorded_steps += 1
        if (
            self._num_recorded_steps < self._min_calibration_steps
            or self._realtime_samples_per_sec is None
            or not math.isfinite(self._realtime_samples_per_sec)
            or self._realtime_samples_per_sec <= 0
        ):
            return None

        mean_step_time_seconds = self._step_time_ema_seconds / (
            1.0 - decay**self._num_recorded_steps
        )
        offline_samples_per_sec = self._global_batch_size / mean_step_time_seconds
        realtime_samples_per_sec = self._realtime_samples_per_sec

        remaining_samples = float(max(0, max_steps - current_step) * self._global_batch_size)
        speedup_over_realtime = offline_samples_per_sec / realtime_samples_per_sec

        if is_data_end_frozen:
            backlog_samples = remaining_samples
            seconds_to_catchup: float | None = remaining_samples / offline_samples_per_sec
        else:
            arrived_since_observation_samples = 0.0
            if self._data_end_observed_unix_seconds is not None:
                elapsed_since_observation_seconds = max(
                    0.0, now_unix_seconds - self._data_end_observed_unix_seconds
                )
                arrived_since_observation_samples = (
                    elapsed_since_observation_seconds * realtime_samples_per_sec
                )
            backlog_samples = remaining_samples + arrived_since_observation_samples
            if speedup_over_realtime > 1.0:
                candidate_seconds = backlog_samples / (
                    offline_samples_per_sec - realtime_samples_per_sec
                )
                seconds_to_catchup = (
                    candidate_seconds
                    if math.isfinite(candidate_seconds)
                    and candidate_seconds <= _MAX_CATCHUP_SECONDS
                    else None
                )
            else:
                seconds_to_catchup = None

        estimated_finish_unix_seconds = (
            now_unix_seconds + seconds_to_catchup if seconds_to_catchup is not None else None
        )
        return CatchupEstimate(
            speedup_over_realtime=speedup_over_realtime,
            offline_samples_per_sec=offline_samples_per_sec,
            realtime_samples_per_sec=realtime_samples_per_sec,
            backlog_samples=backlog_samples,
            seconds_to_catchup=seconds_to_catchup,
            estimated_finish_unix_seconds=estimated_finish_unix_seconds,
        )


class Coordination(Protocol):
    def max_over_processes(self, key: str, round_: int, value: int) -> int: ...

    def broadcast_from_process_0(self, key: str, round_: int, value: str | None) -> str: ...


@final
class KeyValueCoordination:
    def __init__(self, client, process_index: int, process_count: int):
        self._client = client
        self._process_index = process_index
        self._process_count = process_count

    def max_over_processes(self, key: str, round_: int, value: int) -> int:
        from xrex.train.trainer_recsys import max_over_processes

        return max_over_processes(self._client, key, round_, value, COORDINATION_TIMEOUT_MS)

    def broadcast_from_process_0(self, key: str, round_: int, value: str | None) -> str:
        if self._process_count == 1:
            assert value is not None
            return value
        round_key = f"{key}/{round_}"
        if self._process_index == 0:
            assert value is not None
            self._client.key_value_set(round_key, value)
            if round_ > 2:
                self._client.key_value_delete(f"{key}/{round_ - 3}")
        return self._client.blocking_key_value_get(round_key, COORDINATION_TIMEOUT_MS)


_ERROR = "error"


def agree(
    coordination: Coordination, key: str, round_: int, decide: Callable[[], dict] | None
) -> dict:
    failure: Exception | None = None
    message: str | None = None
    if decide is not None:
        try:
            message = json.dumps(decide())
        except Exception as e:
            failure = e
            cause = f" ({e.__cause__!r})" if e.__cause__ is not None else ""
            message = json.dumps({_ERROR: f"{type(e).__name__}: {e}{cause}"})
    payload = json.loads(coordination.broadcast_from_process_0(key, round_, message))
    if failure is not None:
        raise failure
    if _ERROR in payload:
        raise RuntimeError(f"follow_data_end: process 0 failed: {payload[_ERROR]}")
    return payload


def can_move_end(end_batch_id: int, furthest_window_start: int, window: int) -> bool:
    last_window_start = ((end_batch_id - 1) // window) * window
    return furthest_window_start + window < last_window_start


@final
class _Probe:
    def __init__(self, probe: Callable[[int], DataEnd | None], end_batch_id: int):
        self.result: DataEnd | None = None
        self.error: BaseException | None = None
        self._done = threading.Event()

        def run() -> None:
            try:
                self.result = probe(end_batch_id)
            except BaseException as e:
                self.error = e
            finally:
                self._done.set()

        threading.Thread(target=run, name="follow_data_end_probe", daemon=True).start()

    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout_seconds: float) -> bool:
        return self._done.wait(timeout_seconds)


@final
class DataEndFollower:
    def __init__(
        self,
        *,
        data_end: DataEnd,
        window: int,
        check_every_n: int,
        is_process_0: bool,
        probe: Callable[[int], DataEnd | None],
        coordination: Coordination,
        key_prefix: str = "follow_data_end",
        freeze_at_remaining_steps: int | None = None,
    ):
        if freeze_at_remaining_steps is None and window <= 0:
            raise ValueError(f"window must be positive, got {window}")
        if freeze_at_remaining_steps is not None and freeze_at_remaining_steps < 0:
            raise ValueError(
                f"freeze_at_remaining_steps must be non-negative, got {freeze_at_remaining_steps}"
            )
        if check_every_n <= 0:
            raise ValueError(f"check_every_n must be positive, got {check_every_n}")
        self._data_end = data_end
        self._window = window
        self._freeze_at_remaining_steps = freeze_at_remaining_steps
        self._check_every_n = check_every_n
        self._is_process_0 = is_process_0
        self._probe_fn = probe
        self._coordination = coordination
        self._key_prefix = key_prefix
        self._round = 0
        self._frozen = False
        self._failed_counts = 0
        self._probe: _Probe | None = None
        if is_process_0 and freeze_at_remaining_steps is None:
            self._probe = _Probe(probe, data_end.end_batch_id)

    @property
    def data_end(self) -> DataEnd:
        return self._data_end

    @property
    def frozen(self) -> bool:
        return self._frozen

    def check(
        self,
        soft_step: int,
        reader_window_start: int | None = None,
        *,
        current_step: int | None = None,
    ) -> DataEnd | None:
        if self._frozen or soft_step == 0 or soft_step % self._check_every_n:
            return None

        furthest = WINDOW_UNKNOWN
        if self._freeze_at_remaining_steps is not None:
            if current_step is None:
                raise ValueError("current_step is required when freeze_at_remaining_steps is set")
        else:
            furthest = self._coordination.max_over_processes(
                f"{self._key_prefix}/window",
                self._round,
                WINDOW_UNKNOWN if reader_window_start is None else reader_window_start,
            )
        round_ = self._round
        self._round += 1
        decision = agree(
            self._coordination,
            f"{self._key_prefix}/decision",
            round_,
            (lambda: self._decide(furthest, current_step=current_step))
            if self._is_process_0
            else None,
        )

        if decision.get("frozen"):
            self._frozen = True
            self._probe = None
            if self._freeze_at_remaining_steps is not None:
                assert current_step is not None
                logger.info(
                    "follow_data_end: frozen, end_batch_id=%d, max_steps=%d, "
                    "remaining_steps=%d, freeze_at_remaining_steps=%d",
                    self._data_end.end_batch_id,
                    self._data_end.max_steps,
                    self._data_end.max_steps - current_step,
                    self._freeze_at_remaining_steps,
                )
            else:
                logger.info(
                    "follow_data_end: a reader reached window %d, within one window of the end; "
                    "the data end stays at batch_id %d (max_steps=%d)",
                    furthest,
                    self._data_end.end_batch_id,
                    self._data_end.max_steps,
                )
            return None
        if "end_batch_id" not in decision:
            return None

        new = DataEnd(
            end_batch_id=decision["end_batch_id"],
            max_steps=decision["max_steps"],
            end_batch_timestamp_ms=decision.get("end_batch_timestamp_ms"),
            realtime_samples_per_sec=decision.get("realtime_samples_per_sec"),
        )
        old = self._data_end
        self._data_end = new
        logger.info(
            "follow_data_end: data end moved from batch_id %d to %d, max_steps %d -> %d",
            old.end_batch_id,
            new.end_batch_id,
            old.max_steps,
            new.max_steps,
        )
        self._probe = None
        if self._is_process_0 and self._freeze_at_remaining_steps is None:
            self._probe = _Probe(self._probe_fn, new.end_batch_id)
        return new

    def _decide(self, furthest_window_start: int, *, current_step: int | None = None) -> dict:
        if self._freeze_at_remaining_steps is not None:
            assert current_step is not None
            remaining_steps = self._data_end.max_steps - current_step
            steps_until_freeze = remaining_steps - self._freeze_at_remaining_steps
            if steps_until_freeze <= 0:
                return {"frozen": True}
            if steps_until_freeze > EXTEND_WITHIN_CHECKS * self._check_every_n:
                return {}
            is_last_check_before_freeze = steps_until_freeze <= self._check_every_n
            if self._probe is None:
                self._probe = _Probe(self._probe_fn, self._data_end.end_batch_id)
                if not is_last_check_before_freeze:
                    return {}
            if is_last_check_before_freeze and not self._probe.wait(LAST_CHECK_WAIT_SECONDS):
                logger.warning(
                    "follow_data_end: the count of new data did not finish within %ds of the "
                    "last check before the data end",
                    LAST_CHECK_WAIT_SECONDS,
                )
        else:
            if furthest_window_start == WINDOW_UNKNOWN:
                return {}
            if not can_move_end(self._data_end.end_batch_id, furthest_window_start, self._window):
                return {"frozen": True}

        probe = self._probe
        if probe is None or not probe.done():
            return {}
        if probe.error is not None:
            self._failed_counts += 1
            if self._failed_counts >= MAX_FAILED_COUNTS:
                raise RuntimeError(
                    "follow_data_end: counting steps to the new data end failed "
                    f"{self._failed_counts} times in a row"
                ) from probe.error
            logger.warning(
                "follow_data_end: counting steps to the new data end failed (%d of %d in a row); "
                "trying again at the next check: %r",
                self._failed_counts,
                MAX_FAILED_COUNTS,
                probe.error,
            )
            self._probe = _Probe(self._probe_fn, self._data_end.end_batch_id)
            return {}
        self._failed_counts = 0
        found = probe.result
        if found is None or found.end_batch_id <= self._data_end.end_batch_id:
            self._probe = _Probe(self._probe_fn, self._data_end.end_batch_id)
            return {}
        if found.max_steps < self._data_end.max_steps:
            raise RuntimeError(
                f"follow_data_end: more data ({self._data_end.end_batch_id} -> "
                f"{found.end_batch_id} batch_ids) counted fewer steps "
                f"({self._data_end.max_steps} -> {found.max_steps})"
            )
        return found.to_dict()
