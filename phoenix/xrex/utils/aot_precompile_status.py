# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import pathlib
import re
import select
import signal
import threading
import time
import uuid
from typing import Any, Callable

logger = logging.getLogger(__name__)

VERSION = 1
LIVE = ("pending", "running")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def path(cache_dir: str | os.PathLike, run: str) -> pathlib.Path:
    named = re.sub(r"[^A-Za-z0-9._-]", "_", run)[:80]
    if named != run:
        named += "." + hashlib.sha256(run.encode("utf-8")).hexdigest()[:12]
    return pathlib.Path(cache_dir) / f"precompile.status.{named}.json"


def read(cache_dir: str | os.PathLike, run: str) -> dict[str, Any] | None:
    try:
        with open(path(cache_dir, run), encoding="utf-8") as f:
            status = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(status, dict) or status.get("version") != VERSION:
        return None
    if status.get("run") != run:
        return None
    return status


class Writer:
    def __init__(
        self,
        cache_dir: str | os.PathLike,
        run: str,
        *,
        world_size: int,
        task: int | None = None,
        interval: float = 2.0,
        written: Callable[[pathlib.Path], None] | None = None,
        stop_signal: int | None = None,
        stop_on: tuple[int, ...] = (signal.SIGTERM,),
    ) -> None:
        self.path = path(cache_dir, run)
        self._cache_dir, self._run = cache_dir, run
        self._interval = interval
        self._written = written
        self._stop_signal = stop_signal
        self._stop_on = frozenset(int(number) for number in stop_on)
        self._lock = threading.Lock()
        self._ended = threading.Event()
        self._thread: threading.Thread | None = None
        self._status: dict[str, Any] = {
            "version": VERSION,
            "run": run,
            "writer": uuid.uuid4().hex[:12],
            "generation": 1,
            "task": task,
            "state": "running",
            "phase": "preparing",
            "beat": 0,
            "started_at": _now(),
            "updated_at": _now(),
            "world_size": world_size,
            "executables": {},
            "error": None,
        }

    def start(self) -> None:
        there = read(self._cache_dir, self._run)
        if there is not None and isinstance(there.get("generation"), int):
            self._status["generation"] = there["generation"] + 1
        self._write()
        self._thread = threading.Thread(target=self._beat, name="precompile-status", daemon=True)
        self._thread.start()

    def compiling(self, name: str, cache_key: str | None) -> None:
        self._write(
            phase="compiling",
            executable=(name, {"state": "compiling", "cache_key": cache_key, "since": _now()}),
        )

    def done(self, name: str, summary: dict[str, Any]) -> None:
        entry = {"state": "done"}
        entry.update(
            {k: summary[k] for k in ("cache_key", "cache_hit", "compile_seconds") if k in summary}
        )
        self._write(phase="compiling", executable=(name, entry))

    def finish(self, state: str, error: str | None = None) -> None:
        with self._lock:
            ended = self._ended.is_set()
            self._ended.set()
        if not ended:
            self._write(state=state, error=error, final=True)
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)

    def _beat(self) -> None:
        while not self._ended.is_set():
            if self._stop_signal is None:
                if self._ended.wait(self._interval):
                    return
            else:
                readable, _, _ = select.select([self._stop_signal], [], [], self._interval)
                if readable and self._told_to_end() and not self._ended.is_set():
                    self.finish("stopped", "the precompile was told to end")
                    return
            self._write()

    def _told_to_end(self) -> bool:
        try:
            came = os.read(self._stop_signal, 256)
        except BlockingIOError:
            return False
        except OSError:
            return False
        return any(number in self._stop_on for number in came)

    def _write(
        self,
        *,
        state: str | None = None,
        phase: str | None = None,
        executable: tuple[str, dict[str, Any]] | None = None,
        error: str | None = None,
        final: bool = False,
    ) -> None:
        with self._lock:
            if self._ended.is_set() and not final:
                return
            status = self._status
            there = read(self._cache_dir, self._run)
            if there is not None and _later(there, status):
                logger.warning(
                    "%s is now kept by a later precompile of %s (%s); this one writes no "
                    "more to it.",
                    self.path,
                    self._run,
                    there.get("writer"),
                )
                self._ended.set()
                return
            if state is not None:
                status["state"] = state
            if phase is not None:
                status["phase"] = phase
            if executable is not None:
                status["executables"][executable[0]] = executable[1]
            if error is not None:
                status["error"] = error[:1000]
            status["beat"] += 1
            status["updated_at"] = _now()
            _replace(self.path, status, self._written)


def _later(there: dict[str, Any], mine: dict[str, Any]) -> bool:
    if there.get("writer") == mine["writer"]:
        return False
    generation = there.get("generation")
    if not isinstance(generation, int):
        return False
    return (generation, str(there.get("writer"))) > (mine["generation"], mine["writer"])


def _replace(
    file: pathlib.Path,
    status: dict[str, Any],
    written: Callable[[pathlib.Path], None] | None = None,
) -> None:
    tmp = file.with_name(f"{file.name}.tmp.{uuid.uuid4().hex}")
    try:
        tmp.write_text(json.dumps(status, sort_keys=True), encoding="utf-8")
        os.replace(tmp, file)
        if written is not None:
            written(file)
    except OSError as e:
        logger.warning("could not write %s: %s", file, e)
        try:
            tmp.unlink()
        except OSError:
            pass


def _mark_dead(
    cache_dir: str | os.PathLike, run: str, status: dict[str, Any], stale_s: float
) -> None:
    there = read(cache_dir, run)
    if there is None or (there.get("writer"), there.get("beat")) != (
        status.get("writer"),
        status.get("beat"),
    ):
        return
    dead = dict(status)
    dead["state"] = "stopped"
    dead["error"] = (
        f"its beat did not move for {stale_s:.0f}s: marked stopped by the trainer on "
        f"{os.uname().nodename}"
    )
    dead["updated_at"] = _now()
    _replace(path(cache_dir, run), dead)


_waited_s = 0.0


def wait(
    cache_dir: str | os.PathLike,
    run: str,
    name: str,
    entry: pathlib.Path,
    *,
    wait_s: float,
    stale_s: float,
    poll_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    global _waited_s
    started = clock()
    beat, moved_at, said = None, started, False
    while not entry.is_file():
        status = read(cache_dir, run)
        if status is None or status.get("state") not in LIVE:
            break
        executable = (status.get("executables") or {}).get(name) or {}
        its_key = executable.get("cache_key")
        if its_key is not None and its_key != entry.name:
            logger.warning(
                f"AOT precompile: it compiles {name} as {its_key}, this run needs {entry.name}; "
                "compiling it here."
            )
            break
        if executable.get("state") == "done":
            break
        now = clock()
        if status.get("beat") != beat:
            beat, moved_at = status.get("beat"), now
        elif now - moved_at >= stale_s:
            logger.warning(
                f"AOT precompile: its status ({path(cache_dir, run).name}) has not moved for {stale_s:.0f}s; "
                f"not waiting for it to compile {name} any longer."
            )
            _mark_dead(cache_dir, run, status, stale_s)
            break
        if _waited_s + (now - started) >= wait_s:
            logger.warning(
                f"AOT precompile: waited {wait_s:.0f}s for it in all; compiling {name} here."
            )
            break
        if not said:
            said = True
            doing = executable.get("state") or status.get("phase") or status.get("state")
            logger.info(
                f"AOT precompile: waiting for it to deliver {name} ({doing}; task "
                f"{status.get('task')}) instead of compiling it here."
            )
        sleep(poll_s)
    waited = clock() - started if said else 0.0
    _waited_s += waited
    return waited
