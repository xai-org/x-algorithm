# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import atexit
import collections
import concurrent.futures
import contextlib
import datetime
import functools
import json
import logging
import math
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, TypeVar, final
from urllib.parse import urlsplit

try:
    import fcntl
except ImportError:
    fcntl = None

import pyarrow.fs as pafs
from serde.json import from_json, to_json

from xrex import settings
from xrex.utils import metadata
from xrex.utils.metadata import CheckpointMeta, Jsonable, LoadType, Run
from xrex.utils.toolbox_notify import notify_checkpoint_async

logger = logging.getLogger(__name__)
rank_logger = logging.getLogger("rank")

_T = TypeVar("_T")

MIRROR_DIRNAME = "_o2"
COMMIT_FILENAME = "commit.json"
_COMPLETION_MARKERS = frozenset({metadata.COMPLETED_FILENAME, ".COMPLETED"})
RESTORE_DIRNAME = ".o2_restore"

_PROCESS_DIR = re.compile(r"ocdbt\.process_(\d+)")
_INVALID_KEY_CHARS = metadata.O2_INVALID_KEY_CHARS
_MAX_OBJECT_BYTES = 10_000 * 10 * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024
_SMALL_FILE_BYTES = 1024 * 1024
_DOWNLOAD_CHUNK_BYTES = 32 * 1024 * 1024
_COPY_ATTEMPTS = 3
_MAX_WAITING_UPLOADS = 2
TRANSFER_CONCURRENCY = 16
UPLOAD_TIMEOUT_SECS = 3600.0
UPLOAD_WAIT_SECS_WITH_FILESYSTEM = 300.0
_OPTIONAL_DISCOVERY_SECS = 60.0
_CLEAN_INTERVAL_SECS = 300.0
_STALE_UNCOMMITTED_SECS = UPLOAD_TIMEOUT_SECS + 300.0

_poll_secs = 2.0
_exiting = threading.Event()
atexit.register(_exiting.set)


class CheckpointUploadError(RuntimeError):
    pass


is_o2_path = metadata.is_o2_path


def _key(url: str) -> str:
    if not is_o2_path(url):
        raise ValueError(f"{url!r} is not an o2:// URL")
    return url.removeprefix(metadata.O2_SCHEME).rstrip("/")


def _url(key: str) -> str:
    return f"{metadata.O2_SCHEME}{key}"


def _o2_user() -> Optional[str]:
    user = (os.environ.get("XAI_USER") or "").strip()
    if not user:
        return None
    if "/" in user or user in (".", ".."):
        raise ValueError(
            f"XAI_USER={user!r} must be a single path segment when namespacing O2 checkpoints"
        )
    _check_key(user)
    return user


def _with_user_prefix(key: str, user: Optional[str]) -> str:
    if user is None:
        return key
    bucket, _, rest = key.partition("/")
    if not bucket:
        raise ValueError(f"{_url(key)!r} is missing an O2 bucket name")
    rest = rest.lstrip("/")
    if not rest:
        return f"{bucket}/{user}"
    first, _, _ = rest.partition("/")
    if first == user:
        return f"{bucket}/{rest}"
    return f"{bucket}/{user}/{rest}"


def o2_root(checkpoint_dir: Optional[str]) -> Optional[str]:
    _, url = metadata.split_checkpoint_dir(checkpoint_dir)
    if url is None:
        return None
    key = _key(url)
    if not key or key.startswith("/"):
        raise ValueError(f"{url!r} is missing an O2 bucket name")
    _check_key(key)
    key = _with_user_prefix(key, _o2_user())
    return _url(key)


def is_o2_only(checkpoint_dir: Optional[str]) -> bool:
    path, url = metadata.split_checkpoint_dir(checkpoint_dir)
    return url is not None and path is None


def end_of_run_wait_secs(checkpoint_dir: Optional[str]) -> float:
    if is_o2_only(checkpoint_dir):
        return UPLOAD_TIMEOUT_SECS
    return UPLOAD_WAIT_SECS_WITH_FILESYSTEM


LOCAL_SCRATCH_DIR_ENV = "XREX_O2_LOCAL_SCRATCH_DIR"
SCRATCH_CLEANUP_ENV = "XREX_O2_SCRATCH_CLEANUP"
SCRATCH_STALE_SECS_ENV = "XREX_O2_SCRATCH_STALE_SECS"
DEFAULT_SCRATCH_STALE_SECS = 6 * 3600.0
_RANK_DIR_RE = re.compile(r"^rank_\d+$")
USE_RUST_UPLOAD_ENV = "XREX_O2_USE_RUST_UPLOAD"

_DEFAULT_RUST_O2_S3_BACKEND = "xai-o2"
_DEFAULT_RUST_O2_WRITE_CHUNK_SIZE_MIB = "64"
_DEFAULT_RUST_O2_MAX_CONCURRENT_WRITE_REQUESTS = "4"
_DEFAULT_RUST_O2_WRITE_CHUNK_CONCURRENCY = "4"


DIRECT_RESTORE_ENV = "XREX_O2_DIRECT_RESTORE"


def direct_o2_restore_enabled(checkpoint_dir: Optional[str] = None) -> bool:
    raw = os.environ.get(DIRECT_RESTORE_ENV)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no")
    return is_nfs_free_o2(checkpoint_dir)


def local_scratch_dir() -> Optional[str]:
    val = os.environ.get(LOCAL_SCRATCH_DIR_ENV, "").strip()
    return val or None


def is_nfs_free_o2(checkpoint_dir: Optional[str]) -> bool:
    return is_o2_only(checkpoint_dir) and local_scratch_dir() is not None


def local_scratch_checkpoint_path(
    checkpoint_dir: Optional[str],
    run_name: str,
    elapsed_samples: int,
    run_id: str,
    *,
    process_index: int = 0,
) -> str:
    scratch = local_scratch_dir()
    root = o2_root(checkpoint_dir)
    if scratch is None or root is None:
        raise ValueError(
            f"local_scratch_checkpoint_path requires O2-only checkpoint_dir and {LOCAL_SCRATCH_DIR_ENV}"
        )
    return os.path.join(
        scratch,
        f"rank_{process_index}",
        _key(root),
        run_name,
        f"elapsed_samples_{elapsed_samples:018d}",
        run_id,
    )


def _scratch_cleanup_enabled() -> bool:
    raw = os.environ.get(SCRATCH_CLEANUP_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _scratch_stale_secs(override: Optional[float] = None) -> float:
    if override is not None:
        if not math.isfinite(override) or override < 0:
            raise ValueError(f"stale_secs must be finite and >= 0, got {override!r}")
        return float(override)
    raw = (os.environ.get(SCRATCH_STALE_SECS_ENV) or "").strip()
    if not raw:
        return DEFAULT_SCRATCH_STALE_SECS
    try:
        val = float(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %.0fs",
            SCRATCH_STALE_SECS_ENV,
            raw,
            DEFAULT_SCRATCH_STALE_SECS,
        )
        return DEFAULT_SCRATCH_STALE_SECS
    if not math.isfinite(val) or val <= 0:
        logger.warning(
            "Invalid %s=%r (must be > 0); using default %.0fs",
            SCRATCH_STALE_SECS_ENV,
            raw,
            DEFAULT_SCRATCH_STALE_SECS,
        )
        return DEFAULT_SCRATCH_STALE_SECS
    return val


def _is_scratch_temp_name(name: str) -> bool:
    return name.startswith(".trash_") or metadata.ORBAX_TMP_DIR_SUFFIX in name


def _is_excluded_path(path: str, excluded: set[str]) -> bool:
    if not excluded:
        return False
    for candidate in (os.path.abspath(path), os.path.realpath(path)):
        for ex in excluded:
            if (
                candidate == ex
                or candidate.startswith(ex + os.sep)
                or ex.startswith(candidate + os.sep)
            ):
                return True
    return False


def _latest_local_mtime(path: str) -> Optional[float]:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode):
        return None
    latest = st.st_mtime
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    except OSError:
                        return None
                    if est.st_mtime > latest:
                        latest = est.st_mtime
                    if not stat.S_ISLNK(est.st_mode) and stat.S_ISDIR(est.st_mode):
                        stack.append(entry.path)
        except FileNotFoundError:
            continue
        except OSError:
            return None
    return latest


def _remove_scratch_dir(path: str) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as e:
        rank_logger.warning("Could not inspect stale local O2 scratch %s: %s", path, e)
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    try:
        shutil.rmtree(path)
        return True
    except FileNotFoundError:
        return False
    except OSError as e:
        rank_logger.warning("Could not remove stale local O2 scratch %s: %s", path, e)
        return False


def _sweep_own_run_scratch(own_run_dir: str, *, excluded: set[str]) -> list[str]:
    try:
        st = os.lstat(own_run_dir)
    except OSError:
        return []
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return []
    removed: list[str] = []
    try:
        with os.scandir(own_run_dir) as it:
            entries = list(it)
    except OSError:
        return removed
    for entry in entries:
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            continue
        if _is_scratch_temp_name(entry.name):
            if not _is_excluded_path(entry.path, excluded) and _remove_scratch_dir(entry.path):
                removed.append(entry.path)
        elif metadata.PATH1_RE.fullmatch(entry.name):
            try:
                with os.scandir(entry.path) as sub_it:
                    children = list(sub_it)
            except OSError:
                continue
            for child in children:
                if child.is_symlink() or not child.is_dir(follow_symlinks=False):
                    continue
                if not _is_excluded_path(child.path, excluded) and _remove_scratch_dir(child.path):
                    removed.append(child.path)
            if not _is_excluded_path(entry.path, excluded):
                try:
                    os.rmdir(entry.path)
                except OSError:
                    pass
    return removed


def _sweep_stale_tree(
    dir_path: str,
    *,
    excluded: set[str],
    stale_secs: float,
    now_secs: float,
    removed: list[str],
) -> bool:
    try:
        st = os.lstat(dir_path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    orig_mtime = st.st_mtime
    try:
        with os.scandir(dir_path) as it:
            entries = list(it)
    except OSError:
        return False

    did_remove = False
    for entry in entries:
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            continue
        if _is_scratch_temp_name(entry.name):
            if _is_excluded_path(entry.path, excluded):
                continue
            latest = _latest_local_mtime(entry.path)
            if latest is not None and (now_secs - latest) >= stale_secs:
                if _remove_scratch_dir(entry.path):
                    removed.append(entry.path)
                    did_remove = True
        elif metadata.PATH1_RE.fullmatch(entry.name):
            try:
                e_mtime = os.lstat(entry.path).st_mtime
                with os.scandir(entry.path) as sub_it:
                    children = list(sub_it)
            except OSError:
                continue
            removed_child = False
            for child in children:
                if child.is_symlink() or not child.is_dir(follow_symlinks=False):
                    continue
                if _is_excluded_path(child.path, excluded):
                    continue
                latest = _latest_local_mtime(child.path)
                if latest is not None and (now_secs - latest) >= stale_secs:
                    if _remove_scratch_dir(child.path):
                        removed.append(child.path)
                        removed_child = True
                        did_remove = True
            if not _is_excluded_path(entry.path, excluded) and (
                removed_child or (not children and (now_secs - e_mtime) >= stale_secs)
            ):
                try:
                    os.rmdir(entry.path)
                    did_remove = True
                except OSError:
                    pass
        else:
            if _sweep_stale_tree(
                entry.path,
                excluded=excluded,
                stale_secs=stale_secs,
                now_secs=now_secs,
                removed=removed,
            ):
                did_remove = True

    if not _is_excluded_path(dir_path, excluded) and (
        did_remove or (not entries and (now_secs - orig_mtime) >= stale_secs)
    ):
        try:
            os.rmdir(dir_path)
        except OSError:
            pass
    return did_remove


@contextlib.contextmanager
def _scratch_sweep_lock(scratch: str):
    if fcntl is None:
        yield True
        return
    lock_path = os.path.join(scratch, f".xrex-o2-sweep-{os.geteuid()}.lock")
    fd: Optional[int] = None
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if fd is not None:
            os.close(fd)
        yield False
        return
    except OSError as e:
        if fd is not None:
            os.close(fd)
        rank_logger.debug("Could not acquire O2 scratch sweep lock %s: %s", lock_path, e)
        yield False
        return
    try:
        yield True
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(fd)


def cleanup_stale_local_scratch(
    checkpoint_dir: Optional[str],
    run_name: str,
    *,
    process_index: int = 0,
    exclude_paths: Sequence[str] = (),
    stale_secs: Optional[float] = None,
    now_secs: Optional[float] = None,
) -> list[str]:
    if not _scratch_cleanup_enabled() or not is_nfs_free_o2(checkpoint_dir):
        return []
    scratch = local_scratch_dir()
    root = o2_root(checkpoint_dir)
    if scratch is None or root is None:
        return []
    try:
        st = os.lstat(scratch)
    except OSError:
        return []
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return []

    excluded: set[str] = set()
    for p in exclude_paths:
        if p:
            excluded.add(os.path.abspath(p))
            excluded.add(os.path.realpath(p))

    removed: list[str] = []
    scratch_abs = os.path.abspath(scratch)
    rank_root = os.path.abspath(os.path.join(scratch_abs, f"rank_{process_index}", _key(root)))
    if run_name and not os.path.isabs(run_name) and ".." not in Path(run_name).parts:
        own_run_dir = os.path.abspath(os.path.join(rank_root, run_name))
        if os.path.commonpath([rank_root, own_run_dir]) == rank_root and own_run_dir != rank_root:
            removed.extend(_sweep_own_run_scratch(own_run_dir, excluded=excluded))

    threshold = _scratch_stale_secs(stale_secs)
    now = time.time() if now_secs is None else now_secs
    with _scratch_sweep_lock(scratch_abs) as acquired:
        if acquired:
            try:
                with os.scandir(scratch_abs) as it:
                    rank_entries = [
                        e
                        for e in it
                        if not e.is_symlink()
                        and e.is_dir(follow_symlinks=False)
                        and _RANK_DIR_RE.fullmatch(e.name)
                    ]
            except OSError:
                rank_entries = []
            for entry in rank_entries:
                _sweep_stale_tree(
                    entry.path,
                    excluded=excluded,
                    stale_secs=threshold,
                    now_secs=now,
                    removed=removed,
                )

    if removed:
        rank_logger.info(
            "Cleaned %d stale local O2 scratch director%s under %s",
            len(removed),
            "y" if len(removed) == 1 else "ies",
            scratch_abs,
        )
    return removed


def checkpoint_url(checkpoint_dir: Optional[str], local_path: str) -> str:
    root = o2_root(checkpoint_dir)
    if root is None:
        raise ValueError(f"{local_path!r} is not a checkpoint of checkpoint_dir={checkpoint_dir!r}")
    scratch = local_scratch_dir()
    if scratch is not None and is_o2_only(checkpoint_dir):
        rel_to_scratch = os.path.relpath(local_path, scratch)
        parts = rel_to_scratch.split(os.sep)
        root_parts = _key(root).split("/")
        if (
            len(parts) > 1 + len(root_parts)
            and parts[0].startswith("rank_")
            and parts[1 : 1 + len(root_parts)] == root_parts
        ):
            return f"{root}/{'/'.join(parts[1 + len(root_parts) :])}"
    local_dir = metadata.checkpoint_dir_or_default(checkpoint_dir)
    rel = os.path.relpath(local_path, local_dir)
    if rel.startswith(os.pardir):
        raise ValueError(f"{local_path!r} is not a checkpoint of checkpoint_dir={checkpoint_dir!r}")
    return f"{root}/{rel}"


def _check_key(key: str) -> None:
    metadata.check_o2_key(key)


def _has_o2_credentials() -> bool:
    ak, sk = _explicit_o2_keys()
    if ak is not None and sk is not None:
        return True
    if (os.environ.get("AWS_ACCESS_KEY_ID") or "").strip() and (
        os.environ.get("AWS_SECRET_ACCESS_KEY") or ""
    ).strip():
        return True
    for var in (
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_PROFILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "XAI_RECSYS_O2_MTLS_ROLE",
    ):
        if (os.environ.get(var) or "").strip():
            return True
    return os.path.isfile(os.path.expanduser("~/.aws/credentials"))


def _ensure_o2_credentials(fs: pafs.FileSystem, target_url: str) -> None:
    if isinstance(fs, pafs.S3FileSystem) and not _has_o2_credentials():
        raise RuntimeError(
            f"O2 checkpoint access for {target_url} failed: no O2 or AWS credentials found in "
            "the environment (expected O2_ACCESS_KEY_ID/O2_SECRET_ACCESS_KEY, "
            "XAI_O2_ACCESS_KEY_ID/XAI_O2_SECRET_ACCESS_KEY, or "
            "AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY). Attach the 'o2-training-checkpoints' "
            f"credential, or opt out to NFS with {metadata.CHECKPOINT_STORAGE_ENV}=nfs or an "
            "explicit checkpoint_config.checkpoint_dir=/data/..."
        )


def _explicit_o2_keys() -> tuple[str | None, str | None]:
    for ak_var, sk_var in (
        ("XAI_O2_ACCESS_KEY_ID", "XAI_O2_SECRET_ACCESS_KEY"),
        ("O2_ACCESS_KEY_ID", "O2_SECRET_ACCESS_KEY"),
    ):
        ak = os.environ.get(ak_var, "").strip()
        sk = os.environ.get(sk_var, "").strip()
        if ak and sk:
            return ak, sk
    return None, None


@functools.cache
def _object_store() -> pafs.FileSystem:
    endpoint = settings.CHECKPOINT_OBJECT_STORE_ENDPOINT
    parts = urlsplit(endpoint if "://" in endpoint else f"https://{endpoint}")
    os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
    ak, sk = _explicit_o2_keys()
    auth_kwargs: dict[str, str] = {}
    if ak is not None and sk is not None:
        auth_kwargs["access_key"] = ak
        auth_kwargs["secret_key"] = sk
    return pafs.S3FileSystem(
        endpoint_override=parts.netloc,
        scheme=parts.scheme,
        region="us-east-1",
        background_writes=False,
        connect_timeout=10,
        request_timeout=120,
        retry_strategy=pafs.AwsStandardS3RetryStrategy(max_attempts=3),
        **auth_kwargs,
    )


@functools.cache
def _s3_client() -> Any:
    import boto3
    from botocore.config import Config

    endpoint = settings.CHECKPOINT_OBJECT_STORE_ENDPOINT
    endpoint_url = endpoint if "://" in endpoint else f"https://{endpoint}"
    os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
    ak, sk = _explicit_o2_keys()
    auth_kwargs: dict[str, str] = {}
    if ak is not None and sk is not None:
        auth_kwargs["aws_access_key_id"] = ak
        auth_kwargs["aws_secret_access_key"] = sk
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name="us-east-1",
        config=Config(
            s3={"addressing_style": "path"},
            connect_timeout=10,
            read_timeout=120,
            retries={"max_attempts": 3, "mode": "standard"},
        ),
        **auth_kwargs,
    )


def _split_bucket_key(key: str) -> tuple[str, str]:
    bucket, _, obj_prefix = key.partition("/")
    return bucket, obj_prefix


def _list_multipart_uploads_s3(prefix: str) -> list[tuple[str, str, float]]:
    bucket, obj_prefix = _split_bucket_key(prefix)
    if not bucket:
        return []
    s3 = _s3_client()
    now = datetime.datetime.now(datetime.timezone.utc)
    uploads: list[tuple[str, str, float]] = []
    paginator = s3.get_paginator("list_multipart_uploads")
    for page in paginator.paginate(Bucket=bucket, Prefix=obj_prefix):
        for upload in page.get("Uploads", ()):
            obj_key = upload.get("Key")
            upload_id = upload.get("UploadId")
            if not obj_key or not upload_id:
                continue
            initiated = upload.get("Initiated")
            if initiated is not None:
                if initiated.tzinfo is None:
                    initiated = initiated.replace(tzinfo=datetime.timezone.utc)
                age_secs = max(0.0, (now - initiated).total_seconds())
            else:
                age_secs = float("inf")
            uploads.append((obj_key, upload_id, age_secs))
    return uploads


def _abort_multipart_upload_items_s3(
    bucket: str, items: Sequence[tuple[str, str]], label: str
) -> tuple[int, bool]:
    if not items or not bucket:
        return 0, True
    s3 = _s3_client()

    def abort_one(item: tuple[str, str]) -> tuple[bool, bool]:
        obj_key, upload_id = item
        try:
            s3.abort_multipart_upload(Bucket=bucket, Key=obj_key, UploadId=upload_id)
            return True, True
        except Exception as e:
            code = getattr(e, "response", {}).get("Error", {}).get("Code")
            if code == "NoSuchUpload":
                return False, True
            logger.warning(
                "Could not abort multipart upload %s (%s) in bucket %s: %s",
                obj_key,
                upload_id,
                bucket,
                e,
            )
            return False, False

    workers = min(TRANSFER_CONCURRENCY, len(items))
    if workers <= 1:
        results = [abort_one(item) for item in items]
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="o2-abort-mpu"
        ) as pool:
            results = list(pool.map(abort_one, items))
    aborted = sum(1 for did_abort, _ in results if did_abort)
    all_ok = all(ok for _, ok in results)
    if aborted:
        logger.info("Aborted %d incomplete O2 multipart upload(s) under %s", aborted, label)
    return aborted, all_ok


def _abort_multipart_uploads_s3(
    prefix: str,
    *,
    min_age_secs: float = 0.0,
    should_abort: Optional[Callable[[str, float], bool]] = None,
) -> int:
    aborted, _ = _abort_multipart_uploads_s3_checked(
        prefix, min_age_secs=min_age_secs, should_abort=should_abort
    )
    return aborted


def _abort_multipart_uploads_s3_checked(
    prefix: str,
    *,
    min_age_secs: float = 0.0,
    should_abort: Optional[Callable[[str, float], bool]] = None,
) -> tuple[int, bool]:
    bucket, _ = _split_bucket_key(prefix)
    if not bucket:
        return 0, True
    to_abort = [
        (obj_key, upload_id)
        for obj_key, upload_id, age_secs in _list_multipart_uploads_s3(prefix)
        if (
            should_abort(obj_key, age_secs)
            if should_abort is not None
            else age_secs >= min_age_secs
        )
    ]
    return _abort_multipart_upload_items_s3(bucket, to_abort, _url(prefix))


def _list_multipart_uploads(
    fs: pafs.FileSystem, prefix: str
) -> tuple[bool, list[tuple[str, str, float]]]:
    if not isinstance(fs, pafs.S3FileSystem):
        return True, []
    try:
        return True, _list_multipart_uploads_s3(prefix)
    except Exception as e:
        logger.warning(
            "Could not list incomplete O2 multipart uploads under %s: %s", _url(prefix), e
        )
        return False, []


def _abort_multipart_uploads(
    fs: pafs.FileSystem,
    prefix: str,
    *,
    min_age_secs: float = 0.0,
    should_abort: Optional[Callable[[str, float], bool]] = None,
) -> Optional[int]:
    if not isinstance(fs, pafs.S3FileSystem):
        return 0
    try:
        aborted, all_ok = _abort_multipart_uploads_s3_checked(
            prefix, min_age_secs=min_age_secs, should_abort=should_abort
        )
        return aborted if all_ok else None
    except Exception as e:
        logger.warning(
            "Could not sweep incomplete O2 multipart uploads under %s: %s", _url(prefix), e
        )
        return None


def _children(fs: pafs.FileSystem, path: str) -> list[pafs.FileInfo]:
    return fs.get_file_info(pafs.FileSelector(path, recursive=False, allow_not_found=True))


def _subdirs(fs: pafs.FileSystem, path: str) -> list[str]:
    return [i.base_name for i in _children(fs, path) if i.type == pafs.FileType.Directory]


def _files(fs: pafs.FileSystem, path: str) -> dict[str, int]:
    return {rel: size for rel, (size, _) in _file_snapshots(fs, path).items()}


def _file_snapshots(fs: pafs.FileSystem, path: str) -> dict[str, tuple[int, int]]:
    infos = fs.get_file_info(pafs.FileSelector(path, recursive=True, allow_not_found=True))
    prefix = path.rstrip("/") + "/"
    return {
        i.path[len(prefix) :]: (i.size, i.mtime_ns)
        for i in infos
        if i.type == pafs.FileType.File and i.path.startswith(prefix)
    }


def _ensure_parent(fs: pafs.FileSystem, path: str) -> None:
    if not isinstance(fs, pafs.S3FileSystem):
        fs.create_dir(os.path.dirname(path), recursive=True)


def _read_bytes(fs: pafs.FileSystem, path: str) -> bytes:
    with fs.open_input_stream(path) as f:
        return f.read()


def _read_json(fs: pafs.FileSystem, path: str) -> Optional[dict]:
    try:
        return json.loads(_read_bytes(fs, path))
    except FileNotFoundError:
        return None


def _retrying(what: str, operation: Callable[[], None]) -> None:
    for attempt in range(1, _COPY_ATTEMPTS + 1):
        try:
            operation()
            return
        except FileNotFoundError:
            raise
        except Exception as e:
            if attempt == _COPY_ATTEMPTS:
                raise
            logger.warning("%s failed (attempt %d of %d): %s", what, attempt, _COPY_ATTEMPTS, e)
            time.sleep(2**attempt)


def _copy(
    src_fs: pafs.FileSystem, src: str, dst_fs: pafs.FileSystem, dst: str, chunk_bytes: int
) -> None:
    _retrying(
        f"Copying {src} to {dst}",
        lambda: pafs.copy_files(
            src,
            dst,
            source_filesystem=src_fs,
            destination_filesystem=dst_fs,
            chunk_size=chunk_bytes,
            use_threads=False,
        ),
    )


def _write_bytes(fs: pafs.FileSystem, path: str, data: bytes) -> None:
    def write() -> None:
        with fs.open_output_stream(path) as f:
            f.write(data)

    _retrying(f"Writing {path}", write)


def _write_json(fs: pafs.FileSystem, path: str, record: dict) -> None:
    _ensure_parent(fs, path)
    _write_bytes(fs, path, json.dumps(record).encode())


def _within(secs: float, operation: Callable[[], _T]) -> _T:
    outcome: list[tuple[bool, Any]] = []

    def run() -> None:
        try:
            outcome.append((True, operation()))
        except BaseException as e:
            outcome.append((False, e))

    thread = threading.Thread(target=run, name="o2-checkpoint-discovery", daemon=True)
    thread.start()
    thread.join(secs)
    if not outcome:
        raise TimeoutError(f"no answer from O2 within {secs:.0f}s")
    ok, value = outcome[0]
    if not ok:
        raise value
    return value


def _run_all(tasks: Sequence[Callable[[], None]], concurrency: int, deadline: float) -> None:
    pending = collections.deque(tasks)
    errors: list[BaseException] = []
    lock = threading.Lock()

    def work() -> None:
        while True:
            with lock:
                if errors or not pending:
                    return
                task = pending.popleft()
            try:
                if _exiting.is_set():
                    raise CheckpointUploadError("the process is exiting")
                if time.monotonic() > deadline:
                    raise TimeoutError("the transfer ran out of time")
                task()
            except BaseException as e:
                with lock:
                    errors.append(e)
                return

    threads = [
        threading.Thread(target=work, name=f"o2-checkpoint-transfer-{i}", daemon=True)
        for i in range(max(1, min(concurrency, len(tasks))))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def _commit_path(key: str) -> str:
    return f"{key}/{MIRROR_DIRNAME}/{COMMIT_FILENAME}"


def _process_record_name(process_index: int) -> str:
    return f"process_{process_index:05d}.json"


def _local_files(local_path: str) -> list[str]:
    rels = []
    for dirpath, dirnames, filenames in os.walk(local_path):
        dirnames[:] = [d for d in dirnames if metadata.ORBAX_TMP_DIR_SUFFIX not in d]
        for name in filenames:
            rels.append(os.path.relpath(os.path.join(dirpath, name), local_path))
    return sorted(rels)


def _writer(rel: str) -> int:
    for part in rel.split("/")[:-1]:
        m = _PROCESS_DIR.fullmatch(part)
        if m:
            return int(m[1])
    return 0


def _mark_failed(url: str, process_index: int, reason: str, attempt: str) -> None:
    try:
        fs = _object_store()
        path = f"{_key(url)}/{MIRROR_DIRNAME}/{_process_record_name(process_index)}"
        _write_json(fs, path, {"attempt": attempt, "error": reason})
    except Exception:
        logger.exception("Could not record the failed upload of %s", url)


def _await_processes(
    fs: pafs.FileSystem, key: str, process_count: int, deadline: float, attempt: str
) -> dict[str, int]:
    mirror = f"{key}/{MIRROR_DIRNAME}"
    waiting = {_process_record_name(i): i for i in range(1, process_count)}
    files: dict[str, int] = {}
    while waiting:
        present = {i.base_name for i in _children(fs, mirror) if i.type == pafs.FileType.File}
        for name in sorted(waiting.keys() & present):
            try:
                record = _read_json(fs, f"{mirror}/{name}")
            except ValueError:
                continue
            if record is None:
                continue
            if record.get("attempt") != attempt:
                continue
            if "error" in record:
                raise CheckpointUploadError(
                    f"process {waiting[name]} did not upload its files: {record['error']}"
                )
            if "files" not in record:
                continue
            files.update(record["files"])
            del waiting[name]
        if not waiting:
            break
        if _exiting.is_set():
            raise CheckpointUploadError("the process is exiting")
        if time.monotonic() > deadline:
            raise CheckpointUploadError(
                f"processes {sorted(waiting.values())} did not finish uploading in time"
            )
        time.sleep(_poll_secs)
    return files


def _checkpoint_metadata(local_path: str) -> Optional[dict]:
    try:
        with open(os.path.join(local_path, metadata.METADATA_FILENAME)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _cleanup_failed_upload(fs: pafs.FileSystem, key: str) -> bool:
    try:
        _delete_checkpoint(fs, key)
        return True
    except OSError as e:
        rank_logger.warning("Could not clean up failed O2 upload %s: %s", _url(key), e)
        return False


def _rust_o2_upload_enabled() -> bool:
    raw = os.environ.get(USE_RUST_UPLOAD_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _setdefault_env(name: str, value: str) -> None:
    if not (os.environ.get(name) or "").strip():
        os.environ[name] = value


def _prepare_rust_o2_upload(fs: pafs.FileSystem) -> bool:
    if not _rust_o2_upload_enabled():
        return False
    if not isinstance(fs, pafs.S3FileSystem):
        return False

    endpoint = (
        os.environ.get("XAI_O2_ENDPOINT_URL")
        or os.environ.get("O2_ENDPOINT_URL")
        or settings.CHECKPOINT_OBJECT_STORE_ENDPOINT
    ).strip()
    if not endpoint:
        return False
    if "://" not in endpoint:
        endpoint = f"https://{endpoint}"

    has_mtls = bool((os.environ.get("XAI_RECSYS_O2_MTLS_ROLE") or "").strip())
    xai_ak_present = "XAI_O2_ACCESS_KEY_ID" in os.environ
    xai_sk_present = "XAI_O2_SECRET_ACCESS_KEY" in os.environ
    xai_ak = (os.environ.get("XAI_O2_ACCESS_KEY_ID") or "").strip()
    xai_sk = (os.environ.get("XAI_O2_SECRET_ACCESS_KEY") or "").strip()
    o2_ak = (os.environ.get("O2_ACCESS_KEY_ID") or "").strip()
    o2_sk = (os.environ.get("O2_SECRET_ACCESS_KEY") or "").strip()
    has_o2_keys = bool(xai_ak and xai_sk) or (
        not xai_ak_present and not xai_sk_present and bool(o2_ak and o2_sk)
    )
    has_any_o2_cred = bool(xai_ak or xai_sk or o2_ak or o2_sk)
    aws_key = (os.environ.get("AWS_ACCESS_KEY_ID") or "").strip()
    aws_secret = (os.environ.get("AWS_SECRET_ACCESS_KEY") or "").strip()
    has_session_token = bool((os.environ.get("AWS_SESSION_TOKEN") or "").strip())
    has_static_aws_keys = bool(aws_key and aws_secret and not has_session_token)

    if not (has_mtls or has_o2_keys or (not has_any_o2_cred and has_static_aws_keys)):
        return False

    if not (
        (os.environ.get("XAI_O2_ENDPOINT_URL") or "").strip()
        or (os.environ.get("O2_ENDPOINT_URL") or "").strip()
    ):
        os.environ["XAI_O2_ENDPOINT_URL"] = endpoint
    if not has_mtls and not has_o2_keys and not has_any_o2_cred and has_static_aws_keys:
        os.environ["XAI_O2_ACCESS_KEY_ID"] = aws_key
        os.environ["XAI_O2_SECRET_ACCESS_KEY"] = aws_secret

    _setdefault_env("XAI_RECSYS_S3_BACKEND", _DEFAULT_RUST_O2_S3_BACKEND)
    _setdefault_env("XAI_RECSYS_O2_WRITE_CHUNK_SIZE_MIB", _DEFAULT_RUST_O2_WRITE_CHUNK_SIZE_MIB)
    _setdefault_env(
        "XAI_RECSYS_O2_MAX_CONCURRENT_WRITE_REQUESTS",
        _DEFAULT_RUST_O2_MAX_CONCURRENT_WRITE_REQUESTS,
    )
    _setdefault_env(
        "XAI_RECSYS_O2_WRITE_CHUNK_CONCURRENCY",
        _DEFAULT_RUST_O2_WRITE_CHUNK_CONCURRENCY,
    )
    return True


def _finalize_ocdbt_on_o2(url: str, tag: str, process_count: int) -> None:
    from xai_checkpointing import save as checkpointing_save

    orbax_url = f"{url.rstrip('/')}/{tag.strip('/')}"
    checkpointing_save.finalize_ts(
        orbax_url,
        world_size=process_count,
        endpoint=settings.CHECKPOINT_OBJECT_STORE_ENDPOINT,
    )


def upload_checkpoint(
    local_path: str,
    url: str,
    *,
    process_index: int,
    process_count: int,
    concurrency: int = TRANSFER_CONCURRENCY,
    timeout_secs: float = UPLOAD_TIMEOUT_SECS,
    attempt: str = "",
    finalize_on_o2: bool = False,
    tag: str = "orbax-ckpt",
    on_before_commit: Optional[Callable[[], None]] = None,
) -> None:
    fs = _object_store()
    key = _key(url)
    _check_key(key)
    if _read_json(fs, _commit_path(key)) is not None:
        rank_logger.info("Checkpoint %s is already on O2", url)
        return
    deadline = time.monotonic() + timeout_secs
    start = time.time()
    record_path = f"{key}/{MIRROR_DIRNAME}/{_process_record_name(process_index)}"
    committed = False
    try:
        if _exiting.is_set():
            raise CheckpointUploadError("the process is exiting")
        _write_json(fs, record_path, {"attempt": attempt, "status": "uploading"})
        sizes: dict[str, int] = {}
        deferred: dict[str, int] = {}
        for rel in _local_files(local_path):
            writer = _writer(rel)
            if writer == process_index or (process_index == 0 and writer >= process_count):
                size = os.path.getsize(os.path.join(local_path, rel))
                if process_index == 0 and rel in _COMPLETION_MARKERS:
                    deferred[rel] = size
                else:
                    sizes[rel] = size
        too_big = [
            rel for rel, size in (*sizes.items(), *deferred.items()) if size > _MAX_OBJECT_BYTES
        ]
        if too_big:
            raise CheckpointUploadError(
                f"{too_big[0]} is larger than the {_MAX_OBJECT_BYTES >> 30} GiB an O2 upload "
                "allows; lower checkpoint_config.checkpoint_ocdbt_target_data_file_size"
            )
        local_fs = pafs.LocalFileSystem()

        def upload(rel: str, size_map: dict[str, int]) -> None:
            src, dst = os.path.join(local_path, rel), f"{key}/{rel}"
            _ensure_parent(fs, dst)
            if size_map[rel] > _SMALL_FILE_BYTES:
                _copy(local_fs, src, fs, dst, _UPLOAD_CHUNK_BYTES)
                return
            with open(src, "rb") as f:
                data = f.read()
            _write_bytes(fs, dst, data)
            size_map[rel] = len(data)

        remaining = list(sizes)
        large_rels = sorted(rel for rel in remaining if sizes[rel] > _SMALL_FILE_BYTES)
        if large_rels and _prepare_rust_o2_upload(fs):
            try:
                import xai_recsys_engine

                xai_recsys_engine.upload_files_to_storage(local_path, large_rels, url)
                large_set = set(large_rels)
                remaining = [rel for rel in remaining if rel not in large_set]
            except Exception as exc:
                rank_logger.warning(
                    "Rust O2 upload failed (%s); falling back to PyArrow uploader", exc
                )
        if remaining:
            _run_all(
                [functools.partial(upload, rel, sizes) for rel in remaining],
                concurrency,
                deadline,
            )
        _write_json(fs, record_path, {"attempt": attempt, "files": sizes})
        total = sum(sizes.values())
        elapsed = time.time() - start
        rank_logger.info(
            "Uploaded %d files (%.2f GiB) of checkpoint %s to %s in %.1fs (%.2f GiB/s)",
            len(sizes),
            total / (1 << 30),
            local_path,
            url,
            elapsed,
            total / (1 << 30) / max(elapsed, 1e-9),
        )
        if process_index != 0:
            return

        files = dict(sizes)
        files.update(_await_processes(fs, key, process_count, deadline, attempt))
        stored_snapshots = _file_snapshots(fs, key)
        stored = {rel: size for rel, (size, _) in stored_snapshots.items()}
        wrong = sorted(rel for rel, size in files.items() if stored.get(rel) != size)
        if wrong:
            raise CheckpointUploadError(
                f"{len(wrong)} files of {url} are missing or have the wrong size on O2, "
                f"e.g. {wrong[0]}"
            )
        if finalize_on_o2 or on_before_commit is not None:
            known_commit_files: set[str] = set()
            if finalize_on_o2:
                _finalize_ocdbt_on_o2(url, tag, process_count)
                known_commit_files.add(f"{tag.strip('/')}/manifest.ocdbt")
            if on_before_commit is not None:
                on_before_commit()
                known_commit_files.update(
                    {
                        metadata.METADATA_FILENAME,
                        metadata.COMPLETED_FILENAME,
                        "run.json",
                        "config.json",
                    }
                )
            mirror_prefix = f"{MIRROR_DIRNAME}/"
            for rel, snap in _file_snapshots(fs, key).items():
                if rel.startswith(mirror_prefix):
                    continue
                if stored_snapshots.get(rel) != snap or rel in known_commit_files:
                    files[rel] = snap[0]
        if deferred:
            deferred_rels = sorted(deferred)
            for rel in deferred_rels:
                upload(rel, deferred)
            stored_markers = {
                rel: info.size
                for rel, info in zip(
                    deferred_rels,
                    fs.get_file_info([f"{key}/{rel}" for rel in deferred_rels]),
                )
                if info.type == pafs.FileType.File
            }
            wrong_markers = sorted(
                rel for rel, size in deferred.items() if stored_markers.get(rel) != size
            )
            if wrong_markers:
                raise CheckpointUploadError(
                    f"{len(wrong_markers)} files of {url} are missing or have the wrong size on "
                    f"O2, e.g. {wrong_markers[0]}"
                )
            files.update(deferred)
        _write_json(
            fs,
            _commit_path(key),
            {
                "version": 1,
                "process_count": process_count,
                "files": files,
                "metadata": _checkpoint_metadata(local_path)
                or _read_json(fs, f"{key}/{metadata.METADATA_FILENAME}"),
            },
        )
        committed = True
    except BaseException as e:
        if not committed:
            if process_index != 0:
                _mark_failed(url, process_index, repr(e), attempt)
            elif not _exiting.is_set():
                if not _cleanup_failed_upload(fs, key):
                    _mark_failed(url, process_index, repr(e), attempt)
        raise
    notify_checkpoint_async(url)
    rank_logger.info(
        "Committed checkpoint %s on O2: %d files, %.2f GiB, %.1fs after its save finished",
        url,
        len(files),
        sum(files.values()) / (1 << 30),
        time.time() - start,
    )


def _await_local_checkpoint(
    local_path: str, tag: str, timeout_secs: float, *, require_completed: bool = True
) -> None:
    deadline = time.monotonic() + timeout_secs
    while not (
        os.path.isdir(os.path.join(local_path, tag))
        and (
            not require_completed
            or os.path.isfile(os.path.join(local_path, metadata.COMPLETED_FILENAME))
        )
    ):
        if _exiting.is_set():
            raise CheckpointUploadError("the process is exiting")
        if time.monotonic() > deadline:
            raise CheckpointUploadError(
                f"the save to {local_path} did not finish within {timeout_secs:.0f}s"
            )
        time.sleep(min(_poll_secs, 0.5))


def _delete_local_checkpoint(local_path: str) -> Optional[threading.Thread]:
    local_path = local_path.rstrip("/")
    elapsed_dir, run_id = os.path.split(local_path)
    run_dir, elapsed_name = os.path.split(elapsed_dir)
    trash = os.path.join(run_dir, f".trash_{elapsed_name}_{run_id}")
    try:
        shutil.rmtree(trash, ignore_errors=True)
        os.rename(local_path, trash)
    except OSError as e:
        rank_logger.warning("Could not delete the uploaded checkpoint %s: %s", local_path, e)
        return None
    try:
        os.rmdir(elapsed_dir)
    except OSError:
        pass
    thread = threading.Thread(
        target=shutil.rmtree,
        args=(trash,),
        kwargs={"ignore_errors": True},
        name="o2-checkpoint-delete-local",
        daemon=True,
    )
    thread.start()
    return thread


@final
class Upload:
    def __init__(
        self,
        local_path: str,
        url: str,
        tag: str,
        attempt: str,
        *,
        finalize_on_o2: bool = False,
        on_before_commit: Optional[Callable[[], None]] = None,
    ):
        self.local_path = local_path
        self.url = url
        self.tag = tag
        self.attempt = attempt
        self.finalize_on_o2 = finalize_on_o2
        self.on_before_commit = on_before_commit
        self.skipped = False
        self.ok = False
        self.done = threading.Event()

    def wait(self, timeout: Optional[float] = None) -> bool:
        self.done.wait(timeout)
        return self.ok


@final
class Uploader:
    def __init__(
        self,
        *,
        process_index: int,
        process_count: int,
        save_timeout_secs: float,
        delete_local: bool,
    ):
        self._process_index = process_index
        self._process_count = process_count
        self._save_timeout_secs = save_timeout_secs
        self._delete_local = delete_local
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._waiting: collections.deque[Upload] = collections.deque()
        self._unfinished: list[Upload] = []
        self._thread: Optional[threading.Thread] = None

    def submit(
        self,
        local_path: str,
        url: str,
        tag: str,
        attempt: str = "",
        *,
        finalize_on_o2: bool = False,
        on_before_commit: Optional[Callable[[], None]] = None,
    ) -> Upload:
        upload = Upload(
            local_path,
            url,
            tag,
            attempt,
            finalize_on_o2=finalize_on_o2,
            on_before_commit=on_before_commit,
        )
        with self._lock:
            self._unfinished = [u for u in self._unfinished if not u.done.is_set()]
            self._unfinished.append(upload)
            self._waiting.append(upload)
            for stale in list(self._waiting)[:-_MAX_WAITING_UPLOADS]:
                if not stale.skipped:
                    stale.skipped = True
                    rank_logger.warning(
                        "O2 uploads are behind the checkpoint cadence; not uploading %s",
                        stale.local_path,
                    )
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="o2-checkpoint-upload", daemon=True
                )
                self._thread.start()
            self._wake.notify()
        return upload

    def wait(self, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._lock:
            unfinished = list(self._unfinished)
        for upload in unfinished:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if not upload.done.wait(remaining):
                return False
        return True

    def unfinished(self) -> list[Upload]:
        with self._lock:
            return [u for u in self._unfinished if not u.done.is_set()]

    def _run(self) -> None:
        while True:
            with self._lock:
                while not self._waiting:
                    self._wake.wait()
                upload = self._waiting.popleft()
            try:
                self._upload(upload)
                upload.ok = True
            except Exception:
                rank_logger.exception(
                    "Checkpoint %s was not uploaded to %s%s",
                    upload.local_path,
                    upload.url,
                    ""
                    if self._delete_local and upload.finalize_on_o2
                    else "; it stays on the filesystem",
                )
            finally:
                upload.done.set()

    def _cleanup_skipped_scratch(self, upload: Upload) -> None:
        def cleanup() -> None:
            try:
                _await_local_checkpoint(
                    upload.local_path,
                    upload.tag,
                    self._save_timeout_secs,
                    require_completed=False,
                )
            except CheckpointUploadError:
                pass
            if not _exiting.is_set() and os.path.exists(upload.local_path):
                _delete_local_checkpoint(upload.local_path)

        threading.Thread(
            target=cleanup,
            name="o2-checkpoint-cleanup-skipped-scratch",
            daemon=True,
        ).start()

    def _upload(self, upload: Upload) -> None:
        if upload.skipped:
            reason = "skipped: uploads were behind the checkpoint cadence"
            _mark_failed(upload.url, self._process_index, reason, upload.attempt)
            if self._delete_local and upload.finalize_on_o2:
                self._cleanup_skipped_scratch(upload)
            raise CheckpointUploadError(reason)
        try:
            try:
                _await_local_checkpoint(
                    upload.local_path,
                    upload.tag,
                    self._save_timeout_secs,
                    require_completed=not upload.finalize_on_o2,
                )
            except CheckpointUploadError as e:
                _mark_failed(upload.url, self._process_index, str(e), upload.attempt)
                raise
            upload_checkpoint(
                upload.local_path,
                upload.url,
                process_index=self._process_index,
                process_count=self._process_count,
                timeout_secs=UPLOAD_TIMEOUT_SECS,
                attempt=upload.attempt,
                finalize_on_o2=upload.finalize_on_o2,
                tag=upload.tag,
                on_before_commit=upload.on_before_commit,
            )
        finally:
            if self._delete_local and upload.finalize_on_o2 and not _exiting.is_set():
                if os.path.exists(upload.local_path):
                    _delete_local_checkpoint(upload.local_path)
        if self._delete_local and not upload.finalize_on_o2 and self._process_index == 0:
            _delete_local_checkpoint(upload.local_path)


def uploader(checkpoint_config: Any, *, process_index: int, process_count: int) -> Uploader:
    return Uploader(
        process_index=process_index,
        process_count=process_count,
        save_timeout_secs=checkpoint_config.timeout_secs + 120,
        delete_local=is_o2_only(checkpoint_config.checkpoint_dir),
    )


def restore_path(local_dir: str, run_name: str, url: str) -> str:
    elapsed_name, run_id = _key(url).split("/")[-2:]
    return os.path.join(local_dir, run_name, RESTORE_DIRNAME, elapsed_name, run_id)


def _commit_record(fs: pafs.FileSystem, url: str) -> dict:
    key = _key(url)
    commit = _read_commit_or_direct(fs, key)
    if commit is None:
        raise FileNotFoundError(f"{url} is not a committed O2 checkpoint")
    if "files" not in commit:
        commit = {**commit, "files": _files(fs, key)}
    return commit


def download_checkpoint(
    url: str,
    local_path: str,
    *,
    process_index: int,
    process_count: int,
    concurrency: int = TRANSFER_CONCURRENCY,
    barrier: Callable[[str], None] = lambda name: None,
) -> None:
    fs = _object_store()
    key = _key(url)
    files: dict[str, int] = _commit_record(fs, url)["files"]
    start = time.time()
    if process_index == 0:
        _remove_other_downloads(local_path)
    local_fs = pafs.LocalFileSystem()
    mine = sorted(files)[process_index::process_count]

    def download(rel: str) -> None:
        dst = os.path.join(local_path, rel)
        if os.path.isfile(dst) and os.path.getsize(dst) == files[rel]:
            return
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = f"{dst}.tmp-{os.getpid()}"
        _copy(fs, f"{key}/{rel}", local_fs, tmp, _DOWNLOAD_CHUNK_BYTES)
        os.replace(tmp, dst)

    _run_all([functools.partial(download, rel) for rel in mine], concurrency, float("inf"))
    wrong = sorted(
        rel
        for rel in mine
        if not os.path.isfile(os.path.join(local_path, rel))
        or os.path.getsize(os.path.join(local_path, rel)) != files[rel]
    )
    if wrong:
        raise RuntimeError(
            f"{len(wrong)} files of {url} are missing or have the wrong size in {local_path}, "
            f"e.g. {wrong[0]}"
        )
    total = sum(files[rel] for rel in mine)
    elapsed = time.time() - start
    rank_logger.info(
        "Downloaded %d of %d files (%.2f GiB) of checkpoint %s to %s in %.1fs (%.2f GiB/s)",
        len(mine),
        len(files),
        total / (1 << 30),
        url,
        local_path,
        elapsed,
        total / (1 << 30) / max(elapsed, 1e-9),
    )
    barrier("o2-checkpoint-download")


def _remove_other_downloads(local_path: str) -> None:
    elapsed_dir, run_id = os.path.split(local_path.rstrip("/"))
    restore_dir, elapsed_name = os.path.split(elapsed_dir)
    if os.path.basename(restore_dir) != RESTORE_DIRNAME or not os.path.isdir(restore_dir):
        return
    for name in os.listdir(restore_dir):
        if name != elapsed_name:
            shutil.rmtree(os.path.join(restore_dir, name), ignore_errors=True)
    for name in os.listdir(elapsed_dir) if os.path.isdir(elapsed_dir) else ():
        if name != run_id:
            shutil.rmtree(os.path.join(elapsed_dir, name), ignore_errors=True)


def discard_download(
    local_path: str, *, process_index: int, barrier: Callable[[str], None] = lambda name: None
) -> None:
    barrier("o2-checkpoint-discard")
    if process_index != 0 or not os.path.isdir(local_path):
        return
    for entry in os.scandir(local_path):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path, ignore_errors=True)
    rank_logger.info("Deleted the downloaded tensors of the O2 checkpoint in %s", local_path)


def read_text(path: str) -> str:
    if not is_o2_path(path):
        with open(path) as f:
            return f.read()
    return _read_bytes(_object_store(), _key(path)).decode()


def _elapsed_samples(elapsed_name: str) -> Optional[int]:
    m = metadata.PATH1_RE.fullmatch(elapsed_name)
    return int(m["samples"]) if m else None


def _is_file(fs: pafs.FileSystem, path: str) -> bool:
    return fs.get_file_info(path).type == pafs.FileType.File


def _run_id_sort_key(run_id: str) -> tuple[str, int, str]:
    base, sep, count = run_id.rpartition("-")
    if sep and base and count.isdigit():
        return base, int(count), run_id
    return run_id, -1, run_id


def _read_commit_or_direct(fs: pafs.FileSystem, key: str) -> Optional[dict]:
    commit = _read_json(fs, _commit_path(key))
    if commit is not None:
        return commit
    if _children(fs, f"{key}/{MIRROR_DIRNAME}"):
        return None
    if (
        not _is_file(fs, f"{key}/{metadata.COMPLETED_FILENAME}")
        or not _is_file(fs, f"{key}/run.json")
        or not _is_file(fs, f"{key}/orbax-ckpt/manifest.ocdbt")
    ):
        return None
    meta = _read_json(fs, f"{key}/{metadata.METADATA_FILENAME}")
    return {"version": 1, "direct": True, "metadata": meta}


def write_checkpoint_records(
    url: str,
    run: Run,
    config: Optional[Jsonable],
    *,
    elapsed_samples: int,
    checkpoint_index: int,
    checkpoint_ttl: int,
    elapsed_tokens: int,
    step: int,
    notify: bool = True,
) -> None:
    fs = _object_store()
    key = _key(url)
    _check_key(key)
    _ensure_parent(fs, f"{key}/run.json")
    _write_bytes(fs, f"{key}/run.json", to_json(run).encode())
    if config is not None:
        _write_bytes(fs, f"{key}/config.json", config.to_json().encode())
    checkpoint_expiry = (
        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=checkpoint_ttl)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    with tempfile.TemporaryDirectory(prefix="xrex-o2-meta-") as tmpdir:
        tmp = Path(tmpdir)
        metadata.write_metadata_file(
            tmp, elapsed_samples, checkpoint_index, checkpoint_expiry, elapsed_tokens, step
        )
        meta_bytes = (tmp / metadata.METADATA_FILENAME).read_bytes()
        completed_bytes = (tmp / metadata.COMPLETED_FILENAME).read_bytes()
    _write_bytes(fs, f"{key}/{metadata.METADATA_FILENAME}", meta_bytes)
    _write_bytes(fs, f"{key}/{metadata.COMPLETED_FILENAME}", completed_bytes)
    if notify and _read_commit_or_direct(fs, key) is not None:
        notify_checkpoint_async(url)


def _committed_in(fs: pafs.FileSystem, elapsed_key: str) -> Optional[tuple[str, dict]]:
    for run_id in sorted(_subdirs(fs, elapsed_key), key=_run_id_sort_key, reverse=True):
        if not metadata.PATH2_RE.fullmatch(run_id):
            continue
        commit = _read_commit_or_direct(fs, f"{elapsed_key}/{run_id}")
        if commit is not None:
            return f"{elapsed_key}/{run_id}", commit
    return None


def _latest_committed(fs: pafs.FileSystem, run_key: str) -> Optional[tuple[str, dict]]:
    samples = {
        name: n for name in _subdirs(fs, run_key) if (n := _elapsed_samples(name)) is not None
    }
    for name in sorted(samples, key=samples.__getitem__, reverse=True):
        found = _committed_in(fs, f"{run_key}/{name}")
        if found is not None:
            return found
    return None


def _committed_at(fs: pafs.FileSystem, key: str) -> Optional[tuple[str, dict]]:
    key = key.rstrip("/")
    if not key or key.startswith("/"):
        return None
    parts = [p for p in key.split("/") if p]
    if len(parts) < 2:
        return None
    norm_key = "/".join(parts)
    if _elapsed_samples(parts[-1]) is not None:
        return _committed_in(fs, norm_key)
    if _elapsed_samples(parts[-2]) is not None:
        commit = _read_commit_or_direct(fs, norm_key)
        if commit is not None:
            return norm_key, commit
        return None
    if parts[-1] == "latest":
        if len(parts) >= 3:
            found = _latest_committed(fs, "/".join(parts[:-1]))
            if found is not None:
                return found
        return _latest_committed(fs, norm_key)
    return _latest_committed(fs, norm_key)


@final
class ObjectStoreProvider(metadata.MetadataProvider):
    def __init__(
        self,
        root: Optional[str],
        local_dir: str,
        required: bool = True,
        *,
        direct: bool = False,
    ):
        self._root = None if root is None else _key(root)
        self._local_dir = str(local_dir)
        self._required = required
        self._direct = direct
        self._current_config: Optional[Jsonable] = None

    def _own_checkpoint(self, run_key: str) -> Optional[tuple[str, dict]]:
        bucket = run_key.split("/", 1)[0]

        def find() -> tuple[bool, Optional[tuple[str, dict]]]:
            fs = _object_store()
            _ensure_o2_credentials(fs, _url(run_key))
            if fs.get_file_info(bucket).type == pafs.FileType.NotFound:
                return False, None
            return True, _latest_committed(fs, run_key)

        if self._required:
            bucket_exists, found = find()
        else:
            try:
                bucket_exists, found = _within(_OPTIONAL_DISCOVERY_SECS, find)
            except Exception:
                rank_logger.exception(
                    "O2 CHECKPOINTS UNAVAILABLE: could not look for checkpoints under %s; going "
                    "on with the checkpoints in %s alone",
                    _url(run_key),
                    self._local_dir,
                )
                return None
        if not bucket_exists:
            raise FileNotFoundError(
                f"The bucket {bucket!r} of checkpoint_dir does not exist on "
                f"{settings.CHECKPOINT_OBJECT_STORE_ENDPOINT}"
            )
        return found

    def discover_checkpoint(
        self, run_name: Optional[str], load: Optional[str] = None
    ) -> Optional[CheckpointMeta]:
        run_key = None
        if self._root is not None and run_name is not None:
            run_key = f"{self._root}/{run_name}"
            _check_key(run_key)
        load_key = _key(load) if load is not None and is_o2_path(load) else None
        if run_key is None and load_key is None:
            return None

        found, load_type = None, LoadType.RESTART
        if run_key is not None:
            found = self._own_checkpoint(run_key)
        if found is None and load_key is not None:
            fs = _object_store()
            _ensure_o2_credentials(fs, _url(load_key))
            found, load_type = _committed_at(fs, load_key), LoadType.MANUAL_LOAD
        if found is None:
            return None

        key, commit = found
        elapsed_name, run_id = key.split("/")[-2:]
        elapsed_samples = _elapsed_samples(elapsed_name)
        assert elapsed_samples is not None
        record = commit.get("metadata") or {}
        url = _url(key)
        return CheckpointMeta(
            run_id=run_id,
            elapsed_samples=elapsed_samples,
            checkpoint_index=record.get("checkpoint_index"),
            path=restore_path(self._local_dir, run_name or "_load", url),
            load_type=load_type,
            source=url,
            format="orbax",
            elapsed_tokens=record.get("elapsed_tokens") or 0,
        )

    def get_run_info(self, checkpoint: CheckpointMeta) -> Run:
        try:
            data = _read_bytes(_object_store(), f"{_key(checkpoint.source)}/run.json")
        except FileNotFoundError:
            raise FileNotFoundError(
                f"A committed checkpoint was found at {checkpoint.source}, "
                "but is missing metadata 'run.json'"
            ) from None
        return from_json(Run, data.decode())

    def record_run(self, run: Run, config: Jsonable):
        self._current_config = config

    def record_checkpoint(
        self,
        run: Run,
        base_dir: str | None,
        elapsed_samples: int,
        checkpoint_index: int,
        checkpoint_ttl: int,
        elapsed_tokens: int,
        step: int,
    ):
        if not self._direct:
            return
        root = o2_root(base_dir) or (None if self._root is None else _url(self._root))
        if root is None:
            return
        url = f"{root}/{run.name}/elapsed_samples_{elapsed_samples:018d}/{run.run_id}"
        write_checkpoint_records(
            url,
            run,
            self._current_config,
            elapsed_samples=elapsed_samples,
            checkpoint_index=checkpoint_index,
            checkpoint_ttl=checkpoint_ttl,
            elapsed_tokens=elapsed_tokens,
            step=step,
        )


O2MetadataProvider = ObjectStoreProvider


def _delete_checkpoint(fs: pafs.FileSystem, key: str) -> bool:
    for path in (_commit_path(key), *(f"{key}/{rel}" for rel in sorted(_COMPLETION_MARKERS))):
        try:
            fs.delete_file(path)
        except FileNotFoundError:
            pass
    aborted = _abort_multipart_uploads(fs, f"{key}/")
    try:
        fs.delete_dir(key)
    except FileNotFoundError:
        pass
    elapsed_key = os.path.dirname(key)
    try:
        if not _children(fs, elapsed_key):
            fs.delete_dir(elapsed_key)
    except OSError:
        pass
    return isinstance(fs, pafs.S3FileSystem) and aborted is not None


def _process_records(
    fs: pafs.FileSystem, key: str
) -> Optional[dict[str, tuple[dict, Optional[float]]]]:
    mirror = f"{key}/{MIRROR_DIRNAME}"
    try:
        children = _children(fs, mirror)
    except OSError:
        return None
    records: dict[str, tuple[dict, Optional[float]]] = {}
    for info in children:
        if (
            info.type != pafs.FileType.File
            or not info.base_name.startswith("process_")
            or not info.base_name.endswith(".json")
        ):
            continue
        try:
            record = _read_json(fs, info.path)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict):
            return None
        mtime_secs = None if info.mtime_ns is None else info.mtime_ns / 1e9
        records[info.base_name] = (record, mtime_secs)
    return records


def _is_failed_attempt(fs: pafs.FileSystem, key: str) -> bool:
    records = _process_records(fs, key)
    if records is None:
        return False
    p0_name = _process_record_name(0)
    p0_entry = records.get(p0_name)
    if p0_entry is None:
        return False
    p0, p0_mtime = p0_entry
    if "error" not in p0:
        return False
    p0_attempt = p0.get("attempt")
    for name, (rec, mtime) in records.items():
        if name == p0_name:
            continue
        if rec.get("status") == "uploading":
            return False
        rec_attempt = rec.get("attempt")
        if p0_attempt:
            if rec_attempt != p0_attempt:
                return False
        elif rec_attempt:
            return False
        elif p0_mtime is not None and mtime is not None and mtime > p0_mtime:
            return False
    return True


def _latest_mtime_secs(fs: pafs.FileSystem, key: str) -> Optional[float]:
    try:
        infos = fs.get_file_info(pafs.FileSelector(key, recursive=True, allow_not_found=True))
    except OSError:
        return None
    mtimes = [
        info.mtime_ns / 1e9
        for info in infos
        if info.type == pafs.FileType.File and info.mtime_ns is not None
    ]
    if mtimes:
        return max(mtimes)
    try:
        info = fs.get_file_info(key)
    except OSError:
        return None
    if info.type != pafs.FileType.NotFound and info.mtime_ns is not None:
        return info.mtime_ns / 1e9
    return None


@final
class Cleaner:
    def __init__(
        self,
        root: str,
        run_name: str,
        run_id: str,
        *,
        keep_last_n: int,
        keep_every_n: int,
        checkpoint_every_n: int = 0,
        interval_secs: Optional[float] = None,
        stale_uncommitted_secs: Optional[float] = None,
    ):
        self._run_key = f"{_key(root)}/{run_name}"
        self._run_id = run_id
        self._keep_last_n = keep_last_n
        self._keep_every_n = keep_every_n
        self._checkpoint_every_n = checkpoint_every_n
        self._interval_secs = _CLEAN_INTERVAL_SECS if interval_secs is None else interval_secs
        self._stale_uncommitted_secs = (
            _STALE_UNCOMMITTED_SECS if stale_uncommitted_secs is None else stale_uncommitted_secs
        )
        self._last_run = float("-inf")
        self._settled_committed: set[str] = set()
        self._newest_own_committed: Optional[str] = None

    def maybe_clean(self) -> None:
        now = time.monotonic()
        if now - self._last_run < self._interval_secs:
            return
        self._last_run = now
        try:
            self.clean()
        except Exception:
            logger.exception("Cleaning up O2 checkpoints under %s failed", _url(self._run_key))

    def _keep(self, commit: dict) -> bool:
        if self._keep_every_n <= 0:
            return False
        record = commit.get("metadata")
        if not record:
            return True
        if record.get("step") is not None:
            index = record["step"] // (self._checkpoint_every_n or 1)
        else:
            index = record.get("checkpoint_index")
            if index is None:
                return True
        return index % self._keep_every_n == 0

    def _is_earlier_restart(self, run_id: str) -> bool:
        base, _, count = self._run_id.rpartition("-")
        other_base, _, other_count = run_id.rpartition("-")
        return (
            bool(base)
            and other_base == base
            and count.isdigit()
            and other_count.isdigit()
            and int(other_count) < int(count)
        )

    def _is_stale_uncommitted(self, fs: pafs.FileSystem, key: str, now_secs: float) -> bool:
        latest = _latest_mtime_secs(fs, key)
        if latest is None:
            return False
        return (now_secs - latest) >= self._stale_uncommitted_secs

    def _parse_mpu_checkpoint(
        self, obj_key: str, run_prefix_slash: str
    ) -> Optional[tuple[str, str, str]]:
        if not obj_key.startswith(run_prefix_slash):
            return None
        rel = obj_key[len(run_prefix_slash) :]
        parts = rel.split("/", 2)
        if len(parts) < 2:
            return None
        elapsed_name, run_id = parts[0], parts[1]
        if not elapsed_name.startswith("elapsed"):
            return None
        return elapsed_name, run_id, f"{self._run_key}/{elapsed_name}/{run_id}"

    def _abort_run_multipart_uploads(
        self,
        run_mpus: Sequence[tuple[str, str, float]],
        *,
        committed_keys: set[str],
        doomed_keys: set[str],
        mpus_aborted_keys: set[str],
        newest_own_committed: Optional[str],
    ) -> int:
        if not run_mpus:
            return 0
        bucket, run_obj_prefix = _split_bucket_key(self._run_key)
        run_prefix_slash = f"{run_obj_prefix}/" if run_obj_prefix else ""
        to_abort: list[tuple[str, str]] = []
        for obj_key, upload_id, age_secs in run_mpus:
            parsed = self._parse_mpu_checkpoint(obj_key, run_prefix_slash)
            if parsed is None:
                continue
            elapsed_name, run_id, ckpt_key = parsed
            if ckpt_key in mpus_aborted_keys:
                continue
            if self._is_earlier_restart(run_id):
                to_abort.append((obj_key, upload_id))
                continue
            if (
                ckpt_key in committed_keys
                or ckpt_key in doomed_keys
                or age_secs >= self._stale_uncommitted_secs
                or (
                    run_id == self._run_id
                    and newest_own_committed is not None
                    and elapsed_name < newest_own_committed
                )
            ):
                to_abort.append((obj_key, upload_id))
        if not to_abort:
            return 0
        try:
            aborted, _ = _abort_multipart_upload_items_s3(
                bucket, to_abort, _url(f"{self._run_key}/")
            )
            return aborted
        except Exception as e:
            logger.warning(
                "Could not abort incomplete O2 multipart uploads under %s: %s",
                _url(f"{self._run_key}/"),
                e,
            )
            return 0

    def clean(self) -> list[str]:
        fs = _object_store()
        committed: list[tuple[str, str, str, dict]] = []
        uncommitted: list[tuple[str, str, str]] = []
        doomed: list[str] = []
        for name in sorted(_subdirs(fs, self._run_key)):
            if not name.startswith("elapsed"):
                continue
            for run_id in sorted(_subdirs(fs, f"{self._run_key}/{name}"), key=_run_id_sort_key):
                key = f"{self._run_key}/{name}/{run_id}"
                if key in self._settled_committed:
                    continue
                commit = _read_commit_or_direct(fs, key)
                if commit is not None:
                    committed.append((name, run_id, key, commit))
                elif self._is_earlier_restart(run_id):
                    doomed.append(key)
                else:
                    uncommitted.append((name, run_id, key))

        if len(committed) > self._keep_last_n:
            for _name, _run_id, key, commit in committed[: len(committed) - self._keep_last_n]:
                if self._keep(commit):
                    self._settled_committed.add(key)
                else:
                    doomed.append(key)
        own_committed_names = [name for name, run_id, _, _ in committed if run_id == self._run_id]
        if own_committed_names:
            newest_own = own_committed_names[-1]
            if self._newest_own_committed is None or newest_own > self._newest_own_committed:
                self._newest_own_committed = newest_own

        mpu_listing_ok, run_mpus = _list_multipart_uploads(fs, f"{self._run_key}/")
        _, run_obj_prefix = _split_bucket_key(self._run_key)
        run_prefix_slash = f"{run_obj_prefix}/" if run_obj_prefix else ""
        active_mpu_checkpoints: set[str] = set()
        for obj_key, _, age_secs in run_mpus:
            parsed = self._parse_mpu_checkpoint(obj_key, run_prefix_slash)
            if parsed is None:
                continue
            _, _run_id, ckpt_key = parsed
            if age_secs < self._stale_uncommitted_secs:
                active_mpu_checkpoints.add(ckpt_key)

        now_secs = time.time()
        for name, run_id, key in uncommitted:
            if (
                run_id == self._run_id
                and self._newest_own_committed is not None
                and name < self._newest_own_committed
            ):
                doomed.append(key)
            elif (
                mpu_listing_ok
                and key not in active_mpu_checkpoints
                and (_is_failed_attempt(fs, key) or self._is_stale_uncommitted(fs, key, now_secs))
            ):
                doomed.append(key)

        deleted = []
        mpus_aborted_keys: set[str] = set()
        for key in doomed:
            logger.info("Deleting O2 checkpoint %s", _url(key))
            try:
                mpus_aborted = _delete_checkpoint(fs, key)
            except OSError as e:
                logger.warning("Could not delete O2 checkpoint %s: %s", _url(key), e)
                continue
            deleted.append(_url(key))
            if mpus_aborted:
                mpus_aborted_keys.add(key)

        if mpu_listing_ok:
            self._abort_run_multipart_uploads(
                run_mpus,
                committed_keys=self._settled_committed | {key for _, _, key, _ in committed},
                doomed_keys=set(doomed),
                mpus_aborted_keys=mpus_aborted_keys,
                newest_own_committed=self._newest_own_committed,
            )
        return deleted
