# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import atexit
import contextlib
import functools
import os
import pathlib
import shutil
import tempfile
import threading
from typing import Any, Iterator

import tensorstore as ts

OBJECT_STORE_SCHEMES = ("o2://", "s3://", "s3-o2://")
_DEFAULT_O2_ENDPOINT = "http://nova.o2.int-x.ai"
_DEFAULT_REGION = "us-east-1"
_O2_PROFILE_NAME = "xai-o2"

_LOCAL_BUCKET_ROOT: pathlib.Path | None = None
_CRED_SYNC_LOCK = threading.Lock()
_CRED_SYNCED = False
_PROFILE_LOCK = threading.Lock()
_PROFILE_FILES: dict[tuple[int, str, str, str], tuple[str, str]] = {}


def _before_fork() -> None:
    _CRED_SYNC_LOCK.acquire()
    _PROFILE_LOCK.acquire()


def _after_fork_parent() -> None:
    _PROFILE_LOCK.release()
    _CRED_SYNC_LOCK.release()


def _after_fork_child() -> None:
    global _CRED_SYNC_LOCK, _PROFILE_LOCK
    _CRED_SYNC_LOCK = threading.Lock()
    _PROFILE_LOCK = threading.Lock()
    _PROFILE_FILES.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


def is_object_store_uri(path: str | os.PathLike | None) -> bool:
    if path is None:
        return False
    s = os.fspath(path)
    return isinstance(s, str) and s.startswith(OBJECT_STORE_SCHEMES)


def parse_object_store_uri(uri: str) -> tuple[str, str, str]:
    for scheme in OBJECT_STORE_SCHEMES:
        if uri.startswith(scheme):
            rest = uri[len(scheme) :].lstrip("/")
            if not rest:
                raise ValueError(f"object-store URI missing bucket: {uri!r}")
            bucket, _, prefix = rest.partition("/")
            if not bucket:
                raise ValueError(f"object-store URI missing bucket: {uri!r}")
            return scheme.removesuffix("://"), bucket, prefix.strip("/")
    raise ValueError(f"not an O2/S3 URI: {uri!r}")


def join_uri(base: str, *parts: str) -> str:
    out = base.rstrip("/")
    for part in parts:
        clean = part.strip("/")
        if clean:
            out = f"{out}/{clean}"
    return out


def default_o2_endpoint() -> str:
    return (
        os.environ.get("XREX_CHECKPOINT_OBJECT_STORE_ENDPOINT")
        or os.environ.get("XAI_O2_ENDPOINT_URL")
        or os.environ.get("O2_ENDPOINT_URL")
        or _DEFAULT_O2_ENDPOINT
    )


def _sync_aws_credentials_env() -> None:
    global _CRED_SYNCED
    if _CRED_SYNCED:
        return
    with _CRED_SYNC_LOCK:
        if _CRED_SYNCED:
            return
        os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
        if not os.environ.get("AWS_ACCESS_KEY_ID") and not os.environ.get("AWS_SECRET_ACCESS_KEY"):
            ak, sk = _explicit_o2_keys()
            if ak and sk:
                os.environ["AWS_ACCESS_KEY_ID"] = ak
                os.environ["AWS_SECRET_ACCESS_KEY"] = sk
        _CRED_SYNCED = True


def set_local_bucket_root_for_testing(root: pathlib.Path | str | None) -> None:
    global _LOCAL_BUCKET_ROOT
    _LOCAL_BUCKET_ROOT = None if root is None else pathlib.Path(root)


@contextlib.contextmanager
def local_bucket_root_for_testing(root: pathlib.Path | str) -> Iterator[pathlib.Path]:
    prev = _LOCAL_BUCKET_ROOT
    target = pathlib.Path(root)
    set_local_bucket_root_for_testing(target)
    try:
        yield target
    finally:
        set_local_bucket_root_for_testing(prev)


def _write_private_file(path: str, content: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, content.encode("utf-8"))
    finally:
        os.close(fd)


def _explicit_o2_profile_files(access_key: str, secret_key: str, region: str) -> tuple[str, str]:
    for label, val in (("access_key", access_key), ("secret_key", secret_key), ("region", region)):
        if "\n" in val or "\r" in val:
            raise ValueError(f"O2 {label} must not contain newlines")
    owner_pid = os.getpid()
    cache_key = (owner_pid, access_key, secret_key, region)
    with _PROFILE_LOCK:
        cached = _PROFILE_FILES.get(cache_key)
        if cached is not None and os.path.isfile(cached[0]) and os.path.isfile(cached[1]):
            return cached
        tmpdir = tempfile.mkdtemp(prefix="xai-o2-ts-")
        os.chmod(tmpdir, 0o700)
        cred_path = os.path.join(tmpdir, "credentials")
        cfg_path = os.path.join(tmpdir, "config")
        _write_private_file(
            cred_path,
            f"[{_O2_PROFILE_NAME}]\n"
            f"aws_access_key_id = {access_key}\n"
            f"aws_secret_access_key = {secret_key}\n",
        )
        _write_private_file(
            cfg_path,
            f"[profile {_O2_PROFILE_NAME}]\nregion = {region}\n",
        )

        def _cleanup(path: str = tmpdir, pid: int = owner_pid) -> None:
            if os.getpid() == pid:
                shutil.rmtree(path, ignore_errors=True)

        atexit.register(_cleanup)
        pair = (cred_path, cfg_path)
        _PROFILE_FILES[cache_key] = pair
        return pair


def s3_kvstore_spec(
    uri: str,
    *,
    endpoint: str | None = None,
    region: str | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    _, bucket, prefix = parse_object_store_uri(uri)
    if _LOCAL_BUCKET_ROOT is not None:
        local = _LOCAL_BUCKET_ROOT / bucket / prefix if prefix else _LOCAL_BUCKET_ROOT / bucket
        return {"driver": "file", "path": local.as_posix().rstrip("/") + "/"}

    _sync_aws_credentials_env()
    resolved_region = region or os.environ.get("AWS_REGION") or _DEFAULT_REGION
    spec: dict[str, Any] = {
        "driver": "s3",
        "bucket": bucket,
        "endpoint": endpoint or default_o2_endpoint(),
        "aws_region": resolved_region,
    }
    if prefix:
        spec["path"] = prefix + "/"
    if profile:
        spec["aws_credentials"] = {"type": "profile", "profile": profile}
    else:
        ak, sk = _explicit_o2_keys()
        if ak and sk:
            cred_file, cfg_file = _explicit_o2_profile_files(ak, sk, resolved_region)
            spec["aws_credentials"] = {
                "type": "profile",
                "profile": _O2_PROFILE_NAME,
                "credentials_file": cred_file,
                "config_file": cfg_file,
            }
        elif not os.environ.get("AWS_ACCESS_KEY_ID"):
            env_profile = os.environ.get("AWS_PROFILE")
            if env_profile:
                spec["aws_credentials"] = {"type": "profile", "profile": env_profile}
    return spec


def ocdbt_kvstore_spec(
    uri: str,
    *,
    process_id: int | None = None,
    endpoint: str | None = None,
    region: str | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    target = join_uri(uri, f"ocdbt.process_{process_id}") if process_id is not None else uri
    return {
        "driver": "ocdbt",
        "base": s3_kvstore_spec(target, endpoint=endpoint, region=region, profile=profile),
    }


def open_kvstore(
    uri: str,
    *,
    ts_context: ts.Context | None = None,
    endpoint: str | None = None,
    region: str | None = None,
    profile: str | None = None,
) -> ts.KvStore:
    spec = s3_kvstore_spec(uri, endpoint=endpoint, region=region, profile=profile)
    return ts.KvStore.open(spec, context=ts_context).result()


def kv_read_bytes(
    uri: str,
    key: str,
    *,
    ts_context: ts.Context | None = None,
) -> bytes:
    kv = open_kvstore(uri, ts_context=ts_context)
    res = kv.read(key.lstrip("/")).result()
    if res.state == "missing":
        raise FileNotFoundError(f"{join_uri(uri, key)} does not exist")
    return res.value


def _local_bucket_file_path(uri: str, key: str) -> pathlib.Path | None:
    if _LOCAL_BUCKET_ROOT is None:
        return None
    _, bucket, prefix = parse_object_store_uri(uri)
    base = _LOCAL_BUCKET_ROOT / bucket / prefix if prefix else _LOCAL_BUCKET_ROOT / bucket
    return base / key.lstrip("/")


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


@functools.lru_cache(maxsize=16)
def _cached_pyarrow_s3fs(
    endpoint: str,
    region: str,
    access_key: str | None = None,
    secret_key: str | None = None,
):
    import importlib
    from urllib.parse import urlsplit

    pafs = importlib.import_module("pyarrow.fs")
    _sync_aws_credentials_env()
    parts = urlsplit(endpoint if "://" in endpoint else f"https://{endpoint}")
    auth_kwargs: dict[str, str] = {}
    if access_key and secret_key:
        auth_kwargs["access_key"] = access_key
        auth_kwargs["secret_key"] = secret_key
    return pafs.S3FileSystem(
        endpoint_override=parts.netloc,
        scheme=parts.scheme,
        region=region,
        background_writes=False,
        **auth_kwargs,
    )


def _s3_pyarrow_read_range(uri: str, key: str, offset: int, size: int) -> bytes | None:
    import importlib

    try:
        pafs = importlib.import_module("pyarrow.fs")
    except ImportError:
        return None
    _, bucket, prefix = parse_object_store_uri(uri)
    endpoint = default_o2_endpoint()
    region = os.environ.get("AWS_REGION") or _DEFAULT_REGION
    ak, sk = _explicit_o2_keys()
    fs = _cached_pyarrow_s3fs(endpoint, region, ak, sk)
    full_key = f"{bucket}/{prefix}/{key.lstrip('/')}" if prefix else f"{bucket}/{key.lstrip('/')}"
    info = fs.get_file_info(full_key)
    if info.type == pafs.FileType.NotFound:
        raise FileNotFoundError(f"{join_uri(uri, key)} does not exist")
    with fs.open_input_file(full_key) as f:
        return f.read_at(size, offset)


class O2RangeReader:
    def __init__(self, uri: str, *, ts_context: ts.Context | None = None):
        self.uri = uri
        self._kv = open_kvstore(uri, ts_context=ts_context)
        self._supports_byte_range: bool | None = None

    def read_range(self, key: str, offset: int, size: int) -> bytes:
        if size == 0:
            return b""
        k = key.lstrip("/")
        if self._supports_byte_range is not False:
            try:
                res = self._kv.read(k, byte_range=slice(offset, offset + size)).result()
                self._supports_byte_range = True
                if res.state == "missing":
                    raise FileNotFoundError(f"{join_uri(self.uri, key)} does not exist")
                return res.value
            except TypeError:
                self._supports_byte_range = False
        local = _local_bucket_file_path(self.uri, k)
        if local is not None:
            with local.open("rb") as f:
                f.seek(offset)
                return f.read(size)
        pa_bytes = _s3_pyarrow_read_range(self.uri, k, offset, size)
        if pa_bytes is not None:
            return pa_bytes
        res = self._kv.read(k).result()
        if res.state == "missing":
            raise FileNotFoundError(f"{join_uri(self.uri, key)} does not exist")
        return res.value[offset : offset + size]


def kv_read_range(
    uri: str,
    key: str,
    offset: int,
    size: int,
    *,
    ts_context: ts.Context | None = None,
) -> bytes:
    if size == 0:
        return b""
    kv = open_kvstore(uri, ts_context=ts_context)
    k = key.lstrip("/")
    try:
        res = kv.read(k, byte_range=slice(offset, offset + size)).result()
    except TypeError:
        local = _local_bucket_file_path(uri, k)
        if local is not None:
            with local.open("rb") as f:
                f.seek(offset)
                return f.read(size)
        pa_bytes = _s3_pyarrow_read_range(uri, k, offset, size)
        if pa_bytes is not None:
            return pa_bytes
        res = kv.read(k).result()
        if res.state == "missing":
            raise FileNotFoundError(f"{join_uri(uri, key)} does not exist")
        return res.value[offset : offset + size]
    if res.state == "missing":
        raise FileNotFoundError(f"{join_uri(uri, key)} does not exist")
    return res.value


def kv_read_prefix(
    uri: str,
    key: str,
    max_bytes: int,
    *,
    ts_context: ts.Context | None = None,
) -> bytes:
    if max_bytes <= 0:
        return b""
    try:
        return kv_read_range(uri, key, 0, max_bytes, ts_context=ts_context)[:max_bytes]
    except ValueError as err:
        if "OUT_OF_RANGE" not in str(err):
            raise
        return kv_read_bytes(uri, key, ts_context=ts_context)[:max_bytes]


def kv_write_bytes(
    uri: str,
    key: str,
    data: bytes,
    *,
    ts_context: ts.Context | None = None,
    if_not_exists: bool = False,
) -> bool:
    kv = open_kvstore(uri, ts_context=ts_context)
    k = key.lstrip("/")
    if if_not_exists:
        probe = kv.read(k).result()
        if probe.state != "missing":
            return False
        stamp = kv.write(k, data, if_equal=probe.stamp.generation).result()
        return stamp is not None and bool(stamp.generation)
    kv.write(k, data).result()
    return True


def kv_exists(
    uri: str,
    key: str,
    *,
    ts_context: ts.Context | None = None,
) -> bool:
    kv = open_kvstore(uri, ts_context=ts_context)
    k = key.lstrip("/")
    matches = kv.list(ts.KvStore.KeyRange(k, k + "\x00")).result()
    return k.encode() in matches


def kv_list(
    uri: str,
    prefix: str = "",
    *,
    ts_context: ts.Context | None = None,
) -> list[str]:
    kv = open_kvstore(uri, ts_context=ts_context)
    key_range = ts.KvStore.KeyRange.prefix(prefix) if prefix else ts.KvStore.KeyRange()
    return [k.decode() for k in kv.list(key_range).result()]
