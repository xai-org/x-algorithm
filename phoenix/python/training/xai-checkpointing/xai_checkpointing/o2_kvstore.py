# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

import contextlib
import functools
import os
import pathlib
import threading
from typing import Any, Iterator

import tensorstore as ts

OBJECT_STORE_SCHEMES = ("o2://", "s3://", "s3-o2://")
_DEFAULT_O2_ENDPOINT = "http://nova.o2.int-x.ai"
_DEFAULT_REGION = "us-east-1"

_LOCAL_BUCKET_ROOT: pathlib.Path | None = None
_CRED_SYNC_LOCK = threading.Lock()
_CRED_SYNCED = False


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
        if not os.environ.get("AWS_ACCESS_KEY_ID"):
            ak = os.environ.get("XAI_O2_ACCESS_KEY_ID") or os.environ.get("O2_ACCESS_KEY_ID")
            if ak:
                os.environ["AWS_ACCESS_KEY_ID"] = ak
        if not os.environ.get("AWS_SECRET_ACCESS_KEY"):
            sk = os.environ.get("XAI_O2_SECRET_ACCESS_KEY") or os.environ.get(
                "O2_SECRET_ACCESS_KEY"
            )
            if sk:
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
    spec: dict[str, Any] = {
        "driver": "s3",
        "bucket": bucket,
        "endpoint": endpoint or default_o2_endpoint(),
        "aws_region": region or os.environ.get("AWS_REGION") or _DEFAULT_REGION,
    }
    if prefix:
        spec["path"] = prefix + "/"
    resolved_profile = profile or (
        os.environ.get("AWS_PROFILE") if not os.environ.get("AWS_ACCESS_KEY_ID") else None
    )
    if resolved_profile:
        spec["aws_credentials"] = {"type": "profile", "profile": resolved_profile}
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


@functools.lru_cache(maxsize=16)
def _cached_pyarrow_s3fs(endpoint: str, region: str):
    import importlib
    from urllib.parse import urlsplit

    pafs = importlib.import_module("pyarrow.fs")
    _sync_aws_credentials_env()
    parts = urlsplit(endpoint if "://" in endpoint else f"https://{endpoint}")
    return pafs.S3FileSystem(
        endpoint_override=parts.netloc,
        scheme=parts.scheme,
        region=region,
        background_writes=False,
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
    fs = _cached_pyarrow_s3fs(endpoint, region)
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
