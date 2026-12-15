# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import base64
import logging
import pathlib

from xai_checkpointing import o2_kvstore
from xai_checkpointing.dek import publish_tree_dek

rank_logger = logging.getLogger("rank")


def _relative_o2_prefix(inner: dict, target_uri: str) -> str:
    _, bucket, key_prefix = o2_kvstore.parse_object_store_uri(target_uri)
    if bucket != inner.get("bucket"):
        raise ValueError(
            f"{target_uri!r} is outside encrypted kvstore bucket {inner.get('bucket')!r}"
        )
    root_prefix = inner.get("path", "").strip("/")
    if not root_prefix:
        return key_prefix
    if key_prefix == root_prefix:
        return ""
    if key_prefix.startswith(root_prefix + "/"):
        return key_prefix[len(root_prefix) + 1 :]
    raise ValueError(
        f"{target_uri!r} is outside encrypted kvstore root s3://{bucket}/{root_prefix}"
    )


def at_dir(kvstore: dict, path: pathlib.Path | str) -> dict:
    inner = kvstore.get("base")
    scoped = dict(kvstore)
    if isinstance(inner, dict) and inner.get("driver") == "s3":
        if not o2_kvstore.is_object_store_uri(path):
            raise ValueError(f"expected O2/S3 URI for s3-backed encrypted kvstore, got {path!r}")
        rel_str = _relative_o2_prefix(inner, str(path))
        if rel_str:
            scoped["path"] = scoped.get("path", "") + rel_str + "/"
        return scoped

    root = inner.get("path", "/") if isinstance(inner, dict) else "/"
    target_path = (
        o2_kvstore.s3_kvstore_spec(str(path))["path"]
        if o2_kvstore.is_object_store_uri(path)
        else path
    )
    rel = pathlib.Path(target_path).relative_to(root)
    if rel != pathlib.Path("."):
        scoped["path"] = scoped.get("path", "") + rel.as_posix() + "/"
    return scoped


def use_encrypted_kvstore(ocdbt_config: dict, kvstore: dict) -> dict:
    local = ocdbt_config["base"]
    driver = local.get("driver")
    assert driver in ("file", "s3"), local
    if driver == "s3":
        prefix = local.get("path", "").strip("/")
        target: pathlib.Path | str = (
            f"s3://{local['bucket']}/{prefix}" if prefix else f"s3://{local['bucket']}"
        )
    else:
        target = local["path"]
    return {**ocdbt_config, "base": at_dir(kvstore, target)}


def _envelope_spec(
    checkpoint_root: pathlib.Path | str,
    dek_b64: str,
    wrapped_dek: str,
    chunk_size: int,
    encryption_context: dict,
) -> dict:
    inner_base = (
        o2_kvstore.s3_kvstore_spec(str(checkpoint_root))
        if o2_kvstore.is_object_store_uri(checkpoint_root)
        else {"driver": "file", "path": pathlib.Path(checkpoint_root).as_posix() + "/"}
    )
    base = {
        "driver": "xai_encrypted",
        "base": inner_base,
        "dek_b64": dek_b64,
        "wrapped_dek": wrapped_dek,
        "chunk_size": chunk_size,
    }
    if encryption_context:
        base["encryption_context"] = encryption_context
    return base


def encrypted_kvstore(path: pathlib.Path | str, kms_client, encryption_chunk_size: int) -> dict:
    if not o2_kvstore.is_object_store_uri(path):
        pathlib.Path(path).mkdir(parents=True, exist_ok=True)
    raw, wrapped, context, entry = publish_tree_dek(path, kms_client)
    rank_logger.info(
        "KMS unwrap OK for %s (key_id=%s)",
        path,
        entry.get("key_id"),
    )
    return _envelope_spec(
        path, base64.b64encode(raw).decode(), wrapped, encryption_chunk_size, context
    )
