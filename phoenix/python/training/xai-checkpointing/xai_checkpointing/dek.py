# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import json
import logging
import os
import pathlib
import random
import tempfile
import time

from xai_checkpointing import o2_kvstore

rank_logger = logging.getLogger("rank")

TREE_DEK_NAME = "_DEK"
TREE_DEK_CLAIM_NAME = "_DEK.claim"
PUBLISH_TIMEOUT_SECS = 120.0

_TRANSIENT_KMS_MARKERS = ("429", "502", "503", "504", "KMS transport")
_KMS_RETRY_BUDGET_SECS = 300.0


def _retry_delay(error: BaseException, attempt: int, deadline: float) -> float | None:
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not any(m in str(error) for m in _TRANSIENT_KMS_MARKERS):
        return None
    return min(min(2.0**attempt, 30.0) * (0.5 + random.random()), remaining)


def _unwrap_with_backoff(kms_client, dek_path, deadline: float) -> bytes:
    import xai_kms

    attempt = 0
    while True:
        try:
            return bytes(xai_kms.nfs.unwrap_shared_dek(kms_client, dek_path))
        except Exception as error:
            delay = _retry_delay(error, attempt, deadline)
            if delay is None:
                raise
            rank_logger.warning(
                "KMS unwrap of %s failed transiently (%s); retrying in %.1fs (attempt %d)",
                dek_path,
                error,
                delay,
                attempt + 1,
            )
            time.sleep(delay)
            attempt += 1


def _read_wrapped_dek(dek_path: pathlib.Path) -> dict | None:
    try:
        entry = json.loads(dek_path.read_text())
        return entry if entry.get("wrapped") else None
    except (OSError, ValueError):
        return None


def _read_o2_wrapped_dek(uri: str) -> dict | None:
    try:
        raw = o2_kvstore.kv_read_bytes(uri, TREE_DEK_NAME)
    except FileNotFoundError:
        return None
    entry = json.loads(raw.decode())
    if not isinstance(entry, dict) or not entry.get("wrapped"):
        raise ValueError(f"malformed _DEK sidecar at {o2_kvstore.join_uri(uri, TREE_DEK_NAME)}")
    return entry


def _try_acquire_o2_claim(uri: str) -> bytes | None:
    kv = o2_kvstore.open_kvstore(uri)
    now = time.time()
    payload = json.dumps({"claimed_at": now}).encode()
    probe = kv.read(TREE_DEK_CLAIM_NAME).result()
    if probe.state == "missing":
        stamp = kv.write(TREE_DEK_CLAIM_NAME, payload, if_equal=probe.stamp.generation).result()
        return stamp.generation if stamp is not None and stamp.generation else None
    try:
        meta = json.loads(probe.value.decode())
        claimed_at = float(meta["claimed_at"])
    except (ValueError, KeyError, TypeError):
        claimed_at = 0.0
    if now - claimed_at >= PUBLISH_TIMEOUT_SECS:
        rank_logger.warning(
            "Taking over expired O2 _DEK.claim at %s (age %.1fs >= %.1fs)",
            uri,
            now - claimed_at,
            PUBLISH_TIMEOUT_SECS,
        )
        stamp = kv.write(TREE_DEK_CLAIM_NAME, payload, if_equal=probe.stamp.generation).result()
        return stamp.generation if stamp is not None and stamp.generation else None
    return None


def _unwrap_entry_with_backoff(kms_client, entry: dict, deadline: float) -> bytes:
    fd, tmp = tempfile.mkstemp(prefix="xai-ckpt-dek-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(entry, f)
        return _unwrap_with_backoff(kms_client, tmp, deadline)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _publish_o2_tree_dek(uri: str, kms_client) -> tuple[bytes, str, dict, dict]:
    import xai_kms

    deadline = time.monotonic() + _KMS_RETRY_BUDGET_SECS
    mint_failures = 0
    if _read_o2_wrapped_dek(uri) is not None:
        rank_logger.info("adopted existing O2 _DEK at %s", uri)
    while (entry := _read_o2_wrapped_dek(uri)) is None:
        claim_gen = _try_acquire_o2_claim(uri)
        if claim_gen is not None:
            try:
                if _read_o2_wrapped_dek(uri) is None:
                    with tempfile.TemporaryDirectory(prefix="xai-o2-dek-") as tmpdir:
                        tmp_dek = pathlib.Path(tmpdir) / TREE_DEK_NAME
                        xai_kms.nfs.write_shared_dek(kms_client, tmp_dek)
                        raw_json = tmp_dek.read_bytes()
                    o2_kvstore.kv_write_bytes(uri, TREE_DEK_NAME, raw_json, if_not_exists=True)
                    rank_logger.info(
                        "minted and KMS-wrapped new O2 DEK at %s (key_id=%s)",
                        uri,
                        (_read_o2_wrapped_dek(uri) or {}).get("key_id"),
                    )
                else:
                    rank_logger.info("adopted existing O2 _DEK at %s", uri)
            except BaseException as error:
                try:
                    dek_absent = _read_o2_wrapped_dek(uri) is None
                except Exception:
                    dek_absent = False
                if dek_absent:
                    try:
                        o2_kvstore.open_kvstore(uri).delete(
                            TREE_DEK_CLAIM_NAME, if_equal=claim_gen
                        ).result()
                    except Exception:
                        pass
                delay = _retry_delay(error, mint_failures, deadline)
                if delay is None:
                    raise
                rank_logger.warning(
                    "KMS mint at %s failed transiently (%s); re-racing in %.1fs (attempt %d)",
                    uri,
                    error,
                    delay,
                    mint_failures + 1,
                )
                time.sleep(delay)
                mint_failures += 1
            continue
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"timed out waiting for the wrapped DEK at {o2_kvstore.join_uri(uri, TREE_DEK_NAME)}; "
                "its minter (the rank holding the .claim marker) likely died before publishing"
            )
        rank_logger.debug("waiting for wrapped O2 DEK at %s", uri)
        time.sleep(0.1)
    raw = _unwrap_entry_with_backoff(kms_client, entry, deadline)
    return raw, entry["wrapped"], entry.get("context") or {}, entry


def publish_tree_dek(path: pathlib.Path | str, kms_client) -> tuple[bytes, str, dict, dict]:
    if o2_kvstore.is_object_store_uri(path):
        return _publish_o2_tree_dek(str(path), kms_client)

    import xai_kms

    path = pathlib.Path(path)
    dek_path = path / TREE_DEK_NAME
    claim = path / TREE_DEK_CLAIM_NAME

    deadline = time.monotonic() + _KMS_RETRY_BUDGET_SECS
    mint_failures = 0
    if _read_wrapped_dek(dek_path) is not None:
        rank_logger.info("adopted existing _DEK at %s", path)
    while (entry := _read_wrapped_dek(dek_path)) is None:
        try:
            claim.open("x").close()
            won_claim = True
        except FileExistsError:
            won_claim = False
        if won_claim:
            try:
                if _read_wrapped_dek(dek_path) is None:
                    xai_kms.nfs.write_shared_dek(kms_client, dek_path)
                    rank_logger.info(
                        "minted and KMS-wrapped new DEK at %s (key_id=%s)",
                        path,
                        (_read_wrapped_dek(dek_path) or {}).get("key_id"),
                    )
                else:
                    rank_logger.info("adopted existing _DEK at %s", path)
            except BaseException as error:
                if _read_wrapped_dek(dek_path) is None:
                    claim.unlink(missing_ok=True)
                delay = _retry_delay(error, mint_failures, deadline)
                if delay is None:
                    raise
                rank_logger.warning(
                    "KMS mint at %s failed transiently (%s); re-racing in %.1fs (attempt %d)",
                    path,
                    error,
                    delay,
                    mint_failures + 1,
                )
                time.sleep(delay)
                mint_failures += 1
            continue
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"timed out waiting for the wrapped DEK at {dek_path}; its minter "
                "(the rank holding the .claim marker) likely died before publishing"
            )
        rank_logger.debug("waiting for wrapped DEK at %s", dek_path)
        time.sleep(0.1)
    raw = _unwrap_with_backoff(kms_client, dek_path, deadline)
    return raw, entry["wrapped"], entry.get("context") or {}, entry


_ENVELOPE_HEADER_SIZE = 4096
_ENVELOPE_FIXED_LEN = 36
_DERIVED_PREFIX = "xai-dek1:"


def adopt_tree_dek(path: pathlib.Path | str, kms_client) -> bytes:
    if o2_kvstore.is_object_store_uri(path):
        uri = str(path)
        entry = _read_o2_wrapped_dek(uri)
        deadline = time.monotonic() + _KMS_RETRY_BUDGET_SECS
        if entry is not None:
            raw = _unwrap_entry_with_backoff(kms_client, entry, deadline)
            key_id = entry.get("key_id")
        else:
            wrapped, context = _o2_header_wrapped_master(uri)
            raw = _unwrap_entry_with_backoff(
                kms_client,
                {"key_id": "header", "context": context, "wrapped": wrapped},
                deadline,
            )
            key_id = "header"
        rank_logger.info("KMS unwrap OK for %s (key_id=%s)", uri, key_id)
        return raw

    local_path = pathlib.Path(path)
    dek_path = local_path / TREE_DEK_NAME
    if dek_path.exists():
        entry = _read_wrapped_dek(dek_path) or {}
        raw = _unwrap_with_backoff(kms_client, dek_path, time.monotonic() + _KMS_RETRY_BUDGET_SECS)
        key_id = entry.get("key_id")
    else:
        raw = _unwrap_header_master(kms_client, local_path)
        key_id = "header"
    rank_logger.info("KMS unwrap OK for %s (key_id=%s)", local_path, key_id)
    return raw


def _unwrap_header_master(kms_client, path: pathlib.Path) -> bytes:
    wrapped, context = _header_wrapped_master(path)
    entry = {"key_id": "header", "context": context, "wrapped": wrapped}
    return _unwrap_entry_with_backoff(kms_client, entry, time.monotonic() + _KMS_RETRY_BUDGET_SECS)


def _parse_header_wrapped_master(head: bytes, label: object) -> tuple[str, dict]:
    if len(head) < _ENVELOPE_FIXED_LEN or head[:8] != b"XAIENC01":
        raise ValueError(f"not an envelope: {label}")
    wrapped_len = int.from_bytes(head[28:32], "big")
    context_len = int.from_bytes(head[32:36], "big")
    start = _ENVELOPE_FIXED_LEN
    field = head[start : start + wrapped_len].decode()
    context = json.loads(head[start + wrapped_len : start + wrapped_len + context_len])
    if not field.startswith(_DERIVED_PREFIX):
        raise ValueError(
            f"unsupported wrapped-data-key format at {label}: expected "
            f"'{_DERIVED_PREFIX}<salt>:<token>'; convert the tree to the "
            "master-DEK format to load it"
        )
    _salt, master = field[len(_DERIVED_PREFIX) :].split(":", 1)
    if not master:
        raise ValueError(f"malformed xai-dek1 header at {label}")
    return master, context


def _o2_header_wrapped_master(uri: str) -> tuple[str, dict]:
    candidates = ["_METADATA"]
    for key in sorted(o2_kvstore.kv_list(uri)):
        if key != "_METADATA" and not key.startswith("_o2/"):
            candidates.append(key)
    for key in candidates:
        try:
            head = o2_kvstore.kv_read_prefix(uri, key, _ENVELOPE_HEADER_SIZE)
        except FileNotFoundError:
            continue
        if len(head) >= _ENVELOPE_FIXED_LEN and head[:8] == b"XAIENC01":
            return _parse_header_wrapped_master(head, o2_kvstore.join_uri(uri, key))
    raise FileNotFoundError(f"no envelope in {uri}")


def _header_wrapped_master(path: pathlib.Path) -> tuple[str, dict]:
    envelope = _first_envelope(path)
    head = envelope.read_bytes()[:_ENVELOPE_HEADER_SIZE]
    return _parse_header_wrapped_master(head, envelope)


def _first_envelope(path: pathlib.Path) -> pathlib.Path:
    meta = path / "_METADATA"
    if meta.is_file():
        with meta.open("rb") as f:
            if f.read(8) == b"XAIENC01":
                return meta
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        for name in sorted(filenames):
            candidate = pathlib.Path(dirpath) / name
            try:
                with candidate.open("rb") as f:
                    if f.read(8) == b"XAIENC01":
                        return candidate
            except OSError:
                continue
    raise FileNotFoundError(f"no envelope in {path}")
