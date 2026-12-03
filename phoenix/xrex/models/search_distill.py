# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp

from xrex.data.recsys.constants import SEARCH_DISTILL_HEADS
from xrex.data.recsys.recsys_batch import PostSeq

TEACHER_LOGIT_MIN = -6.0
TEACHER_LOGIT_MAX = 4.0


def search_distill_targets(candidate_seq: PostSeq) -> tuple[jax.Array, jax.Array]:
    teacher_logits = candidate_seq.get("search_teacher_logits")
    assert teacher_logits is not None, "search_distill needs the dataset's search_teacher_logits"
    teacher_logits = jnp.asarray(teacher_logits)
    has_post = jnp.asarray(candidate_seq["post_hashes"])[:, :, 0] != 0
    valid = jnp.isfinite(teacher_logits) & has_post[:, :, None]
    return jnp.where(valid, teacher_logits, 0.0), valid


def _clipped_teacher_logits(teacher_logits: jax.Array) -> jax.Array:
    return jnp.clip(teacher_logits.astype(jnp.float32), TEACHER_LOGIT_MIN, TEACHER_LOGIT_MAX)


def _squared_errors(
    predictions: jax.Array, teacher_logits: jax.Array, valid: jax.Array
) -> jax.Array:
    errors = predictions.astype(jnp.float32) - _clipped_teacher_logits(teacher_logits)
    return jnp.where(valid, errors**2, 0.0)


def _normalizer_term(name: str) -> str:
    return f"search_distill/{name}"


def search_distill_row_counts(valid: jax.Array) -> dict[str, jax.Array]:
    return {
        _normalizer_term(name): jnp.sum(valid[..., head], dtype=jnp.float32)
        for head, name in enumerate(SEARCH_DISTILL_HEADS)
    }


def search_distill_loss(
    predictions: jax.Array,
    teacher_logits: jax.Array,
    valid: jax.Array,
    normalizer: Callable[[str], jax.Array | None],
) -> dict[str, jax.Array]:
    squared_errors = _squared_errors(predictions, teacher_logits, valid)
    row_counts = search_distill_row_counts(valid)
    losses = {}
    for head, name in enumerate(SEARCH_DISTILL_HEADS):
        term = _normalizer_term(name)
        step_row_count = normalizer(term)
        row_count = row_counts[term] if step_row_count is None else step_row_count
        losses[name] = jnp.sum(squared_errors[..., head]) / jnp.maximum(row_count, 1.0)
    return losses


def _masked_row_pearson(x: jax.Array, y: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    weight = mask.astype(jnp.float32)
    count = jnp.sum(weight, axis=-1, keepdims=True)
    safe_count = jnp.maximum(count, 1.0)
    x_centered = (x - jnp.sum(x * weight, axis=-1, keepdims=True) / safe_count) * weight
    y_centered = (y - jnp.sum(y * weight, axis=-1, keepdims=True) / safe_count) * weight
    covariance = jnp.sum(x_centered * y_centered, axis=-1)
    variance = jnp.sum(x_centered**2, axis=-1) * jnp.sum(y_centered**2, axis=-1)
    defined = (count[..., 0] >= 2) & (variance > 0)
    correlation = covariance * jax.lax.rsqrt(jnp.where(defined, variance, 1.0))
    return jnp.where(defined, correlation, 0.0), defined


def search_distill_metrics(
    predictions: jax.Array, teacher_logits: jax.Array, valid: jax.Array
) -> dict[str, jax.Array]:
    predictions = predictions.astype(jnp.float32)
    targets = _clipped_teacher_logits(teacher_logits)
    stats: dict[str, jax.Array] = {}
    for head, name in enumerate(SEARCH_DISTILL_HEADS):
        p, t, v = predictions[..., head], targets[..., head], valid[..., head]
        count = jnp.sum(v, dtype=jnp.float32)
        pooled, _ = _masked_row_pearson(p.reshape(1, -1), t.reshape(1, -1), v.reshape(1, -1))
        per_request, defined = _masked_row_pearson(p, t, v)
        num_requests = jnp.sum(defined, dtype=jnp.float32)
        prefix = f"search_distill/{name}"
        stats[f"{prefix}_corr"] = pooled[0]
        stats[f"{prefix}_request_corr"] = jnp.sum(per_request) / jnp.maximum(num_requests, 1.0)
        stats[f"{prefix}_num_rows"] = count
    return stats
