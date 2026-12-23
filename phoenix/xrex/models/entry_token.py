# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

from typing import NamedTuple

import haiku as hk
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from xai_configlib import Config, configclass
from xrex.data.recsys.entry_token import ENTRY_ROLE_ENTRY, ENTRY_WATCH_NO_LABEL
from xrex.models.loss_recsys import cread_log_thresholds, cread_loss_compute
from xrex.models.model_utils import get_parameter

ENTRY_WATCH_HEAD_NAME = "entry_watch_head"


@configclass
class EntryWatchHeadConfig(Config):
    loss_weight: float = 0.1
    norm_scale: float = 240.0
    log_min_threshold: float = 2.0
    num_thresholds: int = 30
    restoration_weight: float = 0.5
    huber_delta_sec: float = 5.0
    hidden_dim: int = 512
    stop_backbone_gradient: bool = False

    @property
    def thresholds(self) -> tuple[float, ...]:
        return cread_log_thresholds(self.norm_scale, self.log_min_threshold, self.num_thresholds)


@configclass
class EntryTokenConfig(Config):
    enabled: bool = False
    watch_head: EntryWatchHeadConfig = EntryWatchHeadConfig()


class EntryRows(NamedTuple):
    positions: jax.Array
    labels: jax.Array
    valid: jax.Array


def entry_rows(
    entry_role: jax.Array,
    watch_label: jax.Array,
    max_entries: int,
    history_positions: jax.Array | None,
    num_user_prefix_tokens: int,
) -> EntryRows:
    is_entry = entry_role.astype(jnp.int32) == ENTRY_ROLE_ENTRY
    rows = jax.vmap(lambda m: jnp.nonzero(m, size=max_entries, fill_value=0)[0])(is_entry)
    rows = rows.astype(jnp.int32)
    valid = jnp.arange(max_entries)[None, :] < is_entry.sum(axis=1, keepdims=True)
    if history_positions is None:
        positions = rows + num_user_prefix_tokens
    else:
        positions = jnp.take_along_axis(history_positions.astype(jnp.int32), rows, axis=1)
    labels = jnp.take_along_axis(watch_label.astype(jnp.float32), rows, axis=1)
    return EntryRows(
        positions=jnp.where(valid, positions, 0),
        labels=jnp.where(valid, labels, ENTRY_WATCH_NO_LABEL),
        valid=valid,
    )


class EntryWatchHead(hk.Module):
    def __init__(self, config: EntryWatchHeadConfig, name: str = ENTRY_WATCH_HEAD_NAME):
        super().__init__(name=name)
        self._config = config

    def _param(self, name: str, shape: list[int], init: hk.initializers.Initializer) -> jax.Array:
        return get_parameter(
            name,
            shape,
            dtype=jnp.float32,
            init=init,
            pspec=P(*([None] * len(shape))),
            dtype_unwrap=jnp.float32,
        )

    def __call__(self, states: jax.Array) -> tuple[jax.Array, jax.Array]:
        cfg = self._config
        thresholds = cfg.thresholds
        x = states.astype(jnp.float32)
        x = x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + 1e-5)
        w_in = self._param(
            "w_in", [x.shape[-1], cfg.hidden_dim], hk.initializers.VarianceScaling(1.0, "fan_in")
        )
        b_in = self._param("b_in", [cfg.hidden_dim], hk.initializers.Constant(0.0))
        hidden = jax.nn.gelu(jnp.einsum("...d,dh->...h", x, w_in) + b_in)
        w_out = self._param(
            "w_out",
            [cfg.hidden_dim, len(thresholds)],
            hk.initializers.VarianceScaling(1.0, "fan_in"),
        )
        b_out = self._param("b_out", [len(thresholds)], hk.initializers.Constant(0.0))
        logits = jnp.einsum("...h,hk->...k", hidden, w_out) + b_out
        widths = jnp.diff(jnp.asarray((0.0, *thresholds), dtype=jnp.float32))
        restored = jnp.einsum("...k,k->...", jax.nn.sigmoid(logits), widths)
        return logits, restored


def entry_watch_loss(
    config: EntryWatchHeadConfig,
    logits: jax.Array,
    restored: jax.Array,
    rows: EntryRows,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    labeled = rows.valid & (rows.labels >= 0.0)
    loss, gt, pred, mask, _, cls_loss, restore_loss = cread_loss_compute(
        gt_raw=jnp.maximum(rows.labels, 0.0),
        cread_logits=logits,
        restored_pred=restored,
        valid_mask=labeled,
        negative_sample_mask=jnp.zeros_like(labeled),
        thresholds=config.thresholds,
        norm_scale=config.norm_scale,
        restoration_weight=config.restoration_weight,
        restoration_loss_type="huber",
        huber_delta=config.huber_delta_sec / config.norm_scale,
    )
    m = mask.astype(jnp.float32)
    n = jnp.maximum(m.sum(), 1.0)
    pred_mean = jnp.sum(pred * m) / n
    gt_mean = jnp.sum(gt * m) / n
    cov = jnp.sum((pred - pred_mean) * (gt - gt_mean) * m) / n
    var_pred = jnp.sum(jnp.square(pred - pred_mean) * m) / n
    var_gt = jnp.sum(jnp.square(gt - gt_mean) * m) / n
    valid = rows.valid.astype(jnp.float32)
    stats = {
        "entry_watch/loss": loss,
        "entry_watch/cls_loss": cls_loss,
        "entry_watch/restoration_loss": restore_loss,
        "entry_watch/mae_s": jnp.sum(jnp.abs(pred - gt) * m) / n,
        "entry_watch/pred_mean_s": pred_mean,
        "entry_watch/label_mean_s": gt_mean,
        "entry_watch/corr": cov / jnp.sqrt(var_pred * var_gt + 1e-12),
        "entry_watch/entry_tokens": valid.sum(),
        "entry_watch/labeled_share": m.sum() / jnp.maximum(valid.sum(), 1.0),
    }
    return loss, stats
