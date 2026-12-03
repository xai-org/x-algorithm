# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import math
from dataclasses import dataclass

import haiku as hk
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from xrex.models.layers import Linear
from xrex.models.model_utils import get_parameter
from xrex.models.normalization import rms_norm_fn
from xrex.models.scaling import ScaleConfig
from xrex.models.sharding_context import ShardingContext

CANDIDATE_SET_PARAM_REGEX = "candidate_set_block"


def page_key_mask(candidate_set_key: jax.Array, set_len: int, num_candidates: int) -> jax.Array:
    keys = candidate_set_key[:, :set_len].astype(jnp.bool_)
    return jnp.pad(keys, ((0, 0), (0, num_candidates - keys.shape[1])))


def candidate_set_mask(key_mask: jax.Array) -> jax.Array:
    self_mask = jnp.eye(key_mask.shape[1], dtype=jnp.bool_)
    return key_mask[:, None, :] | self_mask[None]


def ssmax_log_n(key_mask: jax.Array) -> jax.Array:
    return jnp.log(jnp.sum(key_mask, axis=-1, dtype=jnp.float32) + 1.0)


@dataclass
class CandidateSetBlock(hk.Module):
    num_heads: int
    head_size: int
    set_len: int
    scale_config: ScaleConfig
    sharding_context: ShardingContext

    def __call__(
        self, candidates: jax.Array, query_mask: jax.Array, key_mask: jax.Array
    ) -> jax.Array:
        scale_config = self.scale_config
        normed = rms_norm_fn(
            candidates,
            name="norm",
            lr_multiplier=scale_config.ln_lr_multiplier(),
            weight_decay_mask=scale_config.ln_weight_decay_mask,
        )
        q, k, v = (self._heads(normed, name) for name in ("query", "key", "value"))
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=jnp.float32)
        logits *= self._logit_scale(key_mask)[:, :, None, None]
        logits = jnp.where(candidate_set_mask(key_mask)[:, None], logits, -jnp.inf)
        weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
        attn = jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(*candidates.shape[:2], -1)
        out = Linear(
            candidates.shape[-1],
            w_init=hk.initializers.VarianceScaling(scale_config.attn_init_scale**2),
            pspec=P(None, None),
            lr_multiplier=scale_config.attn_output_lr_multiplier(attn.shape[-1])
            * scale_config.transformer_matrix_lr_scale,
            sharding_context=self.sharding_context,
            name="out",
        )(attn)
        residual_scale = get_parameter(
            "residual_scale", [], dtype=jnp.float32, init=hk.initializers.Constant(0.0), pspec=P()
        )
        update = (residual_scale * out.astype(jnp.float32)).astype(candidates.dtype)
        return jnp.where(query_mask[:, :, None], candidates + update, candidates)

    @hk.transparent
    def _heads(self, x: jax.Array, name: str) -> jax.Array:
        y = Linear(
            self.num_heads * self.head_size,
            w_init=hk.initializers.VarianceScaling(self.scale_config.attn_init_scale**2),
            pspec=P(None, None),
            lr_multiplier=self.scale_config.hidden_lr_multiplier(x.shape[-1])
            * self.scale_config.transformer_matrix_lr_scale,
            sharding_context=self.sharding_context,
            name=name,
        )(x)
        return y.reshape(*x.shape[:-1], self.num_heads, self.head_size)

    def _logit_scale(self, key_mask: jax.Array) -> jax.Array:
        ssmax_scale = get_parameter(
            "ssmax_scale",
            [self.num_heads],
            dtype=jnp.float32,
            init=hk.initializers.Constant(1.0 / math.log(self.set_len)),
            pspec=P(None),
        )
        attn_scale = self.scale_config.attn_output_scale(self.head_size)
        return attn_scale * ssmax_scale.astype(jnp.float32) * ssmax_log_n(key_mask)[:, None]
