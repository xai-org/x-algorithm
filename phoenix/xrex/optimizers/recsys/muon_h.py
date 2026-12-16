# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
from __future__ import annotations

from typing import Any, NamedTuple

import chex
import jax
import jax.numpy as jnp
import optax
from jax.sharding import PartitionSpec as P

from xai_configlib import Config, configclass
from xrex.models.model_utils import Parameter

_NEWTON_SCHULZ_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
_BIAS_LEAF_NAMES = frozenset({"b", "bias"})


def frobenius_norm(matrices: jax.Array) -> jax.Array:
    return jnp.sqrt(jnp.sum(jnp.square(matrices.astype(jnp.float32)), axis=(-2, -1), keepdims=True))


def newton_schulz(matrices: jax.Array, steps: int = 5, dtype: Any = jnp.bfloat16) -> jax.Array:
    a, b, c = _NEWTON_SCHULZ_COEFFICIENTS

    current = matrices.astype(dtype)
    norm = frobenius_norm(current)
    current = current / jnp.where(norm > 0.0, norm, 1.0).astype(dtype)

    is_tall = current.shape[-2] > current.shape[-1]
    for _ in range(steps):
        if is_tall:
            gram = jnp.swapaxes(current, -1, -2) @ current
            current = a * current + current @ (b * gram + c * (gram @ gram))
        else:
            gram = current @ jnp.swapaxes(current, -1, -2)
            current = a * current + (b * gram + c * (gram @ gram)) @ current

    return current.astype(jnp.float32)


@configclass
class MuonHConfig(Config):
    beta: float = 0.95
    newton_schulz_steps: int = 5
    newton_schulz_dtype: str = "bfloat16"
    include_patterns: str = "decoder_layer"
    exclude_patterns: str = "embed,_emb,logits,vocab,norm,table"
    fused_projection_splits: str = "qkv:128"
    lr_scale: float = 0.12
    radius_scale: float = 1.0

    def map_params_to_optimizer(self, params: Any) -> Any:
        include_patterns = tuple(
            pattern.strip().lower()
            for pattern in self.include_patterns.split(",")
            if pattern.strip()
        )
        exclude_patterns = tuple(
            pattern.strip().lower()
            for pattern in self.exclude_patterns.split(",")
            if pattern.strip()
        )

        entries, tree_structure = jax.tree_util.tree_flatten_with_path(
            params, is_leaf=lambda value: isinstance(value, Parameter)
        )
        optimizer_names = []
        num_eligible = 0
        num_matched = 0
        for path, param in entries:
            leaf_path = jax.tree_util.keystr(path, simple=True, separator="/").lower()
            is_eligible = (
                param.x.ndim >= 2
                and param.lr_multiplier > 0.0
                and leaf_path.rsplit("/", 1)[-1] not in _BIAS_LEAF_NAMES
                and not any(pattern in leaf_path for pattern in exclude_patterns)
            )
            is_muon_h = is_eligible and any(pattern in leaf_path for pattern in include_patterns)
            num_eligible += is_eligible
            num_matched += is_muon_h
            optimizer_names.append(Parameter(x="muon_h" if is_muon_h else "dense", **param.fields))

        if num_eligible > 0 and num_matched == 0:
            raise ValueError(
                f"optim='muon_h' matched 0 leaves "
                f"(patterns={include_patterns!r}, exclude={exclude_patterns!r})"
            )

        return tree_structure.unflatten(optimizer_names)


class MuonHState(NamedTuple):
    count: chex.Array
    mu: optax.Updates
    sphere_radii: optax.Updates


class MuonHOptimizer:
    def __init__(self, config: MuonHConfig):
        if config.lr_scale <= 0.0:
            raise ValueError(f"lr_scale must be > 0, got {config.lr_scale}")
        if config.radius_scale <= 0.0:
            raise ValueError(f"radius_scale must be > 0, got {config.radius_scale}")

        fused_splits: dict[str, int] = {}
        for entry in config.fused_projection_splits.split(","):
            entry = entry.strip()
            if not entry:
                continue
            pattern, _, split_dim_text = entry.partition(":")
            split_dim = int(split_dim_text)
            if not pattern.strip() or split_dim <= 0:
                raise ValueError(
                    f"Invalid fused_projection_splits entry {entry!r}, expected 'pattern:dim'"
                )
            fused_splits[pattern.strip().lower()] = split_dim

        self._beta = config.beta
        self._newton_schulz_steps = config.newton_schulz_steps
        self._newton_schulz_dtype = (
            jnp.dtype(config.newton_schulz_dtype) if config.newton_schulz_dtype else jnp.float32
        )
        self._lr_scale = config.lr_scale
        self._radius_scale = config.radius_scale
        self._fused_projection_splits = fused_splits

    def _split_fused_param_dim(self, leaf_path: str, shape: tuple[int, ...]) -> int | None:
        for pattern, split_dim in self._fused_projection_splits.items():
            if pattern in leaf_path:
                if shape[-1] % split_dim != 0:
                    raise ValueError(
                        f"fused_projection_splits block {split_dim} does not divide "
                        f"{leaf_path} shape {shape}"
                    )
                return split_dim if split_dim < shape[-1] else None
        return None

    def init(self, params: Any) -> MuonHState:
        entries, tree_structure = jax.tree_util.tree_flatten_with_path(
            params, is_leaf=lambda value: isinstance(value, Parameter)
        )
        sphere_radii = []
        for path, param in entries:
            if not hasattr(param.x, "ndim"):
                sphere_radii.append(param)
                continue
            leaf_path = jax.tree_util.keystr(path, simple=True, separator="/").lower()
            split_dim = self._split_fused_param_dim(leaf_path, param.x.shape)
            *leading_dims, _, num_cols = param.x.shape
            radius_shape = (
                (*leading_dims, 1, 1)
                if split_dim is None
                else (*leading_dims, num_cols // split_dim, 1, 1)
            )
            sphere_radii.append(Parameter(x=jnp.zeros(radius_shape, jnp.float32), pspec=P()))

        return MuonHState(
            count=jnp.zeros([], jnp.int32),
            mu=optax.tree.zeros_like(params, dtype=jnp.float32),
            sphere_radii=tree_structure.unflatten(sphere_radii),
        )

    def update(
        self,
        updates: Any,
        state: MuonHState,
        params: Any = None,
        *,
        base_lr: jax.Array | float = 1.0,
        lr: jax.Array | float = 1.0,
        **_extra_args: Any,
    ) -> tuple[Any, MuonHState]:
        next_count = optax.safe_int32_increment(state.count)
        step = next_count.astype(jnp.float32)
        step_lr = base_lr * lr
        safe_lr = jnp.where(lr != 0.0, lr, 1.0)

        is_parameter = lambda value: isinstance(value, Parameter)
        grad_entries, tree_structure = jax.tree_util.tree_flatten_with_path(
            updates, is_leaf=is_parameter
        )
        momentum_leaves = jax.tree_util.tree_leaves(state.mu, is_leaf=is_parameter)
        weight_leaves = jax.tree_util.tree_leaves(params, is_leaf=is_parameter)
        radius_leaves = jax.tree_util.tree_leaves(state.sphere_radii, is_leaf=is_parameter)

        next_updates = []
        next_momentum_leaves = []
        next_radius_leaves = []
        for (path, grad_param), momentum_param, weight_param, radius_param in zip(
            grad_entries, momentum_leaves, weight_leaves, radius_leaves, strict=True
        ):
            if not hasattr(grad_param.x, "ndim"):
                next_updates.append(grad_param)
                next_momentum_leaves.append(momentum_param)
                next_radius_leaves.append(radius_param)
                continue

            leaf_path = jax.tree_util.keystr(path, simple=True, separator="/").lower()
            if radius_param.x.dtype != jnp.float32:
                raise ValueError(
                    f"optim='muon_h' requires precision_level >= 2 (fp32 opt_state), "
                    f"got sphere_radii dtype {radius_param.x.dtype} for {leaf_path}"
                )

            grad_f32 = grad_param.x.astype(jnp.float32)
            weight_f32 = weight_param.x.astype(jnp.float32)
            next_momentum = (
                self._beta * momentum_param.x.astype(jnp.float32) + (1.0 - self._beta) * grad_f32
            )
            nesterov_momentum = self._beta * next_momentum / (1.0 - self._beta ** (step + 1.0)) + (
                1.0 - self._beta
            ) * grad_f32 / (1.0 - self._beta**step)

            split_dim = self._split_fused_param_dim(leaf_path, weight_f32.shape)
            if split_dim is not None:
                *leading_dims, num_rows, num_cols = weight_f32.shape
                split_shape = (*leading_dims, num_rows, num_cols // split_dim, split_dim)
                nesterov_blocks = jnp.moveaxis(nesterov_momentum.reshape(split_shape), -2, -3)
                weight_blocks = jnp.moveaxis(weight_f32.reshape(split_shape), -2, -3)
            else:
                nesterov_blocks = nesterov_momentum
                weight_blocks = weight_f32

            orthogonal_direction = newton_schulz(
                nesterov_blocks,
                steps=self._newton_schulz_steps,
                dtype=self._newton_schulz_dtype,
            )

            weight_norm_sq = jnp.sum(jnp.square(weight_blocks), axis=(-2, -1), keepdims=True)
            sphere_radius = jnp.where(
                radius_param.x > 0.0,
                radius_param.x,
                jnp.sqrt(weight_norm_sq) * self._radius_scale,
            )

            radial_dot = jnp.sum(orthogonal_direction * weight_blocks, axis=(-2, -1), keepdims=True)
            tangent = (
                orthogonal_direction
                - (radial_dot / jnp.where(weight_norm_sq > 0.0, weight_norm_sq, 1.0))
                * weight_blocks
            )
            tangent_norm = frobenius_norm(tangent)
            unit_tangent = tangent / jnp.where(tangent_norm > 0.0, tangent_norm, 1.0)

            unprojected_weight = (
                weight_blocks - (step_lr * self._lr_scale * sphere_radius) * unit_tangent
            )
            unprojected_norm = frobenius_norm(unprojected_weight)
            projected_weight = unprojected_weight * (
                sphere_radius / jnp.where(unprojected_norm > 0.0, unprojected_norm, 1.0)
            )
            update_blocks = jnp.where(
                lr != 0.0,
                (projected_weight - weight_blocks) / (safe_lr * weight_param.lr_multiplier),
                0.0,
            )

            leaf_update = (
                jnp.moveaxis(update_blocks, -3, -2).reshape(grad_param.x.shape)
                if split_dim is not None
                else update_blocks
            )
            next_updates.append(
                Parameter(leaf_update.astype(grad_param.x.dtype), **grad_param.fields)
            )
            next_momentum_leaves.append(Parameter(next_momentum, **momentum_param.fields))
            next_radius_leaves.append(Parameter(sphere_radius, **radius_param.fields))

        return (
            tree_structure.unflatten(next_updates),
            MuonHState(
                count=next_count,
                mu=tree_structure.unflatten(next_momentum_leaves),
                sphere_radii=tree_structure.unflatten(next_radius_leaves),
            ),
        )

    def project_to_sphere(self, params: Any, opt_state: Any) -> Any:
        is_muon_h_state = lambda node: isinstance(node, MuonHState)
        muon_h_states = [
            node
            for node in jax.tree_util.tree_leaves(opt_state, is_leaf=is_muon_h_state)
            if is_muon_h_state(node)
        ]
        if not muon_h_states:
            return params

        is_parameter = lambda value: isinstance(value, Parameter)
        entries, tree_structure = jax.tree_util.tree_flatten_with_path(params, is_leaf=is_parameter)
        radius_leaves = jax.tree_util.tree_leaves(
            muon_h_states[0].sphere_radii, is_leaf=is_parameter
        )
        projected_leaves = []
        for (path, param), radius_param in zip(entries, radius_leaves, strict=True):
            if not hasattr(radius_param.x, "ndim"):
                projected_leaves.append(param)
                continue

            leaf_path = jax.tree_util.keystr(path, simple=True, separator="/").lower()
            weight_f32 = param.x.astype(jnp.float32)
            split_dim = self._split_fused_param_dim(leaf_path, weight_f32.shape)
            if split_dim is not None:
                *leading_dims, num_rows, num_cols = weight_f32.shape
                split_shape = (*leading_dims, num_rows, num_cols // split_dim, split_dim)
                weight_blocks = jnp.moveaxis(weight_f32.reshape(split_shape), -2, -3)
            else:
                weight_blocks = weight_f32

            weight_norm = frobenius_norm(weight_blocks)
            sphere_radius = radius_param.x
            safe_norm = jnp.where(weight_norm > 0.0, weight_norm, 1.0)
            projected = weight_blocks * jnp.where(
                sphere_radius > 0.0, sphere_radius / safe_norm, 1.0
            )

            projected_leaf = (
                jnp.moveaxis(projected, -3, -2).reshape(param.x.shape)
                if split_dim is not None
                else projected
            )
            projected_leaves.append(Parameter(projected_leaf.astype(param.x.dtype), **param.fields))

        return tree_structure.unflatten(projected_leaves)
