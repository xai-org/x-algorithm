# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import functools
import inspect
import math
import re
from collections.abc import Sequence
from typing import Any, Callable, Iterable, NamedTuple, Union

import chex
import jax
import jax.numpy as jnp
import optax

from xai_configlib import Config, configclass
from xrex.models.model_utils import Parameter
from xrex.optimizers.schedule import BaseSchedule


def _convert_floats(x, dtype):
    if jax.dtypes.scalar_type_of(x) == float:
        return jnp.asarray(x, dtype=dtype)
    return x


def _instantiate(x: BaseSchedule | Any):
    return x.make() if isinstance(x, BaseSchedule) else x


class InjectHyperparamsState(NamedTuple):
    count: jnp.ndarray
    hyperparams: dict[str, chex.Numeric]
    inner_state: optax.OptState


def inject_hyperparams(
    inner_factory: Callable[..., optax.GradientTransformation],
    static_args: Union[str, Iterable[str]] = (),
) -> Callable[..., optax.GradientTransformationExtraArgs]:
    static_args = {static_args} if isinstance(static_args, str) else set(static_args)
    inner_signature = inspect.signature(inner_factory)

    if not static_args.issubset(inner_signature.parameters):
        raise ValueError(
            "`static_args` must specify a subset of `inner_factory`'s parameters. "
            f"Given `static_args`: {static_args}. `inner_factory` parameters: "
            f"{set(inner_signature.parameters.keys())}"
        )

    @functools.wraps(inner_factory)
    def wrapped_transform(*args, **kwargs) -> optax.GradientTransformation:
        bound_arguments = inner_signature.bind(*args, **kwargs)
        bound_arguments.apply_defaults()

        sched_hps, numeric_hps, other_hps = {}, {}, {}
        for name, value in bound_arguments.arguments.items():
            if name in static_args or isinstance(value, bool):
                other_hps[name] = value
            elif callable(value):
                sched_hps[name] = value
            elif isinstance(value, (int, float, chex.Array)):
                numeric_hps[name] = value
            else:
                other_hps[name] = value

        def schedule_fn(count, dtype):
            return {k: _convert_floats(f(count), dtype) for k, f in sched_hps.items()}

        def init_fn(params):
            count = jnp.zeros([], jnp.int32)
            dtype = getattr(next(iter(jax.tree.leaves(params)), None), "dtype", None)
            hparams = {k: jnp.asarray(_convert_floats(v, dtype)) for k, v in numeric_hps.items()}
            hparams.update(schedule_fn(count, dtype))
            return InjectHyperparamsState(
                count, hparams, inner_factory(**other_hps, **hparams).init(params)
            )

        def update_fn(updates, state, params=None, **extra_args):
            count_inc = optax.safe_int32_increment(state.count)
            dtype = getattr(next(iter(jax.tree.leaves(updates)), None), "dtype", None)
            hparams = {k: _convert_floats(v, dtype) for k, v in state.hyperparams.items()}
            hparams.update(schedule_fn(count_inc, dtype))
            updates, inner_state = optax.with_extra_args_support(
                inner_factory(**other_hps, **hparams)
            ).update(updates, state.inner_state, params, **extra_args)

            return updates, InjectHyperparamsState(count_inc, hparams, inner_state)

        return optax.GradientTransformationExtraArgs(init_fn, update_fn)

    return wrapped_transform


def apply_updates(
    params,
    updates,
    lr: float,
):
    return jax.tree.map(
        lambda p, u: jnp.asarray(p + lr * u).astype(jnp.asarray(p).dtype), params, updates
    )


def parse_norm_gain_rms_caps(spec: str) -> dict[str, tuple[float, ...]]:
    caps = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        pattern, sep, values = item.rpartition(":")
        try:
            cap = tuple(float(v) for v in values.split("/"))
        except ValueError:
            cap = ()
        if not sep or not pattern or not cap or min(cap) <= 0:
            raise ValueError(
                f"norm gain cap {item!r} is not <path substring>:<positive RMS>[/<RMS>...]"
            )
        caps[pattern] = cap
    return caps


def cap_norm_gain_rms(params, caps: dict[str, tuple[float, ...]]) -> tuple[Any, dict[str, Any]]:
    if not caps:
        return params, {}
    capped = {}

    def _cap(path, x):
        *modules, leaf = [k.key for k in path if isinstance(k, jax.tree_util.DictKey)]
        module = "/".join(modules)
        pattern = next((p for p in caps if p in module), None)
        if leaf != "scale" or pattern is None:
            return x
        num_gains = math.prod(x.shape[:-1])
        if len(caps[pattern]) not in (1, num_gains):
            raise ValueError(
                f"{len(caps[pattern])} caps for {pattern!r}, but {module} holds {num_gains} gains"
            )
        cap = jnp.asarray(caps[pattern], jnp.float32)
        if cap.size > 1:
            cap = cap.reshape(*x.shape[:-1], 1)
        rms = jnp.sqrt(jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True))
        capped.setdefault(pattern, []).append((rms > cap).reshape(-1).astype(jnp.int32))
        return (x * jnp.minimum(1.0, cap / jnp.maximum(rms, 1e-12))).astype(x.dtype)

    params = jax.tree_util.tree_map_with_path(_cap, params)
    flags = {pattern: jnp.concatenate(f) for pattern, f in capped.items()}
    metrics = {"norm_gains_capped": sum((jnp.sum(f) for f in flags.values()), jnp.int32(0))}
    for pattern, f in flags.items():
        metrics |= {f"norm_gains_capped/{pattern}/{i}": f[i] for i in range(f.shape[0])}
    return params, metrics


class EmptyState(NamedTuple):
    pass


def init_empty_state(params):
    del params
    return EmptyState()


def scale_by_lr_multiplier() -> optax.GradientTransformation:
    def update_fn(updates, state, params=None):
        updates = jax.tree.map(
            lambda g, p: p.lr_multiplier * g,
            updates,
            params,
            is_leaf=lambda x: isinstance(x, Parameter),
        )
        return updates, state

    return optax.GradientTransformation(init_empty_state, update_fn)


def _is_parameter(x) -> bool:
    return isinstance(x, Parameter)


def _clip_group(path, patterns: list[re.Pattern]) -> int:
    key = jax.tree_util.keystr(path)
    return next((i + 1 for i, rx in enumerate(patterns) if rx.search(key)), 0)


def _clip_group_norms(tree, patterns: list[re.Pattern]) -> list[jax.Array]:
    sums = [jnp.zeros((), jnp.float32) for _ in range(len(patterns) + 1)]
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree, is_leaf=_is_parameter):
        sums[_clip_group(path, patterns)] += sum(
            jnp.sum(jnp.square(a.astype(jnp.float32))) for a in jax.tree.leaves(leaf)
        )
    return [jnp.sqrt(s) for s in sums]


def clip_by_global_norm_partitioned(
    max_norm: float, partitions: Sequence[str]
) -> optax.GradientTransformation:
    patterns = [re.compile(p) for p in partitions]

    def update_fn(updates, state, params=None):
        del params
        scales = [
            jnp.where(norm < max_norm, 1.0, max_norm / jnp.maximum(norm, 1e-6))
            for norm in _clip_group_norms(updates, patterns)
        ]

        def scale_leaf(path, leaf):
            s = scales[_clip_group(path, patterns)]
            return jax.tree.map(lambda a: (a * s).astype(a.dtype), leaf)

        return jax.tree_util.tree_map_with_path(scale_leaf, updates, is_leaf=_is_parameter), state

    return optax.GradientTransformation(init_empty_state, update_fn)


def partition_grad_norms(grads, partitions: Sequence[str]) -> dict[str, jax.Array]:
    base, *parts = _clip_group_norms(grads, [re.compile(p) for p in partitions])
    return {"global_grad_norm_base": base} | {
        f"global_grad_norm_part{i}": norm for i, norm in enumerate(parts)
    }


_OPTIM_ALIASES: dict[str, str] = {}


@configclass
class OptimConfig(Config):
    optim: str
    learning_rate: BaseSchedule | float = 1.0
    b1: float = 0.9
    b2: float = 0.99
    weight_decay: float = 0.0
    clip_by_global_norm: float = 1.0
    clip_partitions: list[str] | None = None

    def make_clip(self) -> optax.GradientTransformation:
        if self.clip_partitions:
            return clip_by_global_norm_partitioned(self.clip_by_global_norm, self.clip_partitions)
        return optax.clip_by_global_norm(self.clip_by_global_norm)

    def make_base_optim_transforms(
        self,
        learning_rate,
        b1,
        b2,
        weight_decay,
    ) -> tuple[optax.GradientTransformation, ...]:
        return (optax.adamw(learning_rate, b1=b1, b2=b2, weight_decay=weight_decay),)

    def make(self, mesh: jax.sharding.Mesh | None = None):
        optim = _OPTIM_ALIASES.get(self.optim, self.optim)
        if optim not in ("adam",):
            raise NotImplementedError(f"unknown optim={optim!r}")

        @inject_hyperparams
        def schedule_optim(learning_rate, b1, b2, weight_decay):
            return optax.chain(
                self.make_clip(),
                *self.make_base_optim_transforms(learning_rate, b1, b2, weight_decay),
                scale_by_lr_multiplier(),
            )

        schedule_args = map(_instantiate, (self.learning_rate, self.b1, self.b2, self.weight_decay))
        return schedule_optim(*schedule_args)
