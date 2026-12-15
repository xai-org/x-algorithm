# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import functools
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import numpy as np
import numpy.typing as npt

rank_logger = logging.getLogger("rank")

_ARRAY_ALIGNMENT_BYTES = 128

_Layout = tuple[tuple[np.dtype, tuple[int, ...], int, int], ...]


class PackedHostBuffer(NamedTuple):
    host_buffer: np.ndarray
    layout: _Layout
    treedef: Any
    nbytes: int


def _packed_layout(leaves: list[Any], leading_dim: int | None = None) -> tuple[_Layout, int]:
    layout, end = [], 0
    for leaf in leaves:
        dtype = jax.dtypes.canonicalize_dtype(leaf.dtype)
        shape = tuple(leaf.shape) if leading_dim is None else (leading_dim, *leaf.shape)
        start = end + -end % _ARRAY_ALIGNMENT_BYTES
        end = start + math.prod(shape) * dtype.itemsize
        layout.append((dtype, shape, start, end))
    return tuple(layout), end


def _split_packed_buffer(buffer: jax.Array, layout: _Layout) -> list[jax.Array]:
    arrays = []
    for dtype, shape, start, stop in layout:
        array_bytes = buffer[start:stop]
        if dtype == np.bool_:
            array = array_bytes.astype(bool)
        else:
            array = jax.lax.bitcast_convert_type(array_bytes.reshape(-1, dtype.itemsize), dtype)
        arrays.append(array.reshape(shape))
    return arrays


@functools.cache
def _compiled_split(layout: _Layout, nbytes: int, device: jax.Device) -> jax.stages.Compiled:
    buffer = jax.ShapeDtypeStruct(
        (nbytes,), np.uint8, sharding=jax.sharding.SingleDeviceSharding(device)
    )
    compiled = jax.jit(_split_packed_buffer, static_argnums=1).lower(buffer, layout).compile()
    rank_logger.info(
        "Compiled the coalesced transfer's split for %d arrays (%.1f MiB)",
        len(layout),
        nbytes / 2**20,
    )
    return compiled


def precompile_device_put_coalesced(tree: Any, device: jax.Device) -> None:
    _compiled_split(*_packed_layout(jax.tree.leaves(tree)), device)


def precompile_stacked_device_put_coalesced(
    microbatch: Any, num_microbatch: int, device: jax.Device
) -> None:
    _compiled_split(
        *_packed_layout(jax.tree.leaves(microbatch), leading_dim=num_microbatch), device
    )


def pack_stacked_for_device_put(
    trees: Sequence[Any],
    host_empty: Callable[[tuple[int, ...], npt.DTypeLike], np.ndarray] = np.empty,
) -> PackedHostBuffer:
    assert len(trees) > 0
    first_leaves, treedef = jax.tree.flatten(trees[0])
    all_leaves = [first_leaves]
    for tree in trees[1:]:
        leaves, td = jax.tree.flatten(tree)
        assert td == treedef, "microbatches have different pytree structures"
        all_leaves.append(leaves)
    assert all(isinstance(leaf, np.ndarray) for leaves in all_leaves for leaf in leaves), (
        "pack_stacked_for_device_put expects numpy leaves"
    )

    layout, nbytes = _packed_layout(first_leaves, leading_dim=len(trees))
    host_buffer = host_empty((nbytes,), np.uint8)
    for j, (dtype, shape, start, stop) in enumerate(layout):
        dst = host_buffer[start:stop].view(dtype).reshape(shape)
        for k, leaves_k in enumerate(all_leaves):
            np.copyto(dst[k : k + 1].reshape(leaves_k[j].shape), leaves_k[j], casting="unsafe")
    return PackedHostBuffer(host_buffer=host_buffer, layout=layout, treedef=treedef, nbytes=nbytes)


def transfer_packed_to_device(packed: PackedHostBuffer, device: jax.Device) -> Any:
    device_buffer = jax.device_put(packed.host_buffer, device)
    device_buffer.block_until_ready()
    arrays = _compiled_split(packed.layout, packed.nbytes, device)(device_buffer)
    del device_buffer
    jax.block_until_ready(arrays)
    return jax.tree.unflatten(packed.treedef, arrays)


def device_put_coalesced(
    tree: Any,
    device: jax.Device,
    host_empty: Callable[[tuple[int, ...], npt.DTypeLike], np.ndarray] = np.empty,
) -> Any:
    leaves, treedef = jax.tree.flatten(tree)
    assert all(isinstance(leaf, np.ndarray) for leaf in leaves), [type(leaf) for leaf in leaves]
    layout, nbytes = _packed_layout(leaves)
    host_buffer = host_empty((nbytes,), np.uint8)
    for leaf, (dtype, shape, start, stop) in zip(leaves, layout, strict=True):
        np.copyto(host_buffer[start:stop].view(dtype).reshape(shape), leaf, casting="unsafe")

    device_buffer = jax.device_put(host_buffer, device)
    device_buffer.block_until_ready()
    return jax.tree.unflatten(treedef, _compiled_split(layout, nbytes, device)(device_buffer))
