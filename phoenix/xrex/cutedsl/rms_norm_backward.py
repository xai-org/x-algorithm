# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 X.AI Corp.
import functools
import math
import operator

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from xrex.utils import gpu

_VECTOR_WIDTH = 8
_MAX_CTAS_PER_SM = 8
_MAX_THREADS_PER_CTA = 1024
_MAX_THREADS_PER_SM = 1024
_MAX_WIDTH = _MAX_THREADS_PER_CTA * _VECTOR_WIDTH
_WARP_SIZE = 32


def rms_norm_backward_supported(
    num_tokens: int,
    width: int,
    dtype: DTypeLike,
    device: jax.Device,
) -> bool:
    return (
        gpu.cuda_compute_capability(device) == (9, 0)
        and dtype == jnp.bfloat16
        and _shape_fits_kernel(num_tokens, width)
    )


def _shape_fits_kernel(num_tokens: int, width: int) -> bool:
    return (
        num_tokens > 0
        and width > 0
        and width % _VECTOR_WIDTH == 0
        and width <= _MAX_WIDTH
        and num_tokens * width < 2**31
    )


def rms_norm_backward(
    grad_output: jax.Array,
    inputs: jax.Array,
    gain: jax.Array,
    *,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    assert jax.default_backend() == "gpu", "rms_norm_backward requires a GPU"
    assert grad_output.shape == inputs.shape, (grad_output.shape, inputs.shape)
    width = inputs.shape[-1]
    num_tokens = math.prod(inputs.shape[:-1])
    assert _shape_fits_kernel(num_tokens, width), inputs.shape
    assert grad_output.dtype == jnp.bfloat16 and inputs.dtype == jnp.bfloat16, (
        grad_output.dtype,
        inputs.dtype,
    )
    assert gain.shape == (width,) and gain.dtype == jnp.float32, (gain.shape, gain.dtype)

    kernel_call = _compiled_kernel(num_tokens, width, float(eps))
    grad_inputs_2d, grad_gain_partials = kernel_call(
        grad_output.reshape(num_tokens, width),
        inputs.reshape(num_tokens, width),
        gain,
    )
    return grad_inputs_2d.reshape(inputs.shape), grad_gain_partials.sum(axis=0)


@functools.cache
def _compiled_kernel(num_tokens: int, width: int, eps: float):
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32
    from cutlass.jax import cutlass_call

    from xrex.cutedsl.ranker_fa4.utils import warp_reduce

    num_vectors = width // _VECTOR_WIDTH
    num_threads = -(-num_vectors // _WARP_SIZE) * _WARP_SIZE
    num_warps = num_threads // _WARP_SIZE
    ctas_per_sm = min(_MAX_CTAS_PER_SM, _MAX_THREADS_PER_SM // num_threads)
    sm_count = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
    num_ctas = min(num_tokens, sm_count * ctas_per_sm)
    width_fp32 = float(width)

    @cute.kernel
    def kernel(grad_output, inputs, gain, grad_inputs, grad_gain_partials):
        thread_idx, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        warp_idx = thread_idx // _WARP_SIZE
        lane_idx = thread_idx % _WARP_SIZE
        shared_memory = cutlass.utils.SmemAllocator()
        warp_sums = shared_memory.allocate_tensor(
            Float32, cute.make_layout((2, num_warps, 2)), byte_alignment=16
        )

        is_active = thread_idx < num_vectors
        gain_fragment = cute.make_rmem_tensor((1, _VECTOR_WIDTH), Float32)
        grad_gain_fragment = cute.make_rmem_tensor((1, _VECTOR_WIDTH), Float32)
        gain_fragment.fill(0.0)
        grad_gain_fragment.fill(0.0)
        if is_active:
            cute.autovec_copy(
                cute.local_tile(gain, (1, _VECTOR_WIDTH), (0, thread_idx)), gain_fragment
            )
        grad_output_fragment = cute.make_rmem_tensor((1, _VECTOR_WIDTH), cutlass.BFloat16)
        inputs_fragment = cute.make_rmem_tensor((1, _VECTOR_WIDTH), cutlass.BFloat16)

        row_parity = cutlass.Int32(0)
        for row_idx in cutlass.range(block_idx, grad_output.shape[0], num_ctas, unroll=1):
            weighted_dot_sum = Float32(0.0)
            squared_input_sum = Float32(0.0)
            if is_active:
                cute.autovec_copy(
                    cute.local_tile(grad_output, (1, _VECTOR_WIDTH), (row_idx, thread_idx)),
                    grad_output_fragment,
                )
                cute.autovec_copy(
                    cute.local_tile(inputs, (1, _VECTOR_WIDTH), (row_idx, thread_idx)),
                    inputs_fragment,
                )
                grad_output_fp32 = grad_output_fragment.load().to(Float32)
                inputs_fp32 = inputs_fragment.load().to(Float32)
                weighted_dot_sum = (inputs_fp32 * (gain_fragment.load() * grad_output_fp32)).reduce(
                    cute.ReductionOp.ADD, 0.0, reduction_profile=0
                )
                squared_input_sum = (inputs_fp32 * inputs_fp32).reduce(
                    cute.ReductionOp.ADD, 0.0, reduction_profile=0
                )

            weighted_dot_sum = warp_reduce(weighted_dot_sum, operator.add)
            squared_input_sum = warp_reduce(squared_input_sum, operator.add)
            if lane_idx == 0:
                warp_sums[0, warp_idx, row_parity] = weighted_dot_sum
                warp_sums[1, warp_idx, row_parity] = squared_input_sum
            cute.arch.barrier()
            weighted_dot_sum = warp_sums[0, 0, row_parity]
            squared_input_sum = warp_sums[1, 0, row_parity]
            for other_warp_idx in cutlass.range_constexpr(1, num_warps):
                weighted_dot_sum += warp_sums[0, other_warp_idx, row_parity]
                squared_input_sum += warp_sums[1, other_warp_idx, row_parity]

            if is_active:
                mean_squared = squared_input_sum / width_fp32 + eps
                inv_rms = cute.math.rsqrt(mean_squared)
                grad_mean_squared = weighted_dot_sum * (-0.5 * (inv_rms / mean_squared))
                grad_output_fp32 = grad_output_fragment.load().to(Float32)
                inputs_fp32 = inputs_fragment.load().to(Float32)
                grad_inputs_fp32 = (gain_fragment.load() * grad_output_fp32) * inv_rms + (
                    inputs_fp32 * ((grad_mean_squared / width_fp32) * 2.0)
                )
                grad_inputs_fragment = cute.make_rmem_tensor((1, _VECTOR_WIDTH), cutlass.BFloat16)
                grad_inputs_fragment.store(grad_inputs_fp32.to(cutlass.BFloat16))
                cute.autovec_copy(
                    grad_inputs_fragment,
                    cute.local_tile(grad_inputs, (1, _VECTOR_WIDTH), (row_idx, thread_idx)),
                )
                grad_gain_fragment.store(
                    grad_gain_fragment.load() + grad_output_fp32 * (inputs_fp32 * inv_rms)
                )
            row_parity ^= 1

        if is_active:
            cute.autovec_copy(
                grad_gain_fragment,
                cute.local_tile(grad_gain_partials, (1, _VECTOR_WIDTH), (block_idx, thread_idx)),
            )

    @cute.jit
    def launch(
        stream: cuda_driver.CUstream,
        grad_output,
        inputs,
        gain,
        grad_inputs,
        grad_gain_partials,
    ):
        gain_2d = cute.make_tensor(gain.iterator, cute.make_layout((1, gain.shape[0])))
        kernel(grad_output, inputs, gain_2d, grad_inputs, grad_gain_partials).launch(
            grid=[num_ctas, 1, 1],
            block=[num_threads, 1, 1],
            min_blocks_per_mp=ctas_per_sm,
            stream=stream,
        )

    return cutlass_call(
        launch,
        output_shape_dtype=[
            jax.ShapeDtypeStruct((num_tokens, width), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_ctas, width), jnp.float32),
        ],
        use_static_tensors=True,
    )
