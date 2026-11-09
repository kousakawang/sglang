"""Independent BF16 linear implementation for the s2-prefill-08 closed-AOT study.

The public baseline is F.linear(input[M,K], weight[N,K]).  This file implements
that contract directly with FP32 accumulation and BF16 output.  No production
source or closed-source library code is modified or reused.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    m,
    n: tl.constexpr,
    k: tl.constexpr,
    stride_am: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(m, BLOCK_M)
    num_pid_n = n // BLOCK_N
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :]
    b_ptrs = b_ptr + rn[None, :] * stride_bn + rk[:, None]
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :]

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_offset in range(0, k, BLOCK_K):
        a_mask = (rm[:, None] < m) & (rk[None, :] + k_offset < k)
        b_mask = rk[:, None] + k_offset < k
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    c = accumulator.to(tl.bfloat16)
    tl.store(c_ptrs, c, mask=(rm[:, None] < m) & (rn[None, :] < n))


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    block_m: int = 128,
    block_n: int = 256,
    block_k: int = 64,
    group_m: int = 8,
    num_warps: int = 8,
    num_stages: int = 4,
) -> torch.Tensor:
    """Return x @ weight.T for the validated dense strided BF16 contract."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("only BF16 inputs are supported")
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("expected input[M,K] and weight[N,K]")
    if x.stride(1) != 1 or weight.stride(1) != 1:
        raise ValueError("innermost input strides must be one")
    m, k = x.shape
    n = weight.shape[0]
    if n % block_n:
        raise ValueError("this tile policy requires N divisible by BLOCK_N")
    output = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    _linear_kernel[grid](
        x,
        weight,
        output,
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        output.stride(0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output
