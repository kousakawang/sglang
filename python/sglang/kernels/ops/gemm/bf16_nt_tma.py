# SPDX-License-Identifier: MIT
"""TMA BF16 NT GEMM for the validated case-170 exact outlier.

Adapted from Triton v3.8.0:
https://github.com/triton-lang/triton/blob/v3.8.0/python/tutorials/09-persistent-matmul.py
The upstream MIT license is retained in LICENSE.triton. The loop annotation API:
https://triton-lang.org/main/python-api/generated/triton.language.range.html

config=(BM, BN, BK, warps, stages, group, use_tma_store, unroll).
All shapes use one common configuration. Every call allocates fresh contiguous
BF16 output and constructs the input TMA descriptors. If use_tma_store is true,
the call also builds an output descriptor and the kernel uses a TMA store;
otherwise the epilogue writes the accumulator with ordinary masked tl.store.
Both paths accumulate in FP32, round once to BF16, and handle every M tail.
No tensor contents, pointers, descriptors, or outputs are cached. All necessary
allocation, descriptor construction, and launch costs remain inside gemm.
"""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _gemm_tma_refine(
    X_DESC,
    W_DESC,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    TMA_STORE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = (pid // (GROUP * nn)) * GROUP
    actual = tl.minimum(nm - first, GROUP)
    pm = first + (pid % (GROUP * nn)) % actual
    pn = (pid % (GROUP * nn)) // actual
    row, col = pm * BM, pn * BN
    acc = tl.zeros((BM, BN), tl.float32)
    for iteration in tl.range(tl.cdiv(K, BK), loop_unroll_factor=UNROLL):
        offset_k = iteration * BK
        left = X_DESC.load([row, offset_k])
        weight = W_DESC.load([col, offset_k])
        acc = tl.dot(left, weight.T, acc)
    value = acc.to(tl.bfloat16)
    if TMA_STORE:
        C.store([row, col], value)
    else:
        rows = row + tl.arange(0, BM)
        cols = col + tl.arange(0, BN)
        tl.store(
            C + rows[:, None] * N + cols[None, :],
            value,
            (rows[:, None] < M) & (cols[None, :] < N),
        )


def gemm(x, w, config=(64, 128, 64, 4, 3, 8, True, 1)):
    """Allocate the output and run the full descriptor/launch call."""
    bm, bn, bk, warps, stages, group, use_tma_store, unroll = config
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("expected x[M,K] and w[N,K]")
    if not x.is_cuda or x.device != w.device:
        raise ValueError("x and w must share a CUDA device")
    if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16:
        raise TypeError("expected BF16 inputs")
    if not x.is_contiguous() or not w.is_contiguous():
        raise ValueError("expected contiguous inputs")
    m, k = x.shape
    n = w.shape[0]
    if min(m, n, k) <= 0 or k % 8 or n % 8:
        raise ValueError("positive dimensions and K/N divisible by 8 required for TMA")
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    x_desc = TensorDescriptor.from_tensor(x, [bm, bk], padding="zero")
    w_desc = TensorDescriptor.from_tensor(w, [bn, bk], padding="zero")
    destination = (
        TensorDescriptor.from_tensor(out, [bm, bn], padding="zero")
        if use_tma_store
        else out
    )
    _gemm_tma_refine[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        x_desc,
        w_desc,
        destination,
        m,
        n,
        k,
        bm,
        bn,
        bk,
        group,
        bool(use_tma_store),
        unroll,
        num_warps=warps,
        num_stages=stages,
    )
    return out
