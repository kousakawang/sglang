"""Tiled BF16 NT GEMM with fresh output and FP32 accumulation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(
    A,
    W,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    nm, nn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first = (pid // (GROUP * nn)) * GROUP
    actual = tl.minimum(nm - first, GROUP)
    pm = first + (pid % (GROUP * nn)) % actual
    pn = (pid % (GROUP * nn)) // actual
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        ks = i * BK + kk
        a = tl.load(
            A + rows[:, None] * K + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        w = tl.load(
            W + cols[None, :] * K + ks[:, None],
            (cols[None, :] < N) & (ks[:, None] < K),
            other=0,
        )
        acc = tl.dot(a, w, acc)
    tl.store(
        C + rows[:, None] * N + cols[None, :],
        acc.to(C.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def gemm(x, w, config=(64, 128, 64, 4, 3, 8)):
    bm, bn, bk, warps, stages, group = config
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    _gemm[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        x, w, out, m, n, k, bm, bn, bk, group, num_warps=warps, num_stages=stages
    )
    return out
