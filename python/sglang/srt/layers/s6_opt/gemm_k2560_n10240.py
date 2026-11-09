"""Shared Triton implementation for the s2-prefill-05 K=2560,N=10240 cluster."""
from __future__ import annotations

import torch

from .common_gemm import gemm

IMPLEMENTATION_ID = "triton-bf16-64x128x64-g8-w4-s4"
K = 2560
N = 10240
M_MIN = 8128
M_MAX = 8192
CONFIG = dict(tile_m=64, tile_n=128, tile_k=64, group_m=8, num_warps=4, num_stages=4)


def supports(a: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        isinstance(a, torch.Tensor) and isinstance(w, torch.Tensor)
        and a.ndim == 2 and w.ndim == 2 and a.shape[1] == K
        and tuple(w.shape) == (N, K) and M_MIN <= a.shape[0] <= M_MAX
        and a.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        and a.is_cuda and w.device == a.device and a.is_contiguous() and w.is_contiguous()
        and not a.requires_grad and not w.requires_grad
        and torch.cuda.get_device_capability(a.device)[0] == 9
    )


def linear(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Allocate and return A[M,K] @ W[N,K].T; routing handles unsupported shapes."""
    if not supports(a, w):
        raise ValueError("outside K=2560,N=10240,M=[8128,8192] BF16 SM90 support domain")
    return gemm(a, w, **CONFIG)
