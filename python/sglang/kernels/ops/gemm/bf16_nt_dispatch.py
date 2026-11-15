"""Fail-closed dispatch for the externally validated BF16 NT GEMM routes."""

from functools import lru_cache
from typing import Optional

import torch

from sglang.kernels.ops.gemm.bf16_nt_tma import gemm as _tma_gemm
from sglang.kernels.ops.gemm.bf16_nt_wave import gemm as _wave_gemm

_CASE_170_CONFIG = (64, 64, 64, 4, 4, 8, False, 1)


@lru_cache(maxsize=16)
def _sm_major(device: torch.device) -> int:
    return torch.cuda.get_device_capability(device)[0]


def _common_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        not torch.compiler.is_compiling()
        and x.ndim == 2
        and weight.ndim == 2
        and x.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and not x.requires_grad
        and not weight.requires_grad
        and x.shape[1] == weight.shape[1]
        and min(*x.shape, *weight.shape) > 0
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and _sm_major(x.device) == 9
    )


def bf16_nt_route(x: torch.Tensor, weight: torch.Tensor) -> Optional[str]:
    if not _common_supported(x, weight):
        return None
    m, k = x.shape
    n = weight.shape[0]
    if (m, k, n) == (8192, 2560, 4096):
        return "case_170_tma"
    if (k, n) == (1536, 2560) and m != 1024 and (948 <= m <= 8192 or m == 9216):
        return "shared_wave"
    return None


def bf16_nt_gemm(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    route = bf16_nt_route(x, weight)
    if route is None:
        return None
    with torch.cuda.device(x.device):
        if route == "case_170_tma":
            return _tma_gemm(x, weight, _CASE_170_CONFIG)
        return _wave_gemm(x, weight)
