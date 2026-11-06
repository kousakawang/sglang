"""T005 Mode B unified runtime-shape JIT launcher; no exact-shape table."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
import sglang.kernels.jit as jit_package
from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8 as _original,
)

_SOURCE = Path(__file__).with_name("schedule_quant.cuh").resolve()


@lru_cache(maxsize=1)
def _load():
    traits = make_cpp_args(
        torch.bfloat16, torch.float8_e4m3fn, 128,
        False, True, True, False, is_arch_support_pdl(),
    )
    return load_jit(
        "s5_t005_mode_b_quant", *traits,
        cuda_files=[str(_SOURCE)],
        cuda_wrappers=[("per_token_group_quant",
                        f"sglang::s5_t005_b::QuantScheduleKernel<{traits}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
        extra_include_paths=[str(Path(jit_package.__file__).resolve().parent / "csrc")],
    )


def sglang_per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    column_major_scales: bool = False,
    scale_tma_aligned: bool = False,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    *,
    output_q: Optional[torch.Tensor] = None,
    output_s: Optional[torch.Tensor] = None,
):
    eligible = (
        x.dim() == 2 and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
        and x.shape[1] % group_size == 0 and group_size == 128 and eps == 1e-10
        and not (column_major_scales or scale_tma_aligned or scale_ue8m0)
        and not fuse_silu_and_mul and masked_m is None
    )
    if not eligible:
        return _original(
            x, group_size, eps, column_major_scales, scale_tma_aligned,
            scale_ue8m0, fuse_silu_and_mul, masked_m,
            output_q=output_q, output_s=output_s,
        )
    if output_q is None:
        assert output_s is None
        output_q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        output_s = torch.empty((x.shape[0], x.shape[1] // 128), device=x.device, dtype=torch.float32)
    else:
        assert output_s is not None
        assert output_q.shape == x.shape and output_q.dtype == torch.float8_e4m3fn
        assert output_q.is_contiguous() and output_q.device == x.device
        assert output_s.shape == (x.shape[0], x.shape[1] // 128)
        assert output_s.dtype == torch.float32 and output_s.is_contiguous() and output_s.device == x.device
    if x.shape[0] > 0:
        _load().per_token_group_quant(x, output_q, output_s)
    return output_q, output_s


per_token_group_quant_fp8 = sglang_per_token_group_quant_fp8
