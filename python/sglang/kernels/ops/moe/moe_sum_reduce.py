"""Source-built full MoE top-k sum and routed-scale operator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_moe_sum_reduce_module(dtype: torch.dtype) -> Module:
    args = make_cpp_args(dtype)
    return load_jit(
        "moe_sum_reduce",
        *args,
        cuda_files=["moe/moe_sum_reduce.cu"],
        cuda_wrappers=[
            ("moe_sum_reduce", f"MoeSumReduceKernel<{args}>::run"),
        ],
    )


def moe_sum_reduce(
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
    routed_scaling_factor: float = 0.0,
) -> None:
    _jit_moe_sum_reduce_module(input_tensor.dtype).moe_sum_reduce(
        input_tensor, output_tensor, routed_scaling_factor
    )
