"""Independent unified Mode B for T004: one source/config for all selected shapes."""
from __future__ import annotations

from pathlib import Path
import time

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_SOURCE = Path(__file__).with_name("mode_b.cu")
BUILD_SECONDS: dict[str, float] = {}


@cache_once
def _module():
    started = time.perf_counter()
    module = load_jit(
        "s5_t004_mode_b_unified",
        cuda_files=[str(_SOURCE)],
        cuda_wrappers=[("moe_align_block_size", "S5ModeBKernel::run")],
    )
    BUILD_SECONDS["unified"] = time.perf_counter() - started
    return module


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = False,
):
    if (
        topk_ids.dtype != torch.int32
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or not 0 < num_experts + 1 <= 1024
        or block_size <= 0
    ):
        raise ValueError("outside T004 Mode B runtime support domain")
    numel = topk_ids.numel()
    if numel < num_experts + 1:
        max_padded = numel * block_size
    else:
        max_padded = numel + (num_experts + 1) * (block_size - 1)
    max_padded = (max_padded + 3) // 4 * 4
    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=topk_ids.device)
    expert_ids = torch.empty((max_padded + block_size - 1) // block_size, dtype=torch.int32, device=topk_ids.device)
    post_pad = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    cumsum = torch.empty(num_experts + 2, dtype=torch.int32, device=topk_ids.device)
    _module().moe_align_block_size(
        topk_ids, num_experts + 1, block_size, sorted_ids, expert_ids,
        post_pad, cumsum, True, ignore_invalid_expert,
    )
    return sorted_ids, expert_ids, post_pad
