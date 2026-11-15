"""Triton elementwise stages for the FP8 block-scaled MoE candidate.

These stages consume the routing tensor on every invocation. Invalid routes
are never read, so their intermediate storage may remain uninitialized.
The activation/quantization formula follows the vendored CUDA implementation:
float32 SiLU and multiplication, one BF16 rounding, then FP8 group quantization.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sorted_activation_quant_kernel(
    x_ptr,
    sorted_ptr,
    count_ptr,
    q_ptr,
    scales_ptr,
    ROWS: tl.constexpr,
    HALF_WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    count = tl.load(count_ptr)
    base = tl.program_id(0) * BLOCK_ROWS
    if base >= count:
        return
    positions = base + tl.arange(0, BLOCK_ROWS)
    rows = tl.load(sorted_ptr + positions, mask=positions < count, other=ROWS)
    valid_rows = (positions < count) & (rows < ROWS)
    if tl.sum(valid_rows.to(tl.int32), 0) == 0:
        return

    groups = tl.arange(0, PADDED_GROUPS)
    within = tl.arange(0, 128)
    columns = groups[:, None] * 128 + within[None, :]
    valid = valid_rows[:, None, None] & (groups[None, :, None] < GROUPS)
    offsets = rows[:, None, None] * (2 * HALF_WIDTH) + columns[None, :, :]
    gate = tl.load(x_ptr + offsets, mask=valid, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + offsets + HALF_WIDTH, mask=valid, other=0.0).to(tl.float32)

    # Match CUDA --use_fast_math expf/division used by silu_and_mul.
    exp_neg = tl.inline_asm_elementwise(
        "{ mul.ftz.f32 $0, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 $0, $0; }",
        "=f,f", [gate], dtype=tl.float32, is_pure=True, pack=1,
    )
    activated = tl.inline_asm_elementwise(
        "div.approx.ftz.f32 $0, $1, $2;",
        "=f,f,f", [gate, 1.0 + exp_neg], dtype=tl.float32,
        is_pure=True, pack=1,
    )
    # The original activation writes BF16 before the separate quantization.
    values = (activated * up).to(x_ptr.dtype.element_ty).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(values), 2), 1.0e-10)
    scales = amax * (1.0 / 448.0)
    quant_multiplier = tl.inline_asm_elementwise(
        "div.approx.ftz.f32 $0, $1, $2;",
        "=f,f,f", [448.0, amax], dtype=tl.float32,
        is_pure=True, pack=1,
    )
    quantized = tl.minimum(values * quant_multiplier[:, :, None], 448.0)
    quantized = quantized.to(q_ptr.dtype.element_ty)
    q_offsets = rows[:, None, None] * HALF_WIDTH + columns[None, :, :]
    tl.store(q_ptr + q_offsets, quantized, mask=valid)
    tl.store(
        scales_ptr + rows[:, None] * GROUPS + groups[None, :],
        scales,
        mask=valid_rows[:, None] & (groups[None, :] < GROUPS),
    )


def fused_activation_quant(x, ids, aligned, block_rows=4, num_warps=4):
    rows, width = x.shape
    half = width // 2
    groups = half // 128
    q = torch.empty((rows, half), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, groups), dtype=torch.float32, device=x.device)
    sorted_ids, experts, count = aligned
    _sorted_activation_quant_kernel[(triton.cdiv(sorted_ids.numel(), block_rows),)](
        x, sorted_ids, count, q, scales, rows, half, groups,
        triton.next_power_of_2(groups), block_rows, num_warps=num_warps,
        enable_fp_fusion=False)
    return q, scales
