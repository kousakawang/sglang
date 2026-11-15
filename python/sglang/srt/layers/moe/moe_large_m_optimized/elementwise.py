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
def _fused_activation_quant_kernel(
    x_ptr,
    ids_ptr,
    q_ptr,
    scales_ptr,
    ROWS: tl.constexpr,
    HALF_WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    ids = tl.load(ids_ptr + rows, mask=rows < ROWS, other=-1)
    valid_rows = (rows < ROWS) & (ids >= 0)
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


@triton.jit
def _masked_combine_kernel(
    down_ptr,
    ids_ptr,
    out_ptr,
    TOKENS: tl.constexpr,
    TOPK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tl.program_id(1) * BLOCK_WIDTH + tl.arange(0, BLOCK_WIDTH)
    output_valid = (rows[:, None] < TOKENS) & (columns[None, :] < WIDTH)
    accumulator = tl.full((BLOCK_ROWS, BLOCK_WIDTH), 0.0, tl.float32)
    # Keep ascending route order and FP32 accumulation, as in the baseline.
    for route in tl.static_range(TOPK):
        ids = tl.load(ids_ptr + rows * TOPK + route, mask=rows < TOKENS, other=-1)
        values = tl.load(
            down_ptr + (rows[:, None] * TOPK + route) * WIDTH + columns[None, :],
            mask=output_valid & (ids[:, None] >= 0),
            other=0.0,
        )
        accumulator += values.to(tl.float32)
    tl.store(
        out_ptr + rows[:, None] * WIDTH + columns[None, :],
        accumulator.to(out_ptr.dtype.element_ty),
        mask=output_valid,
    )


def fused_activation_quant(x: torch.Tensor, ids: torch.Tensor):
    """Half-split SiLU times up, rounded to BF16, then FP8 group128 quant."""
    assert x.ndim == 2 and x.is_contiguous()
    assert x.dtype == torch.bfloat16 and ids.is_contiguous()
    assert x.shape[0] == ids.numel() and x.shape[1] % 256 == 0
    rows, doubled_width = x.shape
    half_width = doubled_width // 2
    groups = half_width // 128
    q = torch.empty((rows, half_width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, groups), dtype=torch.float32, device=x.device)
    if rows:
        _fused_activation_quant_kernel[(triton.cdiv(rows, 4),)](
            x, ids, q, scales, rows, half_width, groups,
            triton.next_power_of_2(groups), 4,
            num_warps=4, enable_fp_fusion=False,
        )
    return q, scales


def masked_combine(down: torch.Tensor, ids: torch.Tensor, out: torch.Tensor | None = None):
    """Sum valid BF16 route outputs in FP32 into a contiguous token output."""
    assert ids.ndim == 2 and ids.is_contiguous() and down.is_contiguous()
    tokens, topk = ids.shape
    width = down.shape[-1]
    assert down.numel() == tokens * topk * width
    if out is None:
        out = torch.empty((tokens, width), dtype=down.dtype, device=down.device)
    else:
        assert out.shape == (tokens, width) and out.is_contiguous()
        assert out.dtype == down.dtype and out.device == down.device
    if tokens:
        _masked_combine_kernel[(triton.cdiv(tokens, 4), triton.cdiv(width, 512))](
            down, ids, out, tokens, topk, width, 4, 512, num_warps=4,
        )
    return out
