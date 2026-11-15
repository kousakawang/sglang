"""Experimental dense tiled attention over a per-query sparse multiplicity mask.

The mask is rebuilt from input indices on every call. Duplicate indices add
integer multiplicity rather than being deduplicated away. The preprocessing
visits exactly the original interface's index-column range (REF_BLOCK_N).
All scratch zeroing, preprocessing and attention launches are in sparse_gqa.
No tensor contents or metadata are cached across calls.

The attention computation derives from the vendored SGLang Triton algorithm,
with queries/heads packed into M tiles and K/V shared across those rows. This
changes floating-point reduction order under the authorized 2e-2 tolerance.
"""
import torch
import triton
import triton.language as tl

from .candidate import _get_best_config


@triton.jit
def _count_sparse_indices(
    indices,
    cu_q,
    kv_lens,
    counts,
    topk,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    TOTAL_K: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    NUM_BATCHES: tl.constexpr,
    REF_BLOCK_N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    columns = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    # Packed cumulative query offsets determine this row's sequence entirely
    # on the GPU. Large batches use logarithmic lookup to avoid long unrolling.
    batch = tl.full((), 0, tl.int32)
    if NUM_BATCHES <= 8:
        for boundary in tl.static_range(1, NUM_BATCHES):
            batch += (query >= tl.load(cu_q + boundary)).to(tl.int32)
    else:
        high = tl.full((), NUM_BATCHES, tl.int32)
        while batch + 1 < high:
            middle = (batch + high) // 2
            after_start = query >= tl.load(cu_q + middle)
            batch = tl.where(after_start, middle, batch)
            high = tl.where(after_start, high, middle)
    q_start = tl.load(cu_q + batch).to(tl.int64)
    q_end = tl.load(cu_q + batch + 1).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query - q_start + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(
        topk, ((row_topk + REF_BLOCK_N - 1) // REF_BLOCK_N) * REF_BLOCK_N
    )
    token = tl.load(
        indices + query * si_m + group * si_g + columns * si_n,
        mask=(columns < topk) & (columns < row_limit),
        other=-1,
    )
    valid = (token >= 0) & (columns < row_limit)
    # Input indices obey the source interface's valid per-sequence token
    # contract. The final dimension is total packed K, so every valid local
    # token has a distinct in-bounds counter for this query and KV head.
    offsets = (query * NUM_KV_HEADS + group) * TOTAL_K + token.to(tl.int64)
    tl.atomic_add(counts + offsets, 1, mask=valid, sem="relaxed")


@triton.jit
def _dense_mask_attention(
    q,
    k,
    v,
    out,
    counts,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    TOTAL_K: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch).to(tl.int64)
    q_end = tl.load(cu_q + batch + 1).to(tl.int64)
    tile_begin = tl.program_id(0) * BLOCK_M
    if tile_begin // GROUP_SIZE >= q_end - q_start:
        return
    m = tile_begin + tl.arange(0, BLOCK_M)
    query = q_start + (m // GROUP_SIZE).to(tl.int64)
    head = group * GROUP_SIZE + m % GROUP_SIZE
    valid_row = query < q_end
    d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q + query[:, None] * sq_m + head[:, None] * sq_h + d[None, :] * sq_d,
        mask=valid_row[:, None],
        other=0.0,
    )
    # Keep the original interface's scaling and BF16 rounding location.
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    count_rows = (query * NUM_KV_HEADS + group) * TOTAL_K
    max_value = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), tl.float32)
    n = tl.arange(0, BLOCK_N)
    for key_begin in range(0, kv_len, BLOCK_N):
        token = key_begin + n
        multiplicity = tl.load(
            counts + count_rows[:, None] + token[None, :],
            mask=valid_row[:, None] & (token < kv_len)[None, :],
            other=0,
        )
        # A whole tile with no selected keys needs no QK/PV work. Individual
        # empty rows in an otherwise active tile retain their online state.
        if tl.sum(tl.sum(multiplicity, 0), 0) > 0:
            keys = tl.load(
                k_base + token[None, :] * sk_n + d[:, None] * sk_d,
                mask=(token < kv_len)[None, :],
                other=0.0,
            ).to(q_values.dtype)
            values = tl.load(
                v_base + token[:, None] * sv_n + d[None, :] * sv_d,
                mask=(token < kv_len)[:, None],
                other=0.0,
            ).to(q_values.dtype)
            scores = tl.dot(q_values, keys)
            scores = tl.where(multiplicity > 0, scores, -float("inf"))
            next_max = tl.maximum(max_value, tl.max(scores, 1))
            # Before a row's first selected block, -inf - -inf must not
            # generate NaNs. Invalid/padded rows remain zeros throughout.
            safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
            alpha = tl.where(
                max_value == -float("inf"),
                0.0,
                tl.math.exp2(max_value - safe_max),
            )
            probabilities = tl.math.exp2(scores - safe_max[:, None])
            probabilities = probabilities * multiplicity.to(tl.float32)
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                accumulator * alpha[:, None],
            )
            normalizer = normalizer * alpha + tl.sum(probabilities, 1)
            max_value = next_max
    denominator = tl.where(normalizer > 0.0, normalizer, 1.0)
    output = accumulator / denominator[:, None]
    tl.store(
        out + query[:, None] * so_m + head[:, None] * so_h + d[None, :] * so_d,
        output,
        mask=valid_row[:, None],
    )


def sparse_gqa(
    q, k, v, indices, cu_q, cu_k, kv_lens, scale,
    *, block_m=32, block_n=64, warps=4, stages=1,
):
    """Allocating sparse attention; all per-call mask construction is included."""
    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    # Aligned counter rows retain vectorized mask loads for odd KV lengths.
    # Actual key bounds still come from kv_lens in the attention kernel.
    total_k = triton.cdiv(k.shape[0], 128) * 128
    batches = cu_q.shape[0] - 1
    topk = indices.shape[-1]
    reference_n = _get_best_config(total_q)[0]
    counts = torch.zeros(
        (total_q, num_kv_heads, total_k), dtype=torch.int32, device=q.device
    )
    out = torch.empty_like(q)
    if total_q == 0:
        return out
    si_g = indices.stride(1) if indices.ndim == 3 else 0
    si_n = indices.stride(2) if indices.ndim == 3 else indices.stride(1)
    preprocess_block = 256
    _count_sparse_indices[(total_q, num_kv_heads, triton.cdiv(topk, preprocess_block))](
        indices, cu_q, kv_lens, counts, topk,
        indices.stride(0), si_g, si_n,
        TOTAL_K=total_k, NUM_KV_HEADS=num_kv_heads, NUM_BATCHES=batches,
        REF_BLOCK_N=reference_n, BLOCK=preprocess_block,
        num_warps=4, num_stages=1,
    )
    _dense_mask_attention[(triton.cdiv(total_q * group_size, block_m), batches * num_kv_heads)](
        q, k, v, out, counts, cu_q, cu_k, kv_lens, scale,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        TOTAL_K=total_k, NUM_KV_HEADS=num_kv_heads, GROUP_SIZE=group_size,
        HEAD_DIM=head_dim, BLOCK_M=block_m, BLOCK_N=block_n,
        num_warps=warps, num_stages=stages,
    )
    return out
