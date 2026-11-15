"""Candidate derived from the vendored cached-prefix QSA Triton implementation.

Source: original SGLang python/sglang/srt/layers/attention/qsa/sparse_attn.py,
commit baa9befa381511cd4d56f83980951e5a45fffc6d (byte-identical at the S3 commit).
Tunable tiles under the user-authorized rtol=atol=2e-2 contract.
REF_BLOCK_N preserves the original set of visited index columns for short rows.
"""
import torch
import triton
import triton.language as tl

_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]


def _get_best_config(total_q: int):
    table = _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS
    return next(cfg for limit, cfg in table if total_q <= limit)


@triton.jit
def _sparse_gqa_chunk_prefill(
    q, k, v, out, indices, cu_q, cu_k, kv_lens, scale, topk,
    sq_m: tl.constexpr, sq_h: tl.constexpr, sq_d: tl.constexpr,
    sk_n: tl.constexpr, sk_h: tl.constexpr, sk_d: tl.constexpr,
    sv_n: tl.constexpr, sv_h: tl.constexpr, sv_d: tl.constexpr,
    so_m: tl.constexpr, so_h: tl.constexpr, so_d: tl.constexpr,
    si_m: tl.constexpr, si_g: tl.constexpr, si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    REF_BLOCK_N: tl.constexpr,
):
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + REF_BLOCK_N - 1) // REF_BLOCK_N) * REF_BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q + query * sq_m + (group * GROUP_SIZE + offs_h[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None], other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=(current < topk) & (current < row_limit), other=-1)
        valid = token >= 0
        keys = tl.load(k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
                       mask=valid[None, :], other=0.0)
        values = tl.load(v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
                         mask=valid[:, None], other=0.0)
        keys = keys.to(q_values.dtype)
        values = values.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(probabilities.to(values.dtype), values, accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(out + query * so_m + (group * GROUP_SIZE + offs_h[:, None]) * so_h + offs_d[None, :] * so_d,
             output, mask=(offs_h < GROUP_SIZE)[:, None])


def sparse_gqa(q, k, v, indices, cu_q, cu_k, kv_lens, scale, *, launch_config=None):
    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    # Every per-sequence length is bounded by the packed tensor row count.
    # The device kernel rejects excess CTAs before touching query/KV data.
    max_q = total_q
    block_m = max(16, triton.next_power_of_2(group_size))
    reference_config = _get_best_config(total_q)
    block_n, warps, stages = launch_config or reference_config
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q, k, v, out, indices, cu_q, cu_k, kv_lens, scale, indices.shape[-1],
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        indices.stride(0), indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads, GROUP_SIZE=group_size,
        BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=head_dim, REF_BLOCK_N=reference_config[0],
        num_warps=warps, num_stages=stages,
    )
    return out
