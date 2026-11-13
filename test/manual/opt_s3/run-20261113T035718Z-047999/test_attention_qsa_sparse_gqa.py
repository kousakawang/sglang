#!/usr/bin/env python3
"""S3 independent UT for attention.qsa_sparse_gqa.bf16.fp32acc.

Production entry: QwenSparseAttnBackend.forward_extend ->
sparse_gqa_fwd_interface_triton for no-prefix prefill. The real TP4 rank shape
is Q[8192,6,256], K/V[8192,1,256], top-k=2048. The Triton source is the original
baseline, not a newly converted operator. The allocating output is consumed by
the attention output gate and o_proj; inputs are not mutated.
"""
from __future__ import annotations

import argparse
import inspect

import torch

from cuda_case_harness import measure_alternating, timing_cli, write_result
from sglang.srt.layers.attention.qsa import sparse_attn as sparse_module
from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

OPERATOR_ID = "attention.qsa_sparse_gqa.bf16.fp32acc"
TRACK = "jit"
KIND = "triton"
CASE_ID = "s2_no_prefix_q8192_h6_kvh1_d256_topk2048"
RTOL = 2e-2
ATOL = 2e-2
ROWS = 8192
Q_HEADS = 6
KV_HEADS = 1
HEAD_DIM = 256
TOPK = 2048
SCALE = HEAD_DIM**-0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    timing_cli(parser)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(42)
    device = torch.device("cuda")
    q = torch.randn(ROWS, Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    k = torch.randn(ROWS, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    v = torch.randn(ROWS, KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    row = torch.arange(ROWS, dtype=torch.int32, device=device)
    column = torch.arange(TOPK, dtype=torch.int32, device=device)
    visible = row + 1
    # Deterministic cyclic unique selections, with -1 padding for short causal rows.
    indices = (column[None, :] + row[:, None] * 31) % visible[:, None]
    indices.masked_fill_(column[None, :] >= visible[:, None], -1)
    cu_seqlens = torch.tensor([0, ROWS], dtype=torch.int32, device=device)
    snapshots = [t.clone() for t in (q, k, v, indices, cu_seqlens)]

    def production_call():
        return sparse_gqa_fwd_interface_triton(
            q, k, v, ROWS, indices, cu_seqlens, SCALE
        )

    output = production_call()
    torch.cuda.synchronize()
    assert output.shape == q.shape and output.dtype == q.dtype
    assert all(output.data_ptr() != t.data_ptr() for t in (q, k, v, indices))
    assert torch.isfinite(output.float()).all().item()
    for tensor, before in zip((q, k, v, indices, cu_seqlens), snapshots):
        assert torch.equal(tensor, before)

    for row_index in (0, 1, 31, 2047, 4096, 8191):
        valid = indices[row_index] >= 0
        selected = indices[row_index, valid].long()
        keys = k.index_select(0, selected).squeeze(1).double()
        values = v.index_select(0, selected).squeeze(1).double()
        expected = torch.softmax(
            q[row_index].double() @ keys.T * SCALE, dim=-1
        ) @ values
        torch.testing.assert_close(
            output[row_index].double(), expected, rtol=RTOL, atol=ATOL
        )

    timing = measure_alternating(
        {"original_triton": production_call},
        warmup=args.warmup,
        iterations=args.iterations,
        rounds=args.rounds,
    )
    median_us = timing["median_ms"]["original_triton"] * 1000.0
    result = {
        "operator_id": OPERATOR_ID,
        "kind": KIND,
        "track": TRACK,
        "case_id": CASE_ID,
        "signature": "q=[8192,6,256],k/v=[8192,1,256],indices=[8192,2048],dtype=bf16,causal=true,acc=fp32",
        "production_entry": "QwenSparseAttnBackend.forward_extend -> sparse_gqa_fwd_interface_triton",
        "implementation_file": inspect.getfile(sparse_module),
        "output_mode": "allocating",
        "output_ownership": "caller",
        "aliases": [],
        "mutations": [],
        "downstream_uses": ["fused sigmoid output gate", "attention o_proj"],
        "compiled_context": "Direct Triton launch in eager forward_extend; production may capture prefill in CUDA Graph, which remains an S4 graph-freshness obligation",
        "correctness": {"status": "passed", "oracle": "independent fp64 sparse softmax attention on six rows", "rtol": RTOL, "atol": ATOL},
        "timing": timing,
    }
    print(f"CASE {CASE_ID}: correctness=PASS original_triton={median_us:.3f} us")
    print(f"PASS {OPERATOR_ID} track={TRACK}; new conversions=0")
    if args.output:
        write_result(args.output, result)


if __name__ == "__main__":
    main()
