from __future__ import annotations

import argparse
from pathlib import Path
import torch

from cuda_case_harness import export_activation_trace, measure_alternating, write_result
from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton_ck

Q_HEADS = 6
KV_HEADS = 1
HEAD_DIM = 256
TOPK = 2048
SCALE = HEAD_DIM ** -0.5


def make_case(q_lens, kv_lens):
    total_q, total_k = sum(q_lens), sum(kv_lens)
    q = torch.randn(total_q, Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(total_k, KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn(total_k, KV_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16) * 0.1
    indices = torch.full((total_q, TOPK), -1, device="cuda", dtype=torch.int32)
    q_base = 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        prefix = kv_len - q_len
        for relative in range(q_len):
            visible = prefix + relative + 1
            count = min(TOPK, visible)
            selected = torch.randperm(visible, device="cuda")[:count].sort().values.int()
            indices[q_base + relative, :count] = selected
        q_base += q_len
    cu_q = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0] + list(torch.tensor(kv_lens).cumsum(0)), device="cuda", dtype=torch.int32)
    kv = torch.tensor(kv_lens, device="cuda", dtype=torch.int32)
    return q, k, v, indices, cu_q, cu_k, kv


def reference(q, k, v, indices, cu_q, cu_k, kv_lens):
    out = torch.empty_like(q)
    group_size = Q_HEADS // KV_HEADS
    for batch in range(len(kv_lens)):
        q_start, q_end = int(cu_q[batch]), int(cu_q[batch + 1])
        k_start = int(cu_k[batch])
        q_len = q_end - q_start
        visible_base = int(kv_lens[batch]) - q_len
        for relative in range(q_len):
            row = q_start + relative
            visible = visible_base + relative + 1
            token = indices[row].long()
            token = token[token >= 0]
            if token.numel() > min(TOPK, visible):
                raise AssertionError("test generated causally invalid indices")
            for group in range(KV_HEADS):
                keys = k[k_start + token, group].float()
                values = v[k_start + token, group].float()
                queries = q[row, group * group_size:(group + 1) * group_size].float()
                probabilities = torch.softmax((queries @ keys.T) * SCALE, dim=-1)
                out[row, group * group_size:(group + 1) * group_size] = (probabilities @ values).to(q.dtype)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("This production-signature UT requires an SM90 CUDA GPU")
    torch.manual_seed(180)
    results = []
    for case_name, q_lens, kv_lens in [
        ("two_request_prefix_prefill", [3, 5], [8192, 8192]),
        ("variable_visibility_padding", [1, 2, 4], [512, 1024, 1536]),
    ]:
        tensors = make_case(q_lens, kv_lens)
        q, k, v, indices, cu_q, cu_k, kv = tensors

        def call():
            return sparse_gqa_fwd_interface_triton_ck(q, k, v, indices, cu_q, cu_k, kv, SCALE)

        actual = call()
        expected = reference(*tensors)
        max_abs = (actual.float() - expected.float()).abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.005)
        trace_path = args.trace_dir / f"s2-prefill-02-{case_name}.json"
        kernels = export_activation_trace(call, trace_path)
        if "_sparse_gqa_chunk_prefill" not in kernels:
            raise AssertionError(f"expected Triton chunk-prefill kernel, observed {kernels}")
        timing = measure_alternating({"existing_triton_jit": call})
        results.append({
            "case": case_name, "q_lens": q_lens, "kv_lens": kv_lens, "q_heads": Q_HEADS,
            "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "topk": TOPK, "scale": SCALE,
            "dtype": "bfloat16", "max_abs_error": max_abs, "rtol": 0.03, "atol": 0.005,
            "observed_cuda_kernels": kernels, "timing": timing, "status": "passed",
        })
        print(f"PASS s2-prefill-02 {case_name} max_abs={max_abs:.6g} median_ms={timing['median_ms']['existing_triton_jit']:.6f}", flush=True)
    write_result(args.output, {"candidate_id": "s2-prefill-02", "kind": "triton", "track": "jit", "conversion": False, "cases": results, "status": "passed"})


if __name__ == "__main__":
    main()
