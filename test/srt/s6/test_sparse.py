from __future__ import annotations

import os

import torch

from s6_ut_common import (
    S6_ROOT,
    check_default_off_and_invalid,
    check_overlap_and_track_isolation,
    median_event_ms,
    profile_kernel_names,
    set_switch,
    write_result,
)
from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton_ck
from sglang.srt.layers.s6_opt.router import get_route_counters

SCALE = 0.0625


def make_case(q_len, kv_len):
    q = torch.randn(q_len, 6, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(kv_len, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn(kv_len, 1, 256, device="cuda", dtype=torch.bfloat16) * 0.1
    topk = 2051
    indices = torch.full((q_len, topk), -1, device="cuda", dtype=torch.int32)
    column = torch.arange(topk, device="cuda")
    permutation = torch.randperm(kv_len, device="cuda")
    shifts = torch.arange(q_len, device="cuda")[:, None]
    visible = kv_len - q_len + torch.arange(q_len, device="cuda") + 1
    selected = (permutation[column % kv_len].unsqueeze(0) + shifts) % visible[:, None]
    valid = column.unsqueeze(0) < visible.clamp(max=topk)[:, None]
    selected = torch.where(valid, selected, kv_len).sort(dim=1).values
    indices.copy_(torch.where(selected == kv_len, -1, selected).int())
    cu_q = torch.tensor([0, q_len], device="cuda", dtype=torch.int64)
    cu_k = torch.tensor([0, kv_len], device="cuda", dtype=torch.int64)
    kv = torch.tensor([kv_len], device="cuda", dtype=torch.int32)
    return q, k, v, indices, cu_q, cu_k, kv


def main():
    torch.manual_seed(180)
    set_switch(1)
    os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "1"
    check_default_off_and_invalid(
        "import sglang.srt.layers.attention.qsa.sparse_attn"
    )
    check_overlap_and_track_isolation()
    tensors = make_case(384, 8704)
    set_switch(0)
    baseline = sparse_gqa_fwd_interface_triton_ck(*tensors, SCALE)
    set_switch(1)
    actual = sparse_gqa_fwd_interface_triton_ck(*tensors, SCALE)
    torch.testing.assert_close(actual, baseline, rtol=0.03, atol=0.005)
    for q_len, kv_len in ((224, 8672), (1024, 9216)):
        boundary = make_case(q_len, kv_len)
        set_switch(0)
        expected = sparse_gqa_fwd_interface_triton_ck(*boundary, SCALE)
        set_switch(1)
        result = sparse_gqa_fwd_interface_triton_ck(*boundary, SCALE)
        torch.testing.assert_close(result, expected, rtol=0.03, atol=0.005)
        del boundary, expected, result
        torch.cuda.empty_cache()
    os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "0"
    original_ms = median_event_ms(
        lambda: __import__("sglang.srt.layers.attention.qsa.sparse_attn", fromlist=["_sparse_gqa_fwd_interface_triton_ck_original"])._sparse_gqa_fwd_interface_triton_ck_original(*tensors, SCALE)
    )
    optimized_ms = median_event_ms(lambda: sparse_gqa_fwd_interface_triton_ck(*tensors, SCALE))
    os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "1"
    speedup = original_ms["median_ms"] / optimized_ms["median_ms"]
    assert speedup > 1.0, speedup
    names = profile_kernel_names(
        lambda: sparse_gqa_fwd_interface_triton_ck(*tensors, SCALE),
        S6_ROOT / "evidence" / "probes" / "sparse-short-kernels.json",
    )
    assert "_sparse_gqa_chunk_prefill_s5" in names
    fallback = make_case(64, 1088)
    set_switch(0)
    expected = sparse_gqa_fwd_interface_triton_ck(*fallback, SCALE)
    set_switch(1)
    result = sparse_gqa_fwd_interface_triton_ck(*fallback, SCALE)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    wrong_scale = sparse_gqa_fwd_interface_triton_ck(*tensors, 0.1)
    set_switch(0)
    wrong_scale_expected = sparse_gqa_fwd_interface_triton_ck(*tensors, 0.1)
    set_switch(1)
    torch.testing.assert_close(wrong_scale, wrong_scale_expected, rtol=0, atol=0)
    set_switch("bad")
    try:
        sparse_gqa_fwd_interface_triton_ck(*tensors, SCALE)
    except ValueError:
        pass
    else:
        raise AssertionError("production entry accepted invalid switch")
    set_switch(1)
    counters = get_route_counters()
    result = {
        "test": "test_sparse",
        "status": "passed",
        "production_entry": "sparse_gqa_fwd_interface_triton_ck",
        "correct": True,
        "original": original_ms,
        "optimized": optimized_ms,
        "speedup": speedup,
        "absolute_saving_ms": original_ms["median_ms"] - optimized_ms["median_ms"],
        "graph": {"status": "unsupported", "reason": "general prefill interface uses host .item() for max_q; packed decode is untouched"},
        "fallbacks": ["default_off", "out_of_range", "metadata_mismatch"],
        "track_isolation": "passed",
        "overlap_detection": "passed",
        "counters": counters,
    }
    write_result("test_sparse", result)


if __name__ == "__main__":
    main()
