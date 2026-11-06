#!/usr/bin/env python3
"""Independent production-wrapper UT for source-visible MoE align/sort."""

import os
import sys
import time
from pathlib import Path

import torch

from operator_ut_common import activation, assert_performance, common_parser, conversion_evidence, finish, measure, measure_pair, require_cuda
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

SWITCH = "SGLANG_MOE_ALIGN_BLOCK_SIZE_USE_JIT"
CASES = (
    {"name": "filtered_experts", "rows": 64, "topk": 10, "experts": 512, "block": 64, "invalid": True},
    {"name": "prefill_medium", "rows": 795, "topk": 10, "experts": 512, "block": 64, "invalid": False},
    {"name": "prefill_large", "rows": 2048, "topk": 10, "experts": 512, "block": 64, "invalid": False},
)


def run_original(ids, case):
    os.environ.pop(SWITCH, None)
    return moe_align_block_size(ids, case["block"], case["experts"], case["invalid"])


def run_candidate(ids, case):
    os.environ[SWITCH] = "1"
    return moe_align_block_size(ids, case["block"], case["experts"], case["invalid"])


def check_outputs(ids, case, outputs):
    sorted_ids, expert_ids, post_pad = outputs
    flat = ids.flatten()
    valid = flat >= 0 if case["invalid"] else torch.ones_like(flat, dtype=torch.bool)
    expected_flat = flat[valid]
    counts = torch.bincount(expected_flat + 1, minlength=case["experts"] + 1)
    padded = ((counts + case["block"] - 1) // case["block"]) * case["block"]
    expected_post_pad = int(padded.sum())
    assert int(post_pad.item()) == expected_post_pad
    blocks = expected_post_pad // case["block"]
    expected_experts = torch.repeat_interleave(
        torch.arange(-1, case["experts"], device="cuda", dtype=torch.int32),
        padded // case["block"],
    )
    torch.testing.assert_close(expert_ids[:blocks], expected_experts, rtol=0, atol=0)
    active_sorted = sorted_ids[:expected_post_pad]
    real = active_sorted[active_sorted < flat.numel()]
    torch.testing.assert_close(torch.sort(real).values, torch.nonzero(valid).flatten().to(torch.int32).sort().values, rtol=0, atol=0)
    block_ids = expert_ids[:blocks].repeat_interleave(case["block"])
    real_mask = active_sorted < flat.numel()
    assert torch.all(flat[active_sorted[real_mask].long()] == block_ids[real_mask])
    assert torch.all(sorted_ids[expected_post_pad:] == flat.numel())


def route_probe(mode):
    require_cuda()
    case = {"rows": 4, "topk": 2, "experts": 8, "block": 4, "invalid": False}
    ids = torch.tensor([[0, 1], [1, 2], [3, 4], [4, 7]], device="cuda", dtype=torch.int32)
    if mode == "unset":
        os.environ.pop(SWITCH, None)
    elif mode == "zero":
        os.environ[SWITCH] = "0"
    elif mode == "invalid":
        os.environ[SWITCH] = "invalid"
    else:
        os.environ[SWITCH] = "1"
    if mode == "enabled_failure":
        try:
            moe_align_block_size(ids, case["block"], case["experts"], False)
        except RuntimeError as error:
            assert "forbids compiling" in str(error), str(error)
            print("ENABLED_FAILURE_PROPAGATED")
            return
        raise AssertionError("Enabled JIT compile failure silently fell back to AOT")
    outputs = moe_align_block_size(ids, case["block"], case["experts"], False)
    if mode == "invalid":
        raise AssertionError("Invalid switch value was accepted")
    check_outputs(ids, case, outputs)
    if mode in ("unset", "zero"):
        assert "sglang.kernels.ops.moe.moe_align" not in sys.modules
    print(f"ROUTE_PROBE_OK {mode}")


def main():
    parser = common_parser("moe_align_block_size AOT/JIT UT")
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--route-evidence", type=Path)
    parser.add_argument("--route-probe", choices=("unset", "zero", "invalid", "enabled_failure"))
    parser.add_argument("--worker", choices=("cold", "clean"))
    args = parser.parse_args()
    if args.route_probe:
        route_probe(args.route_probe)
        return
    started = time.monotonic()
    if not args.original_only and args.worker is None:
        evidence = conversion_evidence(args, SWITCH)
        clean = evidence["workers"]["clean"]["data"]
        finish(args, "language_prefill.sgl_kernel::moe_align_block_size", started, {"track": "jit", "kind": "aot_source_visible", "new_conversion": True, "cases": clean["cases"], "conversion_evidence": evidence})
        return
    require_cuda()
    assert CASES
    results = []
    for index, case in enumerate(CASES):
        torch.manual_seed(240 + index)
        ids = torch.randint(0, case["experts"], (case["rows"], case["topk"]), device="cuda", dtype=torch.int32)
        if case["invalid"]:
            ids[torch.rand_like(ids, dtype=torch.float32) < 0.1] = -1
        original_outputs = run_original(ids, case)
        check_outputs(ids, case, original_outputs)
        trace = args.trace_dir / f"case_{index}_aot.json" if args.trace_dir else None
        original_route = activation(lambda: run_original(ids, case), "count_and_sort_expert_tokens_kernel", trace)
        if args.original_only:
            timing = {"original": measure(lambda: run_original(ids, case))}
        else:
            candidate_outputs = run_candidate(ids, case)
            check_outputs(ids, case, candidate_outputs)
            candidate_trace = args.trace_dir / f"case_{index}_jit.json" if args.trace_dir else None
            candidate_route = activation(lambda: run_candidate(ids, case), "count_and_sort_expert_tokens_kernel", candidate_trace)
            timing = measure_pair(lambda: run_original(ids, case), lambda: run_candidate(ids, case))
            assert_performance(timing)
        result = {**case, "original_activation": original_route, "timing": timing}
        if not args.original_only:
            result["candidate_activation"] = candidate_route
        results.append(result)
    finish(args, "language_prefill.sgl_kernel::moe_align_block_size", started, {"track": "jit", "kind": "aot_source_visible", "new_conversion": not args.original_only, "cases": results})


if __name__ == "__main__":
    main()
