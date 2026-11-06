#!/usr/bin/env python3
"""Independent UT for the full production MoE sum/scale contract."""

import os
import sys
import time
from pathlib import Path

import torch

from operator_ut_common import activation, assert_performance, common_parser, conversion_evidence, finish, measure, measure_pair, require_cuda
import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as production

SWITCH = "SGLANG_MOE_SUM_REDUCE_USE_JIT"
CASES = (
    {"name": "small_general_topk10", "rows": 64, "topk": 10, "hidden": 2560, "dtype": "bfloat16", "scale": 1.0},
    {"name": "bf16_vector_topk10", "rows": 795, "topk": 10, "hidden": 2560, "dtype": "bfloat16", "scale": 1.0},
    {"name": "fp16_warp_topk8_scaled", "rows": 160, "topk": 8, "hidden": 640, "dtype": "float16", "scale": 1.7},
    {"name": "fp32_small_topk4_scaled", "rows": 32, "topk": 4, "hidden": 640, "dtype": "float32", "scale": 0.75},
    {"name": "bf16_tail_hidden264", "rows": 300, "topk": 10, "hidden": 264, "dtype": "bfloat16", "scale": 1.3, "reference_mode": "chunked_general"},
)


def invoke(x, out, scale, jit):
    if jit:
        os.environ[SWITCH] = "1"
    else:
        os.environ.pop(SWITCH, None)
    production.moe_sum_reduce(x, out, scale)
    return out


def route_probe(mode):
    require_cuda()
    x = torch.arange(4 * 2 * 64, device="cuda", dtype=torch.float32).view(4, 2, 64).to(torch.bfloat16) / 100
    out = torch.full((4, 64), 23.0, device="cuda", dtype=torch.bfloat16)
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
            production.moe_sum_reduce(x, out, 1.25)
        except RuntimeError as error:
            assert "forbids compiling" in str(error), str(error)
            assert torch.all(out == 23.0)
            print("ENABLED_FAILURE_PROPAGATED_WITHOUT_AOT_OUTPUT")
            return
        raise AssertionError("Enabled JIT compile failure silently fell back to AOT")
    production.moe_sum_reduce(x, out, 1.25)
    if mode == "invalid":
        raise AssertionError("Invalid switch value was accepted")
    torch.testing.assert_close(out, x.float().sum(dim=1).mul(1.25).to(torch.bfloat16), rtol=0, atol=0)
    if mode in ("unset", "zero"):
        assert "sglang.kernels.ops.moe.moe_sum_reduce" not in sys.modules
    print(f"ROUTE_PROBE_OK {mode}")


def main():
    parser = common_parser("moe_sum_reduce AOT/JIT UT")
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
        finish(args, "language_prefill.sgl_kernel::moe_sum_reduce", started, {"track": "jit", "kind": "aot_source_visible", "new_conversion": True, "cases": clean["cases"], "conversion_evidence": evidence})
        return
    require_cuda()
    assert CASES
    results = []
    for index, case in enumerate(CASES):
        dtype = getattr(torch, case["dtype"])
        torch.manual_seed(250 + index)
        x = torch.randn(case["rows"], case["topk"], case["hidden"], device="cuda", dtype=dtype)
        out_aot = torch.full((case["rows"], case["hidden"]), 23.0, device="cuda", dtype=dtype)
        invoke(x, out_aot, case["scale"], False)
        reference = x.float().sum(dim=1).mul(case["scale"]).to(dtype)
        reference_mode = case.get("reference_mode", "direct_aot")
        aot_reference = out_aot
        if reference_mode == "chunked_general":
            # The original BF16 vector path also has a 16-element tail assumption.
            # Obtain a known-good AOT reference through its general small-token path.
            aot_reference = torch.empty_like(out_aot)
            for start in range(0, case["rows"], 128):
                end = min(start + 128, case["rows"])
                invoke(x[start:end], aot_reference[start:end], case["scale"], False)
        else:
            assert reference_mode == "direct_aot"
        torch.testing.assert_close(aot_reference, reference, rtol=2e-2, atol=2e-2)
        trace = args.trace_dir / f"case_{index}_aot.json" if args.trace_dir else None
        original_route = activation(lambda: invoke(x, out_aot, case["scale"], False), "moe_sum_reduce", trace)
        if args.original_only:
            timing = {"original": measure(lambda: invoke(x, out_aot, case["scale"], False))}
        else:
            out_jit = torch.full_like(out_aot, 19.0)
            invoke(x, out_jit, case["scale"], True)
            torch.testing.assert_close(out_jit, aot_reference, rtol=0, atol=0)
            candidate_trace = args.trace_dir / f"case_{index}_jit.json" if args.trace_dir else None
            candidate_route = activation(lambda: invoke(x, out_jit, case["scale"], True), "moe_sum_reduce", candidate_trace)
            timing = measure_pair(lambda: invoke(x, out_aot, case["scale"], False), lambda: invoke(x, out_jit, case["scale"], True))
            assert_performance(timing)
        result = {**case, "original_activation": original_route, "timing": timing}
        if not args.original_only:
            result["candidate_activation"] = candidate_route
        results.append(result)
    finish(args, "language_prefill.sgl_kernel::moe_sum_reduce", started, {"track": "jit", "kind": "aot_source_visible", "new_conversion": not args.original_only, "cases": results})


if __name__ == "__main__":
    main()
