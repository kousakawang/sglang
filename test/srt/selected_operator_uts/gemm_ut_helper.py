"""Shared harness for one-file, one-kernel closed-source GEMM UTs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from cuda_case_harness import export_activation_trace, measure_alternating, write_result


def run_gemm_cases(*, candidate_id: str, expected_kernel: str, cases: list[dict]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("This production-signature UT requires an SM90 CUDA GPU")
    torch.manual_seed(180)
    results = []
    for case in cases:
        name, m, k, n = case["name"], case["m"], case["k"], case["n"]
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.05
        weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05

        def call():
            return F.linear(x, weight)

        actual = call()
        # Independent same-layout FP32 oracle; TF32 is explicitly disabled.
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            expected = F.linear(x.float(), weight.float())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        max_abs = (actual.float() - expected).abs().max().item()
        torch.testing.assert_close(actual.float(), expected, rtol=0.03, atol=0.08)
        trace_path = args.trace_dir / f"{candidate_id}-{name}.json"
        kernels = export_activation_trace(call, trace_path)
        matching = [kernel for kernel in kernels if kernel == expected_kernel]
        if len(matching) != 1:
            raise AssertionError(f"{name}: expected {expected_kernel}, observed {kernels}")
        timing = measure_alternating({"original_closed_aot": call})
        row = {
            "case": name,
            "shape_m_k_n": [m, k, n],
            "dtype": "bfloat16",
            "interface": "torch.nn.functional.linear(input[M,K], weight[N,K])",
            "oracle": "FP32 F.linear with TF32 disabled",
            "rtol": 0.03,
            "atol": 0.08,
            "max_abs_error": max_abs,
            "expected_kernel": expected_kernel,
            "observed_cuda_kernels": kernels,
            "timing": timing,
            "status": "passed",
        }
        results.append(row)
        print(
            f"PASS {candidate_id} {name} M={m} K={k} N={n} "
            f"max_abs={max_abs:.6g} median_ms={timing['median_ms']['original_closed_aot']:.6f} "
            f"kernel={expected_kernel}",
            flush=True,
        )
        del x, weight, actual, expected
    write_result(
        args.output,
        {
            "candidate_id": candidate_id,
            "track": "closed_aot",
            "kind": "aot",
            "conversion": False,
            "cases": results,
            "status": "passed",
        },
    )
