from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

from cuda_case_harness import export_activation_trace, measure_alternating, write_result
from sglang.kernels.ops.elementwise.hc_combine import hc_combine

HC_COUNT = 4
HIDDEN = 2560


def reference(block, residual, normed, inject):
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        gate = 2 * torch.sigmoid(F.linear(normed.float(), inject.float()) / HC_COUNT)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    result = residual.float().view(-1, HC_COUNT, HIDDEN) + block.float().unsqueeze(1) * gate.unsqueeze(-1)
    return result.flatten(1).to(residual.dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("This production-signature UT requires an SM90 CUDA GPU")
    torch.manual_seed(180)
    results = []
    for case_name, rows, explicit_out in [("extend_8133", 8133, False), ("extend_256_preallocated", 256, True)]:
        block = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.1
        residual = torch.randn(rows, HC_COUNT * HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.1
        normed = torch.randn_like(residual) * 0.1
        inject = torch.randn(HC_COUNT, HC_COUNT * HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.02
        out = torch.empty_like(residual) if explicit_out else None

        def call():
            return hc_combine(block, residual, normed, inject, HC_COUNT, HIDDEN, out=out)

        actual = call()
        expected = reference(block, residual, normed, inject)
        if explicit_out and actual.data_ptr() != out.data_ptr():
            raise AssertionError("preallocated output was not returned")
        max_abs = (actual.float() - expected.float()).abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.01)
        trace_path = args.trace_dir / f"s2-prefill-07-{case_name}.json"
        kernels = export_activation_trace(call, trace_path)
        if not any("hc_combine_kernel" in kernel and "2560" in kernel for kernel in kernels):
            raise AssertionError(f"expected native hc_combine_kernel, observed {kernels}")
        timing = measure_alternating({"existing_native_jit": call})
        results.append({
            "case": case_name, "rows": rows, "hc_count": HC_COUNT, "hidden_size": HIDDEN,
            "dtype": "bfloat16", "explicit_out": explicit_out, "max_abs_error": max_abs,
            "rtol": 0.02, "atol": 0.01, "observed_cuda_kernels": kernels,
            "timing": timing, "status": "passed",
        })
        print(f"PASS s2-prefill-07 {case_name} max_abs={max_abs:.6g} median_ms={timing['median_ms']['existing_native_jit']:.6f}", flush=True)
    write_result(args.output, {"candidate_id": "s2-prefill-07", "kind": "jit", "track": "jit", "conversion": False, "cases": results, "status": "passed"})


if __name__ == "__main__":
    main()
