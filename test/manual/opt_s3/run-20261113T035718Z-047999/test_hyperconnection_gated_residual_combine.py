#!/usr/bin/env python3
"""S3 independent UT for hyperconnection.gated_residual_combine.bf16.sigmoid.fp32acc.

Production entry: GatedResidual.combine -> hc_combine for the observed 8192-row
BF16 prefill case (HC=4, H=2560). The original implementation is already a
source-visible JIT CUDA kernel; this UT does not claim a new AOT conversion.
It checks allocating and caller-owned explicit-output forms, no input mutation,
and the same fp64 oracle/tolerances as the original kernel test.
"""
from __future__ import annotations

import argparse
import inspect

import torch
import torch.nn.functional as F

from cuda_case_harness import measure_alternating, timing_cli, write_result
from sglang.kernels.ops.elementwise import hc_combine as hc_module
from sglang.kernels.ops.elementwise.hc_combine import hc_combine

OPERATOR_ID = "hyperconnection.gated_residual_combine.bf16.sigmoid.fp32acc"
TRACK = "jit"
KIND = "jit"
CASE_ID = "s2_m8192_hc4_h2560_allocating_and_explicit_out"
RTOL = 1e-2
ATOL = 5e-3
HC = 4
H = 2560


def reference(block_output, residual, normed_residual, inject_weight):
    r = residual.double().unflatten(-1, (HC, H))
    gates = 2 * torch.sigmoid(
        F.linear(normed_residual.double(), inject_weight.double()) / HC
    )
    injection = block_output.double().unsqueeze(-2) * gates.unsqueeze(-1)
    return (r + injection).flatten(-2).to(torch.bfloat16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    timing_cli(parser)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(0)  # Preserve the original hc_combine test distribution.
    rows = 8192
    block_output = torch.randn(rows, H, dtype=torch.bfloat16, device="cuda")
    residual = torch.randn(rows, HC * H, dtype=torch.bfloat16, device="cuda")
    normed_residual = torch.randn(rows, HC * H, dtype=torch.bfloat16, device="cuda")
    inject_weight = torch.randn(HC, HC * H, dtype=torch.bfloat16, device="cuda") * 0.02
    snapshots = [t.clone() for t in (block_output, residual, normed_residual, inject_weight)]

    def production_call():
        return hc_combine(block_output, residual, normed_residual, inject_weight, HC, H)

    output = production_call()
    torch.cuda.synchronize()
    assert output.shape == residual.shape and output.dtype == residual.dtype
    assert all(output.data_ptr() != t.data_ptr() for t in (block_output, residual, normed_residual, inject_weight))
    for tensor, before in zip((block_output, residual, normed_residual, inject_weight), snapshots):
        assert torch.equal(tensor, before)

    selected = torch.tensor([0, 1, 31, 1024, 4096, 8191], device="cuda")
    expected = reference(
        block_output.index_select(0, selected),
        residual.index_select(0, selected),
        normed_residual.index_select(0, selected),
        inject_weight,
    )
    torch.testing.assert_close(output.index_select(0, selected), expected, rtol=RTOL, atol=ATOL)

    explicit = torch.empty_like(residual)
    returned = hc_combine(
        block_output, residual, normed_residual, inject_weight, HC, H, out=explicit
    )
    torch.cuda.synchronize()
    assert returned.data_ptr() == explicit.data_ptr()
    torch.testing.assert_close(explicit.index_select(0, selected), expected, rtol=RTOL, atol=ATOL)
    for tensor, before in zip((block_output, residual, normed_residual, inject_weight), snapshots):
        assert torch.equal(tensor, before)

    timing = measure_alternating(
        {"original_source_jit": production_call},
        warmup=args.warmup,
        iterations=args.iterations,
        rounds=args.rounds,
    )
    median_us = timing["median_ms"]["original_source_jit"] * 1000.0
    result = {
        "operator_id": OPERATOR_ID,
        "kind": KIND,
        "track": TRACK,
        "case_id": CASE_ID,
        "signature": "m=8192,hc=4,h=2560,dtype=bf16,gate=2sigmoid(dot/hc),acc=fp32",
        "production_entry": "GatedResidual.combine -> hc_combine",
        "implementation_file": inspect.getfile(hc_module),
        "output_mode": "allocating and explicit_output; production prefill uses allocating",
        "output_ownership": "caller",
        "aliases": ["explicit-output return aliases the supplied out tensor only"],
        "mutations": ["explicit out is overwritten; all inputs remain unchanged"],
        "downstream_uses": ["retained BF16 residual", "optional next HyperConnection normalization"],
        "compiled_context": "Eager JIT call selected by GatedResidual.combine; _combine_compute torch.compile is the non-JIT fallback",
        "correctness": {"status": "passed", "oracle": "original fp64 eager formula on six rows", "rtol": RTOL, "atol": ATOL},
        "timing": timing,
    }
    print(f"CASE {CASE_ID}: correctness=PASS original_source_jit={median_us:.3f} us")
    print(f"PASS {OPERATOR_ID} track={TRACK}; new conversions=0")
    if args.output:
        write_result(args.output, result)


if __name__ == "__main__":
    main()
