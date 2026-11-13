#!/usr/bin/env python3
"""S3 independent UT for gemm.bf16.no_bias.none.nt.fp32acc.

Production entry: UnquantizedLinearMethod.apply(layer, x, bias=None), which
uses the closed cuBLAS/cuBLASLt F.linear core on this CUDA backend. The observed
case is M=8180, K=160, N=2560 with BF16 NT operands. The allocating return is
owned by the caller; inputs are neither aliased nor mutated. Downstream uses
include dense projections and HyperConnection compiled regions. This UT invokes
the immediate production method, not a standalone replacement for Model.forward.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from cuda_case_harness import measure_alternating, timing_cli, write_result
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

OPERATOR_ID = "gemm.bf16.no_bias.none.nt.fp32acc"
TRACK = "closed_aot"
KIND = "aot"
CASE_ID = "s2_m8180_k160_n2560_unquantized_linear"
RTOL = 2e-2
ATOL = 2e-2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    timing_cli(parser)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(180)
    device = torch.device("cuda")
    m, k, n = 8180, 160, 2560
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.nn.Parameter(
        torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02,
        requires_grad=False,
    )
    layer = SimpleNamespace(weight=weight)
    method = UnquantizedLinearMethod()
    x_before = x.clone()
    weight_before = weight.detach().clone()

    def production_call() -> torch.Tensor:
        return method.apply(layer, x, None)

    output = production_call()
    torch.cuda.synchronize()
    assert output.shape == (m, n) and output.dtype == torch.bfloat16
    assert output.data_ptr() != x.data_ptr() and output.data_ptr() != weight.data_ptr()
    assert torch.isfinite(output.float()).all().item()
    assert torch.equal(x, x_before) and torch.equal(weight, weight_before)

    # Independent fp32 GEMM oracle on deterministic real-case rows. The complete
    # allocating production call above is retained; only oracle cost is bounded.
    rows = torch.tensor([0, 1, 17, 1023, 4096, 8179], device=device)
    expected = F.linear(x.index_select(0, rows).float(), weight.detach().float())
    actual = output.index_select(0, rows).float()
    torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)

    timing = measure_alternating(
        {"original_closed_aot": production_call},
        warmup=args.warmup,
        iterations=args.iterations,
        rounds=args.rounds,
    )
    median_us = timing["median_ms"]["original_closed_aot"] * 1000.0
    result = {
        "operator_id": OPERATOR_ID,
        "kind": KIND,
        "track": TRACK,
        "case_id": CASE_ID,
        "signature": "m=8180,k=160,n=2560,input=bf16,weight=bf16,layout=nt,bias=none,acc=fp32",
        "production_entry": "UnquantizedLinearMethod.apply",
        "implementation_file": inspect.getfile(UnquantizedLinearMethod),
        "output_mode": "allocating",
        "output_ownership": "caller",
        "aliases": [],
        "mutations": [],
        "downstream_uses": ["dense projection consumer", "HyperConnection compiled region"],
        "compiled_context": "F.linear is also called inside GatedResidual._mix_compute torch.compile; this UT covers the immediate production method in eager mode",
        "correctness": {"status": "passed", "oracle": "independent fp32 F.linear on six rows", "rtol": RTOL, "atol": ATOL},
        "timing": timing,
    }
    print(f"CASE {CASE_ID}: correctness=PASS original_closed_aot={median_us:.3f} us")
    print(f"PASS {OPERATOR_ID} track={TRACK}")
    if args.output:
        write_result(args.output, result)


if __name__ == "__main__":
    main()
