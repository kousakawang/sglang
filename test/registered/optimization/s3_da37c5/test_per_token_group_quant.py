#!/usr/bin/env python3
"""Independent UT for the existing source-built per-token-group FP8 quantizer."""

import time

import torch

from operator_ut_common import activation, common_parser, finish, measure, require_cuda
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

CASES = (
    {"name": "moe_input", "rows": 795, "width": 2560, "fused_silu": False},
    {"name": "moe_intermediate", "rows": 2048, "width": 1280, "fused_silu": True},
)
GROUP_SIZE = 128


def main():
    args = common_parser("per_token_group_quant JIT UT").parse_args()
    started = time.monotonic()
    require_cuda()
    assert CASES
    results = []
    for index, case in enumerate(CASES):
        torch.manual_seed(200 + index)
        x = torch.randn(case["rows"], case["width"], device="cuda", dtype=torch.bfloat16)

        def run():
            return sglang_per_token_group_quant_fp8(x, GROUP_SIZE, fuse_silu_and_mul=case["fused_silu"])

        q, scales = run()
        if case["fused_silu"]:
            gate, up = x.float().chunk(2, dim=-1)
            source = torch.nn.functional.silu(gate) * up
        else:
            source = x.float()
        dequantized = q.float().view(q.shape[0], -1, GROUP_SIZE) * scales.view(q.shape[0], -1, 1)
        torch.testing.assert_close(dequantized.flatten(1), source, rtol=0.12, atol=0.025)
        expected_scales = source.view(source.shape[0], -1, GROUP_SIZE).abs().amax(dim=-1).clamp_min(1e-10) / 448.0
        torch.testing.assert_close(scales, expected_scales, rtol=1e-2, atol=1e-6)
        trace = args.trace_dir / f"case_{index}.json" if args.trace_dir else None
        route = activation(run, "per_token_group_quant", trace)
        timing = measure(run)
        results.append({**case, "group_size": GROUP_SIZE, "activation": route, "original": timing})
    finish(args, "language_prefill.sglang::per_token_group_quant", started, {"track": "jit", "kind": "jit", "new_conversion": False, "cases": results})


if __name__ == "__main__":
    main()
