#!/usr/bin/env python3
"""Independent production-shape UT for language_prefill.aten::mm (closed AOT)."""

import time

import torch

from operator_ut_common import activation, common_parser, finish, measure, require_cuda

CASES = (
    {"name": "hc_down_prefill", "m": 795, "k": 2560, "n": 320},
    {"name": "hc_up_prefill", "m": 795, "k": 320, "n": 10240},
    {"name": "qwen_projection_prefill", "m": 257, "k": 2560, "n": 10240},
)


def main():
    args = common_parser("aten::mm closed-AOT UT").parse_args()
    started = time.monotonic()
    require_cuda()
    assert CASES
    results = []
    for index, case in enumerate(CASES):
        torch.manual_seed(180 + index)
        a = torch.randn(case["m"], case["k"], device="cuda", dtype=torch.bfloat16)
        b = torch.randn(case["k"], case["n"], device="cuda", dtype=torch.bfloat16) * 0.03
        out = torch.mm(a, b)
        reference = torch.mm(a.float(), b.float()).to(torch.bfloat16)
        torch.testing.assert_close(out, reference, rtol=2e-2, atol=2e-2)
        trace = args.trace_dir / f"case_{index}.json" if args.trace_dir else None
        route = activation(lambda: torch.mm(a, b), "nvjet_", trace)
        timing = measure(lambda: torch.mm(a, b))
        results.append({**case, "correctness": "bf16 mm versus fp32 oracle", "activation": route, "original": timing})
    finish(args, "language_prefill.aten::mm", started, {"track": "closed_aot", "kind": "aot", "cases": results})


if __name__ == "__main__":
    main()
