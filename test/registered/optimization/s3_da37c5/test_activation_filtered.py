#!/usr/bin/env python3
"""Independent UT for the existing source-built filtered activation/mul kernel."""

import time

import torch

from operator_ut_common import activation, common_parser, finish, measure, require_cuda
from sglang.kernels.ops.activation.activation import _run_activation_filtered_inplace

CASES = (
    {"name": "prefill_medium", "rows": 2048, "width": 1280, "expert_step": 16},
    {"name": "prefill_large", "rows": 8192, "width": 1280, "expert_step": 16},
)


def main():
    args = common_parser("filtered activation JIT UT").parse_args()
    started = time.monotonic()
    require_cuda()
    assert CASES
    results = []
    for index, case in enumerate(CASES):
        torch.manual_seed(210 + index)
        x = torch.randn(case["rows"], case["width"], device="cuda", dtype=torch.bfloat16)
        expert_ids = torch.arange((case["rows"] + case["expert_step"] - 1) // case["expert_step"], device="cuda", dtype=torch.int32) % 64
        expert_ids[::7] = -1
        poison = 37.0
        out = torch.full((case["rows"], case["width"] // 2), poison, device="cuda", dtype=torch.bfloat16)

        def run():
            _run_activation_filtered_inplace("silu", x, out, expert_ids, case["expert_step"])

        out.fill_(poison)
        run()
        expected = torch.nn.functional.silu(x[:, : case["width"] // 2].float()) * x[:, case["width"] // 2 :].float()
        active = expert_ids[torch.arange(case["rows"], device="cuda") // case["expert_step"]] >= 0
        torch.testing.assert_close(out[active], expected[active].to(torch.bfloat16), rtol=2e-2, atol=2e-2)
        assert torch.all(out[~active] == poison)
        trace = args.trace_dir / f"case_{index}.json" if args.trace_dir else None
        route = activation(run, "act_and_mul_kernel", trace)
        timing = measure(run)
        results.append({**case, "activation": route, "original": timing})
    finish(args, "language_prefill.sglang::_run_activation_filtered_inplace", started, {"track": "jit", "kind": "jit", "new_conversion": False, "cases": results})


if __name__ == "__main__":
    main()
