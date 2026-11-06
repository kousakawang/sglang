#!/usr/bin/env python3
"""Independent UT for Qwen's torch.compile mean/mul/sigmoid/view mix tail."""

import time

import torch
import torch.nn.functional as F

from operator_ut_common import activation, common_parser, finish, measure, require_cuda
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

HC = 4
HIDDEN = 2560
LOW_RANK = 320
CASES = (
    {"name": "prefill_medium", "rows": 64},
    {"name": "prefill_large", "rows": 257},
)


def eager_tail(weight, normed):
    weight = torch.sigmoid(weight).unflatten(-1, (HC, HIDDEN))
    return (weight * normed.unflatten(-1, (HC, HIDDEN))).mean(dim=-2)


compiled_tail = torch.compile(eager_tail)


def main():
    args = common_parser("hyperconnection mix-tail Triton UT").parse_args()
    started = time.monotonic()
    require_cuda()
    assert CASES
    results = []
    for index, case in enumerate(CASES):
        torch.manual_seed(220 + index)
        normed = torch.randn(case["rows"], HC * HIDDEN, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(case["rows"], HC * HIDDEN, device="cuda", dtype=torch.bfloat16)

        def run():
            return compiled_tail(weight, normed)

        actual = run()
        expected = eager_tail(weight, normed)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        trace = args.trace_dir / f"case_{index}.json" if args.trace_dir else None
        route = activation(run, "triton_poi_fused_mean_mul_sigmoid_view", trace)
        timing = measure(run)
        results.append({**case, "hc": HC, "hidden": HIDDEN, "activation": route, "original": timing})

    # Activate the real Qwen production wrapper, not only the extracted tail.
    torch.manual_seed(229)
    layer = GatedResidual(HyperConnectionConfig(hc_count=HC, hidden_size=HIDDEN, hc_lowrank=LOW_RANK, params_dtype=torch.bfloat16, hc_per_branch_norm=True), use_combine=False).cuda()
    hyper = torch.randn(64, HC * HIDDEN, device="cuda", dtype=torch.bfloat16)
    normalized = torch.randn_like(hyper)
    production_out, _ = layer.mix(hyper, normalized_input=normalized)
    production_expected = F.linear(F.silu(F.linear(normalized, layer.input_mix_weight_down.weight) / HC), layer.input_mix_weight_up.weight)
    production_expected = eager_tail(production_expected, normalized)
    torch.testing.assert_close(production_out, production_expected, rtol=3e-2, atol=3e-2)
    production_trace = args.trace_dir / "production_mix.json" if args.trace_dir else None
    production_route = activation(lambda: layer.mix(hyper, normalized_input=normalized), "triton_poi_fused_mean_mul_sigmoid_view", production_trace)
    finish(args, "language_prefill.triton_poi_fused_mean_mul_sigmoid_view_1", started, {"track": "jit", "kind": "triton", "new_conversion": False, "cases": results, "production_activation": production_route})


if __name__ == "__main__":
    main()
