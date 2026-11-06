#!/usr/bin/env python3
"""Independent FP8 block-wise UT for the complete outplace fused-experts wrapper."""

import time

import torch

from operator_ut_common import activation, common_parser, finish, measure, require_cuda
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import outplace_fused_experts
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

LOCAL_EXPERTS = 64
TOPK = 10
HIDDEN = 2560
INTERMEDIATE = 640
BLOCK = 128
CASES = (
    {"name": "prefill_medium", "rows": 64},
    {"name": "prefill_large", "rows": 257},
)


def dequantize(weight, scales):
    expanded = scales.repeat_interleave(BLOCK, dim=-2).repeat_interleave(BLOCK, dim=-1)
    return weight.float() * expanded[..., : weight.shape[-2], : weight.shape[-1]]


def oracle(x, w1, w2, w1s, w2s, ids, weights):
    w1 = dequantize(w1, w1s)
    w2 = dequantize(w2, w2s)
    output = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float32, device=x.device)
    for token in range(x.shape[0]):
        token_output = torch.zeros(HIDDEN, dtype=torch.float32, device=x.device)
        for slot in range(TOPK):
            expert = int(ids[token, slot])
            gate_up = x[token].float() @ w1[expert].transpose(0, 1)
            gate, up = gate_up.chunk(2)
            intermediate = torch.nn.functional.silu(gate) * up
            down = intermediate @ w2[expert].transpose(0, 1)
            token_output += down * weights[token, slot].float()
        output[token] = token_output
    return output.to(torch.bfloat16)


def main():
    args = common_parser("outplace fused-experts Triton/JIT UT").parse_args()
    started = time.monotonic()
    require_cuda()
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    get_parallel().override_permanently(tp_group=None, tp_size=1, tp_rank=0)
    assert CASES
    results = []
    for index, case in enumerate(CASES):
        torch.manual_seed(230 + index)
        x = torch.randn(case["rows"], HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.1
        w1 = (torch.randn(LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
        w2 = (torch.randn(LOCAL_EXPERTS, HIDDEN, INTERMEDIATE, device="cuda", dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
        w1s = torch.full((LOCAL_EXPERTS, 2 * INTERMEDIATE // BLOCK, HIDDEN // BLOCK), 0.75, device="cuda", dtype=torch.float32)
        w2s = torch.full((LOCAL_EXPERTS, HIDDEN // BLOCK, INTERMEDIATE // BLOCK), 0.75, device="cuda", dtype=torch.float32)
        ids = torch.stack([torch.randperm(LOCAL_EXPERTS, device="cuda")[:TOPK] for _ in range(case["rows"])]).to(torch.int32)
        weights = torch.rand(case["rows"], TOPK, device="cuda", dtype=torch.float32)
        weights = weights / weights.sum(dim=-1, keepdim=True)

        def run():
            return outplace_fused_experts(
                x, w1, w2, weights, ids,
                use_fp8_w8a8=True,
                w1_scale=w1s,
                w2_scale=w2s,
                block_shape=[BLOCK, BLOCK],
                filter_expert=True,
                routed_scaling_factor=1.0,
            )

        actual = run()
        expected = oracle(x, w1, w2, w1s, w2s, ids, weights)
        torch.testing.assert_close(actual, expected, rtol=0.12, atol=0.04)
        trace = args.trace_dir / f"case_{index}.json" if args.trace_dir else None
        route = activation(run, "fused_moe_kernel", trace)
        timing = measure(run)
        results.append({**case, "local_experts": LOCAL_EXPERTS, "topk": TOPK, "hidden": HIDDEN, "intermediate": INTERMEDIATE, "block": BLOCK, "activation": route, "original": timing})
        del w1, w2, w1s, w2s, actual, expected
        torch.cuda.empty_cache()
    finish(args, "language_prefill.sglang::outplace_fused_experts", started, {"track": "jit", "kind": "triton", "new_conversion": False, "cases": results})


if __name__ == "__main__":
    main()
