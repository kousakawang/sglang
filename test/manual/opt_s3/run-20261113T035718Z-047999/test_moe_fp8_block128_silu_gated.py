#!/usr/bin/env python3
"""S3 independent UT for moe.fp8_e4m3_block128x128.bf16_io.silu_gated.no_bias.fp32acc.

Production entry: outplace_fused_experts, reached through Fp8MoEMethod.apply and
Triton MoE dispatch. Exact observed TP4/EP4 local shapes are retained:
M=8180, K=2560, 128 local FP8 experts, gate-up N=1280, down N=640, top-k=10,
weight scales [128,10,20] and [128,20,5]. Nonlocal routes use -1 and are
filtered. The Triton source is the original baseline, not a new conversion.
Values and routing are deterministic synthetic inputs anchored to those real
signatures; S4 must capture the production routing profile separately.
"""
from __future__ import annotations

import argparse
import inspect

import torch
import torch.nn.functional as F

from cuda_case_harness import measure_alternating, timing_cli, write_result
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as fused_module
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import outplace_fused_experts
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

OPERATOR_ID = "moe.fp8_e4m3_block128x128.bf16_io.silu_gated.no_bias.fp32acc"
TRACK = "jit"
KIND = "triton"
CASE_ID = "s2_m8180_e128_k2560_gate1280_down640_topk10_ep_local_filter"
RTOL = 1e-1  # Original fused-MoE BF16 test tolerance.
ATOL = 1e-2
M = 8180
E = 128
K = 2560
GATE_UP = 1280
DOWN = 640
TOPK = 10
BLOCK = 128


def dequant_activation(x):
    q, scale = sglang_per_token_group_quant_fp8(x.contiguous(), BLOCK)
    return q.float() * scale.repeat_interleave(BLOCK, dim=-1)


def dequant_weight(weight, scale):
    expanded = scale.repeat_interleave(BLOCK, dim=0).repeat_interleave(BLOCK, dim=1)
    return weight.float() * expanded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    timing_cli(parser)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    # Standalone single-process UT: symmetric allocation is disabled, but the
    # production wrapper still resolves tp_group before entering that no-op context.
    get_parallel().override_permanently(tp_group=None)

    torch.manual_seed(180)
    device = torch.device("cuda")
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    w1 = (torch.randn(E, GATE_UP, K, dtype=torch.bfloat16, device=device) * 0.02).to(torch.float8_e4m3fn)
    w2 = (torch.randn(E, K, DOWN, dtype=torch.bfloat16, device=device) * 0.02).to(torch.float8_e4m3fn)
    w1_scale = torch.empty(E, GATE_UP // BLOCK, K // BLOCK, dtype=torch.float32, device=device).uniform_(0.5, 1.5)
    w2_scale = torch.empty(E, K // BLOCK, DOWN // BLOCK, dtype=torch.float32, device=device).uniform_(0.5, 1.5)
    router_logits = torch.randn(M, 512, dtype=torch.float32, device=device)
    selected_weights, global_ids = torch.topk(router_logits, TOPK, dim=-1)
    topk_weights = torch.softmax(selected_weights, dim=-1, dtype=torch.float32)
    topk_ids = torch.where(global_ids < E, global_ids, -1)
    del router_logits, selected_weights, global_ids

    hidden_before = hidden.clone()
    w1_before = w1.clone()
    w2_before = w2.clone()
    weights_before = topk_weights.clone()
    ids_before = topk_ids.clone()

    def production_call():
        return outplace_fused_experts(
            hidden,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            use_fp8_w8a8=True,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            block_shape=[BLOCK, BLOCK],
            no_combine=False,
            filter_expert=True,
            gate_up_interleaved=True,
            fuse_swiglu_interleaved=False,
        )

    output = production_call()
    torch.cuda.synchronize()
    assert output.shape == hidden.shape and output.dtype == torch.bfloat16
    assert output.data_ptr() != hidden.data_ptr()
    assert torch.isfinite(output.float()).all().item()
    assert torch.equal(hidden, hidden_before)
    assert torch.equal(w1, w1_before) and torch.equal(w2, w2_before)
    assert torch.equal(topk_weights, weights_before) and torch.equal(topk_ids, ids_before)

    # Independent block-dequantization and two-GEMM oracle on six rows. It uses
    # the production quantizer only to reproduce the dynamic-FP8 input contract.
    for row_index in (0, 1, 17, 1023, 4096, 8179):
        expected = torch.zeros(1, K, dtype=torch.float32, device=device)
        a1 = dequant_activation(hidden[row_index : row_index + 1])
        for route in range(TOPK):
            expert = int(topk_ids[row_index, route].item())
            if expert < 0:
                continue
            gate_up = (a1 @ dequant_weight(w1[expert], w1_scale[expert]).T).to(torch.bfloat16)
            gate, up = gate_up.chunk(2, dim=-1)
            activated = F.silu(gate) * up
            a2 = dequant_activation(activated)
            down = a2 @ dequant_weight(w2[expert], w2_scale[expert]).T
            down = (down * topk_weights[row_index, route]).to(torch.bfloat16)
            expected += down.float()
        torch.testing.assert_close(
            output[row_index : row_index + 1],
            expected.to(torch.bfloat16),
            rtol=RTOL,
            atol=ATOL,
        )

    timing = measure_alternating(
        {"original_triton": production_call},
        warmup=args.warmup,
        iterations=args.iterations,
        rounds=args.rounds,
    )
    median_us = timing["median_ms"]["original_triton"] * 1000.0
    result = {
        "operator_id": OPERATOR_ID,
        "kind": KIND,
        "track": TRACK,
        "case_id": CASE_ID,
        "signature": "m=8180,e_local=128,k=2560,gate_up=1280,down=640,topk=10,w_fp8_e4m3,block=128x128,bf16_io,filter=-1",
        "production_entry": "Fp8MoEMethod.apply -> Triton dispatch -> outplace_fused_experts",
        "implementation_file": inspect.getfile(fused_module),
        "output_mode": "allocating",
        "output_ownership": "caller",
        "aliases": [],
        "mutations": [],
        "downstream_uses": ["standard MoE combine", "subsequent TP reduction/finalization"],
        "compiled_context": "Registered outplace custom op with fake shape rule; eager UT preserves the production op boundary, CUDA Graph validation is deferred to S4",
        "input_provenance": "deterministic synthetic values/routing anchored to S2 observed production shapes; not a captured production TopK profile",
        "correctness": {"status": "passed", "oracle": "independent block-dequantized fp32 two-GEMM MoE on six rows", "rtol": RTOL, "atol": ATOL},
        "timing": timing,
    }
    print(f"CASE {CASE_ID}: correctness=PASS original_triton={median_us:.3f} us")
    print(f"PASS {OPERATOR_ID} track={TRACK}; new conversions=0")
    if args.output:
        write_result(args.output, result)


if __name__ == "__main__":
    main()
