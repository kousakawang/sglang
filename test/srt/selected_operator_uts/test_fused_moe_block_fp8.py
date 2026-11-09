from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn.functional as F

from cuda_case_harness import export_activation_trace, measure_alternating, write_result
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import outplace_fused_experts
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.layer_ut_utils import init_single_process_dist

EXPERTS = 128
HIDDEN = 2560
INTERMEDIATE = 640
TOPK = 10
BLOCK = 128


def quant_weight(weight):
    experts, n, k = weight.shape
    blocks = weight.view(experts, n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    scale = blocks.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-6) / 448.0
    quantized = (blocks / scale).clamp(-448, 448).view(experts, n, k).to(torch.float8_e4m3fn)
    return quantized, scale.squeeze(-1).squeeze(2)


def dequant_weight(quantized, scale):
    e, n, k = quantized.shape
    value = quantized.float().view(e, n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    return (value * scale[:, :, None, :, None]).view(e, n, k).to(torch.bfloat16)


def quant_activation(value):
    rows, width = value.shape
    blocks = value.float().view(rows, width // BLOCK, BLOCK)
    scale = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
    quantized = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (quantized.float() * scale).view(rows, width).to(torch.bfloat16)


def reference(x, w1, s1, w2, s2, topk_weights, topk_ids):
    rows = x.shape[0]
    routed = torch.zeros(rows, TOPK, HIDDEN, device=x.device, dtype=torch.bfloat16)
    for expert in range(EXPERTS):
        locations = (topk_ids == expert).nonzero(as_tuple=False)
        if not locations.numel():
            continue
        token_rows, slots = locations[:, 0], locations[:, 1]
        activation = quant_activation(x[token_rows])
        weight1 = dequant_weight(w1[expert:expert + 1], s1[expert:expert + 1])[0]
        gate_up = F.linear(activation, weight1)
        gate, up = gate_up[:, :INTERMEDIATE], gate_up[:, INTERMEDIATE:]
        intermediate = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        intermediate = quant_activation(intermediate)
        weight2 = dequant_weight(w2[expert:expert + 1], s2[expert:expert + 1])[0]
        routed[token_rows, slots] = F.linear(intermediate, weight2)
    return (routed.float() * topk_weights[:, :, None]).sum(dim=1).to(torch.bfloat16)


def make_weights():
    w1 = torch.empty(EXPERTS, 2 * INTERMEDIATE, HIDDEN, device="cuda", dtype=torch.float8_e4m3fn)
    w2 = torch.empty(EXPERTS, HIDDEN, INTERMEDIATE, device="cuda", dtype=torch.float8_e4m3fn)
    s1 = torch.empty(EXPERTS, 2 * INTERMEDIATE // BLOCK, HIDDEN // BLOCK, device="cuda", dtype=torch.float32)
    s2 = torch.empty(EXPERTS, HIDDEN // BLOCK, INTERMEDIATE // BLOCK, device="cuda", dtype=torch.float32)
    for expert in range(EXPERTS):
        q, s = quant_weight(torch.randn(1, 2 * INTERMEDIATE, HIDDEN, device="cuda") * 0.02)
        w1[expert], s1[expert] = q[0], s[0]
        q, s = quant_weight(torch.randn(1, HIDDEN, INTERMEDIATE, device="cuda") * 0.02)
        w2[expert], s2[expert] = q[0], s[0]
    return w1, s1, w2, s2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        raise RuntimeError("This production-signature UT requires an SM90 CUDA GPU")
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    init_single_process_dist(master_port=29641)
    torch.manual_seed(180)
    w1, s1, w2, s2 = make_weights()
    results = []
    for case_name, rows in [("production_dims_small", 64), ("extend_8133", 8133)]:
        x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.05
        topk_weights = torch.rand(rows, TOPK, device="cuda")
        topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)
        topk_ids = torch.stack([torch.randperm(EXPERTS, device="cuda")[:TOPK] for _ in range(rows)]).int()

        def call():
            return outplace_fused_experts(
                x, w1, w2, topk_weights, topk_ids,
                use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[BLOCK, BLOCK],
            )

        actual = call()
        expected = reference(x, w1, s1, w2, s2, topk_weights, topk_ids)
        difference = actual.float() - expected.float()
        max_abs = difference.abs().max().item()
        relative_l2 = (difference.norm() / expected.float().norm().clamp(min=1e-12)).item()
        if relative_l2 >= 0.02:
            raise AssertionError(f"relative L2 error too large: {relative_l2}")
        torch.testing.assert_close(actual, expected, rtol=0.1, atol=0.0002)
        trace_path = args.trace_dir / f"s2-prefill-01-{case_name}.json"
        kernels = export_activation_trace(call, trace_path)
        if "fused_moe_kernel" not in kernels:
            raise AssertionError(f"expected Triton fused_moe_kernel, observed {kernels}")
        timing = measure_alternating({"existing_triton_jit": call})
        results.append({
            "case": case_name, "rows": rows, "experts": EXPERTS, "hidden": HIDDEN,
            "intermediate": INTERMEDIATE, "topk": TOPK, "block_shape": [BLOCK, BLOCK],
            "weight_dtype": "float8_e4m3fn", "activation_dtype": "bfloat16",
            "max_abs_error": max_abs, "relative_l2_error": relative_l2,
            "rtol": 0.1, "atol": 0.0002, "observed_cuda_kernels": kernels,
            "timing": timing, "status": "passed",
        })
        print(f"PASS s2-prefill-01 {case_name} max_abs={max_abs:.6g} rel_l2={relative_l2:.6g} median_ms={timing['median_ms']['existing_triton_jit']:.6f}", flush=True)
        del x, topk_weights, topk_ids, actual, expected
    write_result(args.output, {"candidate_id": "s2-prefill-01", "kind": "triton", "track": "jit", "conversion": False, "cases": results, "status": "passed"})


if __name__ == "__main__":
    main()
