#!/usr/bin/env python3
"""Public outplace_fused_experts production integration with naive routing oracle."""
import importlib
from common import REPO, capture_call, emit, fresh_graph, nondefault_stream, profile_kernels, require_cuda, set_mode
import torch

MODE = "b" if "mode_b" in str(REPO) else "a"
set_mode(MODE)
import sglang  # noqa: F401
from sglang.srt.distributed.parallel_state import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import outplace_fused_experts

implementation = importlib.import_module(
    "sglang.srt.layers.optimization.implementations.fused_experts.opt_fused_experts"
)
ROWS = (8192, 8188, 8129) if MODE == "a" else (8192, 8188, 8129, 8144, 8164, 8180)


def dequantize(weight, scales):
    expanded = scales.repeat_interleave(128, dim=-2).repeat_interleave(128, dim=-1)
    return weight.float() * expanded[..., :weight.shape[-2], :weight.shape[-1]]


def oracle(x, w1, w2, w1s, w2s, ids, weights):
    output = torch.zeros(x.shape[0], 2560, dtype=torch.float32, device=x.device)
    for expert in range(64):
        locations = (ids == expert).nonzero()
        if locations.numel() == 0:
            continue
        tokens, slots = locations[:, 0], locations[:, 1]
        selected = x[tokens].float()
        gate_up = selected @ dequantize(w1[expert], w1s[expert]).transpose(0, 1)
        gate, up = gate_up.chunk(2, dim=-1)
        intermediate = torch.nn.functional.silu(gate) * up
        down = intermediate @ dequantize(w2[expert], w2s[expert]).transpose(0, 1)
        output.index_add_(0, tokens, down * weights[tokens, slots].float().unsqueeze(-1))
    return output.to(x.dtype)


def invoke(x, w1, w2, weights, ids, w1s, w2s):
    return outplace_fused_experts(
        x, w1, w2, weights, ids, use_fp8_w8a8=True,
        w1_scale=w1s, w2_scale=w2s, block_shape=[128, 128],
        filter_expert=True, routed_scaling_factor=None, gate_up_interleaved=True,
    )


def main():
    require_cuda()
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    get_parallel().override_permanently(tp_group=None, tp_size=1, tp_rank=0)
    results = []
    for index, rows in enumerate(ROWS):
        torch.manual_seed(6500 + index)
        x = (torch.randn(rows, 2560, device="cuda") * 0.1).to(torch.bfloat16)
        w1 = (torch.randn(64, 1280, 2560, device="cuda") * 0.02).to(torch.float8_e4m3fn)
        w2 = (torch.randn(64, 2560, 640, device="cuda") * 0.02).to(torch.float8_e4m3fn)
        w1s = torch.rand(64, 10, 20, device="cuda").clamp_(0.5, 1.0)
        w2s = torch.rand(64, 20, 5, device="cuda").clamp_(0.5, 1.0)
        ids = torch.rand(rows, 64, device="cuda").topk(10, dim=-1).indices.to(torch.int32)
        weights = torch.rand(rows, 10, device="cuda", dtype=torch.float32)
        weights /= weights.sum(dim=-1, keepdim=True)
        snapshots = tuple(t.clone() for t in (x, w1, w2, w1s, w2s, ids, weights))
        expected = oracle(x, w1, w2, w1s, w2s, ids, weights)
        set_mode("off")
        baseline = invoke(x, w1, w2, weights, ids, w1s, w2s)
        torch.testing.assert_close(baseline, expected, rtol=0.12, atol=0.04)
        set_mode(MODE)
        before = sum(record["calls"] for record in implementation.activation_records())
        actual = invoke(x, w1, w2, weights, ids, w1s, w2s)
        after = sum(record["calls"] for record in implementation.activation_records())
        assert after > before
        torch.testing.assert_close(actual, expected, rtol=0.12, atol=0.04)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.data_ptr() not in {t.data_ptr() for t in (x, w1, w2, w1s, w2s, ids, weights)}
        for tensor, snapshot in zip((x, w1, w2, w1s, w2s, ids, weights), snapshots):
            assert torch.equal(tensor, snapshot)
        streamed = nondefault_stream(lambda: invoke(x, w1, w2, weights, ids, w1s, w2s))
        torch.testing.assert_close(streamed, expected, rtol=0.12, atol=0.04)
        graph, static = capture_call(lambda: invoke(x, w1, w2, weights, ids, w1s, w2s))
        def mutate():
            x.add_(0.015625)
            weights.copy_(torch.rand_like(weights))
            weights.div_(weights.sum(dim=-1, keepdim=True))
            ids.copy_(torch.roll(ids, 1, dims=0))
            w1.view(torch.uint8).copy_(torch.roll(w1.view(torch.uint8), 1, dims=0))
            w2.view(torch.uint8).copy_(torch.roll(w2.view(torch.uint8), 1, dims=0))
            w1s.copy_(torch.roll(w1s, 1, dims=0))
            w2s.copy_(torch.roll(w2s, 1, dims=0))
        def fresh_reference():
            set_mode("off")
            value = invoke(x, w1, w2, weights, ids, w1s, w2s)
            set_mode(MODE)
            return value
        freshness = fresh_graph(graph, static, mutate, fresh_reference, rtol=0.12, atol=0.04)
        names = profile_kernels(lambda: invoke(x, w1, w2, weights, ids, w1s, w2s))
        assert any("fused_moe_kernel" in name for name in names), names
        records = implementation.activation_records()
        assert all(record["route"] == f"mode_{MODE}" for record in records)
        results.append({"rows": rows, "correctness": "naive dequantization/routing oracle and original comparison",
                        "graph_freshness": freshness, "nondefault_stream": "passed",
                        "route_records": records, "triton_kernel_activated": True})
        del x, w1, w2, w1s, w2s, ids, weights, snapshots, expected, baseline, actual, streamed, graph, static
        torch.cuda.empty_cache()

    if MODE == "a":
        # The three inconclusive Mode A shapes stay on the original fused path.
        rows = 8144
        x = (torch.randn(rows, 2560, device="cuda") * 0.1).to(torch.bfloat16)
        w1 = (torch.randn(64, 1280, 2560, device="cuda") * 0.02).to(torch.float8_e4m3fn)
        w2 = (torch.randn(64, 2560, 640, device="cuda") * 0.02).to(torch.float8_e4m3fn)
        w1s = torch.rand(64, 10, 20, device="cuda").clamp_(0.5, 1.0)
        w2s = torch.rand(64, 20, 5, device="cuda").clamp_(0.5, 1.0)
        ids = torch.rand(rows, 64, device="cuda").topk(10, dim=-1).indices.to(torch.int32)
        weights = torch.rand(rows, 10, device="cuda")
        set_mode("off")
        expected = invoke(x, w1, w2, weights, ids, w1s, w2s)
        set_mode("a")
        before = sum(record["calls"] for record in implementation.activation_records())
        actual = invoke(x, w1, w2, weights, ids, w1s, w2s)
        after = sum(record["calls"] for record in implementation.activation_records())
        assert before == after
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        del x, w1, w2, w1s, w2s, ids, weights, expected, actual
        torch.cuda.empty_cache()

    # Recreate a minimal accepted call and prove enabled failures are not hidden.
    rows = ROWS[0]
    x = (torch.randn(rows, 2560, device="cuda") * 0.1).to(torch.bfloat16)
    w1 = (torch.randn(64, 1280, 2560, device="cuda") * 0.02).to(torch.float8_e4m3fn)
    w2 = (torch.randn(64, 2560, 640, device="cuda") * 0.02).to(torch.float8_e4m3fn)
    w1s = torch.rand(64, 10, 20, device="cuda").clamp_(0.5, 1.0)
    w2s = torch.rand(64, 20, 5, device="cuda").clamp_(0.5, 1.0)
    ids = torch.rand(rows, 64, device="cuda").topk(10, dim=-1).indices.to(torch.int32)
    weights = torch.rand(rows, 10, device="cuda")
    original = implementation._fused_moe_kernel_sequence
    def fail_sequence(*args, **kwargs):
        raise RuntimeError("intentional fused route failure")
    implementation._fused_moe_kernel_sequence = fail_sequence
    set_mode(MODE)
    try:
        invoke(x, w1, w2, weights, ids, w1s, w2s)
        raise AssertionError("enabled fused failure was silently hidden")
    except RuntimeError as error:
        assert "intentional fused route failure" in str(error)
    finally:
        implementation._fused_moe_kernel_sequence = original
    emit("language_prefill.sglang::outplace_fused_experts", results,
         implementation=implementation.__file__, mode_a_inconclusive_fallback=(MODE == "a"),
         enabled_failure_visible=True)


if __name__ == "__main__":
    main()
