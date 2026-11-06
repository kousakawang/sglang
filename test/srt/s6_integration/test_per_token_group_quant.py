#!/usr/bin/env python3
"""Production FP8 per-token-group quantization integration for accepted shapes only."""
import importlib
from common import REPO, capture_call, emit, fresh_graph, nondefault_stream, profile_kernels, require_cuda, set_mode
import torch

MODE = "b" if "mode_b" in str(REPO) else "a"
set_mode(MODE)
import sglang  # noqa: F401
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8 as public_quant

implementation = importlib.import_module(
    "sglang.srt.layers.optimization.implementations.per_token_group_quant.implementation"
)
SHAPES = ((8192, 2560), (81920, 640), (8188, 2560), (81880, 640), (8129, 2560), (8144, 2560))


def dequantized(q, scales):
    return (q.float().view(q.shape[0], -1, 128) * scales.float().view(q.shape[0], -1, 1)).flatten(1)


def oracle(q, scales, source):
    expected_scales = source.float().view(source.shape[0], -1, 128).abs().amax(dim=-1).clamp_min(1e-10) / 448.0
    torch.testing.assert_close(dequantized(q, scales), source.float(), rtol=0.12, atol=0.025)
    torch.testing.assert_close(scales, expected_scales, rtol=1e-2, atol=1e-6)


def main():
    require_cuda()
    results = []
    for index, shape in enumerate(SHAPES):
        torch.manual_seed(6300 + index)
        x = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
        set_mode("off")
        baseline_q, baseline_s = public_quant(x, 128)
        oracle(baseline_q, baseline_s, x)
        set_mode(MODE)
        actual_q, actual_s = public_quant(x, 128)
        oracle(actual_q, actual_s, x)
        torch.testing.assert_close(actual_q, baseline_q, rtol=0, atol=0)
        torch.testing.assert_close(actual_s, baseline_s, rtol=0, atol=0)
        assert actual_q.data_ptr() != x.data_ptr() and actual_s.data_ptr() != x.data_ptr()
        streamed = nondefault_stream(lambda: public_quant(x, 128))
        torch.testing.assert_close(streamed[0], baseline_q, rtol=0, atol=0)
        torch.testing.assert_close(streamed[1], baseline_s, rtol=0, atol=0)
        graph, static = capture_call(lambda: public_quant(x, 128))
        def fresh_reference():
            set_mode("off")
            value = public_quant(x, 128)
            set_mode(MODE)
            return value
        freshness = fresh_graph(graph, static, lambda: x.add_(0.015625), fresh_reference)
        names = profile_kernels(lambda: public_quant(x, 128))
        fragment = f"mode_{MODE}_quant_kernel"
        assert any(fragment in name for name in names), names
        results.append({"shape": list(shape), "correctness": "dequant oracle and bitwise original comparison",
                        "graph_freshness": freshness, "nondefault_stream": "passed", "kernels": names})
        del x, baseline_q, baseline_s, actual_q, actual_s, streamed, graph, static
        torch.cuda.empty_cache()

    # Non-null output buffers and an unaccepted row count are original-route misses.
    x = torch.randn(8192, 2560, device="cuda", dtype=torch.bfloat16)
    output_q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    output_s = torch.empty(8192, 20, device="cuda", dtype=torch.float32)
    set_mode("off")
    expected = public_quant(x, 128, output_q=output_q, output_s=output_s)
    set_mode(MODE)
    actual = public_quant(x, 128, output_q=output_q, output_s=output_s)
    assert actual[0] is output_q and actual[1] is output_s
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    small = torch.randn(16, 2560, device="cuda", dtype=torch.bfloat16)
    set_mode("off")
    expected = public_quant(small, 128)
    set_mode(MODE)
    actual = public_quant(small, 128)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)

    original_load = implementation._load
    def fail_load(*args, **kwargs):
        raise RuntimeError("intentional quant build failure")
    implementation._load = fail_load
    set_mode(MODE)
    try:
        public_quant(x, 128)
        raise AssertionError("enabled quant failure was silently hidden")
    except RuntimeError as error:
        assert "intentional quant build failure" in str(error)
    finally:
        implementation._load = original_load
    emit("language_prefill.sglang::per_token_group_quant", results,
         implementation=implementation.__file__, misses="original output-buffer and shape routes",
         enabled_failure_visible=True)


if __name__ == "__main__":
    main()
