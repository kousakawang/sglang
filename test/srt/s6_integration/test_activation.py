#!/usr/bin/env python3
"""Production run_activation filtered-SiLU integration for all accepted row counts."""
import importlib
from common import REPO, capture_call, emit, fresh_graph, nondefault_stream, profile_kernels, require_cuda, set_mode
import torch

MODE = "b" if "mode_b" in str(REPO) else "a"
set_mode(MODE)
import sglang  # noqa: F401
from sglang.kernels.ops.activation.activation import run_activation

implementation = importlib.import_module(
    f"sglang.srt.layers.optimization.implementations.activation.mode_{MODE}"
)
POISON = 37.0


def reference(x, expert_ids):
    expected = torch.nn.functional.silu(x[:, :640].float()) * x[:, 640:].float()
    active = expert_ids >= 0
    result = torch.full((x.shape[0], 640), POISON, device=x.device, dtype=x.dtype)
    result[active] = expected[active].to(x.dtype)
    return result, active


def check(actual, x, expert_ids):
    expected, active = reference(x, expert_ids)
    torch.testing.assert_close(actual[active], expected[active], rtol=2e-2, atol=2e-2)
    assert torch.all(actual[~active] == POISON)


def main():
    require_cuda()
    results = []
    for index, rows in enumerate((81920, 81880, 81290, 81440, 81640, 81800)):
        torch.manual_seed(6400 + index)
        x = torch.randn(rows, 1280, device="cuda", dtype=torch.bfloat16)
        expert_ids = torch.arange(rows, device="cuda", dtype=torch.int32) % 64
        expert_ids[::7] = -1
        out = torch.full((rows, 640), POISON, device="cuda", dtype=torch.bfloat16)
        set_mode("off")
        baseline = run_activation("silu", x, out, expert_ids, 1).clone()
        check(baseline, x, expert_ids)
        set_mode(MODE)
        actual = run_activation("silu", x, out, expert_ids, 1)
        assert actual is out
        check(actual, x, expert_ids)
        torch.testing.assert_close(actual, baseline, rtol=2e-2, atol=2e-2)
        streamed = nondefault_stream(lambda: run_activation("silu", x, out, expert_ids, 1))
        check(streamed, x, expert_ids)
        graph, static = capture_call(lambda: run_activation("silu", x, out, expert_ids, 1))
        def mutate():
            x.add_(0.03125)
            expert_ids.copy_(torch.arange(rows, device="cuda", dtype=torch.int32).roll(1) % 64)
            expert_ids[::5] = -1
        def fresh_reference():
            set_mode("off")
            fresh_out = torch.full_like(out, POISON)
            value = run_activation("silu", x, fresh_out, expert_ids, 1)
            set_mode(MODE)
            return value
        freshness = fresh_graph(
            graph, static, mutate, fresh_reference, rtol=2e-2, atol=2e-2,
            compare=lambda got, wanted: (check(got[0], x, expert_ids),
                                         torch.testing.assert_close(got[0], wanted, rtol=2e-2, atol=2e-2)),
        )
        names = profile_kernels(lambda: run_activation("silu", x, out, expert_ids, 1))
        fragment = "flat_kernel" if MODE == "a" else "unified_filtered_silu"
        assert any(fragment in name for name in names), names
        results.append({"rows": rows, "correctness": "active oracle, inactive poison, original comparison",
                        "graph_freshness": freshness, "nondefault_stream": "passed", "kernels": names})
        del x, expert_ids, out, baseline, actual, streamed, graph, static
        torch.cuda.empty_cache()

    # Shape and activation misses use the original custom-op route.
    rows = 81920
    x = torch.randn(rows, 1280, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(rows, device="cuda", dtype=torch.int32) % 64
    out = torch.full((rows, 640), POISON, device="cuda", dtype=torch.bfloat16)
    set_mode("off")
    expected = run_activation("gelu", x, out, ids, 1).clone()
    set_mode(MODE)
    actual = run_activation("gelu", x, out, ids, 1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    original_module = implementation._module
    def fail_module():
        raise RuntimeError("intentional activation build failure")
    implementation._module = fail_module
    try:
        run_activation("silu", x, out, ids, 1)
        raise AssertionError("enabled activation failure was silently hidden")
    except RuntimeError as error:
        assert "intentional activation build failure" in str(error)
    finally:
        implementation._module = original_module
    emit("language_prefill.sglang::_run_activation_filtered_inplace", results,
         implementation=implementation.__file__, miss_fallback="original_custom_op", enabled_failure_visible=True)


if __name__ == "__main__":
    main()
