#!/usr/bin/env python3
"""Production tuple-returning MoE alignment integration for all six accepted rows."""
import importlib
import os
from common import REPO, capture_call, emit, fresh_graph, nondefault_stream, profile_kernels, require_cuda, set_mode
import torch

MODE = "b" if "mode_b" in str(REPO) else "a"
set_mode(MODE)
import sglang  # noqa: F401
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

implementation = importlib.import_module(
    f"sglang.srt.layers.optimization.implementations.moe_align_block_size.mode_{MODE}"
)


def check_outputs(ids, outputs):
    sorted_ids, expert_ids, post_pad = outputs
    flat = ids.flatten()
    counts = torch.bincount(flat + 1, minlength=65)
    padded = ((counts + 63) // 64) * 64
    expected_post_pad = int(padded.sum())
    assert int(post_pad.item()) == expected_post_pad
    blocks = expected_post_pad // 64
    expected_experts = torch.repeat_interleave(
        torch.arange(-1, 64, device="cuda", dtype=torch.int32), padded // 64
    )
    torch.testing.assert_close(expert_ids[:blocks], expected_experts, rtol=0, atol=0)
    active = sorted_ids[:expected_post_pad]
    real = active < flat.numel()
    torch.testing.assert_close(
        torch.sort(active[real]).values,
        torch.arange(flat.numel(), device="cuda", dtype=torch.int32).sort().values,
        rtol=0, atol=0,
    )
    block_ids = expert_ids[:blocks].repeat_interleave(64)
    assert torch.all(flat[active[real].long()] == block_ids[real])
    assert torch.all(sorted_ids[expected_post_pad:] == flat.numel())
    pointers = [tensor.data_ptr() for tensor in outputs]
    assert len(set(pointers)) == 3 and ids.data_ptr() not in pointers


def compare(actual, expected, ids):
    check_outputs(ids, actual)
    check_outputs(ids, expected)
    assert int(actual[2].item()) == int(expected[2].item())
    blocks = int(actual[2].item()) // 64
    torch.testing.assert_close(actual[1][:blocks], expected[1][:blocks], rtol=0, atol=0)
    for got, wanted in zip(actual, expected):
        assert got.shape == wanted.shape and got.dtype == wanted.dtype and got.device == wanted.device


def main():
    require_cuda()
    results = []
    for index, rows in enumerate((8192, 8188, 8129, 8144, 8164, 8180)):
        torch.manual_seed(6200 + index)
        ids = torch.randint(0, 64, (rows, 10), device="cuda", dtype=torch.int32)
        original_ids = ids.clone()
        set_mode("off")
        os.environ["SGLANG_MOE_ALIGN_BLOCK_SIZE_USE_JIT"] = "0"
        aot = moe_align_block_size(ids, 64, 64, False)
        os.environ["SGLANG_MOE_ALIGN_BLOCK_SIZE_USE_JIT"] = "1"
        baseline = moe_align_block_size(ids, 64, 64, False)
        set_mode(MODE)
        actual = moe_align_block_size(ids, 64, 64, False)
        for output in (aot, baseline, actual):
            check_outputs(ids, output)
        compare(actual, aot, ids)
        compare(baseline, aot, ids)
        assert torch.equal(ids, original_ids)
        streamed = nondefault_stream(lambda: moe_align_block_size(ids, 64, 64, False))
        compare(streamed, aot, ids)
        graph, static = capture_call(lambda: moe_align_block_size(ids, 64, 64, False))
        def fresh_reference():
            set_mode("off")
            value = moe_align_block_size(ids, 64, 64, False)
            set_mode(MODE)
            return value
        freshness = fresh_graph(
            graph, static,
            lambda: ids.copy_(torch.randint(0, 64, ids.shape, device="cuda", dtype=ids.dtype)),
            fresh_reference,
            compare=lambda got, wanted: compare(got, wanted, ids),
        )
        names = profile_kernels(lambda: moe_align_block_size(ids, 64, 64, False))
        fragments = ("exact_align_kernel", "exact_scatter_kernel") if MODE == "a" else ("unified_align_kernel", "unified_scatter_kernel")
        for fragment in fragments:
            assert any(fragment in name for name in names), (fragment, names)
        results.append({"rows": rows, "correctness": "exact routing/multiset/post-padding; AOT-compatible outputs",
                        "graph_freshness": freshness, "nondefault_stream": "passed", "kernels": names})
        del ids, original_ids, aot, baseline, actual, streamed, graph, static
        torch.cuda.empty_cache()

    # Misses return through the unchanged public S3 route.
    ids = torch.randint(0, 64, (16, 10), device="cuda", dtype=torch.int32)
    set_mode("off")
    expected = moe_align_block_size(ids, 64, 64, False)
    set_mode(MODE)
    actual = moe_align_block_size(ids, 64, 64, False)
    compare(actual, expected, ids)

    original_module = implementation._module
    def fail_module(*args, **kwargs):
        raise RuntimeError("intentional align build failure")
    implementation._module = fail_module
    ids = torch.randint(0, 64, (8192, 10), device="cuda", dtype=torch.int32)
    try:
        moe_align_block_size(ids, 64, 64, False)
        raise AssertionError("enabled align failure was silently hidden")
    except RuntimeError as error:
        assert "intentional align build failure" in str(error)
    finally:
        implementation._module = original_module
    emit("language_prefill.sgl_kernel::moe_align_block_size", results,
         implementation=implementation.__file__, miss_fallback="original_s3_jit", enabled_failure_visible=True)


if __name__ == "__main__":
    main()
