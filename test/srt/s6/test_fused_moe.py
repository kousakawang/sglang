from __future__ import annotations

import os

import torch

from s6_ut_common import (
    S6_ROOT,
    check_default_off_and_invalid,
    check_overlap_and_track_isolation,
    graph_freshness,
    median_event_ms,
    profile_kernel_names,
    set_switch,
    write_result,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import outplace_fused_experts
from sglang.srt.layers.s6_opt import moe_large, moe_small_227, moe_small_517
from sglang.srt.layers.s6_opt.router import get_route_counters
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.layer_ut_utils import init_single_process_dist


def make_weights():
    w1 = (torch.randn(128, 1280, 2560, device="cuda", dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
    w2 = (torch.randn(128, 2560, 640, device="cuda", dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
    s1 = torch.ones(128, 10, 20, device="cuda", dtype=torch.float32)
    s2 = torch.ones(128, 20, 5, device="cuda", dtype=torch.float32)
    return w1, w2, s1, s2


def make_inputs(rows):
    hidden = torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16) * 0.05
    topk_ids = torch.randint(0, 128, (rows, 10), device="cuda", dtype=torch.int32)
    topk_weights = torch.rand(rows, 10, device="cuda", dtype=torch.float32)
    return hidden, topk_weights, topk_ids


def run(hidden, w1, w2, weights, ids, s1, s2):
    return outplace_fused_experts(
        hidden, w1, w2, weights, ids,
        use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2,
        block_shape=[128, 128], activation="silu", is_gated=True,
        gate_up_interleaved=True, filter_expert=True,
    )


def main():
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    init_single_process_dist(master_port=29761)
    torch.manual_seed(180)
    set_switch(1)
    os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "1"
    check_default_off_and_invalid(
        "import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
    )
    check_overlap_and_track_isolation()
    w1, w2, s1, s2 = make_weights()
    rows = []
    modules = {227: moe_small_227, 517: moe_small_517, 8192: moe_large}
    for row_count, module in modules.items():
        hidden, weights, ids = make_inputs(row_count)
        set_switch(0)
        baseline = run(hidden, w1, w2, weights, ids, s1, s2)
        before = module.INVOCATIONS
        set_switch(1)
        actual = run(hidden, w1, w2, weights, ids, s1, s2)
        assert module.INVOCATIONS == before + 1
        torch.testing.assert_close(actual, baseline, rtol=0.05, atol=0.04)
        os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "0"
        set_switch(0)
        original_ms = median_event_ms(lambda: run(hidden, w1, w2, weights, ids, s1, s2))
        set_switch(1)
        optimized_ms = median_event_ms(lambda: run(hidden, w1, w2, weights, ids, s1, s2))
        os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "1"
        speedup = original_ms["median_ms"] / optimized_ms["median_ms"]
        assert speedup > 1.0, (row_count, speedup)
        rows.append({
            "rows": row_count, "cluster": module.__name__, "correct": True,
            "original": original_ms, "optimized": optimized_ms,
            "speedup": speedup,
            "absolute_saving_ms": original_ms["median_ms"] - optimized_ms["median_ms"],
        })
        if row_count == 227:
            names = profile_kernel_names(
                lambda: run(hidden, w1, w2, weights, ids, s1, s2),
                S6_ROOT / "evidence" / "probes" / "fused-moe-small227-kernels.json",
            )
            assert any("moe" in name.lower() for name in names)
            graph_result = graph_freshness(
                lambda: run(hidden, w1, w2, weights, ids, s1, s2),
                (hidden, w1, w2, weights, ids),
                lambda: hidden.normal_(0, 0.05),
            )
        del hidden, weights, ids, baseline, actual
        torch.cuda.empty_cache()
    for excluded in (1, 640):
        hidden, weights, ids = make_inputs(excluded)
        set_switch(0)
        expected = run(hidden, w1, w2, weights, ids, s1, s2)
        set_switch(1)
        actual = run(hidden, w1, w2, weights, ids, s1, s2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    hidden, weights, ids = make_inputs(300)
    set_switch(0)
    expected = run(hidden, w1, w2, weights, ids, s1, s2)
    set_switch(1)
    actual = run(hidden, w1, w2, weights, ids, s1, s2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    mismatch = hidden.float()
    set_switch(0)
    expected = run(mismatch, w1, w2, weights, ids, s1, s2)
    set_switch(1)
    actual = run(mismatch, w1, w2, weights, ids, s1, s2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    set_switch("bad")
    try:
        run(hidden, w1, w2, weights, ids, s1, s2)
    except ValueError:
        pass
    else:
        raise AssertionError("production entry accepted invalid switch")
    set_switch(1)
    counters = get_route_counters()
    result = {
        "test": "test_fused_moe",
        "status": "passed",
        "production_entry": "outplace_fused_experts",
        "cases": rows,
        "graph": graph_result,
        "fallbacks": ["default_off", "excluded_rows_1_640", "out_of_range", "metadata_mismatch"],
        "track_isolation": "passed",
        "overlap_detection": "passed",
        "counters": counters,
    }
    write_result("test_fused_moe", result)


if __name__ == "__main__":
    main()
