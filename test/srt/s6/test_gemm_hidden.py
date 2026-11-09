from __future__ import annotations

import os
from types import SimpleNamespace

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
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.s6_opt.router import get_route_counters, reset_route_counters

CASES = ((8130, 160, 2560), (8130, 1536, 2560), (8130, 2560, 2560), (8167, 2560, 10240))


def main():
    torch.manual_seed(180)
    set_switch(1)
    os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "1"
    check_default_off_and_invalid(
        "import sglang.srt.layers.quantization.unquant"
    )
    check_overlap_and_track_isolation()
    method = UnquantizedLinearMethod()
    rows = []
    for m, k, n in CASES:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.05
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
        layer = SimpleNamespace(weight=w)
        set_switch(0)
        baseline = method.apply(layer, x)
        off_again = method.apply(layer, x)
        assert torch.equal(baseline, off_again)
        set_switch(1)
        actual = method.apply(layer, x)
        torch.testing.assert_close(actual, baseline, rtol=0.03, atol=0.03)
        os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "0"
        original_ms = median_event_ms(lambda: torch.nn.functional.linear(x, w))
        optimized_ms = median_event_ms(lambda: method.apply(layer, x))
        os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "1"
        speedup = original_ms["median_ms"] / optimized_ms["median_ms"]
        assert speedup > 1.0, (k, n, speedup)
        rows.append({
            "k": k, "n": n, "m": m, "correct": True,
            "original": original_ms, "optimized": optimized_ms,
            "speedup": speedup,
            "absolute_saving_ms": original_ms["median_ms"] - optimized_ms["median_ms"],
        })
        if (k, n) == (2560, 10240):
            for excluded in (8150, 8162):
                xe = torch.randn(excluded, k, device="cuda", dtype=torch.bfloat16)
                result = method.apply(layer, xe)
                torch.testing.assert_close(result, torch.nn.functional.linear(xe, w), rtol=0, atol=0)
                del xe, result
            out = torch.randn(8000, k, device="cuda", dtype=torch.bfloat16)
            result = method.apply(layer, out)
            torch.testing.assert_close(result, torch.nn.functional.linear(out, w), rtol=0, atol=0)
            del out, result
        names = profile_kernel_names(
            lambda: method.apply(layer, x),
            S6_ROOT / "evidence" / "probes" / f"gemm-hidden-k{k}-n{n}-kernels.json",
        )
        assert "_gemm_kernel" in names
        if (k, n) == (1536, 2560):
            graph_result = graph_freshness(lambda: method.apply(layer, x), (x, w), lambda: x.normal_(0, 0.05))
        del x, w, layer, baseline, actual
        torch.cuda.empty_cache()
    x = torch.randn(8130, 160, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2560, 160, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(2560, device="cuda", dtype=torch.bfloat16)
    actual = method.apply(SimpleNamespace(weight=w), x, bias)
    torch.testing.assert_close(actual, torch.nn.functional.linear(x, w, bias), rtol=0, atol=0)
    set_switch("bad")
    try:
        method.apply(SimpleNamespace(weight=w), x)
    except ValueError:
        pass
    else:
        raise AssertionError("production entry accepted invalid switch")
    set_switch(1)
    counters = get_route_counters()
    statuses = {row["status"] for row in counters}
    assert {"cluster_optimized", "excluded_original", "out_of_range_original", "metadata_mismatch_original"} <= statuses
    result = {
        "test": "test_gemm_hidden",
        "status": "passed",
        "production_entry": "UnquantizedLinearMethod.apply",
        "cases": rows,
        "graph": graph_result,
        "fallbacks": ["default_off", "excluded_8150", "excluded_8162", "out_of_range", "bias_metadata_mismatch"],
        "track_isolation": "passed",
        "overlap_detection": "passed",
        "counters": counters,
    }
    write_result("test_gemm_hidden", result)


if __name__ == "__main__":
    main()
