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
from sglang.srt.layers.s6_opt.router import get_route_counters

CASES = ((8162, 320, 10240), (8160, 2560, 3584))


def main():
    torch.manual_seed(180)
    set_switch(1)
    os.environ["SGLANG_S6_ROUTE_COUNTERS"] = "1"
    check_default_off_and_invalid(
        "import sglang.srt.layers.quantization.unquant; import sglang.srt.layers.hyperconnection"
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
        names = profile_kernel_names(
            lambda: method.apply(layer, x),
            S6_ROOT / "evidence" / "probes" / f"gemm-wide-k{k}-n{n}-kernels.json",
        )
        assert "_linear_kernel" in names
        if (k, n) == (2560, 3584):
            graph_result = graph_freshness(lambda: method.apply(layer, x), (x, w), lambda: x.normal_(0, 0.05))
        out = torch.randn(8000, k, device="cuda", dtype=torch.bfloat16)
        fallback = method.apply(layer, out)
        torch.testing.assert_close(fallback, torch.nn.functional.linear(out, w), rtol=0, atol=0)
        del out, fallback
        noncontiguous = x[:, :].transpose(0, 1).transpose(0, 1)
        if not noncontiguous.is_contiguous():
            fallback = method.apply(layer, noncontiguous)
            torch.testing.assert_close(fallback, torch.nn.functional.linear(noncontiguous, w), rtol=0, atol=0)
        del x, w, layer, baseline, actual
        torch.cuda.empty_cache()
    # Caller-owned output is deliberately original: this blocks the aborted
    # s2-prefill-08-c03 K=2560/N=10240 domain and all other explicit-out shapes.
    x = torch.randn(8130, 2560, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(10240, 2560, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(8130, 10240, device="cuda", dtype=torch.bfloat16)
    method.apply_into(SimpleNamespace(weight=w), x, out)
    expected = torch.nn.functional.linear(x, w)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    del x, w, out, expected
    torch.cuda.empty_cache()

    # The production hyperconnection uses nn.Parameter weights. Its optimized
    # forward must detach those weights without changing the original fallback.
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    hyper = GatedResidual(
        HyperConnectionConfig(
            hc_count=4, hidden_size=2560, hc_lowrank=320, hc_per_branch_norm=True
        ),
        use_combine=False,
    ).cuda()
    hyper_input = torch.randn(8162, 10240, device="cuda", dtype=torch.bfloat16) * 0.02
    hyper_normed = torch.randn_like(hyper_input)
    with torch.no_grad():
        set_switch(0)
        hyper_expected, _ = hyper.mix(hyper_input, hyper_normed)
        set_switch(1)
        hyper_actual, _ = hyper.mix(hyper_input, hyper_normed)
    torch.testing.assert_close(hyper_actual, hyper_expected, rtol=0.03, atol=0.03)
    counters = get_route_counters()
    assert any(
        row["cluster_id"] == "s2-prefill-08-c01-k320-n10240"
        and row["status"] == "cluster_optimized"
        for row in counters
    ), counters
    result = {
        "test": "test_gemm_wide",
        "status": "passed",
        "production_entry": "UnquantizedLinearMethod.apply and GatedResidual.mix; apply_into remains original",
        "cases": rows,
        "graph": graph_result,
        "fallbacks": ["default_off", "out_of_range", "metadata_mismatch", "explicit_out_original"],
        "track_isolation": "passed",
        "overlap_detection": "passed",
        "counters": get_route_counters(),
    }
    write_result("test_gemm_wide", result)


if __name__ == "__main__":
    main()
