from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch

S6_ROOT = Path(os.environ.get("S6_OUTPUT_ROOT", Path(__file__).resolve().parents[1]))
WORKTREE = Path(os.environ.get("S6_WORKTREE", Path(__file__).resolve().parents[3]))


def set_switch(value):
    if value is None:
        os.environ.pop("SGLANG_S6_OPTIMIZED", None)
    else:
        os.environ["SGLANG_S6_OPTIMIZED"] = str(value)


def check_default_off_and_invalid(entry: str):
    code = f"""
import os, sys
sys.path.insert(0, {str(WORKTREE / 'python')!r})
os.environ.pop('SGLANG_S6_OPTIMIZED', None)
{entry}
assert not any(m.startswith('sglang.srt.layers.s6_opt') for m in sys.modules)
os.environ['SGLANG_S6_OPTIMIZED'] = 'invalid-value'
from sglang.srt.environ import s6_optimized_enabled
try:
    s6_optimized_enabled()
except ValueError:
    pass
else:
    raise AssertionError('invalid total switch was accepted')
"""
    env = dict(os.environ)
    env.pop("SGLANG_S6_OPTIMIZED", None)
    subprocess.run([sys.executable, "-I", "-c", code], env=env, check=True)


def check_overlap_and_track_isolation():
    from sglang.srt.layers.s6_opt.router import (
        ClusterSpec,
        detect_overlaps,
        route_linear,
    )

    left = ClusterSpec("left", "test", "closed_aot", 160, 2560, 1, 10, None)
    right = ClusterSpec("right", "test", "closed_aot", 160, 2560, 10, 20, None)
    try:
        detect_overlaps((left, right))
    except RuntimeError:
        pass
    else:
        raise AssertionError("overlapping support domains were not blocked")
    x = torch.randn(8130, 160, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2560, 160, device="cuda", dtype=torch.bfloat16)
    called = []
    expected = torch.nn.functional.linear(x, w)
    actual = route_linear(lambda: called.append(True) or expected, x, w, track="jit")
    assert called == [True] and actual is expected


def median_event_ms(fn, warmup=2, repetitions=3, inner_iterations=100):
    """Match S5's repeated-call protocol, including allocation and dispatch."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner_iterations):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) / inner_iterations)
    return {"median_ms": statistics.median(values), "samples_ms": values}


def graph_freshness(fn, static_inputs, mutate=None):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    if mutate is not None:
        mutate()
    graph.replay()
    torch.cuda.synchronize()
    replayed = output.clone()
    expected = fn()
    torch.testing.assert_close(replayed, expected, rtol=0.04, atol=0.04)
    return {"supported": True, "freshness": True}


def profile_kernel_names(fn, output_path: Path):
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        fn()
        torch.cuda.synchronize()
    names = sorted({event.key for event in profiler.key_averages()})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"kernel_names": names}, indent=2))
    return names


def write_result(name: str, result: dict):
    destination = S6_ROOT / "evidence" / "ut" / f"{name}.json"
    destination.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
