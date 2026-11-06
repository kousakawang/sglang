"""Shared helpers for independently executable S6 integration UTs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))
os.environ.setdefault("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK", "1")
os.environ.setdefault("SGLANG_MOE_ALIGN_BLOCK_SIZE_USE_JIT", "1")
os.environ.setdefault("SGLANG_MOE_SUM_REDUCE_USE_JIT", "1")

import torch


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; a skip is not a pass")
    torch.cuda.init()


def set_mode(value):
    os.environ["SGLANG_OPT_MODE"] = value


def capture_call(function, warmup=3):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            function()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = function()
    if isinstance(outputs, (tuple, list)):
        outputs = tuple(outputs)
    elif outputs is None:
        raise AssertionError("graph freshness requires a returned static output")
    else:
        outputs = (outputs,)
    return graph, outputs


def fresh_graph(graph, static_outputs, mutate, reference, *, rtol=0, atol=0, compare=None):
    mutate()
    for output in static_outputs:
        output.fill_(37.0)
    graph.replay()
    torch.cuda.synchronize()
    expected = reference()
    if compare is not None:
        compare(static_outputs, expected)
    else:
        if not isinstance(expected, (tuple, list)):
            expected = (expected,)
        for actual, wanted in zip(static_outputs, expected):
            torch.testing.assert_close(
                actual, wanted, rtol=rtol, atol=atol, check_device=True,
                check_dtype=True, equal_nan=True,
            )
    return {"passed": True, "output_poison": 37.0, "rtol": rtol, "atol": atol}


def profile_kernels(function):
    for _ in range(2):
        function()
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        function()
        torch.cuda.synchronize()
    return sorted({
        event.key for event in profile.key_averages()
        if event.device_type == torch.autograd.DeviceType.CUDA
    })


def nondefault_stream(function):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = function()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return result


def emit(operator, cases, **extra):
    payload = {
        "operator_id": operator,
        "status": "passed",
        "mode": os.environ.get("SGLANG_OPT_MODE"),
        "source": str(REPO),
        "device": torch.cuda.get_device_name(),
        "cases": cases,
        **extra,
    }
    output = os.environ.get("S6_UT_OUTPUT")
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(f"PASS {operator} cases={len(cases)} mode={payload['mode']}", flush=True)
