"""Copy this helper beside one-operator UTs; it is not an operator dispatcher.

PyTorch is imported inside functions so the file can be inspected without CUDA.
Case factories, references, tolerances, and graph capture remain operator-specific.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any, Callable, Iterable, Sequence


def median(values: Iterable[float]) -> float:
    result = statistics.median(values)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("timing median must be finite and positive")
    return float(result)


def measure_alternating(
    callables: dict[str, Callable[[], Any]],
    *,
    warmup: int = 20,
    iterations: int = 100,
    rounds: int = 3,
) -> dict[str, Any]:
    """Measure each callable with CUDA events, rotating order between rounds."""
    if not callables:
        raise ValueError("at least one callable is required")
    if warmup < 0 or iterations < 1 or rounds < 1:
        raise ValueError("warmup must be >= 0; iterations and rounds must be positive")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for device-event measurement")

    samples = {name: [] for name in callables}
    round_medians = {name: [] for name in callables}
    for name, function in callables.items():
        for _ in range(warmup):
            function()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        end.record()
        end.synchronize()

    names = list(callables)
    for round_index in range(rounds):
        ordered = names[round_index % len(names):] + names[:round_index % len(names)]
        for name in ordered:
            function = callables[name]
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(iterations)]
            for index in range(iterations):
                starts[index].record()
                function()
                ends[index].record()
            ends[-1].synchronize()
            round_samples = [float(start.elapsed_time(end)) for start, end in zip(starts, ends)]
            if any(not math.isfinite(value) or value <= 0 for value in round_samples):
                raise RuntimeError(f"invalid CUDA-event timing for {name}")
            samples[name].extend(round_samples)
            round_medians[name].append(median(round_samples))

    return {
        "warmup": warmup,
        "iterations_per_round": iterations,
        "rounds": rounds,
        "round_medians_ms": round_medians,
        "samples_ms": samples,
        "median_ms": {name: median(values) for name, values in round_medians.items()},
    }


def export_activation_trace(
    function: Callable[[], Any], trace_path: str | Path, *, warmup: int = 3
) -> list[str]:
    """Run one profiled call and return observed CUDA kernel names."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for activation profiling")
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        function()
        torch.cuda.synchronize()
    trace_path = Path(trace_path)
    if trace_path.exists():
        raise FileExistsError(f"refusing to overwrite trace: {trace_path}")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(trace_path))
    return sorted({event.key for event in profile.key_averages() if event.device_type == torch.autograd.DeviceType.CUDA})


def check_graph_freshness(
    graph: Any,
    static_outputs: Sequence[Any],
    *,
    mutate_inputs: Callable[[], None],
    poison_outputs: Callable[[], None],
    fresh_reference: Callable[[], Sequence[Any] | Any],
    rtol: float,
    atol: float,
) -> None:
    """Prove replay uses mutated inputs and overwrites poisoned static outputs.

    The caller captures one complete operator invocation. mutate_inputs must update
    the static graph inputs; fresh_reference must read that same mutated state.
    """
    import torch

    mutate_inputs()
    poison_outputs()
    graph.replay()
    torch.cuda.synchronize()
    actual = list(static_outputs)
    expected = fresh_reference()
    if isinstance(expected, (tuple, list)):
        expected = list(expected)
    else:
        expected = [expected]
    if len(actual) != len(expected):
        raise AssertionError(f"output count changed: {len(actual)} != {len(expected)}")
    for index, (actual_tensor, expected_tensor) in enumerate(zip(actual, expected)):
        torch.testing.assert_close(
            actual_tensor, expected_tensor, rtol=rtol, atol=atol,
            check_device=True, check_dtype=True, equal_nan=True,
            msg=lambda message, index=index: f"graph output {index} is stale or incorrect: {message}",
        )


def write_result(path: str | Path, result: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


def timing_cli(parser: argparse.ArgumentParser) -> None:
    """Add optional common timing flags without defining an operator CLI."""
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
