"""Self-contained helpers for the run-specific independent CUDA operator UTs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import torch


def common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-dir", type=Path)
    return parser


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("This operator UT requires an available CUDA GPU; skipping is not a pass")
    torch.cuda.init()


def timed_calls(fn: Callable[[], None], warmup: int = 20, calls: int = 100) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(calls):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def measure(fn: Callable[[], None], warmup: int = 20, calls: int = 100, rounds: int = 3) -> dict:
    all_samples = []
    round_medians = []
    for _ in range(rounds):
        samples = timed_calls(fn, warmup=warmup, calls=calls)
        all_samples.extend(samples)
        round_medians.append(statistics.median(samples))
    return {
        "median_ms": statistics.median(all_samples),
        "mean_ms": statistics.fmean(all_samples),
        "round_medians_ms": round_medians,
        "warmup_per_round": warmup,
        "calls_per_round": calls,
        "rounds": rounds,
    }


def measure_pair(
    original: Callable[[], None],
    candidate: Callable[[], None],
    warmup: int = 20,
    calls: int = 100,
    rounds: int = 3,
) -> dict:
    original_samples = []
    candidate_samples = []
    original_rounds = []
    candidate_rounds = []
    for round_index in range(rounds):
        first, second = (original, candidate) if round_index % 2 == 0 else (candidate, original)
        for _ in range(warmup):
            first()
            second()
        torch.cuda.synchronize()
        round_original = []
        round_candidate = []
        for call_index in range(calls):
            pair = ((original, round_original), (candidate, round_candidate))
            if (call_index + round_index) % 2:
                pair = tuple(reversed(pair))
            for fn, destination in pair:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                end.synchronize()
                destination.append(start.elapsed_time(end))
        original_samples.extend(round_original)
        candidate_samples.extend(round_candidate)
        original_rounds.append(statistics.median(round_original))
        candidate_rounds.append(statistics.median(round_candidate))
    original_median = statistics.median(original_samples)
    candidate_median = statistics.median(candidate_samples)
    return {
        "original": {
            "median_ms": original_median,
            "mean_ms": statistics.fmean(original_samples),
            "round_medians_ms": original_rounds,
        },
        "candidate": {
            "median_ms": candidate_median,
            "mean_ms": statistics.fmean(candidate_samples),
            "round_medians_ms": candidate_rounds,
        },
        "ratio": candidate_median / original_median,
        "warmup_per_round": warmup,
        "calls_per_round": calls,
        "rounds": rounds,
    }


def activation(
    fn: Callable[[], None], expected: str, trace_path: Path | None = None
) -> dict:
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        fn()
        torch.cuda.synchronize()
    names = sorted({event.key for event in prof.key_averages()})
    matches = [name for name in names if expected in name]
    if not matches:
        raise AssertionError(f"Expected device activation containing {expected!r}; events: {names}")
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_path))
    return {"expected": expected, "matches": matches, "event_names": names}


def finish(args: argparse.Namespace, operator: str, started: float, payload: dict) -> None:
    result = {
        "operator": operator,
        "status": "passed",
        "device": torch.cuda.get_device_name(),
        "device_capability": list(torch.cuda.get_device_capability()),
        "torch_version": torch.__version__,
        "elapsed_seconds": time.monotonic() - started,
        **payload,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


def assert_performance(timing: dict, limit: float = 1.05) -> None:
    if timing["ratio"] > limit:
        raise AssertionError(
            f"Candidate median {timing['candidate']['median_ms']:.6f} ms regresses beyond "
            f"{limit:.2f}x original {timing['original']['median_ms']:.6f} ms "
            f"(ratio={timing['ratio']:.4f})"
        )


def _run_logged(script: Path, arguments: list[str], env: dict, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        completed = subprocess.run(
            [sys.executable, str(script), *arguments],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return completed.returncode


def conversion_evidence(args: argparse.Namespace, switch: str) -> dict:
    """Run route probes, an empty-cache cold worker, and a clean warm-cache worker."""
    script = Path(sys.argv[0]).resolve()
    evidence = args.route_evidence or (args.output.parent / f"{script.stem}_evidence" if args.output else Path.cwd() / f"{script.stem}_evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    route_root = evidence / "routes"
    probes = {}
    for mode in ("unset", "zero", "invalid", "enabled_failure"):
        cache = route_root / mode / "cache"
        if cache.parent.exists():
            shutil.rmtree(cache.parent)
        env = os.environ.copy()
        env["SGLANG_JIT_CACHE_DIR"] = str(cache)
        env.pop("SGLANG_CRASH_ON_JIT_COMPILE", None)
        if mode == "unset":
            env.pop(switch, None)
        elif mode == "zero":
            env[switch] = "0"
        elif mode == "invalid":
            env[switch] = "invalid"
        else:
            env[switch] = "1"
            env["SGLANG_CRASH_ON_JIT_COMPILE"] = "1"
        log = route_root / mode / "probe.log"
        code = _run_logged(script, ["--route-probe", mode], env, log)
        expected_code = 1 if mode == "invalid" else 0
        if code != expected_code:
            raise AssertionError(f"{switch} {mode} route probe exited {code}, expected {expected_code}; see {log}")
        if mode in ("unset", "zero") and cache.exists() and any(cache.rglob("*")):
            raise AssertionError(f"Default AOT route imported/built JIT artifacts in {cache}")
        probes[mode] = {"exit_code": code, "log": str(log), "cache": str(cache)}

    cache = Path(os.environ.get("SGLANG_JIT_CACHE_DIR", str(evidence / "jit_cache")))
    if cache.exists():
        shutil.rmtree(cache)
    workers = {}
    for phase in ("cold", "clean"):
        env = os.environ.copy()
        env["SGLANG_JIT_CACHE_DIR"] = str(cache)
        env.pop("SGLANG_CRASH_ON_JIT_COMPILE", None)
        env.pop(switch, None)
        output = evidence / f"{phase}.json"
        log = evidence / f"{phase}.log"
        arguments = ["--worker", phase, "--output", str(output)]
        if args.trace_dir:
            arguments += ["--trace-dir", str(args.trace_dir / phase)]
        code = _run_logged(script, arguments, env, log)
        if code != 0:
            raise AssertionError(f"{switch} {phase} worker exited {code}; see {log}")
        result = json.loads(output.read_text())
        if result.get("status") != "passed" or not result.get("cases"):
            raise AssertionError(f"{switch} {phase} worker did not produce nonempty passing cases")
        workers[phase] = {"exit_code": code, "log": str(log), "result": str(output), "data": result}
    return {"switch": switch, "cache": str(cache), "route_probes": probes, "workers": workers}
