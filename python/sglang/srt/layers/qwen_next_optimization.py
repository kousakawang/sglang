"""Unified opt-in routing and independent diagnostics for validated Qwen Next kernels."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch

from sglang.srt.environ import envs

_WRITE_LOCK = threading.Lock()
_MOE_CLASS_01 = frozenset((4, 5, 12, 14, 15, 22, 23, 27, 34, 36, 38, 42, 43, 46, 47))
_MOE_CLASS_02 = frozenset((37, 44, 45))


def optimization_mode() -> str:
    mode = envs.SGLANG_QWEN_NEXT_OPT.get()
    if mode not in ("off", "optimized"):
        raise ValueError(
            f"SGLANG_QWEN_NEXT_OPT must be 'off' or 'optimized', got {mode!r}"
        )
    return mode


def optimization_enabled() -> bool:
    return optimization_mode() == "optimized"


def current_phase() -> str:
    from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch

    try:
        forward_mode = get_forward_batch().forward_mode
    except RuntimeError:
        return "unknown"
    return "prefill" if forward_mode.is_extend() else "decode"


def moe_routing_class(layer_id: int | None) -> str | None:
    if layer_id is None or not 0 <= layer_id < 48:
        return None
    if layer_id in _MOE_CLASS_01:
        return "routing-class-01"
    if layer_id in _MOE_CLASS_02:
        return "routing-class-02"
    return "routing-class-00"


def tensor_signature(tensor: torch.Tensor) -> dict:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "layout": str(tensor.layout).removeprefix("torch."),
        "device_type": tensor.device.type,
        "contiguous": tensor.is_contiguous(),
    }


def canonical_signature(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _rank() -> int:
    for name in ("TP_RANK", "RANK", "LOCAL_RANK"):
        value = os.environ.get(name)
        if value is not None:
            return int(value)
    return 0


def _profiler_active() -> bool:
    return bool(torch._C._autograd._profiler_enabled())


def _event_base(
    *,
    call_id: str,
    operator_id: str,
    production_entry: str,
    function_signature: str,
    production_contract: dict,
    signature: dict,
    route: dict,
) -> dict:
    event = {
        "schema_version": "qwen-next-s6-route-1.0",
        "call_id": call_id,
        "pid": os.getpid(),
        "rank": _rank(),
        "host_time_ns": time.time_ns(),
        "operator_id": operator_id,
        "phase": current_phase(),
        "signature": canonical_signature(signature),
        "production_entry": production_entry,
        "function_signature": function_signature,
        "production_contract": production_contract,
        "count": 1,
        "case_origin": "unresolved_offline",
        "s4_case_id": None,
        "eager_optimized_dispatch": route["status"] == "optimized",
        "graph_confirmation": (
            "unresolved" if route["status"] == "optimized" else "not_applicable"
        ),
        "eligible_but_original": False,
    }
    event.update(route)
    return event


def _write_events(directory: Path, events: list[dict]) -> None:
    path = directory / f"route-events-{os.getpid()}.jsonl"
    payload = "".join(
        json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for event in events
    )
    with _WRITE_LOCK:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(payload)


@contextmanager
def observe_route(
    *,
    operator_id: str,
    production_entry: str,
    function_signature: str,
    production_contract: dict,
    signatures: list[dict],
    route: dict,
):
    directory_value = envs.SGLANG_QWEN_NEXT_OPT_DIAGNOSTIC_DIR.get()
    if directory_value is None or not _profiler_active():
        yield None
        return
    call_id = f"s6-{operator_id}-{os.getpid()}-{uuid.uuid4().hex}"
    events = [
        _event_base(
            call_id=call_id,
            operator_id=operator_id,
            production_entry=production_entry,
            function_signature=function_signature,
            production_contract=production_contract,
            signature=signature,
            route=route,
        )
        for signature in signatures
    ]
    for index, event in enumerate(events):
        event["subcall_index"] = index
        event["subcall_count"] = len(events)
    with torch.autograd.profiler.record_function(f"qwen_next_s6:{call_id}"):
        yield call_id
    directory = Path(directory_value)
    directory.mkdir(parents=True, exist_ok=True)
    _write_events(directory, events)
