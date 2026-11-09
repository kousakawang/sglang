"""S6 admitted-cluster routing. Import this module only when the total switch is on."""
from __future__ import annotations

import atexit
import importlib.metadata
import json
import os
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Optional

import torch

from sglang.srt.environ import s6_route_counters_enabled

from . import (
    gemm_k160_n2560,
    gemm_k1536_n2560,
    gemm_k2560_n2560,
    gemm_k2560_n3584,
    gemm_k2560_n10240,
    gemm_k320_n10240,
    moe_large,
    moe_small_227,
    moe_small_517,
    sparse_short,
)


@dataclass(frozen=True)
class ClusterSpec:
    cluster_id: str
    operator_id: str
    track: str
    k: int
    n: int
    m_min: int
    m_max: int
    module: object
    excluded_m: frozenset[int] = frozenset()


GEMM_SPECS = (
    ClusterSpec("cluster-k160-n2560", "s2-prefill-05", "closed_aot", 160, 2560, 8128, 8192, gemm_k160_n2560),
    ClusterSpec("cluster-k1536-n2560", "s2-prefill-05", "closed_aot", 1536, 2560, 8128, 8192, gemm_k1536_n2560),
    ClusterSpec("cluster-k2560-n2560", "s2-prefill-05", "closed_aot", 2560, 2560, 8128, 8192, gemm_k2560_n2560),
    ClusterSpec("cluster-k2560-n10240", "s2-prefill-05", "closed_aot", 2560, 10240, 8128, 8192, gemm_k2560_n10240, frozenset((8150, 8162))),
    ClusterSpec("s2-prefill-08-c01-k320-n10240", "s2-prefill-08", "closed_aot", 320, 10240, 8128, 8256, gemm_k320_n10240),
    ClusterSpec("s2-prefill-08-c02-k2560-n3584", "s2-prefill-08", "closed_aot", 2560, 3584, 8128, 8256, gemm_k2560_n3584),
)


def detect_overlaps(specs: Iterable[ClusterSpec]) -> None:
    """Block ambiguous domains with identical non-shape compatibility."""
    ordered = tuple(specs)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            same_contract = (
                left.operator_id,
                left.track,
                left.k,
                left.n,
            ) == (
                right.operator_id,
                right.track,
                right.k,
                right.n,
            )
            ranges_overlap = max(left.m_min, right.m_min) <= min(left.m_max, right.m_max)
            if same_contract and ranges_overlap:
                raise RuntimeError(
                    f"ambiguous S6 support domains: {left.cluster_id} and {right.cluster_id}"
                )


detect_overlaps(GEMM_SPECS)

_COUNTERS: Counter = Counter()
_COUNTER_LOCK = threading.Lock()
_COUNTER_THREAD: Optional[threading.Thread] = None


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _count(operator: str, cluster: str, status: str) -> None:
    global _COUNTER_THREAD
    if not s6_route_counters_enabled():
        return
    key = {
        "rank": _rank(),
        "operator_id": operator,
        "cluster_id": cluster,
        "status": status,
    }
    with _COUNTER_LOCK:
        _COUNTERS[json.dumps(key, sort_keys=True)] += 1
        if _COUNTER_THREAD is None:
            _COUNTER_THREAD = threading.Thread(target=_counter_loop, daemon=True)
            _COUNTER_THREAD.start()


def _snapshot() -> list[dict]:
    with _COUNTER_LOCK:
        rows = []
        for encoded, count in _COUNTERS.items():
            row = json.loads(encoded)
            row["count"] = count
            rows.append(row)
    return sorted(rows, key=lambda row: (row["rank"], row["operator_id"], row["cluster_id"], row["status"]))


def get_route_counters() -> list[dict]:
    return _snapshot()


def reset_route_counters() -> None:
    with _COUNTER_LOCK:
        _COUNTERS.clear()


def dump_route_counters() -> Optional[str]:
    directory = os.getenv("SGLANG_S6_ROUTE_COUNTER_DIR")
    if not directory:
        return None
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"routes-rank{_rank()}-pid{os.getpid()}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"rows": _snapshot()}, indent=2, sort_keys=True))
    temporary.replace(path)
    return str(path)


def _counter_loop() -> None:
    import time

    while True:
        time.sleep(1.0)
        if s6_route_counters_enabled():
            dump_route_counters()


atexit.register(dump_route_counters)


@lru_cache(None)
def _sm90(device: int) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 9


@lru_cache(None)
def _triton_38() -> bool:
    return importlib.metadata.version("triton") == "3.8.0"


def _moe_static_compatible(hidden, w1, w2, topk_weights, topk_ids, kwargs) -> bool:
    tensors = (hidden, w1, w2, topk_weights, topk_ids)
    if any(not tensor.is_cuda for tensor in tensors):
        return False
    device = hidden.device
    if any(tensor.device != device for tensor in tensors):
        return False
    rows = hidden.shape[0] if hidden.ndim == 2 else -1
    return (
        _sm90(device.index)
        and _triton_38()
        and hidden.dtype == torch.bfloat16
        and hidden.is_contiguous()
        and hidden.shape == (rows, 2560)
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and topk_ids.shape == (rows, 10)
        and topk_weights.shape == (rows, 10)
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and w1.dtype == torch.float8_e4m3fn
        and w2.dtype == torch.float8_e4m3fn
        and w1.shape == (128, 1280, 2560)
        and w2.shape == (128, 2560, 640)
        and w1.is_contiguous()
        and w2.is_contiguous()
        and kwargs.get("w1_scale") is not None
        and kwargs.get("w2_scale") is not None
        and kwargs["w1_scale"].shape == (128, 10, 20)
        and kwargs["w2_scale"].shape == (128, 20, 5)
        and kwargs["w1_scale"].dtype == torch.float32
        and kwargs["w2_scale"].dtype == torch.float32
        and kwargs["w1_scale"].is_contiguous()
        and kwargs["w2_scale"].is_contiguous()
        and kwargs.get("block_shape") == [128, 128]
        and kwargs.get("use_fp8_w8a8") is True
        and not kwargs.get("use_int8_w8a8")
        and not kwargs.get("use_int8_w8a16")
        and not kwargs.get("use_int4_w4a16")
        and not kwargs.get("per_channel_quant")
        and kwargs.get("activation") == "silu"
        and kwargs.get("is_gated") is True
        and kwargs.get("gate_up_interleaved") is True
        and kwargs.get("filter_expert") is True
        and not kwargs.get("no_combine")
        and not kwargs.get("apply_router_weight_on_input")
        and not kwargs.get("fuse_swiglu_interleaved")
        and kwargs.get("a1_q") is None
        and kwargs.get("a1_scale") is None
        and kwargs.get("a2_scale") is None
        and kwargs.get("b1") is None
        and kwargs.get("b2") is None
        and kwargs.get("w1_zp") is None
        and kwargs.get("w2_zp") is None
        and kwargs.get("gemm1_alpha") is None
        and kwargs.get("gemm1_limit") is None
        and kwargs.get("swiglu_limit") is None
        and not hidden.requires_grad
        and not w1.requires_grad
        and not w2.requires_grad
    )


def route_fused_moe(original: Callable, args: tuple, kwargs: dict):
    hidden, w1, w2, topk_weights, topk_ids = args
    operator = "s2-prefill-01"
    rows = hidden.shape[0] if hidden.ndim == 2 else -1
    static = _moe_static_compatible(*args, kwargs)
    # Exact excluded metadata is considered before range selection. Exclusions
    # are terminal and can never be recaptured by another range.
    if static and rows == 1:
        cluster = "cluster-small-227"
        _count(operator, cluster, "excluded_original")
        return original()
    if static and rows == 640:
        cluster = "cluster-small-517"
        _count(operator, cluster, "excluded_original")
        return original()
    if not static:
        _count(operator, "unmatched", "metadata_mismatch_original")
        return original()
    if 128 <= rows <= 256:
        cluster, module = "cluster-small-227", moe_small_227
    elif 512 <= rows <= 1024:
        cluster, module = "cluster-small-517", moe_small_517
    elif 4096 <= rows <= 12288:
        cluster, module = "cluster-large", moe_large
    else:
        _count(operator, "unmatched", "out_of_range_original")
        return original()
    _count(operator, cluster, "cluster_optimized")
    return module.optimized_outplace_fused_experts(*args, **kwargs)


def _gemm_static_compatible(x, weight, bias) -> bool:
    return (
        x.ndim == 2
        and weight.ndim == 2
        and x.shape[1] == weight.shape[1]
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.device == x.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and bias is None
        and not x.requires_grad
        and not weight.requires_grad
        and _sm90(x.device.index)
    )


def route_linear(original: Callable, x, weight, bias=None, *, track="closed_aot"):
    # This entry is the allocating F.linear/aten::mm TNT contract. The
    # caller-owned-output apply_into path never calls it, so aborted C03 and
    # every other explicit-out/no-gain domain remain original.
    m, k = x.shape if x.ndim == 2 else (-1, -1)
    n = weight.shape[0] if weight.ndim == 2 else -1
    candidates = [spec for spec in GEMM_SPECS if spec.k == k and spec.n == n]
    operator = candidates[0].operator_id if candidates else "s2-prefill-gemm"
    static = track == "closed_aot" and _gemm_static_compatible(x, weight, bias)
    for spec in candidates:
        if static and m in spec.excluded_m:
            _count(operator, spec.cluster_id, "excluded_original")
            return original()
    if not static or not candidates:
        _count(operator, "unmatched", "metadata_mismatch_original")
        return original()
    detect_overlaps(candidates)
    matches = [spec for spec in candidates if spec.m_min <= m <= spec.m_max]
    if len(matches) != 1:
        _count(operator, "unmatched", "out_of_range_original")
        return original()
    spec = matches[0]
    _count(operator, spec.cluster_id, "cluster_optimized")
    if spec.operator_id == "s2-prefill-08":
        return spec.module.linear(
            x, weight, block_m=64, block_n=128, block_k=64,
            group_m=8, num_warps=4, num_stages=4,
        )
    return spec.module.linear(x, weight)


def route_sparse(original: Callable, q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    operator = "s2-prefill-02"
    cluster = "s2-prefill-02-short"
    static = (
        q.ndim == 3
        and k.ndim == 3
        and v.ndim == 3
        and q.shape[1:] == (6, 256)
        and k.shape[1:] == (1, 256)
        and v.shape == k.shape
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.is_cuda
        and k.device == q.device
        and v.device == q.device
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and indices.dtype == torch.int32
        and indices.is_contiguous()
        and indices.shape == (q.shape[0], 2051)
        and cu_q.numel() == 2
        and cu_k.numel() == 2
        and kv_lens.numel() == 1
        and scale == 0.0625
        and _sm90(q.device.index)
        and _triton_38()
    )
    if not static:
        _count(operator, "unmatched", "metadata_mismatch_original")
        return original()
    kv_len = int(kv_lens[0].item())
    if not (224 <= q.shape[0] <= 1024 and 8672 <= kv_len <= 9216):
        _count(operator, cluster, "out_of_range_original")
        return original()
    _count(operator, cluster, "cluster_optimized")
    return sparse_short.sparse_gqa_fwd_s5_short(q, k, v, indices, cu_q, cu_k, kv_lens, scale)


def route_hyper_mix(original: Callable, hyper_input_normed, down_weight, up_weight, hc: int, hs: int):
    """Route the two admitted hyperconnection GEMMs, preserving eager math."""
    m = hyper_input_normed.shape[0] if hyper_input_normed.ndim == 2 else -1
    down = (down_weight.shape[1], down_weight.shape[0]) if down_weight.ndim == 2 else None
    up = (up_weight.shape[1], up_weight.shape[0]) if up_weight.ndim == 2 else None
    relevant = down == (320, 10240) or up in ((160, 2560), (320, 10240))
    if not relevant or not (8128 <= m <= 8256):
        return original()
    lowrank = route_linear(
        lambda: torch.nn.functional.linear(hyper_input_normed, down_weight),
        hyper_input_normed, down_weight.data,
    )
    mixed = torch.nn.functional.silu(lowrank / hc)
    expanded = route_linear(
        lambda: torch.nn.functional.linear(mixed, up_weight), mixed, up_weight.data,
    )
    weights = torch.sigmoid(expanded).unflatten(-1, (hc, hs))
    return (weights * hyper_input_normed.unflatten(-1, (hc, hs))).mean(dim=-2)
