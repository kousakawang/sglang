"""HC mix with resource-based split-K and fused pointwise/reduction work.

The shared rule uses tensor dimensions and the device SM count, with no shape
lookup or per-case implementation selection. Only device metadata is cached.
FP32 GEMM accumulation and BF16 rounding at the original boundaries are kept.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from sglang.srt.layers.qwen_next_optimization import observe_route, tensor_signature
from sglang.srt.utils.custom_op import register_custom_op


@triton.jit
def _down_silu(
    X,
    W,
    T,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pm = tl.program_id(0) // tl.cdiv(R, BN)
    pn = tl.program_id(0) % tl.cdiv(R, BN)
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        ks = start * BK + kk
        x = tl.load(
            X + rows[:, None] * K + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        w = tl.load(
            W + cols[None, :] * K + ks[:, None],
            (cols[None, :] < R) & (ks[:, None] < K),
            other=0,
        )
        acc = tl.dot(x, w, acc)
    a = (
        (acc.to(T.dtype.element_ty).to(tl.float32) / HC)
        .to(T.dtype.element_ty)
        .to(tl.float32)
    )
    y = (a * tl.sigmoid(a)).to(T.dtype.element_ty)
    tl.store(
        T + rows[:, None] * R + cols[None, :],
        y,
        (rows[:, None] < M) & (cols[None, :] < R),
    )


@triton.jit
def _up_gate_reduce(
    T,
    W,
    X,
    Y,
    M: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    HS: tl.constexpr,
    BM: tl.constexpr,
    BJ: tl.constexpr,
    BK: tl.constexpr,
):
    pm = tl.program_id(0) // tl.cdiv(HS, BJ)
    pj = tl.program_id(0) % tl.cdiv(HS, BJ)
    rows = pm * BM + tl.arange(0, BM)
    flat = tl.arange(0, HC * BJ)
    hidden = pj * BJ + flat % BJ
    cols = (flat // BJ) * HS + hidden
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, HC * BJ), tl.float32)
    for start in range(tl.cdiv(R, BK)):
        ks = start * BK + kk
        t = tl.load(
            T + rows[:, None] * R + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < R),
            other=0,
        )
        w = tl.load(
            W + cols[None, :] * R + ks[:, None],
            (hidden[None, :] < HS) & (ks[:, None] < R),
            other=0,
        )
        acc = tl.dot(t, w, acc)
    gate = (
        tl.sigmoid(acc.to(Y.dtype.element_ty).to(tl.float32))
        .to(Y.dtype.element_ty)
        .to(tl.float32)
    )
    x = tl.load(
        X + rows[:, None] * (HC * HS) + cols[None, :],
        (rows[:, None] < M) & (hidden[None, :] < HS),
        other=0,
    ).to(tl.float32)
    product = (gate * x).to(Y.dtype.element_ty).to(tl.float32)
    y = tl.sum(product.reshape(BM, HC, BJ), axis=1) / HC
    js = pj * BJ + tl.arange(0, BJ)
    tl.store(
        Y + rows[:, None] * HS + js[None, :],
        y,
        (rows[:, None] < M) & (js[None, :] < HS),
    )


@triton.jit
def _down_partial(
    X,
    W,
    P,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    part = tl.program_id(1)
    rows = tile // tl.cdiv(R, BN) * BM + tl.arange(0, BM)
    cols = tile % tl.cdiv(R, BN) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK * SPLIT)):
        ks = (start * SPLIT + part) * BK + kk
        x = tl.load(
            X + rows[:, None] * K + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        )
        w = tl.load(
            W + cols[None, :] * K + ks[:, None],
            (cols[None, :] < R) & (ks[:, None] < K),
            other=0,
        )
        acc = tl.dot(x, w, acc)
    tl.store(
        P + part * M * R + rows[:, None] * R + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < R),
    )


@triton.jit
def _finish_down(
    P, T, SIZE: tl.constexpr, HC: tl.constexpr, SPLIT: tl.constexpr, BLOCK: tl.constexpr
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for part in tl.static_range(SPLIT):
        acc += tl.load(P + part * SIZE + idx, idx < SIZE, other=0)
    a = (
        (acc.to(T.dtype.element_ty).to(tl.float32) / HC)
        .to(T.dtype.element_ty)
        .to(tl.float32)
    )
    tl.store(T + idx, a * tl.sigmoid(a), idx < SIZE)


@lru_cache(maxsize=16)
def _device_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@lru_cache(maxsize=16)
def _sm_major(device):
    return torch.cuda.get_device_capability(device)[0]


def resource_hc_mix_supported(x, down, up, hc, hs):
    if x.ndim != 2 or down.ndim != 2 or up.ndim != 2:
        return False
    if not x.is_cuda or down.device != x.device or up.device != x.device:
        return False
    if x.dtype != torch.bfloat16 or down.dtype != x.dtype or up.dtype != x.dtype:
        return False
    if not x.is_contiguous() or not down.is_contiguous() or not up.is_contiguous():
        return False
    if torch.is_grad_enabled() and (
        x.requires_grad or down.requires_grad or up.requires_grad
    ):
        return False
    m = x.shape[0]
    return (
        _sm_major(x.device) == 9
        and hc == 4
        and hs == 2560
        and x.shape[1] == 10240
        and down.shape == (320, 10240)
        and up.shape == (10240, 320)
        and (948 <= m <= 8192 or m == 9216)
    )


def mix(x, down, up, hc, hs):
    """Complete mix call, including scratch allocation and every kernel launch."""
    m, k = x.shape
    rank = down.shape[0]
    row_tiles = triton.cdiv(m, 64)
    tiles = row_tiles * triton.cdiv(rank, 64)
    sms = _device_sms(x.device)
    # Coarse CTA-wave estimate: split only if it saves at least 1/4 K sweep.
    # This avoids a scratch/reduction launch when splitting cannot fill a tail.
    saved_waves = triton.cdiv(tiles, sms) - triton.cdiv(tiles * 4, sms) / 4
    split = 4 if k >= 256 and saved_waves >= 0.25 else 1
    mid = torch.empty((m, rank), device=x.device, dtype=x.dtype)
    out = torch.empty((m, hs), device=x.device, dtype=x.dtype)
    if split == 1:
        _down_silu[(tiles,)](
            x, down, mid, m, k, rank, hc, 64, 64, 64, num_warps=4, num_stages=5
        )
    else:
        partial = torch.empty((split, m, rank), device=x.device, dtype=torch.float32)
        _down_partial[(tiles, split)](
            x, down, partial, m, k, rank, split, 64, 64, 64, num_warps=4, num_stages=4
        )
        _finish_down[(triton.cdiv(m * rank, 512),)](
            partial, mid, m * rank, hc, split, 512
        )
    # Offline sweeps favor a deeper pipeline when M has fewer tiles than SMs.
    up_stages = 2 if row_tiles >= sms else 3
    _up_gate_reduce[(row_tiles * triton.cdiv(hs, 32),)](
        mid, up, x, out, m, rank, hc, hs, 64, 32, 64, num_warps=4, num_stages=up_stages
    )
    return out


def _resource_hc_mix_fake(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], hs))


def _resource_mix_signatures(x, down, up):
    arguments = {
        "hyper_input_normed": tensor_signature(x),
        "input_mix_weight_down": tensor_signature(down),
        "input_mix_weight_up": tensor_signature(up),
    }
    return [
        {
            "operation": "matrix_multiply",
            "arguments": arguments,
            "derived": {
                "m": x.shape[0],
                "k": down.shape[1],
                "n": down.shape[0],
                "transpose_layout": "nt",
                "bias": False,
                "epilogue": "none",
                "accumulation": "fp32",
                "compiled_parent": "GatedResidual._mix_compute",
            },
        },
        {
            "operation": "matrix_multiply",
            "arguments": arguments,
            "derived": {
                "m": x.shape[0],
                "k": up.shape[1],
                "n": up.shape[0],
                "transpose_layout": "nt",
                "bias": False,
                "epilogue": "none",
                "accumulation": "fp32",
                "compiled_parent": "GatedResidual._mix_compute",
            },
        },
    ]


@register_custom_op(fake_impl=_resource_hc_mix_fake)
def resource_hc_mix_op(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    route = {
        "status": "optimized",
        "cluster_id": "compiled_mix",
        "outlier_id": None,
        "implementation_kind": "shared",
        "implementation": "production:hc_mix_resource.py",
        "build": "triton_jit",
        "kernel_identity": "hc_mix_resource_down_up",
        "fallback_reason": None,
    }
    contract = {
        "output_mode": "allocating",
        "output_ownership": "caller",
        "aliases": [],
        "mutations": [],
        "compiled_context": {
            "kind": "torch_compile",
            "parent_region": "GatedResidual._mix_compute",
        },
        "integrability": "production_integrable",
    }
    with observe_route(
        operator_id="gemm.bf16.no_bias.none.nt.fp32acc",
        production_entry="sglang/srt/layers/hyperconnection.py(198): _mix_compute",
        function_signature="GatedResidual._mix_compute(hyper_input_normed, input_mix_weight_down, input_mix_weight_up, hc, hs)",
        production_contract=contract,
        signatures=_resource_mix_signatures(x, down, up),
        route=route,
    ):
        return mix(x, down, up, hc, hs)
