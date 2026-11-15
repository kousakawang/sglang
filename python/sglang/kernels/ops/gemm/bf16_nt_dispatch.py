"""Fail-closed dispatch for the externally validated BF16 NT GEMM routes."""

from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.layers.qwen_next_optimization import (
    observe_route,
    tensor_signature,
)
from sglang.srt.utils.custom_op import register_custom_op

_CASE_170_CONFIG = (64, 64, 64, 4, 4, 8, False, 1)
_OPERATOR_ID = "gemm.bf16.no_bias.none.nt.fp32acc"
_PRODUCTION_ENTRY = "sglang/srt/layers/quantization/unquant.py(494): apply"
_FUNCTION_SIGNATURE = "UnquantizedLinearMethod.apply(self, layer, x, bias=None)"
_CONTRACT = {
    "output_mode": "allocating",
    "output_ownership": "caller",
    "aliases": [],
    "mutations": [],
    "compiled_context": {"kind": "eager", "parent_region": _PRODUCTION_ENTRY},
    "integrability": "production_integrable",
}


@lru_cache(maxsize=16)
def _sm_major(device: torch.device) -> int:
    return torch.cuda.get_device_capability(device)[0]


def _metadata_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.ndim == 2
        and weight.ndim == 2
        and x.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and (
            not torch.is_grad_enabled() or not (x.requires_grad or weight.requires_grad)
        )
        and x.shape[1] == weight.shape[1]
        and min(*x.shape, *weight.shape) > 0
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and _sm_major(x.device) == 9
    )


def bf16_nt_signature(x: torch.Tensor, weight: torch.Tensor) -> dict:
    k = x.shape[-1]
    m = x.numel() // k
    n = weight.shape[0]
    return {
        "operation": "matrix_multiply",
        "arguments": {"x": tensor_signature(x), "weight": tensor_signature(weight)},
        "derived": {
            "m": m,
            "k": k,
            "n": n,
            "transpose_layout": "nt",
            "bias": False,
            "epilogue": "none",
            "accumulation": "fp32",
        },
    }


def _decision(status: str, **kwargs) -> dict:
    result = {
        "status": status,
        "route": None,
        "cluster_id": None,
        "outlier_id": None,
        "implementation_kind": "original",
        "implementation": "original_closed_aot",
        "build": "original_aot",
        "kernel_identity": "original_cublas_or_dispatch",
        "fallback_reason": None if status == "optimized" else status,
    }
    result.update(kwargs)
    return result


def bf16_nt_route_details(x: torch.Tensor, weight: torch.Tensor) -> dict:
    if not _metadata_supported(x, weight):
        return _decision("metadata_mismatch_original")
    m, k = x.shape
    n = weight.shape[0]
    if (m, k, n) == (8192, 2560, 4096):
        return _decision(
            "optimized",
            route="case_170_tma",
            outlier_id="case-170-exact-tma",
            implementation_kind="exact_outlier",
            implementation="production:bf16_nt_tma_case_170",
            build="triton_jit",
            kernel_identity="bf16_nt_tma_case_170",
        )
    if (k, n) == (1536, 2560) and m == 1024:
        return _decision("exact_excluded_original", cluster_id="eager_k1536_n2560")
    if (k, n) == (1536, 2560) and (948 <= m <= 8192 or m == 9216):
        return _decision(
            "optimized",
            route="shared_wave",
            cluster_id="eager_k1536_n2560",
            implementation_kind="shared",
            implementation="production:bf16_nt_wave.py",
            build="triton_jit",
            kernel_identity="bf16_nt_wave",
        )
    return _decision("out_of_validated_range_original")


def bf16_nt_route(x: torch.Tensor, weight: torch.Tensor) -> Optional[str]:
    return bf16_nt_route_details(x, weight)["route"]


def _run_optimized(route: str, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    with torch.cuda.device(x.device):
        if route == "case_170_tma":
            from sglang.kernels.ops.gemm.bf16_nt_tma import gemm

            return gemm(x, weight, _CASE_170_CONFIG)
        from sglang.kernels.ops.gemm.bf16_nt_wave import gemm

        return gemm(x, weight)


def _bf16_nt_optimized_fake(
    x: torch.Tensor, weight: torch.Tensor, route: str
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(fake_impl=_bf16_nt_optimized_fake)
def bf16_nt_optimized_op(
    x: torch.Tensor, weight: torch.Tensor, route: str
) -> torch.Tensor:
    decision = bf16_nt_route_details(x, weight)
    if decision["route"] != route or route is None:
        raise RuntimeError(f"BF16 NT route changed before execution: {route}")
    with observe_route(
        operator_id=_OPERATOR_ID,
        production_entry=_PRODUCTION_ENTRY,
        function_signature=_FUNCTION_SIGNATURE,
        production_contract=_CONTRACT,
        signatures=[{"canonical": bf16_nt_signature(x, weight)}],
        route=decision,
    ):
        return _run_optimized(route, x, weight)


def bf16_nt_gemm_with_fallback(x, weight, original):
    decision = bf16_nt_route_details(x, weight)
    if decision["route"] is not None:
        if torch.compiler.is_compiling():
            return bf16_nt_optimized_op(x, weight, decision["route"])
        with observe_route(
            operator_id=_OPERATOR_ID,
            production_entry=_PRODUCTION_ENTRY,
            function_signature=_FUNCTION_SIGNATURE,
            production_contract=_CONTRACT,
            signatures=[{"canonical": bf16_nt_signature(x, weight)}],
            route=decision,
        ):
            return _run_optimized(decision["route"], x, weight)
    with observe_route(
        operator_id=_OPERATOR_ID,
        production_entry=_PRODUCTION_ENTRY,
        function_signature=_FUNCTION_SIGNATURE,
        production_contract=_CONTRACT,
        signatures=[{"canonical": bf16_nt_signature(x, weight)}],
        route=decision,
    ):
        return original()


def bf16_nt_gemm(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    route = bf16_nt_route(x, weight)
    if route is None:
        return None
    return _run_optimized(route, x, weight)
