"""T002 shape-specialized and unified FP8 fused-experts launch policies.

Only the two Triton fused-MoE GEMM configurations differ from the frozen S4
baseline. Routing alignment, dynamic activation quantization, SiLU/mul, routed
reduction, output allocation, and stream behavior remain the production calls.
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

import torch
import triton.language as tl

from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    _fused_moe_kernel_sequence,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)

# Mode B is a dimension-based policy, not an exact-M lookup or an assembly of
# Mode A winners. The constants are selected by joint all-signature evaluation.
_MODE_B_UP = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 8,
    "num_stages": 3,
    "num_warps": 4,
}
_MODE_B_DOWN = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 32,
    "num_stages": 3,
    "num_warps": 4,
}

_ACTIVATIONS: Counter = Counter()


def _key(config: dict) -> tuple:
    return tuple(config[name] for name in (
        "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
        "num_stages", "num_warps",
    ))


def activation_records() -> list[dict]:
    """Observed host routes; the UT also checks actual Triton kernel launches."""
    return [
        {"route": route[0], "up_config": route[1], "down_config": route[2],
         "calls": calls}
        for route, calls in sorted(_ACTIVATIONS.items(), key=lambda item: str(item[0]))
    ]


def _validate_common(hidden_states, w1, w2, topk_weights, topk_ids,
                     b1, b2, activation, is_gated,
                     apply_router_weight_on_input, use_fp8_w8a8,
                     use_int8_w8a8, use_int8_w8a16, use_int4_w4a16,
                     per_channel_quant, w1_scale, w2_scale, w1_zp, w2_zp,
                     a1_scale, a2_scale, block_shape, no_combine,
                     routed_scaling_factor, gemm1_alpha, gemm1_limit,
                     filter_expert, swiglu_limit, gate_up_interleaved, a1_q,
                     fuse_swiglu_interleaved) -> None:
    valid = (
        hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous() and hidden_states.stride(1) == 1
        and hidden_states.shape[1] == 2560
        and w1.is_contiguous() and w1.dtype == torch.float8_e4m3fn
        and tuple(w1.shape) == (64, 1280, 2560)
        and w2.is_contiguous() and w2.dtype == torch.float8_e4m3fn
        and tuple(w2.shape) == (64, 2560, 640)
        and w1_scale is not None and w1_scale.dtype == torch.float32
        and w1_scale.is_contiguous() and tuple(w1_scale.shape) == (64, 10, 20)
        and w2_scale is not None and w2_scale.dtype == torch.float32
        and w2_scale.is_contiguous() and tuple(w2_scale.shape) == (64, 20, 5)
        and topk_ids.is_contiguous() and topk_ids.dtype == torch.int32
        and tuple(topk_ids.shape) == (hidden_states.shape[0], 10)
        and topk_weights.is_contiguous() and topk_weights.dtype == torch.float32
        and tuple(topk_weights.shape) == (hidden_states.shape[0], 10)
        and b1 is None and b2 is None and activation == "silu" and is_gated
        and not apply_router_weight_on_input and use_fp8_w8a8
        and not use_int8_w8a8 and not use_int8_w8a16 and not use_int4_w4a16
        and not per_channel_quant and w1_zp is None and w2_zp is None
        and a1_scale is None and a2_scale is None
        and list(block_shape) == [128, 128] and not no_combine
        and routed_scaling_factor is None and gemm1_alpha is None
        and gemm1_limit is None and filter_expert and swiglu_limit is None
        and gate_up_interleaved and a1_q is None
        and not fuse_swiglu_interleaved
    )
    if not valid:
        raise ValueError("outside the validated T002 fused-experts support domain")


def outplace_fused_experts_with_configs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1: Optional[torch.Tensor] = None,
    b2: Optional[torch.Tensor] = None,
    activation: str = "silu",
    is_gated: bool = True,
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    no_combine: bool = False,
    routed_scaling_factor: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_limit: Optional[float] = None,
    filter_expert: bool = True,
    swiglu_limit: Optional[float] = None,
    gate_up_interleaved: bool = True,
    a1_q: Optional[torch.Tensor] = None,
    fuse_swiglu_interleaved: bool = False,
    *,
    up_config: dict,
    down_config: dict,
    route: str = "tuning",
) -> torch.Tensor:
    """Complete public-level call with explicit configs (also used for tuning)."""
    _validate_common(
        hidden_states, w1, w2, topk_weights, topk_ids, b1, b2, activation,
        is_gated, apply_router_weight_on_input, use_fp8_w8a8, use_int8_w8a8,
        use_int8_w8a16, use_int4_w4a16, per_channel_quant, w1_scale, w2_scale,
        w1_zp, w2_zp, a1_scale, a2_scale, block_shape, no_combine,
        routed_scaling_factor, gemm1_alpha, gemm1_limit, filter_expert,
        swiglu_limit, gate_up_interleaved, a1_q, fuse_swiglu_interleaved,
    )
    if up_config["BLOCK_SIZE_M"] != down_config["BLOCK_SIZE_M"]:
        raise ValueError("shared routing alignment requires equal BLOCK_SIZE_M")
    up_config = dict(up_config)
    down_config = dict(down_config)
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, up_config["BLOCK_SIZE_M"], w1.shape[0]
    )
    _ACTIVATIONS[(route, _key(up_config), _key(down_config))] += 1
    return _fused_moe_kernel_sequence(
        hidden_states, w1, w2, topk_weights, topk_ids,
        sorted_token_ids, expert_ids, num_tokens_post_padded,
        up_config, down_config, False, False,
        b1=b1, b2=b2, use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8, use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16, per_channel_quant=per_channel_quant,
        w1_scale=w1_scale, w2_scale=w2_scale, w1_zp=w1_zp, w2_zp=w2_zp,
        a1_scale=a1_scale, a2_scale=a2_scale, block_shape=block_shape,
        activation=activation, is_gated=is_gated, no_combine=no_combine,
        inplace=False, apply_router_weight_on_input=apply_router_weight_on_input,
        routed_scaling_factor=routed_scaling_factor, gemm1_alpha=gemm1_alpha,
        gemm1_limit=gemm1_limit, filter_expert=filter_expert, hooks=None,
        swiglu_limit=swiglu_limit, gate_up_interleaved=gate_up_interleaved,
        a1_q=a1_q, fuse_swiglu_interleaved=fuse_swiglu_interleaved,
    )


def mode_b_outplace_fused_experts(*args, **kwargs) -> torch.Tensor:
    """Unified Mode B: one source and one dimension-based launch/config policy."""
    return outplace_fused_experts_with_configs(
        *args, up_config=_MODE_B_UP, down_config=_MODE_B_DOWN,
        route="mode_b", **kwargs
    )
