"""S5 cluster-large: one frozen M64/N128 TMA block-FP8 MoE implementation.

The mathematical sequence is the frozen SGLang sequence. TMA and the shared
up/down launch policy are fixed; there is no shape winner table or mode.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import _fused_moe_kernel_sequence
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

DEFAULT_CONFIG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 3,
}
UP_CONFIG: Dict[str, Any] = dict(DEFAULT_CONFIG)
DOWN_CONFIG: Dict[str, Any] = dict(DEFAULT_CONFIG)
UP_TMA = True
DOWN_TMA = True
INVOCATIONS = 0
LAST_CONFIGS: Optional[Dict[str, Dict[str, Any]]] = None


def optimized_outplace_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    b1=None,
    b2=None,
    activation="silu",
    is_gated=True,
    apply_router_weight_on_input=False,
    use_fp8_w8a8=False,
    use_int8_w8a8=False,
    use_int8_w8a16=False,
    use_int4_w4a16=False,
    per_channel_quant=False,
    w1_scale=None,
    w2_scale=None,
    w1_zp=None,
    w2_zp=None,
    a1_scale=None,
    a2_scale=None,
    block_shape=None,
    no_combine=False,
    routed_scaling_factor=None,
    gemm1_alpha=None,
    gemm1_limit=None,
    filter_expert=True,
    swiglu_limit=None,
    gate_up_interleaved=True,
    a1_q=None,
    fuse_swiglu_interleaved=False,
):
    """Out-of-place public contract with one shared up/down config policy."""
    global INVOCATIONS, LAST_CONFIGS
    if not (use_fp8_w8a8 and block_shape == [128, 128]):
        raise ValueError("this optimized domain requires block-wise FP8 [128,128]")
    if hidden_states.shape[1] != w1.shape[2]:
        raise ValueError("hidden size mismatch")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("topk shape mismatch")
    if not (hidden_states.is_contiguous() and w1.is_contiguous() and w2.is_contiguous()):
        raise ValueError("contiguous inputs and weights are required")
    if hidden_states.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("unsupported input dtype")
    if UP_CONFIG["BLOCK_SIZE_M"] != DOWN_CONFIG["BLOCK_SIZE_M"]:
        raise ValueError("up/down BLOCK_SIZE_M must match the shared routing layout")

    config = dict(UP_CONFIG)
    down_config = dict(DOWN_CONFIG)
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, config["BLOCK_SIZE_M"], w1.shape[0]
    )
    INVOCATIONS += 1
    LAST_CONFIGS = {"up": dict(config), "down": dict(down_config)}
    return _fused_moe_kernel_sequence(
        hidden_states, w1, w2, topk_weights, topk_ids,
        sorted_token_ids, expert_ids, num_tokens_post_padded,
        config, down_config, DOWN_TMA, UP_TMA,
        b1=b1, b2=b2,
        use_fp8_w8a8=use_fp8_w8a8,
        use_int8_w8a8=use_int8_w8a8,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        per_channel_quant=per_channel_quant,
        w1_scale=w1_scale, w2_scale=w2_scale,
        w1_zp=w1_zp, w2_zp=w2_zp,
        a1_scale=a1_scale, a2_scale=a2_scale,
        block_shape=block_shape,
        activation=activation, is_gated=is_gated,
        no_combine=no_combine, inplace=False,
        apply_router_weight_on_input=apply_router_weight_on_input,
        routed_scaling_factor=routed_scaling_factor,
        gemm1_alpha=gemm1_alpha, gemm1_limit=gemm1_limit,
        filter_expert=filter_expert, hooks=None,
        swiglu_limit=swiglu_limit,
        gate_up_interleaved=gate_up_interleaved,
        a1_q=a1_q,
        fuse_swiglu_interleaved=fuse_swiglu_interleaved,
    )
