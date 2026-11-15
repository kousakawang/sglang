"""FP8 block128 MoE specialization, preserving fresh outputs and dynamic routing.

No weights, routes, outputs, or intermediate results are cached. Alignment,
quantization, allocation, both GEMMs and reduction are part of every call.
"""
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size
from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.runtime_context import get_parallel
from .gemm import fused_moe_kernel
from .elementwise import fused_activation_quant, masked_combine

CONFIG = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128,
              GROUP_SIZE_M=8, num_warps=4, num_stages=3)


def launch_gemm(a, b, c, a_scale, b_scale, weights, ids, aligned, top_k,
                weighted, config):
    sorted_ids, experts, count = aligned
    grid = (triton.cdiv(sorted_ids.numel(), config['BLOCK_SIZE_M']) *
            triton.cdiv(b.shape[1], config['BLOCK_SIZE_N']),)
    fused_moe_kernel[grid](
        a, None, b, None, None, c, a_scale, b_scale, weights,
        sorted_ids, experts, count, None,
        b.shape[1], b.shape[2], sorted_ids.numel(), ids.numel(),
        a.stride(0), a.stride(1), b.stride(0), b.stride(2), b.stride(1),
        0, 0, c.stride(-2), c.stride(-1),
        a_scale.stride(0), a_scale.stride(1),
        b_scale.stride(0), b_scale.stride(2), b_scale.stride(1),
        128, 128, MUL_ROUTED_WEIGHT=weighted, top_k=top_k,
        compute_type=tl.bfloat16, use_fp8_w8a8=True, use_int8_w8a8=False,
        use_int8_w8a16=False, per_channel_quant=False, even_Ks=True,
        c_sorted=False, filter_expert=True,
        swap_ab=(config['BLOCK_SIZE_M'] < 64 and config['BLOCK_SIZE_N'] >= 64),
        FUSE_ADD_TO_OUTPUT=False, MASK_OUTPUT=False, FUSE_SUM_ALL_REDUCE=False,
        LORA_PRESERVE_BASE=False, ROUTER_TOPK=ids.shape[1], **config)


def fused_experts(hidden, w1, w2, weights, ids, w1_scale, w2_scale,
                  config=None, down_config=None):
    config = CONFIG if config is None else config
    down_config = config if down_config is None else down_config
    assert down_config['BLOCK_SIZE_M'] == config['BLOCK_SIZE_M']
    aligned = moe_align_block_size(ids, config['BLOCK_SIZE_M'], w1.shape[0], ignore_invalid_expert=True)
    a1, s1 = sglang_per_token_group_quant_fp8(hidden, 128)
    gate_up = torch.empty((ids.numel(), w1.shape[1]), device=hidden.device, dtype=hidden.dtype)
    launch_gemm(a1, w1, gate_up, s1, w1_scale, weights, ids, aligned, ids.shape[1], False, config)
    a2, s2 = fused_activation_quant(gate_up, ids)
    down = torch.empty((ids.numel(), w2.shape[1]), device=hidden.device, dtype=hidden.dtype)
    launch_gemm(a2, w2, down, s2, w2_scale, weights, ids, aligned, 1, True, down_config)
    with use_symmetric_memory(get_parallel().tp_group, disabled=not is_allocation_symmetric()):
        out = torch.empty_like(hidden)
    return masked_combine(down, ids, out)
