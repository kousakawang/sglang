"""Experimental device-counted persistent scheduling of the same FP8 GEMMs.

The grid is independent of routing values. Each CTA reads the device-produced
valid padded count and processes a strided subset of the compact tile domain.
All routing, quantization, allocation and output work remains inside each call.
"""
import torch
import triton.language as tl
from sglang.kernels.ops.moe.fused_moe_triton_kernels import _get_b_tma_desc_cached, _set_triton_tma_allocator

from . import optimized as opt
from .persistent_gemm import persistent_moe_kernel


def _cta_count(device, persistent_ctas):
    if persistent_ctas is None:
        return 2 * torch.cuda.get_device_properties(device).multi_processor_count
    count = int(persistent_ctas)
    if count <= 0:
        raise ValueError('persistent_ctas must be positive or None')
    return count


def launch_gemm(a, b, c, a_scale, b_scale, weights, ids, aligned, top_k,
                weighted, config, persistent_ctas=None):
    """Same launch interface as optimized.launch_gemm, plus resident CTA count.

    `aligned` must come from moe_align_block_size(ignore_invalid_expert=True).
    No routing value or padded count is read back to the host.
    """
    _set_triton_tma_allocator()
    b_desc = _get_b_tma_desc_cached(b, config["BLOCK_SIZE_N"], config["BLOCK_SIZE_K"])
    sorted_ids, experts, count = aligned
    num_ctas = _cta_count(a.device, persistent_ctas)
    persistent_moe_kernel[(num_ctas,)](
        a, None, b, b_desc, None, c, a_scale, b_scale, weights,
        sorted_ids, experts, count, None,
        b.shape[1], b.shape[2], sorted_ids.numel(), ids.numel(),
        a.stride(0), a.stride(1), b.stride(0), b.stride(2), b.stride(1),
        0, 0, c.stride(-2), c.stride(-1),
        a_scale.stride(0), a_scale.stride(1),
        b_scale.stride(0), b_scale.stride(2), b_scale.stride(1),
        128, 128, NUM_CTAS=num_ctas,
        MUL_ROUTED_WEIGHT=weighted, top_k=top_k,
        compute_type=tl.bfloat16, use_fp8_w8a8=True, use_int8_w8a8=False,
        use_int8_w8a16=False, per_channel_quant=False, even_Ks=True,
        c_sorted=False, filter_expert=True,
        swap_ab=(config['BLOCK_SIZE_M'] < 64 and config['BLOCK_SIZE_N'] >= 64),
        FUSE_ADD_TO_OUTPUT=False, MASK_OUTPUT=False, FUSE_SUM_ALL_REDUCE=False,
        LORA_PRESERVE_BASE=False, ROUTER_TOPK=ids.shape[1], **config)


def fused_experts(hidden, w1, w2, weights, ids, w1_scale, w2_scale,
                  config=None, down_config=None, persistent_ctas=None):
    config = opt.CONFIG if config is None else config
    down_config = config if down_config is None else down_config
    assert down_config['BLOCK_SIZE_M'] == config['BLOCK_SIZE_M']
    num_ctas = _cta_count(hidden.device, persistent_ctas)
    aligned = opt.moe_align_block_size(
        ids, config['BLOCK_SIZE_M'], w1.shape[0], ignore_invalid_expert=True)
    a1, s1 = opt.sglang_per_token_group_quant_fp8(hidden, 128)
    gate_up = torch.empty((ids.numel(), w1.shape[1]), device=hidden.device,
                          dtype=hidden.dtype)
    launch_gemm(a1, w1, gate_up, s1, w1_scale, weights, ids, aligned,
                ids.shape[1], False, config, persistent_ctas=num_ctas)
    a2, s2 = opt.fused_activation_quant(gate_up, ids)
    down = torch.empty((ids.numel(), w2.shape[1]), device=hidden.device,
                       dtype=hidden.dtype)
    launch_gemm(a2, w2, down, s2, w2_scale, weights, ids, aligned, 1, True,
                down_config, persistent_ctas=num_ctas)
    with opt.use_symmetric_memory(opt.get_parallel().tp_group,
                                  disabled=not opt.is_allocation_symmetric()):
        out = torch.empty_like(hidden)
    return opt.masked_combine(down, ids, out)
