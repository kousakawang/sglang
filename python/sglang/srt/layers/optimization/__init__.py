"""Default-off S6 unified-winner routing with lazy implementation imports."""
from __future__ import annotations

import os

import torch

_ENABLED_MODE = "b"
_FUSED_ROWS = frozenset((8192, 8188, 8129, 8144, 8164, 8180))
_ALIGN_ROWS = _FUSED_ROWS
_QUANT_SHAPES = frozenset(
    ((8192, 2560), (81920, 640), (8188, 2560), (81880, 640), (8129, 2560), (8144, 2560))
)
_ACTIVATION_ROWS = frozenset((81920, 81880, 81290, 81440, 81640, 81800))


def mode() -> str:
    value = os.environ.get("SGLANG_OPT_MODE", "off").strip().lower()
    if value not in ("off", _ENABLED_MODE):
        raise ValueError(
            f"SGLANG_OPT_MODE must be 'off' or '{_ENABLED_MODE}' on this branch; got {value!r}"
        )
    return value


def configure_mm() -> None:
    # aten::mm has no accepted Mode B winner and remains original closed AOT.
    mode()


def _tensor(t, *, dtype, shape=None, stride=None) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dtype == dtype
        and t.layout == torch.strided
        and t.storage_offset() == 0
        and (shape is None or tuple(t.shape) == shape)
        and (stride is None or tuple(t.stride()) == stride)
    )


def get_fused_experts(arguments):
    if mode() != "b":
        return None
    h = arguments["hidden_states"]
    w1 = arguments["w1"]
    w2 = arguments["w2"]
    ids = arguments["topk_ids"]
    weights = arguments["topk_weights"]
    w1s = arguments["w1_scale"]
    w2s = arguments["w2_scale"]
    rows = h.shape[0] if isinstance(h, torch.Tensor) and h.ndim == 2 else -1
    tensors = (
        _tensor(h, dtype=torch.bfloat16, shape=(rows, 2560), stride=(2560, 1))
        and _tensor(w1, dtype=torch.float8_e4m3fn, shape=(64, 1280, 2560), stride=(3276800, 2560, 1))
        and _tensor(w2, dtype=torch.float8_e4m3fn, shape=(64, 2560, 640), stride=(1638400, 640, 1))
        and _tensor(ids, dtype=torch.int32, shape=(rows, 10), stride=(10, 1))
        and _tensor(weights, dtype=torch.float32, shape=(rows, 10), stride=(10, 1))
        and _tensor(w1s, dtype=torch.float32, shape=(64, 10, 20), stride=(200, 20, 1))
        and _tensor(w2s, dtype=torch.float32, shape=(64, 20, 5), stride=(100, 5, 1))
        and len({t.data_ptr() for t in (h, w1, w2, ids, weights, w1s, w2s)}) == 7
        and all(t.device == h.device for t in (w1, w2, ids, weights, w1s, w2s))
    )
    scalars = (
        rows in _FUSED_ROWS
        and arguments["b1"] is None and arguments["b2"] is None
        and arguments["activation"] == "silu" and arguments["is_gated"]
        and not arguments["apply_router_weight_on_input"] and arguments["use_fp8_w8a8"]
        and not arguments["use_int8_w8a8"] and not arguments["use_int8_w8a16"]
        and not arguments["use_int4_w4a16"] and not arguments["per_channel_quant"]
        and arguments["w1_zp"] is None and arguments["w2_zp"] is None
        and arguments["a1_scale"] is None and arguments["a2_scale"] is None
        and arguments["block_shape"] == [128, 128] and not arguments["no_combine"]
        and arguments["routed_scaling_factor"] is None
        and arguments["gemm1_alpha"] is None and arguments["gemm1_limit"] is None
        and arguments["filter_expert"] and arguments["swiglu_limit"] is None
        and arguments["gate_up_interleaved"] and arguments["a1_q"] is None
        and not arguments["fuse_swiglu_interleaved"]
    )
    if not (tensors and scalars):
        return None
    from .implementations.fused_experts.opt_fused_experts import mode_b_outplace_fused_experts

    return mode_b_outplace_fused_experts


def get_sum_reduce(input_tensor, output_tensor, scale):
    # No Mode B winner: retain the S3 JIT/original-AOT selection.
    mode()
    return None


def get_align(topk_ids, block_size, num_experts, ignore_invalid_expert):
    rows = topk_ids.shape[0] if topk_ids.ndim == 2 else -1
    if mode() != "b" or rows not in _ALIGN_ROWS:
        return None
    if not (
        _tensor(topk_ids, dtype=torch.int32, shape=(rows, 10), stride=(10, 1))
        and block_size == 64 and num_experts == 64 and not ignore_invalid_expert
    ):
        return None
    from .implementations.moe_align_block_size.mode_b import moe_align_block_size

    return moe_align_block_size


def get_quant(arguments):
    if mode() != "b":
        return None
    x = arguments["x"]
    if not (
        isinstance(x, torch.Tensor) and x.ndim == 2 and tuple(x.shape) in _QUANT_SHAPES
        and _tensor(x, dtype=torch.bfloat16, stride=(x.shape[1], 1))
        and arguments["group_size"] == 128 and arguments["eps"] == 1e-10
        and not arguments["column_major_scales"] and not arguments["scale_tma_aligned"]
        and not arguments["scale_ue8m0"] and not arguments["fuse_silu_and_mul"]
        and arguments["masked_m"] is None and arguments["output_q"] is None
        and arguments["output_s"] is None
    ):
        return None
    from .implementations.per_token_group_quant.implementation import sglang_per_token_group_quant_fp8

    return sglang_per_token_group_quant_fp8


def get_activation(op_name, x, out, expert_ids, expert_step):
    rows = x.shape[0] if x.ndim == 2 else -1
    if mode() != "b" or rows not in _ACTIVATION_ROWS:
        return None
    if not (
        _tensor(x, dtype=torch.bfloat16, shape=(rows, 1280), stride=(1280, 1))
        and _tensor(out, dtype=torch.bfloat16, shape=(rows, 640), stride=(640, 1))
        and _tensor(expert_ids, dtype=torch.int32, shape=(rows,), stride=(1,))
        and x.device == out.device == expert_ids.device
        and len({x.data_ptr(), out.data_ptr(), expert_ids.data_ptr()}) == 3
        and op_name == "silu" and expert_step == 1
    ):
        return None
    from .implementations.activation.mode_b import run_activation_filtered_mode_b

    return run_activation_filtered_mode_b
