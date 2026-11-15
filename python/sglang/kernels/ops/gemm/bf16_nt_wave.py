"""One GEMM with a device-resource-based tile-width rule for every shape.

Both widths use BM=64, BK=64, four warps/stages and M grouping=16.
The H20 compiled resources were inspected: BN64 uses 65536 shared bytes and
64 registers/thread; BN128 uses 98304 bytes and at most 120 registers/thread.
Only immutable device metadata is cached. No shapes, inputs or outputs are cached.
"""

from functools import lru_cache
import torch
import triton
from sglang.kernels.ops.gemm.bf16_nt_tiled import gemm as _tiled_gemm


@lru_cache(maxsize=16)
def _capacities(device):
    props = torch.cuda.get_device_properties(device)
    capacities = []
    for shared, registers in ((65536, 64), (98304, 120)):
        resident = min(
            props.shared_memory_per_multiprocessor // shared,
            props.regs_per_multiprocessor // (registers * 128),
            props.max_threads_per_multi_processor // 128,
        )
        capacities.append(props.multi_processor_count * max(1, resident))
    return tuple(capacities)


def tile_width(m, n, device):
    narrow_capacity, wide_capacity = _capacities(device)
    row_tiles = triton.cdiv(m, 64)
    narrow_tiles = row_tiles * triton.cdiv(n, 64)
    wide_tiles = row_tiles * triton.cdiv(n, 128)
    narrow_padding = (
        triton.cdiv(narrow_tiles, narrow_capacity) * narrow_capacity / narrow_tiles
    )
    wide_padding = triton.cdiv(wide_tiles, wide_capacity) * wide_capacity / wide_tiles
    # Use the smaller tile only when its estimated wave utilization improves
    # by more than 5%, leaving margin for its higher per-output tile overhead.
    return 64 if wide_padding > 1.05 * narrow_padding else 128


def gemm(x, w, config=None):
    if config:
        raise ValueError("the resource-based policy has no per-shape overrides")
    bn = tile_width(x.shape[0], w.shape[0], x.device)
    return _tiled_gemm(x, w, (64, bn, 64, 4, 4, 16))
