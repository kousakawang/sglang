"""Exact no-prefix sparse GQA outlier implementation.

Int32 multiplicity counters, actual key bounds, and input-derived occupancy
flags use BM64/BN64, 4 warps and 1 stage. Every call rebuilds all scratch.
The production entry guards the frozen case-017 metadata before calling this.
"""
from .candidate_occupancy import sparse_gqa as _occupied


def sparse_gqa(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    return _occupied(
        q,
        k,
        v,
        max_seqlen_k,
        indices,
        cu_seqlens,
        scale,
        block_m=64,
        block_n=64,
        warps=4,
        stages=1,
    )
