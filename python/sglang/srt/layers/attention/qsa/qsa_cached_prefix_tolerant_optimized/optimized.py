"""Cached-prefix sparse GQA under the user-authorized 2e-2 tolerance.

Large packed-query workloads share K/V across query/head tiles using a fresh
multiplicity mask. Small workloads use the original gathered kernel with N64.
Both paths are allocating and include all preparation in each call.
"""
from .candidate import sparse_gqa as _gathered
from .candidate_densemask import sparse_gqa as _shared_kv


def sparse_gqa(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    if q.shape[0] <= 1024:
        return _gathered(q, k, v, indices, cu_q, cu_k, kv_lens, scale,
                         launch_config=(64, 4, 2))
    return _shared_kv(q, k, v, indices, cu_q, cu_k, kv_lens, scale,
                      block_m=64, block_n=64, warps=4, stages=1)
