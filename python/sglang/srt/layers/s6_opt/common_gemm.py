"""FP16/BF16 GEMM adapted from Triton's official matrix-multiplication tutorial.

Upstream v3.7.1 commit f797708c0626e5f9840ca5b0a98790e2c7cb09ad:
https://github.com/triton-lang/triton/blob/f797708c0626e5f9840ca5b0a98790e2c7cb09ad/python/tutorials/03-matrix-multiplication.py

The grouped program mapping, stride pointers, masked K mainloop and masked
output store below derive directly from that tutorial's matmul_kernel. Local
changes remove activation/demo/autotuning, preserve the output tensor's dtype
instead of always casting FP16, and add the shared A @ W.T PyTorch interface.
The original source and its MIT license are retained in _vendor/ and
LICENSE.triton. Do not import the original tutorial: it runs demos at import.

This is a configurable starting point, not an already tuned performance claim.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import triton
import triton.language as tl


UPSTREAM_COMMIT = "f797708c0626e5f9840ca5b0a98790e2c7cb09ad"
UPSTREAM_TAG = "v3.7.1"


@triton.jit
def _gemm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
):
    # Upstream grouped ordering promotes neighboring tiles' L2 data reuse.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # Upstream modulo M/N loads avoid reading invalid rows/columns. Duplicate
    # tail computations are discarded by the final output mask.
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for ki in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - ki * BLOCK_SIZE_K, other=0.0)
        b = tl.load(b_ptrs, mask=offs_k[:, None] < K - ki * BLOCK_SIZE_K, other=0.0)
        accumulator = tl.dot(a, b, accumulator)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # Unlike the tutorial's unconditional FP16 cast, preserve FP16/BF16 out.
    c = accumulator.to(c_ptr.dtype.element_ty)
    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def _validate(a, w, out):
    if not all(isinstance(x, torch.Tensor) for x in (a, w)):
        raise TypeError("A and W must be torch.Tensor")
    if a.ndim != 2 or w.ndim != 2:
        raise ValueError("expected rank-2 A[M,K] and W[N,K]")
    m, k = a.shape
    n, wk = w.shape
    if min(m, n, k) <= 0 or wk != k:
        raise ValueError("expected positive M/N/K and matching input K")
    if not a.is_cuda or w.device != a.device:
        raise ValueError("A and W must use the same CUDA device")
    if a.dtype not in (torch.float16, torch.bfloat16) or w.dtype != a.dtype:
        raise TypeError("A/W must share float16 or bfloat16 dtype")
    if not a.is_contiguous() or not w.is_contiguous():
        raise ValueError("A and W must be contiguous; no packing/copy is performed")
    if a.requires_grad or w.requires_grad:
        raise ValueError("this is a forward-only reference")
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be torch.Tensor")
        if out.device != a.device or out.dtype != a.dtype or tuple(out.shape) != (m, n):
            raise ValueError("out must have input dtype and shape [M,N] on the same CUDA device")
        if not out.is_contiguous() or out.requires_grad:
            raise ValueError("out must be contiguous and not require gradients")
        start, stop = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
        for source in (a, w):
            other_start = source.data_ptr()
            other_stop = other_start + source.numel() * source.element_size()
            if max(start, other_start) < min(stop, other_stop):
                raise ValueError("out must not overlap an input")
    return m, n, k


def _config(tile_m, tile_n, tile_k, group_m, num_warps, num_stages):
    values = (tile_m, tile_n, tile_k, group_m, num_warps, num_stages)
    if any(not isinstance(x, int) or isinstance(x, bool) for x in values):
        raise TypeError("tile/group/warp/stage parameters must be integers")
    if tile_m not in (16, 32, 64, 128, 256) or tile_n not in (16, 32, 64, 128, 256):
        raise ValueError("tile_m/n must be 16/32/64/128/256")
    if tile_k not in (16, 32, 64, 128, 256):
        raise ValueError("tile_k must be 16/32/64/128/256")
    if group_m < 1 or num_warps not in (4, 8) or num_stages not in (1, 2, 3, 4, 5):
        raise ValueError("group_m must be positive; num_warps=4/8; num_stages=1..5")
    return dict(tile_m=tile_m, tile_n=tile_n, tile_k=tile_k, group_m=group_m,
                num_warps=num_warps, num_stages=num_stages)


@dataclass
class PreparedGemm:
    a: torch.Tensor
    w: torch.Tensor
    out: torch.Tensor
    config: dict
    kernel: object = None

    def __call__(self):
        m, k = self.a.shape
        n = self.w.shape[0]
        cfg = self.config
        grid = (triton.cdiv(m, cfg["tile_m"]) * triton.cdiv(n, cfg["tile_n"]),)
        with torch.cuda.device(self.a.device):
            # W[N,K] is B[K,N]'s existing column-major storage. Contiguous
            # storage permits these canonical dense strides even for singleton
            # dimensions whose PyTorch stride may be zero; no copy is made.
            self.kernel = _gemm_kernel[grid](
                self.a, self.w, self.out, m, n, k,
                k, 1, 1, k, n, 1,
                BLOCK_SIZE_M=cfg["tile_m"], BLOCK_SIZE_N=cfg["tile_n"],
                BLOCK_SIZE_K=cfg["tile_k"], GROUP_SIZE_M=cfg["group_m"],
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
            )
        return self.out


def make_runner(a, w, out, *, tile_m=64, tile_n=128, tile_k=32,
                group_m=8, num_warps=4, num_stages=3):
    """Bind buffers; call once before timing/capture to compile on current stream.

    Each call launches on the input device's current PyTorch CUDA stream. The
    caller must compare this prepared path with an equally preallocated baseline.
    """
    if out is None:
        raise ValueError("make_runner requires an explicit output")
    _validate(a, w, out)
    config = _config(tile_m, tile_n, tile_k, group_m, num_warps, num_stages)
    return PreparedGemm(a, w, out, config)


def gemm(a, w, out=None, **config):
    """Compute A[M,K] @ W[N,K].T, preserving FP16/BF16 output dtype.

    M/N/K may be any positive integers; no tile-divisibility or additional base
    alignment requirement is imposed. No hidden cast/copy, fallback or sync.
    """
    _validate(a, w, out)
    if out is None:
        out = torch.empty((a.shape[0], w.shape[0]), device=a.device, dtype=a.dtype)
    return make_runner(a, w, out, **config)()


def export_ptx(runner, path):
    """Write PTX of the actual specialization returned by the latest launch."""
    if runner.kernel is None:
        raise RuntimeError("launch the runner before exporting compiled PTX")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(runner.kernel.asm["ptx"])
    return destination
