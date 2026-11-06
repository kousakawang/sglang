// T004 Mode B: one runtime-dimensional source and one launch policy for all cases.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace {

__device__ __forceinline__ int warp_inclusive_sum_b(int value) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int other = __shfl_up_sync(0xffffffffu, value, offset);
    if ((threadIdx.x & 31) >= offset) value += other;
  }
  return value;
}

__device__ __forceinline__ void add_histogram_b(
    const int* __restrict__ topk, int numel, bool ignore_invalid, int* counts) {
  int vectors = numel / 4;
  const int4* input4 = reinterpret_cast<const int4*>(topk);
  for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
    int4 value = input4[i];
    if (!(ignore_invalid && value.x < 0)) atomicAdd(counts + value.x + 1, 1);
    if (!(ignore_invalid && value.y < 0)) atomicAdd(counts + value.y + 1, 1);
    if (!(ignore_invalid && value.z < 0)) atomicAdd(counts + value.z + 1, 1);
    if (!(ignore_invalid && value.w < 0)) atomicAdd(counts + value.w + 1, 1);
  }
  for (int i = vectors * 4 + threadIdx.x; i < numel; i += blockDim.x) {
    int value = topk[i];
    if (!(ignore_invalid && value < 0)) atomicAdd(counts + value + 1, 1);
  }
}

__global__ void unified_align_kernel(
    const int* __restrict__ topk,
    int* __restrict__ sorted,
    int* __restrict__ experts,
    int* __restrict__ total_out,
    int* __restrict__ cumsum,
    int num_experts,
    int block_size,
    int numel,
    bool ignore_invalid,
    int max_num_tokens_padded) {
  if (blockIdx.x == 1) {
    int4 fill = make_int4(numel, numel, numel, numel);
    int4* output = reinterpret_cast<int4*>(sorted);
    for (int i = threadIdx.x; i < max_num_tokens_padded / 4; i += blockDim.x) {
      output[i] = fill;
    }
    return;
  }

  extern __shared__ int shared[];
  int* counts = shared;
  int* prefix = counts + num_experts;
  int* warp_totals = prefix + num_experts + 1;
  int tid = threadIdx.x;
  for (int i = tid; i < num_experts; i += blockDim.x) counts[i] = 0;
  __syncthreads();
  add_histogram_b(topk, numel, ignore_invalid, counts);
  __syncthreads();

  int padded = 0;
  if (tid < num_experts) {
    padded = ((counts[tid] + block_size - 1) / block_size) * block_size;
  }
  int inclusive = warp_inclusive_sum_b(padded);
  if ((tid & 31) == 31) warp_totals[tid / 32] = inclusive;
  __syncthreads();
  if (tid < 32) {
    int value = tid < blockDim.x / 32 ? warp_totals[tid] : 0;
    warp_totals[tid] = warp_inclusive_sum_b(value);
  }
  __syncthreads();
  if (tid < num_experts) {
    int warp = tid / 32;
    int warp_offset = warp == 0 ? 0 : warp_totals[warp - 1];
    prefix[tid] = warp_offset + inclusive - padded;
  }
  if (tid == 0) {
    int total = warp_totals[blockDim.x / 32 - 1];
    prefix[num_experts] = total;
    *total_out = total;
  }
  __syncthreads();
  if (tid <= num_experts) cumsum[tid] = prefix[tid];

  int blocks = prefix[num_experts] / block_size;
  for (int block = tid; block < blocks; block += blockDim.x) {
    int left = 0;
    int right = num_experts;
    int start = block * block_size;
    while (left < right) {
      int middle = (left + right) >> 1;
      if (prefix[middle] <= start) left = middle + 1;
      else right = middle;
    }
    experts[block] = left - 2;
  }
}

__global__ void unified_scatter_kernel(
    const int* __restrict__ topk,
    int* __restrict__ sorted,
    int* __restrict__ cursors,
    int numel,
    bool ignore_invalid) {
  int global = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  int vectors = numel / 4;
  const int4* input4 = reinterpret_cast<const int4*>(topk);
  for (int i = global; i < vectors; i += stride) {
    int4 value = input4[i];
    int token = i * 4;
    if (!(ignore_invalid && value.x < 0)) sorted[atomicAdd(cursors + value.x + 1, 1)] = token;
    if (!(ignore_invalid && value.y < 0)) sorted[atomicAdd(cursors + value.y + 1, 1)] = token + 1;
    if (!(ignore_invalid && value.z < 0)) sorted[atomicAdd(cursors + value.z + 1, 1)] = token + 2;
    if (!(ignore_invalid && value.w < 0)) sorted[atomicAdd(cursors + value.w + 1, 1)] = token + 3;
  }
  if (blockIdx.x == 0) {
    for (int i = vectors * 4 + threadIdx.x; i < numel; i += blockDim.x) {
      int value = topk[i];
      if (!(ignore_invalid && value < 0)) sorted[atomicAdd(cursors + value + 1, 1)] = i;
    }
  }
}

}  // namespace

struct S5ModeBKernel {
  static void run(
      tvm::ffi::TensorView topk,
      int64_t num_experts,
      int64_t block_size,
      tvm::ffi::TensorView sorted,
      tvm::ffi::TensorView experts,
      tvm::ffi::TensorView total,
      tvm::ffi::TensorView cumsum,
      bool pad_sorted,
      bool ignore_invalid) {
    using namespace host;
    RuntimeCheck(num_experts > 0 && num_experts <= 1024, "Mode B supports 1..1024 expert buckets");
    RuntimeCheck(block_size > 0, "Mode B requires positive block size");
    RuntimeCheck(pad_sorted, "Mode B requires padded sorted output");
    int numel = static_cast<int>(topk.numel());
    cudaStream_t stream = LaunchKernel::resolve_device(topk.device());
    size_t shared_bytes = (2 * num_experts + 1 + 32) * sizeof(int);
    LaunchKernel(dim3(2), dim3(1024), stream, shared_bytes)(
        unified_align_kernel,
        static_cast<const int*>(topk.data_ptr()),
        static_cast<int*>(sorted.data_ptr()),
        static_cast<int*>(experts.data_ptr()),
        static_cast<int*>(total.data_ptr()),
        static_cast<int*>(cumsum.data_ptr()),
        static_cast<int>(num_experts),
        static_cast<int>(block_size),
        numel,
        ignore_invalid,
        static_cast<int>(sorted.size(0)));
    int scatter_blocks = (numel / 4 + 255) / 256;
    if (numel % 4 != 0) scatter_blocks = max(scatter_blocks, 1);
    LaunchKernel(dim3(scatter_blocks), dim3(256), stream)(
        unified_scatter_kernel,
        static_cast<const int*>(topk.data_ptr()),
        static_cast<int*>(sorted.data_ptr()),
        static_cast<int*>(cumsum.data_ptr()),
        numel,
        ignore_invalid);
  }
};

}  // namespace sglang
