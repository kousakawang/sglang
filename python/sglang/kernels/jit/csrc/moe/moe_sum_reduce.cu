/* Source-visible JIT port of sgl_kernel's full moe_sum_reduce contract. */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace sglang {
namespace moe {

template <typename T>
__device__ __forceinline__ float to_acc(T x) {
  return device::cast<float>(x);
}

template <typename T>
__device__ __forceinline__ T from_acc(float x) {
  return device::cast<T>(x);
}

__device__ __forceinline__ uint4 ldg_cg(const uint4* p) { return __ldg(p); }

union Pack16B {
  uint4 v;
  bf16_t values[8];
};

template <int WARPS_PER_BLOCK>
__global__ void moe_sum_reduce_warp_per_token_vec_kernel(
    const bf16_t* __restrict__ x,
    bf16_t* __restrict__ y,
    const int64_t token_num,
    const int64_t hidden_dim,
    const int64_t topk_num,
    const int64_t stride_token,
    const int64_t stride_topk,
    const int64_t out_stride_token,
    const float scale) {
  constexpr int VEC = 16;
  constexpr int PACKS = VEC / 8;
  const int warp_id = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int64_t t = static_cast<int64_t>(blockIdx.y) * WARPS_PER_BLOCK + warp_id;
  if (t >= token_num) return;
  const int64_t n_chunks = hidden_dim / VEC;
  for (int64_t chunk = static_cast<int64_t>(blockIdx.x) * 32 + lane; chunk < n_chunks;
       chunk += static_cast<int64_t>(gridDim.x) * 32) {
    const int64_t d = chunk * VEC;
    const int64_t base = t * stride_token + d;
    float acc[VEC];
#pragma unroll
    for (int i = 0; i < VEC; ++i) acc[i] = 0.f;
#pragma unroll
    for (int k = 0; k < topk_num; ++k) {
#pragma unroll
      for (int p = 0; p < PACKS; ++p) {
        const int64_t offset = base + static_cast<int64_t>(k) * stride_topk + p * 8;
        Pack16B pack = {ldg_cg(reinterpret_cast<const uint4*>(x + offset))};
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[p * 8 + i] += to_acc(pack.values[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < VEC; ++i) acc[i] *= scale;
#pragma unroll
    for (int p = 0; p < PACKS; ++p) {
      Pack16B outp;
#pragma unroll
      for (int i = 0; i < 8; ++i) outp.values[i] = from_acc<bf16_t>(acc[p * 8 + i]);
      const int64_t dst = t * out_stride_token + d + p * 8;
      *reinterpret_cast<uint4*>(y + dst) = outp.v;
    }
  }
}

template <typename scalar_t, int TOPK, int WARPS_PER_BLOCK>
__global__ void moe_sum_reduce_kernel_warp_token_topk(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const int64_t token_num,
    const int64_t hidden_dim,
    const int64_t stride_token,
    const int64_t stride_topk,
    const int64_t out_stride_token,
    const float scale) {
  const int warp_id = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int64_t t = static_cast<int64_t>(blockIdx.y) * WARPS_PER_BLOCK + warp_id;
  if (t >= token_num) return;
  for (int64_t d = static_cast<int64_t>(blockIdx.x) * 32 + lane; d < hidden_dim;
       d += static_cast<int64_t>(gridDim.x) * 32) {
    float acc = 0.f;
    const int64_t base = t * stride_token + d;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) acc += to_acc(x[base + static_cast<int64_t>(k) * stride_topk]);
    acc *= scale;
    y[t * out_stride_token + d] = from_acc<scalar_t>(acc);
  }
}

template <typename scalar_t, int TOPK>
__global__ void moe_sum_reduce_kernel(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const int64_t token_num,
    const int64_t hidden_dim,
    const int64_t stride_token,
    const int64_t stride_topk,
    const int64_t out_stride_token,
    const float scale) {
  for (int t = blockIdx.y; t < token_num; t += gridDim.y) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < hidden_dim; d += blockDim.x * gridDim.x) {
      const int64_t base = t * stride_token + d;
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; ++k) acc += to_acc(x[base + static_cast<int64_t>(k) * stride_topk]);
      acc *= scale;
      y[t * out_stride_token + d] = from_acc<scalar_t>(acc);
    }
  }
}

template <typename scalar_t>
__global__ void moe_sum_reduce_kernel_general(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const int64_t token_num,
    const int64_t hidden_dim,
    const int64_t stride_token,
    const int64_t stride_topk,
    const int64_t out_stride_token,
    const int topk_num,
    const float scale) {
  for (int t = blockIdx.y; t < token_num; t += gridDim.y) {
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < hidden_dim; d += blockDim.x * gridDim.x) {
      const int64_t base = t * stride_token + d;
      float acc = 0.f;
#pragma unroll 1
      for (int k = 0; k < topk_num; ++k) acc += to_acc(x[base + static_cast<int64_t>(k) * stride_topk]);
      acc *= scale;
      y[t * out_stride_token + d] = from_acc<scalar_t>(acc);
    }
  }
}

template <typename scalar_t, int WARPS_PER_BLOCK>
__global__ void moe_sum_reduce_kernel_warp_token_general(
    const scalar_t* __restrict__ x,
    scalar_t* __restrict__ y,
    const int64_t token_num,
    const int64_t hidden_dim,
    const int64_t stride_token,
    const int64_t stride_topk,
    const int64_t out_stride_token,
    const int topk_num,
    const float scale) {
  const int warp_id = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int64_t t = static_cast<int64_t>(blockIdx.y) * WARPS_PER_BLOCK + warp_id;
  if (t >= token_num) return;
  for (int64_t d = static_cast<int64_t>(blockIdx.x) * 32 + lane; d < hidden_dim;
       d += static_cast<int64_t>(gridDim.x) * 32) {
    float acc = 0.f;
    const int64_t base = t * stride_token + d;
#pragma unroll 1
    for (int k = 0; k < topk_num; ++k) acc += to_acc(x[base + static_cast<int64_t>(k) * stride_topk]);
    acc *= scale;
    y[t * out_stride_token + d] = from_acc<scalar_t>(acc);
  }
}

}  // namespace moe

template <typename scalar_t>
struct MoeSumReduceKernel {
  static void run(tvm::ffi::TensorView input, tvm::ffi::TensorView output, double routed_scaling_factor) {
    using namespace host;
    auto M = SymbolicSize{"token_num"};
    auto T = SymbolicSize{"topk_num"};
    auto K = SymbolicSize{"hidden_dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, T, K}).with_dtype<scalar_t>().with_device(device).verify(input);
    TensorMatcher({M, K}).with_dtype<scalar_t>().with_device(device).verify(output);
    RuntimeCheck(input.is_contiguous(), "expect input to be contiguous");
    RuntimeCheck(output.is_contiguous(), "expect output to be contiguous");

    const int64_t token_num = M.unwrap();
    const int64_t topk_num = T.unwrap();
    const int64_t hidden_dim = K.unwrap();
    const int64_t in_stride_token = input.stride(0);
    const int64_t in_stride_topk = input.stride(1);
    const int64_t out_stride_token = output.stride(0);
    const float scale = static_cast<float>(routed_scaling_factor);
    const scalar_t* x = static_cast<const scalar_t*>(input.data_ptr());
    scalar_t* y = static_cast<scalar_t*>(output.data_ptr());
    const cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
    if (token_num == 0 || hidden_dim == 0) return;

    if constexpr (std::is_same_v<scalar_t, bf16_t>) {
      if (token_num > 256 && hidden_dim % 16 == 0) {
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int THREADS = WARPS_PER_BLOCK * 32;
        const int64_t n_chunks = hidden_dim / 8;
        const int64_t grid_x = std::min<int64_t>((n_chunks + 31) / 32, 65535);
        const int64_t grid_y = std::min<int64_t>((token_num + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, 65535);
        auto kernel = moe::moe_sum_reduce_warp_per_token_vec_kernel<WARPS_PER_BLOCK>;
        LaunchKernel(
            dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)), dim3(THREADS), stream)(
            kernel,
            static_cast<const bf16_t*>(x),
            static_cast<bf16_t*>(y),
            token_num,
            hidden_dim,
            topk_num,
            in_stride_token,
            in_stride_topk,
            out_stride_token,
            scale);
        return;
      }
    }

    if (token_num <= 128) {
      const int block_size = 256;
      const int64_t grid_x = std::min<int64_t>((hidden_dim + block_size - 1) / block_size, 65535);
      const int64_t grid_y = std::min<int64_t>(token_num, 65535);
      const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
      auto launch_topk = [&](auto topk_tag) {
        constexpr int TOPK = decltype(topk_tag)::value;
        auto kernel = moe::moe_sum_reduce_kernel<scalar_t, TOPK>;
        LaunchKernel(grid, dim3(block_size), stream)(
            kernel, x, y, token_num, hidden_dim, in_stride_token, in_stride_topk, out_stride_token, scale);
      };
      switch (topk_num) {
        case 2: launch_topk(std::integral_constant<int, 2>{}); break;
        case 4: launch_topk(std::integral_constant<int, 4>{}); break;
        case 8: launch_topk(std::integral_constant<int, 8>{}); break;
        case 9: launch_topk(std::integral_constant<int, 9>{}); break;
        default: {
          auto kernel = moe::moe_sum_reduce_kernel_general<scalar_t>;
          LaunchKernel(grid, dim3(block_size), stream)(
              kernel, x, y, token_num, hidden_dim, in_stride_token, in_stride_topk, out_stride_token,
              static_cast<int>(topk_num), scale);
        }
      }
      return;
    }

    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int THREADS = WARPS_PER_BLOCK * 32;
    const int64_t grid_x = std::min<int64_t>((hidden_dim + 31) / 32, 65535);
    const int64_t grid_y = std::min<int64_t>((token_num + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, 65535);
    const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y));
    auto launch_topk = [&](auto topk_tag) {
      constexpr int TOPK = decltype(topk_tag)::value;
      auto kernel = moe::moe_sum_reduce_kernel_warp_token_topk<scalar_t, TOPK, WARPS_PER_BLOCK>;
      LaunchKernel(grid, dim3(THREADS), stream)(
          kernel, x, y, token_num, hidden_dim, in_stride_token, in_stride_topk, out_stride_token, scale);
    };
    switch (topk_num) {
      case 2: launch_topk(std::integral_constant<int, 2>{}); break;
      case 4: launch_topk(std::integral_constant<int, 4>{}); break;
      case 8: launch_topk(std::integral_constant<int, 8>{}); break;
      case 9: launch_topk(std::integral_constant<int, 9>{}); break;
      default: {
        auto kernel = moe::moe_sum_reduce_kernel_warp_token_general<scalar_t, WARPS_PER_BLOCK>;
        LaunchKernel(grid, dim3(THREADS), stream)(
            kernel, x, y, token_num, hidden_dim, in_stride_token, in_stride_topk, out_stride_token,
            static_cast<int>(topk_num), scale);
      }
    }
  }
};

}  // namespace sglang
