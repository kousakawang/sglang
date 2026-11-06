#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

// Independent unified implementation: one compile-time-width, grid-stride
// kernel and one launch policy for every runtime row count. No shape dispatch.
namespace {
constexpr int kWidth = 640;
constexpr int kVec = 8;
constexpr int kVecsPerRow = kWidth / kVec;

union Vector {
  uint4 raw;
  __nv_bfloat16 lanes[kVec];
};

__device__ __forceinline__ Vector activate(Vector gate, Vector up) {
  Vector value;
#pragma unroll
  for (int lane = 0; lane < kVec; ++lane) {
    const float g = __bfloat162float(gate.lanes[lane]);
    const float u = __bfloat162float(up.lanes[lane]);
    value.lanes[lane] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * u);
  }
  return value;
}

template <int kThreads, int kItems>
__global__ void unified_filtered_silu(
    const __nv_bfloat16* __restrict__ input,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ expert_ids,
    int64_t rows,
    int expert_step) {
  const int64_t vectors = rows * kVecsPerRow;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kThreads * kItems + threadIdx.x;
#pragma unroll
  for (int item = 0; item < kItems; ++item) {
    const int64_t vector = first + static_cast<int64_t>(item) * kThreads;
    if (vector >= vectors) continue;
    const int64_t row = vector / kVecsPerRow;
    const int column = static_cast<int>(vector - row * kVecsPerRow);
    if (expert_ids[row / expert_step] == -1) continue;
    const int64_t gate_vector = row * (2 * kVecsPerRow) + column;
    const Vector gate = *reinterpret_cast<const Vector*>(input + gate_vector * kVec);
    const Vector up = *reinterpret_cast<const Vector*>(input + (gate_vector + kVecsPerRow) * kVec);
    *reinterpret_cast<Vector*>(out + vector * kVec) = activate(gate, up);
  }
}

void validate(const torch::Tensor& input, const torch::Tensor& out,
              const torch::Tensor& expert_ids, int64_t expert_step) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda() && expert_ids.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "bfloat16 input/out required");
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt, "int32 expert_ids required");
  TORCH_CHECK(input.is_contiguous() && out.is_contiguous() && expert_ids.is_contiguous(),
              "contiguous tensors required");
  TORCH_CHECK(input.dim() == 2 && input.size(1) == 2 * kWidth, "input must be [N,1280]");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == input.size(0) && out.size(1) == kWidth,
              "out must be [N,640]");
  TORCH_CHECK(expert_step >= 1 && expert_ids.dim() == 1 &&
              expert_ids.numel() * expert_step >= input.size(0), "invalid expert filter");
}

void run(torch::Tensor input, torch::Tensor out, torch::Tensor expert_ids,
         int64_t expert_step, int64_t config) {
  validate(input, out, expert_ids, expert_step);
  const int64_t rows = input.size(0);
  if (rows == 0) return;
  const int64_t vectors = rows * kVecsPerRow;
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* in_ptr = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr());
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const auto* ids = expert_ids.data_ptr<int32_t>();
  const int step = static_cast<int>(expert_step);
  // The config argument exists only for offline tuning. The public Python entry
  // fixes one configuration for all signatures; there is no row-count switch.
  switch (config) {
    case 0:
      unified_filtered_silu<128, 1><<<(vectors + 127) / 128, 128, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    case 1:
      unified_filtered_silu<256, 1><<<(vectors + 255) / 256, 256, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    case 2:
      unified_filtered_silu<512, 1><<<(vectors + 511) / 512, 512, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    case 3:
      unified_filtered_silu<128, 2><<<(vectors + 255) / 256, 128, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    case 4:
      unified_filtered_silu<256, 2><<<(vectors + 511) / 512, 256, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    case 5:
      unified_filtered_silu<512, 2><<<(vectors + 1023) / 1024, 512, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    case 6:
      unified_filtered_silu<128, 4><<<(vectors + 511) / 512, 128, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    case 7:
      unified_filtered_silu<256, 4><<<(vectors + 1023) / 1024, 256, 0, stream>>>(in_ptr, out_ptr, ids, rows, step);
      break;
    default:
      TORCH_CHECK(false, "unknown Mode B tuning config");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run, "Unified filtered SiLU tuning entry");
}
