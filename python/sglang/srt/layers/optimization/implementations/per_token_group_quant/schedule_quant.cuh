// T005 Mode B: one unified runtime-group schedule for every selected shape.
#include <gemm/per_token_group_quant.cuh>

namespace sglang::s5_t005_b {

template <typename Trait, bool kUsePDL>
__global__ __launch_bounds__(128) void mode_b_quant_kernel(
    const __grid_constant__ QuantKernelParams params) {
  using namespace device;
  constexpr uint32_t kNumLanes = Trait::kNumLanes;
  constexpr uint32_t kSubwarpsPerBlock = 128 / kNumLanes;
  const uint32_t work_id = blockIdx.x * kSubwarpsPerBlock + threadIdx.x / kNumLanes;
  const uint32_t num_groups = params.scale.num_groups;
  const uint32_t total_work = params.num_tokens * num_groups;
  if (work_id >= total_work) return;
  const uint32_t token_idx = work_id / num_groups;
  const uint32_t group_idx = work_id - token_idx * num_groups;
  const uint32_t lane_id = threadIdx.x % kNumLanes;
  PDLWaitPrimary<kUsePDL>();
  Trait::run(params, 0, token_idx, group_idx, lane_id);
  PDLTriggerSecondary<kUsePDL>();
}

template <
    typename InputType, typename QuantType, uint32_t kGroupSize,
    bool kUe8m0, bool kRowMajor, bool kAligned, bool kFuseSiluAndMul,
    bool kUsePDL>
struct QuantScheduleKernel {
  using Trait = QuantTrait<InputType, QuantType, kGroupSize, kUe8m0, kRowMajor, kAligned, kFuseSiluAndMul>;
  static void run(tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
    using namespace host;
    const auto ctx = build_quant_context<Trait, false>(input, output_q, output_s);
    const auto& p = ctx.params;
    const uint64_t total_work = uint64_t{p.num_tokens} * p.scale.num_groups;
    if (total_work == 0) return;
    constexpr uint64_t kSubwarpsPerBlock = 128 / Trait::kNumLanes;
    const uint32_t num_blocks = static_cast<uint32_t>(div_ceil(total_work, kSubwarpsPerBlock));
    LaunchKernel(num_blocks, 128, ctx.device)
        .config({.use_pdl = kUsePDL})(mode_b_quant_kernel<Trait, kUsePDL>, p);
  }
};

}  // namespace sglang::s5_t005_b
