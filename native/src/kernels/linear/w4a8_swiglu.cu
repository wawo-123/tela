#include "kernels/linear/int4_common.cuh"

namespace h3::linear::w4a8 {
namespace {

using namespace detail;

constexpr int kRank32 = 32;
constexpr std::size_t kSwiGLUBaseSmem = sizeof(SmemMain) + kBM * 128 * sizeof(__nv_bfloat16) + kBM * sizeof(__half);
constexpr std::size_t kSwiGLUSmem = kSwiGLUBaseSmem + 128;
static_assert(sizeof(SmemMain) == 67840 && sizeof(SwiGLUBranch) * kMaxSwiGLUBranches <= 128 &&
              kSwiGLUSmem == k_swiglu_quant_smem_bytes && kSwiGLUSmem <= 101376);

template <bool HasBranch, bool EmitAct>
__global__ void __launch_bounds__(kThreads, 1) swiglu_quant256_r32_kernel(SwiGLUQuantArgs<std::int8_t> a) {
  extern __shared__ std::uint8_t smem_raw[];

  if constexpr (HasBranch) {
    if (threadIdx.x == 0) {
      auto* sb = reinterpret_cast<SwiGLUBranch*>(smem_raw + kSwiGLUBaseSmem);
#pragma unroll
      for (int bi = 0; bi < kMaxSwiGLUBranches; ++bi) sb[bi] = a.branches[bi];
    }
    __syncthreads();
  }

  int tm = 0, tg = 0;
  map_cta(blockIdx.x, (a.M + kBM - 1) / kBM, a.N_half / 256, a.n_serpentine, tm, tg);
  const std::uint32_t tm_tg = (static_cast<std::uint32_t>(tm) << 16) | static_cast<std::uint32_t>(tg);

  auto& main = *reinterpret_cast<SmemMain*>(smem_raw);

#pragma unroll 1
  for (int sub_out = 0; sub_out < 2; ++sub_out) {
    float acc[4][8][4];
    run_mainloop<true, 256>(main, a.q_x, a.s_x, a.q_w, a.w_scale, a.M, a.N_half * 2, a.K, a.s_x_stride, a.N_half * 2,
                            static_cast<int>(tm_tg >> 16) * kBM,
                            static_cast<int>(tm_tg & 0xffffu) * 256 + sub_out * 128, acc);

    const int bm = static_cast<int>(tm_tg >> 16) * kBM;
    const int bn = static_cast<int>(tm_tg & 0xffffu) * 256 + sub_out * 128;
    const int N = a.N_half * 2;
    const bool has_svd = (a.fc1_rank == kRank32 && a.lora_t != nullptr && a.lora_up != nullptr);
    if constexpr (HasBranch) {
      add_svd_and_branches_smem<true>(smem_raw, a.lora_t, a.lora_up, has_svd,
                                      reinterpret_cast<const SwiGLUBranch*>(smem_raw + kSwiGLUBaseSmem),
                                      a.branch_count, a.M, N, bm, bn, acc, sub_out == 1);
    } else if (has_svd) {
      add_svd_r32<true>(smem_raw, a.lora_t, a.lora_up, a.M, N, bm, bn, acc);
    }

    const auto [tid, warp, lane, wm, wn, gid, t4] = warp_coord<2>();
    auto* sX_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + (sub_out == 0 ? sizeof(SmemMain) : 0));
    store_swiglu_smem<128, true>(acc, sX_dst, wm, wn, gid, t4);
    __syncthreads();
  }

  const int bm = static_cast<int>(tm_tg >> 16) * kBM;
  const int tg_out = static_cast<int>(tm_tg & 0xffffu);
  quantize_and_lora_down_256<false, EmitAct>(smem_raw, sizeof(SmemMain), a.fc2_smooth, a.fc2_lora_down, a.fc2_codes,
                                             a.fc2_s_x, a.fc2_lora_t_f32, a.act_out, a.M, a.N_half, a.fc2_s_stride, bm,
                                             tg_out * 256, tg_out);
}

}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream,
                               const SwiGLUBranch* branches, int branch_count, __nv_bfloat16* act_out) {
  auto plan = plan_swiglu_quant<std::int8_t, false>(x, fc1, fc2, fc2_codes_mem, scratch_f32, branches, branch_count,
                                                    act_out, "w4a8 multiply_swiglu_quantize");
  const int rows = plan.args.M;
  if (rows > 0) {
    const int grid = ((rows + kBM - 1) / kBM) * plan.g_tiles;
    auto launch = [&]<bool HasBr, bool EmitA>() {
      const int dev = configure_smem<swiglu_quant256_r32_kernel<HasBr, EmitA>>(int(kSwiGLUSmem));
      plan.args.n_serpentine = use_n_serpentine_swizzle(dev);
      swiglu_quant256_r32_kernel<HasBr, EmitA><<<grid, kThreads, kSwiGLUSmem, stream>>>(plan.args);
    };
    auto run_br = [&]<bool HasBr>() {
      if (act_out) launch.template operator()<HasBr, true>();
      else launch.template operator()<HasBr, false>();
    };
    if (branch_count > 0) run_br.template operator()<true>();
    else run_br.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
    launch_reduce_lora_t_r32(plan.args.fc2_lora_t_f32, plan.lora_t, rows, plan.g_tiles, stream);
  }
  return plan.coded;
}

}
