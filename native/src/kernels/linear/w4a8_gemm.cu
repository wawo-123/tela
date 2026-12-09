#include "kernels/linear/int4_common.cuh"

#include <stdexcept>
#include <string>

namespace h3::linear::w4a8 {
namespace {

using namespace detail;

struct SmemSvd {
  alignas(128) __nv_bfloat16 T[kBM * kRankTile];
  alignas(128) __nv_bfloat16 Lup[kBN * kRankTile];
};

template <int StagesA>
struct SmemEpilogueT {
  alignas(128) __nv_bfloat16 buf[(StagesA == 2 ? (kBM / 2) : kBM) * (kBN + 8)];
};

template <int StagesA>
union SmemUnionT {
  SmemMainT<StagesA> main;
  SmemSvd svd;
  SmemEpilogueT<StagesA> epi;
};

constexpr std::size_t kSmemBytes = sizeof(SmemUnionT<3>);
constexpr std::size_t kSmemBytes2 = sizeof(SmemUnionT<2>);
static_assert(kSmemBytes == 67840 && kSmemBytes <= 101376 && kSmemBytes2 <= 65536);

struct GemmArgs {
  const std::int8_t* q_x;
  const __half* s_x;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  int M, N, K, s_x_stride, w_scale_stride, rank;
  bool n_serpentine;
};

template <bool IsDualSwiGLU>
__device__ __forceinline__ void add_svd_generic(SmemSvd& svd, const __nv_bfloat16* lora_t, const __nv_bfloat16* lora_up,
                                                int M, int N, int bm, int bn, int rank, float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int n_half = N >> 1;
  auto* sT = reinterpret_cast<std::uint8_t*>(svd.T);
  auto* sL = reinterpret_cast<std::uint8_t*>(svd.Lup);

  for (int r0 = 0; r0 < rank; r0 += kRankTile) {
    const int r_rem = min(kRankTile, rank - r0);
    const int r_chunks = (r_rem + 7) >> 3;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * kThreads, row = idx >> 3, chunk = idx & 7;
      const int g_row = bm + row;
      const bool pred = (g_row < M) && (chunk < r_chunks);
      cp_async_cg_16(sT + swizzle128_offset(row, chunk),
                     lora_t + std::size_t(min(g_row, M - 1)) * rank + (pred ? r0 + chunk * 8 : 0), pred);
    }
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads, row = idx >> 3, chunk = idx & 7;
      const int g_row = map_n_row<IsDualSwiGLU>(bn, n_half, row);
      const bool pred = valid_n_row<IsDualSwiGLU>(bn, N, n_half, row) && (chunk < r_chunks);
      cp_async_cg_16(sL + swizzle128_offset(row, chunk),
                     lora_up + std::size_t(min(g_row, N - 1)) * rank + (pred ? r0 + chunk * 8 : 0), pred);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int k_steps = (r_rem + 15) >> 4;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int b_base = warp_n_base<IsDualSwiGLU>(wn, ni2 * 2);
        const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t lb00, lb10, lb01, lb11;
        ldmatrix_x4(lb00, lb10, lb01, lb11, sL + swizzle128_offset(br, ks * 2 + ((lane >> 3) & 1)));
        const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          std::uint32_t a0, a1, a2, a3;
          const int ra = wm * 64 + mi * 16 + (lane & 15);
          ldmatrix_x4(a0, a1, a2, a3, sT + swizzle128_offset(ra, ks * 2 + (lane >> 4)));
          mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3], a0, a1, a2, a3, lb00, lb10);
          mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3], a0, a1, a2, a3, lb01, lb11);
        }
      }
    }
    __syncthreads();
  }
}

template <EpilogueKind Epilogue, int GroupSize, bool HasBias = false, int StagesA = 3>
__global__ void __launch_bounds__(kThreads, 1) gemm_kernel(GemmArgs a) {
  constexpr bool kDual = (Epilogue == EpilogueKind::DualSwiGLU);
  extern __shared__ std::uint8_t smem_raw[];
  SmemUnionT<StagesA>& sm = *reinterpret_cast<SmemUnionT<StagesA>*>(smem_raw);

  const int n_half = a.N >> 1;
  const int n_tiles = kDual ? ((n_half + 127) / 128) : ((a.N + kBN - 1) / kBN);
  const int m_tiles = (a.M + kBM - 1) / kBM;
  int tile_m = 0, tile_n = 0;
  map_cta(blockIdx.x, m_tiles, n_tiles, a.n_serpentine, tile_m, tile_n);
  const std::uint32_t tm_tn = (static_cast<std::uint32_t>(tile_m) << 16) | static_cast<std::uint32_t>(tile_n);

  float acc[4][8][4];
  run_mainloop<kDual, GroupSize, StagesA>(sm.main, a.q_x, a.s_x, a.q_w, a.w_scale, a.M, a.N, a.K, a.s_x_stride,
                                          a.w_scale_stride, static_cast<int>(tm_tn >> 16) * kBM,
                                          static_cast<int>(tm_tn & 0xffffu) * (kDual ? 128 : kBN), acc);

  const int bm = static_cast<int>(tm_tn >> 16) * kBM;
  const int bn = static_cast<int>(tm_tn & 0xffffu) * (kDual ? 128 : kBN);
  if (a.rank > 0 && a.lora_t != nullptr && a.lora_up != nullptr) {
    if (a.rank == 32) add_svd_r32<kDual>(smem_raw, a.lora_t, a.lora_up, a.M, a.N, bm, bn, acc);
    else add_svd_generic<kDual>(sm.svd, a.lora_t, a.lora_up, a.M, a.N, bm, bn, a.rank, acc);
  }

  const auto [tid, warp, lane, wm, wn, gid, t4] = warp_coord<2>();
  store_epilogue_256<kDual, Epilogue == EpilogueKind::Gate, HasBias, StagesA == 2>(
      sm.epi.buf, acc, a.bias, a.y, a.gate, a.M, a.N, bm, bn, tid, wm, wn, gid, t4);
}

template <EpilogueKind Epilogue, int GroupSize, bool HasBias>
void dispatch_impl(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  const int m_tiles = (x.rows + kBM - 1) / kBM;
  const int n_tiles =
      (Epilogue == EpilogueKind::DualSwiGLU) ? (((w.rows / 2) + 127) / 128) : ((w.rows + kBN - 1) / kBN);
  const int grid = m_tiles * n_tiles;
  if (grid <= 0) return;

  auto run = [&]<int StagesA>(std::size_t smem_bytes) {
    const int dev = configure_smem<gemm_kernel<Epilogue, GroupSize, HasBias, StagesA>>(int(smem_bytes));
    GemmArgs args{static_cast<const std::int8_t*>(x.codes), x.group_scale, x.lora_t,
                  static_cast<const std::uint8_t*>(w.codes), w.w_scale, w.lora_up, w.bias, y, gate,
                  x.rows, w.rows, w.cols, x.scale_stride, w.scale_stride > 0 ? w.scale_stride : w.rows, w.rank,
                  use_n_serpentine_swizzle(dev)};
    gemm_kernel<Epilogue, GroupSize, HasBias, StagesA><<<grid, kThreads, smem_bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
  };
  if (kernels::device_smem_per_block_optin() < int(kSmemBytes)) run.template operator()<2>(kSmemBytes2);
  else run.template operator()<3>(kSmemBytes);
}

template <EpilogueKind Epilogue>
void launch_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream) {
  if (x.rows == 0 || w.rows == 0) {
    H3_CHECK(x.cols == w.cols, "w4a8 gemm: activations have " + std::to_string(x.cols) + " cols, weight has " +
                                   std::to_string(w.cols));
    return;
  }
  const int grp = validate_gemm_args<Epilogue>(x, w, "w4a8 gemm");
  auto run_bias = [&]<bool HasBias>() {
    if (grp == 256) dispatch_impl<Epilogue, 256, HasBias>(x, w, y, gate, stream);
    else if (grp == 128) dispatch_impl<Epilogue, 128, HasBias>(x, w, y, gate, stream);
    else dispatch_impl<Epilogue, 64, HasBias>(x, w, y, gate, stream);
  };
  if constexpr (Epilogue != EpilogueKind::DualSwiGLU) {
    if (w.bias != nullptr) { run_bias.template operator()<true>(); return; }
  }
  run_bias.template operator()<false>();
}

}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_gemm<EpilogueKind::Plain>(x, w, y, Gate{}, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  launch_gemm<EpilogueKind::Gate>(x, w, nullptr, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_gemm<EpilogueKind::DualSwiGLU>(x, w, y, Gate{}, stream);
}

}
