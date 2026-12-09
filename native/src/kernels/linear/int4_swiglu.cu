#include "kernels/linear/int4_common.cuh"

namespace h3::linear::int4 {
namespace {

using namespace detail;

struct StageBuf128 {
  alignas(128) std::uint8_t A[kBM * (kBK / 2)];
  alignas(128) std::uint8_t B[kBN * (kBK / 2)];
  alignas(128) __half sA[kBM];
  alignas(128) __half sB[kBN];
};

// 50,176 B SMEM (0 spills): sub-tile 0 writes SwiGLU into sX0; sub-tile 1 reuses offset 0 for sX1 before quantize + fc2.lora_down.
constexpr std::size_t kSwiGLUQuantSmem = 2 * sizeof(StageBuf128) + kBM * 64 * sizeof(__nv_bfloat16);
static_assert(kSwiGLUQuantSmem == k_swiglu_quant128_smem_bytes);

__device__ __forceinline__ void swiglu_quant_subtile(const SwiGLUQuantArgs<std::uint8_t>& a, std::uint8_t* smem_raw,
                                                     int bm, int bn_grp, int sub) {
  auto* stages = reinterpret_cast<StageBuf128*>(smem_raw);
  const auto [tid, warp, lane, wm, wn, gid, t4] = warp_coord<1>();
  const int bn = bn_grp + sub * 64;
  const int N = a.N_half * 2;
  const int k_bytes = a.K >> 1;
  const int num_k_tiles = a.K / kBK;

  auto global_n_row = [&](int r) -> int { return (r < 64) ? (bn + r) : (a.N_half + bn + (r - 64)); };

  auto issue_stage = [&](int kt, int st) {
    const int k_byte_off = kt * 64;
    StageBuf128& buf = stages[st];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 2, c = idx & 3;
      const int ga = bm + r;
      cp_async_cg_16(buf.A + swizzle64_offset(r, c),
                     a.q_x + std::size_t(min(ga, a.M - 1)) * k_bytes + k_byte_off + c * 16, ga < a.M);
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * kThreads;
      const int r = idx >> 2, c = idx & 3;
      const int gb = global_n_row(r);
      cp_async_cg_16(buf.B + swizzle64_offset(r, c),
                     a.q_w + std::size_t(gb) * k_bytes + k_byte_off + c * 16, true);
    }
    if (tid < 16) {
      const int r = tid * 8, m_row = bm + r;
      const bool pred = (m_row < a.M);
      cp_async_cg_16(&buf.sA[r], &a.s_x[std::size_t(kt) * a.s_x_stride + (pred ? m_row : 0)], pred);
    } else if (tid < 32) {
      const int r = (tid - 16) * 8, n_row = global_n_row(r);
      cp_async_cg_16(&buf.sB[r], &a.w_scale[std::size_t(kt) * N + n_row], true);
    }
    cp_async_commit();
  };

  float acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  if (num_k_tiles > 0) {
    issue_stage(0, 0);
    cp_async_wait<0>();
  }
  __syncthreads();

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st = kt & 1;
    if (kt + 1 < num_k_tiles) issue_stage(kt + 1, st ^ 1);

    const StageBuf128& buf = stages[st];
#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (64 + wn * 32 + (ni2 - 2) * 16);
      const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
      const int bc = (lane >> 3) & 1;
      std::uint32_t b00, b10, b01, b11, c00, c10, c01, c11;
      ldmatrix_x4(b00, b10, b01, b11, buf.B + swizzle64_offset(br, bc));
      ldmatrix_x4(c00, c10, c01, c11, buf.B + swizzle64_offset(br, 2 + bc));
      const float2 sw0 = __half22float2(*reinterpret_cast<const __half2*>(&buf.sB[b_base + t4 * 2]));
      const float2 sw1 = __half22float2(*reinterpret_cast<const __half2*>(&buf.sB[b_base + 8 + t4 * 2]));
      const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        std::uint32_t a0, a1, a2, a3;
        const int ra = wm * 64 + mi * 16 + (lane & 15);
        std::int32_t d0, d1, d2, d3, e0, e1, e2, e3;
        ldmatrix_x4(a0, a1, a2, a3, buf.A + swizzle64_offset(ra, lane >> 4));
        mma_s4_m16n8k64_zero(d0, d1, d2, d3, a0, a1, a2, a3, b00, b10);
        mma_s4_m16n8k64_zero(e0, e1, e2, e3, a0, a1, a2, a3, b01, b11);
        ldmatrix_x4(a0, a1, a2, a3, buf.A + swizzle64_offset(ra, 2 + (lane >> 4)));
        mma_s4_m16n8k64_acc(d0, d1, d2, d3, a0, a1, a2, a3, c00, c10);
        mma_s4_m16n8k64_acc(e0, e1, e2, e3, a0, a1, a2, a3, c01, c11);
        const int r0 = wm * 64 + mi * 16 + gid;
        accumulate_s4_pair(d0, d1, d2, d3, e0, e1, e2, e3, __half2float(buf.sA[r0]), __half2float(buf.sA[r0 + 8]), sw0,
                           sw1, acc[mi][n0], acc[mi][n1]);
      }
    }
    if (kt + 1 < num_k_tiles) cp_async_wait<0>();
    __syncthreads();
  }

  if (a.fc1_rank == kRankTile && a.lora_t != nullptr && a.lora_up != nullptr) {
    std::uint8_t* sT_ptr = reinterpret_cast<std::uint8_t*>(&stages[0]);
    std::uint8_t* sL_ptr = reinterpret_cast<std::uint8_t*>(&stages[1]);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads;
      const int row = idx >> 3, chunk = idx & 7;
      const int g_row = bm + row;
      cp_async_cg_16(sT_ptr + swizzle128_offset(row, chunk),
                     a.lora_t + std::size_t(min(g_row, a.M - 1)) * kRankTile + chunk * 8, g_row < a.M);
    }
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads;
      const int row = idx >> 3, chunk = idx & 7;
      const int g_row = global_n_row(row);
      cp_async_cg_16(sL_ptr + swizzle128_offset(row, chunk),
                     a.lora_up + std::size_t(g_row) * kRankTile + chunk * 8, true);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int b_base = (ni2 < 2) ? (wn * 32 + ni2 * 16) : (64 + wn * 32 + (ni2 - 2) * 16);
        const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
        const int bc = ks * 2 + ((lane >> 3) & 1);
        std::uint32_t b00, b10, b01, b11;
        ldmatrix_x4(b00, b10, b01, b11, sL_ptr + swizzle128_offset(br, bc));
        const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          std::uint32_t a0, a1, a2, a3;
          const int r = wm * 64 + mi * 16 + (lane & 15);
          ldmatrix_x4(a0, a1, a2, a3, sT_ptr + swizzle128_offset(r, ks * 2 + (lane >> 4)));
          mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3], a0, a1, a2, a3, b00, b10);
          mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3], a0, a1, a2, a3, b01, b11);
        }
      }
    }
    __syncthreads();
  }

  __nv_bfloat16* sX_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + (sub == 0 ? (2 * sizeof(StageBuf128)) : 0));
  store_swiglu_smem<64, true>(acc, sX_dst, wm, wn, gid, t4);
  __syncthreads();
}

__device__ __noinline__ void quantize_and_lora_down_128(const __nv_bfloat16* fc2_smooth,
                                                        const __nv_bfloat16* fc2_lora_down, std::uint8_t* fc2_codes,
                                                        __half* fc2_s_x, float* fc2_lora_t_f32, int M, int N_half,
                                                        int fc2_s_stride, int bm, int bn_grp) {
  extern __shared__ std::uint8_t smem_raw[];
  const auto [tid, warp, lane, wm, wn, gid, t4] = warp_coord<1>();

  __nv_bfloat16* sX0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 2 * sizeof(StageBuf128));
  __nv_bfloat16* sX1 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  __nv_bfloat16* sL0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
  __nv_bfloat16* sL1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
  __half* sSc = reinterpret_cast<__half*>(smem_raw + 32768);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = tid + i * kThreads;
    const int r = idx >> 3, c = (idx & 7) << 3;
    cp_async_cg_16(&sL0[swz_bf16_64(r, c)], fc2_lora_down + std::size_t(r) * N_half + bn_grp + c, true);
    cp_async_cg_16(&sL1[swz_bf16_64(r, c)], fc2_lora_down + std::size_t(r) * N_half + bn_grp + 64 + c, true);
  }
  cp_async_commit();

  const int hw = tid >> 4;
  const int t16 = tid & 15;
  float inv_sm[8];
  load_inv_smooth(fc2_smooth, bn_grp + t16 * 8, inv_sm);
  const __nv_bfloat16* sX_src = (t16 < 8) ? sX0 : sX1;
  const int c_x = (t16 & 7) << 3;

#pragma unroll 1
  for (int ri = 0; ri < 16; ++ri) {
    const int lr = hw + ri * 8;
    const int g_row = bm + lr;
    float v[8];
    unpack_bf16(*reinterpret_cast<const uint4*>(sX_src + swz_bf16_64(lr, c_x)), v);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
    walsh_hadamard<128>(v, t16);
    __half s_h;
    const std::uint32_t pk = quantize_group_pack<128>(v, 1.f, s_h);
    if (g_row < M) {
      *reinterpret_cast<std::uint32_t*>(fc2_codes + std::size_t(g_row) * (N_half >> 1) + (bn_grp >> 1) + t16 * 4) = pk;
      if (t16 == 0) sSc[lr] = s_h;
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  if (bm + tid < fc2_s_stride)
    fc2_s_x[std::size_t(bn_grp >> 7) * fc2_s_stride + bm + tid] = (bm + tid < M) ? sSc[tid] : __float2half(0.f);

  const int b_r = wn * 32 + (lane & 7) + ((lane & 16) >> 1), b_c = ((lane >> 3) & 1) << 3;
#pragma unroll 1
  for (int m_half = 0; m_half < 2; ++m_half) {
    float lacc[2][4][4] = {{{0.f}}};
#pragma unroll
    for (int half_k = 0; half_k < 2; ++half_k) {
      const __nv_bfloat16* sXh = (half_k == 0) ? sX0 : sX1;
      const __nv_bfloat16* sLh = (half_k == 0) ? sL0 : sL1;
#pragma unroll 1
      for (int ks = 0; ks < 4; ++ks) {
        std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          const int ar = wm * 64 + m_half * 32 + mi * 16 + (lane & 15);
          const int ac = ks * 16 + ((lane >> 4) << 3);
          ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sXh[swz_bf16_64(ar, ac)]);
        }
#pragma unroll
        for (int ni2 = 0; ni2 < 2; ++ni2) {
          std::uint32_t b00, b10, b01, b11;
          ldmatrix_x4(b00, b10, b01, b11, &sLh[swz_bf16_64(b_r + ni2 * 16, ks * 16 + b_c)]);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            mma_bf16_m16n8k16(lacc[mi][2 * ni2][0], lacc[mi][2 * ni2][1], lacc[mi][2 * ni2][2], lacc[mi][2 * ni2][3],
                              a0[mi], a1[mi], a2[mi], a3[mi], b00, b10);
            mma_bf16_m16n8k16(lacc[mi][2 * ni2 + 1][0], lacc[mi][2 * ni2 + 1][1], lacc[mi][2 * ni2 + 1][2],
                              lacc[mi][2 * ni2 + 1][3], a0[mi], a1[mi], a2[mi], a3[mi], b01, b11);
          }
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = bm + wm * 64 + m_half * 32 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int c0 = wn * 32 + ni * 8 + t4 * 2;
        if (r0 < M) {
          atomicAdd(fc2_lora_t_f32 + std::size_t(r0) * kRankTile + c0, lacc[mi][ni][0]);
          atomicAdd(fc2_lora_t_f32 + std::size_t(r0) * kRankTile + c0 + 1, lacc[mi][ni][1]);
        }
        if (r1 < M) {
          atomicAdd(fc2_lora_t_f32 + std::size_t(r1) * kRankTile + c0, lacc[mi][ni][2]);
          atomicAdd(fc2_lora_t_f32 + std::size_t(r1) * kRankTile + c0 + 1, lacc[mi][ni][3]);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 2)
    gemm_swiglu_quant128_kernel(SwiGLUQuantArgs<std::uint8_t> a) {
  extern __shared__ std::uint8_t smem_raw[];

  int tm = 0, tg = 0;
  map_cta_swizzle(blockIdx.x, (a.M + kBM - 1) / kBM, a.N_half / 128, a.n_serpentine, tm, tg);
  const int bm = tm * kBM;
  const int bn_grp = tg * 128;

  swiglu_quant_subtile(a, smem_raw, bm, bn_grp, 0);
  swiglu_quant_subtile(a, smem_raw, bm, bn_grp, 1);

  quantize_and_lora_down_128(a.fc2_smooth, a.fc2_lora_down, a.fc2_codes, a.fc2_s_x, a.fc2_lora_t_f32, a.M, a.N_half,
                             a.fc2_s_stride, bm, bn_grp);
}

constexpr int kBM_SQ256 = 128;
constexpr int kThreadsSQ256 = 256;
constexpr int kRank32 = 32;

struct MainSmemSQ256 {
  alignas(128) std::uint8_t A[2][kBM_SQ256 * 128];
  alignas(128) std::uint8_t B[2][128 * 128];
  alignas(128) __half sA[2][kBM_SQ256];
  alignas(128) __half sB[2][128];
};

constexpr std::size_t kSwiGLUQuant256Smem =
    sizeof(MainSmemSQ256) + kBM_SQ256 * 128 * sizeof(__nv_bfloat16) + kBM_SQ256 * sizeof(__half);
static_assert(sizeof(MainSmemSQ256) == 66560 && kSwiGLUQuant256Smem == k_swiglu_quant256_smem_bytes &&
              kSwiGLUQuant256Smem <= 101376);

template <bool HasBranch, bool EmitAct>
__global__ void __launch_bounds__(kThreadsSQ256, 1)
    gemm_swiglu_quant256_r32_kernel(SwiGLUQuantArgs<std::uint8_t> a) {
  extern __shared__ std::uint8_t smem_raw[];

  int tm = 0, tg = 0;
  map_cta_swizzle(blockIdx.x, (a.M + kBM_SQ256 - 1) / kBM_SQ256, a.N_half / 256, a.n_serpentine, tm, tg);
  const int bm = tm * kBM_SQ256;
  const int bn_grp = tg * 256;

  auto& main = *reinterpret_cast<MainSmemSQ256*>(smem_raw);
  const auto [tid, warp, lane, wm, wn, gid, t4] = warp_coord<2>();
  const int N = a.N_half * 2;
  const int k_bytes = a.K >> 1;
  const int num_k_tiles = a.K >> 8;

  const int r0_ld = tid >> 3, c_ld = tid & 7;

#pragma unroll 1
  for (int sub_out = 0; sub_out < 2; ++sub_out) {
    const int bn = bn_grp + sub_out * 128;

    auto issue_a = [&](int kt, int st_a) {
      const std::size_t col_off = std::size_t(kt) * 128 + std::size_t(c_ld * 16);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = r0_ld + it * 32;
        const int ga = bm + r;
        cp_async_cg_16(main.A[st_a] + swizzle128_offset(r, c_ld),
                       a.q_x + wide_off(min(ga, a.M - 1), k_bytes, col_off), ga < a.M);
      }
      if (tid < 16) {
        const int r = tid * 8, m_row = bm + r;
        const bool pred = (m_row < a.M);
        cp_async_cg_16(&main.sA[st_a][r], a.s_x + wide_off(kt, a.s_x_stride, std::size_t(pred ? m_row : 0)), pred);
      }
    };
    auto issue_b = [&](int kt, int is_up, int st_b) {
      const std::size_t col_off = std::size_t(kt) * 128 + std::size_t(c_ld * 16);
      const int row_base = bn + (is_up ? a.N_half : 0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int r = r0_ld + it * 32;
        cp_async_cg_16(main.B[st_b] + swizzle128_offset(r, c_ld),
                       a.q_w + wide_off(row_base + r, k_bytes, col_off), true);
      }
      if (tid < 16) {
        const int r = tid * 8;
        cp_async_cg_16(&main.sB[st_b][r], a.w_scale + wide_off(kt, N, std::size_t(row_base + r)), true);
      }
    };

    __half2 acc_h2[4][8][2];
    const __half2 h2_zero = __floats2half2_rn(0.f, 0.f);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) acc_h2[mi][ni][0] = acc_h2[mi][ni][1] = h2_zero;

    if (num_k_tiles > 0) {
      issue_a(0, 0);
      issue_b(0, 0, 0);
      cp_async_commit();
      issue_b(0, 1, 1);
      cp_async_commit();
      cp_async_wait<1>();
    }
    __syncthreads();

#pragma unroll 1
  #pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
      const int st_a = kt & 1;

      std::uint32_t fa[4][4][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int ra = wm * 64 + mi * 16 + (lane & 15);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
          ldmatrix_x4(fa[mi][ks][0], fa[mi][ks][1], fa[mi][ks][2], fa[mi][ks][3],
                      main.A[st_a] + swizzle128_offset(ra, ks * 2 + (lane >> 4)));
      }

      const __half2 h2_inv64 = __float2half2_rn(1.f / 64.f);
      auto run_b_half = [&](int b_slot, int ni2_start) {
#pragma unroll
        for (int ni2 = ni2_start; ni2 < ni2_start + 2; ++ni2) {
          const int b_base = wn * 32 + (ni2 - ni2_start) * 16;
          int br = b_base + (lane & 7) + ((lane & 16) >> 1);
          // Zero-instruction dependency prevents ptxas from hoisting all 4 ni2 fb[4][4] sets simultaneously (0 spills).
          if (ni2 > 0) {
            std::uint32_t dep;
            memcpy(&dep, &acc_h2[3][ni2 * 2 - 1][1], sizeof(dep));
            asm volatile("" : "+r"(br) : "r"(dep));
          }
          const int bc0 = (lane >> 3) & 1;
          const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
          std::uint32_t fb[4][4];
#pragma unroll
          for (int ks = 0; ks < 4; ++ks)
            ldmatrix_x4(fb[ks][0], fb[ks][1], fb[ks][2], fb[ks][3], main.B[b_slot] + swizzle128_offset(br, ks * 2 + bc0));

          const __half2 sw0 = *reinterpret_cast<const __half2*>(&main.sB[b_slot][b_base + t4 * 2]);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            std::int32_t d0, d1, d2, d3;
            mma_s4_m16n8k64_zero(d0, d1, d2, d3, fa[mi][0][0], fa[mi][0][1], fa[mi][0][2], fa[mi][0][3], fb[0][0], fb[0][1]);
#pragma unroll
            for (int ks = 1; ks < 4; ++ks)
              mma_s4_m16n8k64_acc(d0, d1, d2, d3, fa[mi][ks][0], fa[mi][ks][1], fa[mi][ks][2], fa[mi][ks][3], fb[ks][0], fb[ks][1]);
            const int r0 = wm * 64 + mi * 16 + gid;
            const __half2 s01 = __hmul2(__hmul2(i32x2_to_h2(d0, d1), h2_inv64), sw0);
            const __half2 s23 = __hmul2(__hmul2(i32x2_to_h2(d2, d3), h2_inv64), sw0);
            acc_h2[mi][n0][0] = __hfma2(s01, __half2half2(main.sA[st_a][r0]), acc_h2[mi][n0][0]);
            acc_h2[mi][n0][1] = __hfma2(s23, __half2half2(main.sA[st_a][r0 + 8]), acc_h2[mi][n0][1]);
          }

          const __half2 sw1 = *reinterpret_cast<const __half2*>(&main.sB[b_slot][b_base + 8 + t4 * 2]);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            std::int32_t e0, e1, e2, e3;
            mma_s4_m16n8k64_zero(e0, e1, e2, e3, fa[mi][0][0], fa[mi][0][1], fa[mi][0][2], fa[mi][0][3], fb[0][2], fb[0][3]);
#pragma unroll
            for (int ks = 1; ks < 4; ++ks)
              mma_s4_m16n8k64_acc(e0, e1, e2, e3, fa[mi][ks][0], fa[mi][ks][1], fa[mi][ks][2], fa[mi][ks][3], fb[ks][2], fb[ks][3]);
            const int r0 = wm * 64 + mi * 16 + gid;
            const __half2 s01 = __hmul2(__hmul2(i32x2_to_h2(e0, e1), h2_inv64), sw1);
            const __half2 s23 = __hmul2(__hmul2(i32x2_to_h2(e2, e3), h2_inv64), sw1);
            acc_h2[mi][n1][0] = __hfma2(s01, __half2half2(main.sA[st_a][r0]), acc_h2[mi][n1][0]);
            acc_h2[mi][n1][1] = __hfma2(s23, __half2half2(main.sA[st_a][r0 + 8]), acc_h2[mi][n1][1]);
          }
        }
      };

      run_b_half(0, 0);
      cp_async_wait<0>();
      __syncthreads();
      if (kt + 1 < num_k_tiles) {
        issue_a(kt + 1, st_a ^ 1);
        issue_b(kt + 1, 0, 0);
        cp_async_commit();
      }
      run_b_half(1, 2);

      if (kt + 1 < num_k_tiles) {
        cp_async_wait<0>();
        __syncthreads();
        issue_b(kt + 1, 1, 1);
        cp_async_commit();
      } else {
        __syncthreads();
      }
    }

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const float2 f01 = __half22float2(acc_h2[mi][ni][0]);
        const float2 f23 = __half22float2(acc_h2[mi][ni][1]);
        acc[mi][ni][0] = f01.x * 64.f;
        acc[mi][ni][1] = f01.y * 64.f;
        acc[mi][ni][2] = f23.x * 64.f;
        acc[mi][ni][3] = f23.y * 64.f;
      }
    }

    if (a.fc1_rank == kRank32 && a.lora_t != nullptr && a.lora_up != nullptr)
      w4a8::detail::add_svd_r32<true>(smem_raw, a.lora_t, a.lora_up, a.M, N, bm, bn, acc);
    if constexpr (HasBranch)
      w4a8::detail::add_branches_bf16<true>(smem_raw, a.branches, a.branch_count, a.M, N, bm, bn, acc);

    auto* sX_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + (sub_out == 0 ? sizeof(MainSmemSQ256) : 0));
    store_swiglu_smem<128, true>(acc, sX_dst, wm, wn, gid, t4);
    __syncthreads();
  }

  quantize_and_lora_down_256<true, EmitAct>(smem_raw, sizeof(MainSmemSQ256), a.fc2_smooth, a.fc2_lora_down,
                                            a.fc2_codes, a.fc2_s_x, a.fc2_lora_t_f32, a.act_out, a.M, a.N_half,
                                            a.fc2_s_stride, bm, bn_grp, tg);
}

__global__ void reduce_lora_t_r32_kernel(const float* __restrict__ partials, __nv_bfloat16* __restrict__ dst,
                                         int rows, int g_tiles) {
  const int vidx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_v4 = rows * (kRank32 / 4);
  if (vidx >= total_v4) return;
  const std::size_t stride_v4 = std::size_t(rows) * (kRank32 / 4);
  const auto* src = reinterpret_cast<const uint4*>(partials);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  for (int tg = 0; tg < g_tiles; ++tg) {
    const uint4 raw = l2::ld_stream<l2::Evict::first>(src + std::size_t(tg) * stride_v4 + vidx, pol);
    s0 += __uint_as_float(raw.x);
    s1 += __uint_as_float(raw.y);
    s2 += __uint_as_float(raw.z);
    s3 += __uint_as_float(raw.w);
  }
  const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
  const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
  uint2 out;
  out.x = *reinterpret_cast<const std::uint32_t*>(&b01);
  out.y = *reinterpret_cast<const std::uint32_t*>(&b23);
  l2::store_u32x2_cs(reinterpret_cast<uint2*>(dst) + vidx, out);
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (i + 1 < n) {
    *reinterpret_cast<__nv_bfloat162*>(dst + i) = __floats2bfloat162_rn(src[i], src[i + 1]);
  } else if (i < n) {
    dst[i] = __float2bfloat16_rn(src[i]);
  }
}

}

namespace detail {

void launch_reduce_lora_t_r32(const float* partials, __nv_bfloat16* dst, int rows, int g_tiles, cudaStream_t stream) {
  const int total_v4 = rows * (kRank32 / 4);
  reduce_lora_t_r32_kernel<<<(total_v4 + 255) / 256, 256, 0, stream>>>(partials, dst, rows, g_tiles);
  CUDA_CHECK(cudaGetLastError());
}

}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  detail::launch_gemm<detail::EpilogueKind::DualSwiGLU>(x, w, y, Gate{}, stream);
}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream,
                               const SwiGLUBranch* branches, int branch_count, __nv_bfloat16* act_out) {
  auto plan = plan_swiglu_quant<std::uint8_t, true>(x, fc1, fc2, fc2_codes_mem, scratch_f32, branches, branch_count,
                                                    act_out, "int4 multiply_swiglu_quantize");
  const int rows = plan.args.M;
  if (rows > 0) {
    const int m_tile_h = plan.is_g128 ? kBM : kBM_SQ256;
    const int grid = ((rows + m_tile_h - 1) / m_tile_h) * plan.g_tiles;
    if (plan.is_g128) {
      CUDA_CHECK(cudaMemsetAsync(plan.args.fc2_lora_t_f32, 0, std::size_t(rows) * fc2.rank * sizeof(float), stream));
      const int dev = configure_smem<gemm_swiglu_quant128_kernel>(int(kSwiGLUQuantSmem));
      plan.args.n_serpentine = use_n_serpentine_swizzle(dev);
      gemm_swiglu_quant128_kernel<<<grid, kThreads, kSwiGLUQuantSmem, stream>>>(plan.args);
      CUDA_CHECK(cudaGetLastError());
      const int total = rows * fc2.rank;
      cast_f32_to_bf16_kernel<<<((total + 1) / 2 + 255) / 256, 256, 0, stream>>>(plan.args.fc2_lora_t_f32, plan.lora_t,
                                                                                 total);
      CUDA_CHECK(cudaGetLastError());
    } else {
      auto launch = [&]<bool HasBr, bool EmitA>() {
        const int dev = configure_smem<gemm_swiglu_quant256_r32_kernel<HasBr, EmitA>>(int(kSwiGLUQuant256Smem));
        plan.args.n_serpentine = use_n_serpentine_swizzle(dev);
        gemm_swiglu_quant256_r32_kernel<HasBr, EmitA><<<grid, kThreadsSQ256, kSwiGLUQuant256Smem, stream>>>(plan.args);
      };
      if (branch_count > 0) {
        if (act_out) launch.template operator()<true, true>();
        else launch.template operator()<true, false>();
      } else {
        if (act_out) launch.template operator()<false, true>();
        else launch.template operator()<false, false>();
      }
      CUDA_CHECK(cudaGetLastError());
      detail::launch_reduce_lora_t_r32(plan.args.fc2_lora_t_f32, plan.lora_t, rows, plan.g_tiles, stream);
    }
  }
  return plan.coded;
}

}
