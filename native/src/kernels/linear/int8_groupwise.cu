#include "kernels/linear/int8_groupwise.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace h3::linear::int8_groupwise {
namespace {

constexpr std::size_t k_align_bytes = 256;
constexpr int k_quant_threads = 256;
constexpr float k_scale_floor = 1.0e-6f;
constexpr float k_inv_127 = 1.0f / 127.0f;
constexpr int k_gchunk = 8;
constexpr int k_swizzle_group = 8;

__device__ __forceinline__ float max_nan(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float d;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
#else
  return (isnan(a) || isnan(b)) ? (a + b) : (a > b ? a : b);
#endif
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, bool aligned16, float (&out)[8]) {
  if (aligned16) {
    uint4 raw;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                 : "l"(ptr));
    h3::kernels::unpack_bf16x8(raw, out);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __bfloat162float(ptr[i]);
  }
}

__device__ __forceinline__ std::int8_t quant_f32_inv_to_i8(float v, float scale, float inv_scale) {
  const float q0 = __fmul_rn(v, inv_scale);
  const float q = fmaf(fmaf(-q0, scale, v), inv_scale, q0);
  const float qf = fminf(fmaxf(rintf(q), -127.0f), 127.0f);
  return static_cast<std::int8_t>(static_cast<int>(qf));
}

__device__ __forceinline__ std::uint32_t quant_pack_inv_i8x4(float a, float b, float c, float d, float scale,
                                                             float inv_scale) {
  return static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_inv_to_i8(a, scale, inv_scale))) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_inv_to_i8(b, scale, inv_scale))) << 8) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_inv_to_i8(c, scale, inv_scale))) << 16) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(quant_f32_inv_to_i8(d, scale, inv_scale))) << 24);
}

template <int k_lanes>
__device__ __forceinline__ void finish_quant_subwarp(const float (&v)[8], bool active, int sub_lane,
                                                     std::int8_t* __restrict__ codes_dst,
                                                     float* __restrict__ scale_dst) {
  float amax = active ? fabsf(v[0]) : 0.0f;
  if (active) {
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = max_nan(amax, fabsf(v[i]));
  }
#pragma unroll
  for (int off = k_lanes / 2; off > 0; off >>= 1) {
    amax = max_nan(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  }
  if (!active) return;

  const float scale = __fmul_rn(max_nan(amax, k_scale_floor), k_inv_127);
  const float inv_scale = __frcp_rn(scale);
  const std::uint32_t lo = quant_pack_inv_i8x4(v[0], v[1], v[2], v[3], scale, inv_scale);
  const std::uint32_t hi = quant_pack_inv_i8x4(v[4], v[5], v[6], v[7], scale, inv_scale);
  h3::l2::store_u32x2_cs(codes_dst, make_uint2(lo, hi));
  if (sub_lane == 0) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(scale_dst), "f"(scale) : "memory");
  }
}

template <int k_group, bool k_swiglu>
__global__ void __launch_bounds__(k_quant_threads)
quantize_groups_kernel(const __nv_bfloat16* __restrict__ x, int rows, int cols, int groups, bool x_aligned16,
                       std::int8_t* __restrict__ codes, float* __restrict__ scales) {
  constexpr int k_lanes = k_group / 8;
  constexpr int k_groups_per_cta = k_quant_threads / k_lanes;
  static_assert(k_lanes == 8 || k_lanes == 16);

  const int g_base = static_cast<int>(blockIdx.x) * k_groups_per_cta;
  const int local_g = static_cast<int>(threadIdx.x) / k_lanes;
  const int sub_lane = static_cast<int>(threadIdx.x) & (k_lanes - 1);
  const int g = g_base + local_g;
  const std::size_t col = static_cast<std::size_t>(g) * k_group + static_cast<std::size_t>(sub_lane) * 8u;
  const bool col_active = (g < groups);

  for (int r = static_cast<int>(blockIdx.y); r < rows; r += static_cast<int>(gridDim.y)) {
    const std::size_t row = static_cast<std::size_t>(r);
    float v[8]{};
    std::size_t elem_off = 0;
    std::size_t sc_off = 0;
    if (col_active) {
      elem_off = row * static_cast<std::size_t>(cols) + col;
      sc_off = row * static_cast<std::size_t>(groups) + static_cast<std::size_t>(g);
      if constexpr (k_swiglu) {
        const std::size_t row_base = row * (static_cast<std::size_t>(cols) * 2u);
        float gate[8];
        float up[8];
        load_bf16x8(x + row_base + col, x_aligned16, gate);
        load_bf16x8(x + row_base + static_cast<std::size_t>(cols) + col, x_aligned16, up);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float silu = __fdiv_rn(gate[i], __fadd_rn(1.0f, expf(-gate[i])));
          v[i] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(silu, up[i])));
        }
      } else {
        load_bf16x8(x + elem_off, x_aligned16, v);
      }
    }
    finish_quant_subwarp<k_lanes>(v, col_active, sub_lane, codes + elem_off, scales + sc_off);
  }
}

__device__ __forceinline__ void mma_m16n8k32_s8_zero(std::int32_t (&d)[4], const std::uint32_t (&a)[4],
                                                     std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  d[0] = d[1] = d[2] = d[3] = 0;
  h3::kernels::mma_m16n8k32_s8(d, a, b0, b1);
#endif
}

// XOR chunk with (row >> 1) & 3 gives 0-way bank conflicts across 8-row ldmatrix loads for 64B rows.
__device__ __forceinline__ int swizzle_k64(int row, int chunk) {
  return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ void map_cta_swizzle(int cta_id, int m_tiles, int n_tiles, int& tile_m, int& tile_n) {
  if (n_tiles >= m_tiles) {
    const int group_ctas = k_swizzle_group * m_tiles;
    const int group_id = cta_id / group_ctas;
    const int first_n = group_id * k_swizzle_group;
    const int gn = min(k_swizzle_group, n_tiles - first_n);
    const int rem = cta_id - group_id * group_ctas;
    tile_n = first_n + (rem % gn);
    tile_m = rem / gn;
    if (group_id & 1) tile_m = m_tiles - 1 - tile_m;
  } else {
    const int group_ctas = k_swizzle_group * n_tiles;
    const int group_id = cta_id / group_ctas;
    const int first_m = group_id * k_swizzle_group;
    const int gm = min(k_swizzle_group, m_tiles - first_m);
    const int rem = cta_id - group_id * group_ctas;
    tile_m = first_m + (rem % gm);
    tile_n = rem / gm;
    if (group_id & 1) tile_n = n_tiles - 1 - tile_n;
  }
}

template <int k_bm, int k_bn, int k_wm, int k_wn>
__device__ __forceinline__ void store_epilogue_smem(__nv_bfloat16* epi, const float (&acc)[k_wm][k_wn][4],
                                                    __nv_bfloat16* __restrict__ y_ptr, int m, int n, int m_cta,
                                                    int n_cta, int m_warp, int n_warp, int tid, int g_lane, int t_lane) {
  constexpr int k_ld = k_bn + 8;
#pragma unroll
  for (int mi = 0; mi < k_wm; ++mi) {
    const int r0 = m_warp + mi * 16 + g_lane;
    const int r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < k_wn; ++ni) {
      const int c0 = n_warp + ni * 8 + 2 * t_lane;
      *reinterpret_cast<__nv_bfloat162*>(epi + r0 * k_ld + c0) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<__nv_bfloat162*>(epi + r1 * k_ld + c0) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
    }
  }
  __syncthreads();

  const bool vec8_ok = ((n & 7) == 0) && h3::kernels::is_aligned16(y_ptr);
  if (vec8_ok) {
    constexpr int k_vecs = (k_bm * k_bn) / 8;
    constexpr int k_cvecs = k_bn / 8;
#pragma unroll
    for (int idx = tid; idx < k_vecs; idx += 256) {
      const int r = idx / k_cvecs;
      const int c = (idx - r * k_cvecs) * 8;
      const int gm = m_cta + r;
      const int gn = n_cta + c;
      if (gm < m && gn < n) {
        const float4 vo = *reinterpret_cast<const float4*>(epi + r * k_ld + c);
        h3::l2::store_f32x4_cs(reinterpret_cast<float*>(y_ptr + static_cast<std::size_t>(gm) * n + gn), vo);
      }
    }
  } else {
    for (int idx = tid; idx < k_bm * k_bn; idx += 256) {
      const int r = idx / k_bn;
      const int c = idx - r * k_bn;
      const int gm = m_cta + r;
      const int gn = n_cta + c;
      if (gm < m && gn < n) y_ptr[static_cast<std::size_t>(gm) * n + gn] = epi[r * k_ld + c];
    }
  }
}

template <int k_bm, int k_bn, int k_stages, int k_gstride>
struct TileSmemK64 {
  static constexpr int k_epi_ld = k_bn + 8;
  struct Main {
    alignas(128) std::int8_t a[k_stages][k_bm * 64];
    alignas(128) std::int8_t b[k_stages][k_bn * 64];
    alignas(16) float sa[2][k_bm][k_gstride];
    alignas(16) float sb[2][k_bn][k_gstride];
  };
  union Storage {
    Main main;
    alignas(128) __nv_bfloat16 epi[k_bm * k_epi_ld];
  };
};

template <int k_rows, int k_gstride, int k_sc_vec>
__device__ __forceinline__ void load_scale_chunk(std::uint32_t sm_base, const float* __restrict__ g_scales,
                                                 int row_cta, int row_limit, int g_base, int groups, int tid) {
  if constexpr (k_sc_vec == 4) {
    const int r = tid >> 1;
    const int c = (tid & 1) << 2;
    if (r < k_rows) {
      const int gr = row_cta + r;
      const int gc = g_base + c;
      const bool ok = (gr < row_limit) && (gc < groups);
      const float* src = ok ? (g_scales + static_cast<std::size_t>(gr) * groups + gc) : g_scales;
      const std::uint32_t dst = sm_base + static_cast<std::uint32_t>((r * k_gstride + c) * 4);
      h3::kernels::cp_async16(dst, src, ok ? 16 : 0);
    }
  } else {
    const int r0 = tid >> 3;
    const int c = tid & 7;
#pragma unroll 1
    for (int rr = 0; rr < k_rows; rr += 32) {
      const int r = rr + r0;
      if (r < k_rows) {
        const int gr = row_cta + r;
        const int gc = g_base + c;
        const bool ok = (gr < row_limit) && (gc < groups);
        const float* src = ok ? (g_scales + static_cast<std::size_t>(gr) * groups + gc) : g_scales;
        const std::uint32_t dst = sm_base + static_cast<std::uint32_t>((r * k_gstride + c) * 4);
        h3::kernels::cp_async4(dst, src, ok ? 4 : 0);
      }
    }
  }
}

template <int k_bm, int k_bn, int k_stages, int k_subs, int k_min_blocks, int k_sc_vec, int k_gstride>
__global__ void __launch_bounds__(256, k_min_blocks)
grouped_gemm_k64_kernel(const std::int8_t* __restrict__ a_ptr, const float* __restrict__ act_scales,
                        const std::int8_t* __restrict__ b_ptr, const float* __restrict__ weight_scales,
                        __nv_bfloat16* __restrict__ y_ptr, int m, int n, int k, int groups) {
  static_assert(k_bm == 64 || k_bm == 128);
  static_assert(k_bn == 128);
  static_assert(k_stages == 3 || k_stages == 4);
  static_assert(k_subs == 1 || k_subs == 2);

  constexpr int k_wm = k_bm / 32;
  constexpr int k_wn = k_bn / 32;
  constexpr int k_wn2 = k_wn / 2;
  constexpr int k_a_iters = k_bm / 64;
  constexpr int k_b_iters = k_bn / 64;

  using Smem = TileSmemK64<k_bm, k_bn, k_stages, k_gstride>;
  extern __shared__ std::uint8_t smem_raw[];
  auto& sm = *reinterpret_cast<typename Smem::Storage*>(smem_raw);

  const int m_tiles = (m + k_bm - 1) / k_bm;
  const int n_tiles = (n + k_bn - 1) / k_bn;
  int tile_m = 0;
  int tile_n = 0;
  map_cta_swizzle(static_cast<int>(blockIdx.x), m_tiles, n_tiles, tile_m, tile_n);
  const int m_cta = tile_m * k_bm;
  const int n_cta = tile_n * k_bn;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_warp = (warp >> 2) * (k_bm / 2);
  const int n_warp = (warp & 3) * (k_bn / 4);
  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;

  const std::uint32_t a_base_u = h3::kernels::smem_addr(sm.main.a[0]);
  const std::uint32_t b_base_u = h3::kernels::smem_addr(sm.main.b[0]);
  const std::uint32_t a_off0 = static_cast<std::uint32_t>(swizzle_k64(m_warp + (lane & 15), lane >> 4));
  const std::uint32_t b_off0 =
      static_cast<std::uint32_t>(swizzle_k64(n_warp + ((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1));

  const int ld_r = tid >> 2;
  const int ld_c = tid & 3;
  std::uint32_t s_ld[k_b_iters];
#pragma unroll
  for (int i = 0; i < k_b_iters; ++i) s_ld[i] = static_cast<std::uint32_t>(swizzle_k64(ld_r + i * 64, ld_c));

  const std::int8_t* ga[k_a_iters];
  bool a_ok[k_a_iters];
#pragma unroll
  for (int i = 0; i < k_a_iters; ++i) {
    const int gr = m_cta + ld_r + i * 64;
    a_ok[i] = gr < m;
    ga[i] = a_ok[i] ? (a_ptr + static_cast<std::size_t>(gr) * k + ld_c * 16) : a_ptr;
  }
  const std::int8_t* gb[k_b_iters];
  bool b_ok[k_b_iters];
#pragma unroll
  for (int i = 0; i < k_b_iters; ++i) {
    const int gn = n_cta + ld_r + i * 64;
    b_ok[i] = gn < n;
    gb[i] = b_ok[i] ? (b_ptr + static_cast<std::size_t>(gn) * k + ld_c * 16) : b_ptr;
  }

  const std::uint32_t sa_sm_base = h3::kernels::smem_addr(&sm.main.sa[0][0][0]);
  const std::uint32_t sb_sm_base = h3::kernels::smem_addr(&sm.main.sb[0][0][0]);
  const int total_stages = groups * k_subs;

  auto load_stage = [&](int st, int buf) {
    const bool ok = st < total_stages;
    const std::size_t ko = ok ? (static_cast<std::size_t>(st) * 64u) : 0u;
    const std::uint32_t ad = a_base_u + static_cast<std::uint32_t>(buf * k_bm * 64);
    const std::uint32_t bd = b_base_u + static_cast<std::uint32_t>(buf * k_bn * 64);
#pragma unroll
    for (int i = 0; i < k_a_iters; ++i) {
      h3::kernels::cp_async16(ad + s_ld[i], a_ok[i] ? (ga[i] + ko) : a_ptr, (ok && a_ok[i]) ? 16 : 0);
    }
#pragma unroll
    for (int i = 0; i < k_b_iters; ++i) {
      h3::kernels::cp_async16(bd + s_ld[i], b_ok[i] ? (gb[i] + ko) : b_ptr, (ok && b_ok[i]) ? 16 : 0);
    }
  };
  auto load_scales = [&](int g_base, int sbuf) {
    load_scale_chunk<k_bm, k_gstride, k_sc_vec>(
        sa_sm_base + static_cast<std::uint32_t>(sbuf * k_bm * k_gstride * 4), act_scales, m_cta, m, g_base, groups, tid);
    load_scale_chunk<k_bn, k_gstride, k_sc_vec>(
        sb_sm_base + static_cast<std::uint32_t>(sbuf * k_bn * k_gstride * 4), weight_scales, n_cta, n, g_base, groups,
        tid);
  };

  float acc[k_wm][k_wn][4];
#pragma unroll
  for (int mi = 0; mi < k_wm; ++mi) {
#pragma unroll
    for (int ni = 0; ni < k_wn; ++ni) {
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;
    }
  }

  load_scales(0, 0);
  load_stage(0, 0);
  h3::kernels::cp_async_commit();
#pragma unroll
  for (int p = 1; p < k_stages - 1; ++p) {
    load_stage(p, p);
    h3::kernels::cp_async_commit();
  }
  h3::kernels::cp_async_wait<k_stages - 2>();
  __syncthreads();

  std::uint32_t fa[2][k_wm][4];
  std::uint32_t fb[2][k_wn2][4];
#pragma unroll
  for (int mi = 0; mi < k_wm; ++mi) h3::kernels::ldmatrix_x4(fa[0][mi], a_base_u + a_off0 + mi * 1024);
#pragma unroll
  for (int ni2 = 0; ni2 < k_wn2; ++ni2) h3::kernels::ldmatrix_x4(fb[0][ni2], b_base_u + b_off0 + ni2 * 1024);

  int cur = 0;
  int iss = k_stages - 1;
  std::int32_t dot[k_wm][k_wn][4];

#pragma unroll 1
  for (int grp = 0; grp < groups; ++grp) {
    const int sbuf = (grp >> 3) & 1;
    const int g_in = grp & 7;

#pragma unroll
    for (int s = 0; s < k_subs; ++s) {
      const int st = grp * k_subs + s;
      const int nxt = (cur == k_stages - 1) ? 0 : (cur + 1);
      const std::uint32_t as = a_base_u + static_cast<std::uint32_t>(cur * k_bm * 64);
      const std::uint32_t bs = b_base_u + static_cast<std::uint32_t>(cur * k_bn * 64);

      load_stage(st + k_stages - 1, iss);
      h3::kernels::cp_async_commit();

#pragma unroll
      for (int mi = 0; mi < k_wm; ++mi) h3::kernels::ldmatrix_x4(fa[1][mi], as + (a_off0 ^ 32u) + mi * 1024);
#pragma unroll
      for (int ni2 = 0; ni2 < k_wn2; ++ni2) h3::kernels::ldmatrix_x4(fb[1][ni2], bs + (b_off0 ^ 32u) + ni2 * 1024);

#pragma unroll
      for (int mi = 0; mi < k_wm; ++mi) {
#pragma unroll
        for (int ni2_i = 0; ni2_i < k_wn2; ++ni2_i) {
          const int ni2 = (mi & 1) ? (k_wn2 - 1 - ni2_i) : ni2_i;
          if (s == 0) {
            mma_m16n8k32_s8_zero(dot[mi][2 * ni2], fa[0][mi], fb[0][ni2][0], fb[0][ni2][1]);
            mma_m16n8k32_s8_zero(dot[mi][2 * ni2 + 1], fa[0][mi], fb[0][ni2][2], fb[0][ni2][3]);
          } else {
            h3::kernels::mma_m16n8k32_s8(dot[mi][2 * ni2], fa[0][mi], fb[0][ni2][0], fb[0][ni2][1]);
            h3::kernels::mma_m16n8k32_s8(dot[mi][2 * ni2 + 1], fa[0][mi], fb[0][ni2][2], fb[0][ni2][3]);
          }
        }
      }

      // Prevents ptxas from hoisting DEPBAR.LE above kk=0 IMMAs.
      asm volatile("" :: "r"(dot[k_wm - 1][0][0]) : "memory");
      h3::kernels::cp_async_wait<k_stages - 2>();
      __syncthreads();

      if (s == 0 && g_in == 0 && grp + k_gchunk < groups) load_scales(grp + k_gchunk, sbuf ^ 1);

      const std::uint32_t as_n = a_base_u + static_cast<std::uint32_t>(nxt * k_bm * 64);
      const std::uint32_t bs_n = b_base_u + static_cast<std::uint32_t>(nxt * k_bn * 64);
#pragma unroll
      for (int mi = 0; mi < k_wm; ++mi) h3::kernels::ldmatrix_x4(fa[0][mi], as_n + a_off0 + mi * 1024);
#pragma unroll
      for (int ni2 = 0; ni2 < k_wn2; ++ni2) h3::kernels::ldmatrix_x4(fb[0][ni2], bs_n + b_off0 + ni2 * 1024);

      float ws0[k_wn];
      float ws1[k_wn];
      if (s == k_subs - 1) {
#pragma unroll
        for (int ni = 0; ni < k_wn; ++ni) {
          const int c0 = n_warp + ni * 8 + 2 * t_lane;
          ws0[ni] = sm.main.sb[sbuf][c0][g_in];
          ws1[ni] = sm.main.sb[sbuf][c0 + 1][g_in];
        }
      }

#pragma unroll
      for (int mi = 0; mi < k_wm; ++mi) {
#pragma unroll
        for (int ni2_i = 0; ni2_i < k_wn2; ++ni2_i) {
          const int ni2 = (mi & 1) ? (k_wn2 - 1 - ni2_i) : ni2_i;
          h3::kernels::mma_m16n8k32_s8(dot[mi][2 * ni2], fa[1][mi], fb[1][ni2][0], fb[1][ni2][1]);
          h3::kernels::mma_m16n8k32_s8(dot[mi][2 * ni2 + 1], fa[1][mi], fb[1][ni2][2], fb[1][ni2][3]);
        }
        if (s == k_subs - 1 && mi > 0) {
          const int pm = mi - 1;
          const int r0 = m_warp + pm * 16 + g_lane;
          const float a0 = sm.main.sa[sbuf][r0][g_in];
          const float a1 = sm.main.sa[sbuf][r0 + 8][g_in];
#pragma unroll
          for (int ni = 0; ni < k_wn; ++ni) {
            acc[pm][ni][0] = fmaf(static_cast<float>(dot[pm][ni][0]), __fmul_rn(a0, ws0[ni]), acc[pm][ni][0]);
            acc[pm][ni][1] = fmaf(static_cast<float>(dot[pm][ni][1]), __fmul_rn(a0, ws1[ni]), acc[pm][ni][1]);
            acc[pm][ni][2] = fmaf(static_cast<float>(dot[pm][ni][2]), __fmul_rn(a1, ws0[ni]), acc[pm][ni][2]);
            acc[pm][ni][3] = fmaf(static_cast<float>(dot[pm][ni][3]), __fmul_rn(a1, ws1[ni]), acc[pm][ni][3]);
          }
        }
      }
      if (s == k_subs - 1) {
        constexpr int k_last = k_wm - 1;
        const int r0 = m_warp + k_last * 16 + g_lane;
        const float a0 = sm.main.sa[sbuf][r0][g_in];
        const float a1 = sm.main.sa[sbuf][r0 + 8][g_in];
#pragma unroll
        for (int ni = 0; ni < k_wn; ++ni) {
          acc[k_last][ni][0] = fmaf(static_cast<float>(dot[k_last][ni][0]), __fmul_rn(a0, ws0[ni]), acc[k_last][ni][0]);
          acc[k_last][ni][1] = fmaf(static_cast<float>(dot[k_last][ni][1]), __fmul_rn(a0, ws1[ni]), acc[k_last][ni][1]);
          acc[k_last][ni][2] = fmaf(static_cast<float>(dot[k_last][ni][2]), __fmul_rn(a1, ws0[ni]), acc[k_last][ni][2]);
          acc[k_last][ni][3] = fmaf(static_cast<float>(dot[k_last][ni][3]), __fmul_rn(a1, ws1[ni]), acc[k_last][ni][3]);
        }
      }

      cur = nxt;
      iss = (iss == k_stages - 1) ? 0 : (iss + 1);
    }
  }

  h3::kernels::cp_async_wait<0>();
  __syncthreads();
  store_epilogue_smem<k_bm, k_bn, k_wm, k_wn>(sm.epi, acc, y_ptr, m, n, m_cta, n_cta, m_warp, n_warp, tid, g_lane,
                                              t_lane);
}

template <int k_subs>
__global__ void __launch_bounds__(128)
grouped_gemm_16x64_kernel(const std::int8_t* __restrict__ a_ptr, const float* __restrict__ act_scales,
                          const std::int8_t* __restrict__ b_ptr, const float* __restrict__ weight_scales,
                          __nv_bfloat16* __restrict__ y_ptr, int m, int n, int k, int groups) {
  constexpr int k_bm = 16;
  constexpr int k_bn = 64;
  constexpr int k_threads = 128;

  __shared__ alignas(16) std::int8_t smem_a[2][k_bm * 64];
  __shared__ alignas(16) std::int8_t smem_b[2][k_bn * 64];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m_cta = static_cast<int>(blockIdx.x) * k_bm;
  const int n_cta = static_cast<int>(blockIdx.y) * k_bn;
  const int n_warp = warp * 16;

  auto load_stage = [&](int stage, int buf) {
    const std::size_t k_base = static_cast<std::size_t>(stage) * 64u;
    if (tid < k_bm * 4) {
      const int r = tid >> 2;
      const int c = tid & 3;
      const int gm = m_cta + r;
      const bool ok = gm < m;
      const std::int8_t* src = ok ? (a_ptr + static_cast<std::size_t>(gm) * k + k_base + c * 16) : a_ptr;
      h3::kernels::cp_async16(smem_a[buf] + swizzle_k64(r, c), src, ok ? 16 : 0);
    }
#pragma unroll
    for (int i = tid; i < k_bn * 4; i += k_threads) {
      const int r = i >> 2;
      const int c = i & 3;
      const int gn = n_cta + r;
      const bool ok = gn < n;
      const std::int8_t* src = ok ? (b_ptr + static_cast<std::size_t>(gn) * k + k_base + c * 16) : b_ptr;
      h3::kernels::cp_async16(smem_b[buf] + swizzle_k64(r, c), src, ok ? 16 : 0);
    }
  };

  float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
  const int total_stages = groups * k_subs;
  load_stage(0, 0);
  h3::kernels::cp_async_commit();

  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;

  for (int grp = 0; grp < groups; ++grp) {
    std::int32_t dot[2][4];
#pragma unroll
    for (int s = 0; s < k_subs; ++s) {
      const int st = grp * k_subs + s;
      const int cur = st & 1;
      const int nxt = cur ^ 1;
      if (st + 1 < total_stages) {
        load_stage(st + 1, nxt);
        h3::kernels::cp_async_commit();
        h3::kernels::cp_async_wait<1>();
      } else {
        h3::kernels::cp_async_wait<0>();
      }
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k_chunk = kk * 2;
        std::uint32_t a_frag[4];
        h3::kernels::ldmatrix_x4(a_frag, smem_a[cur] + swizzle_k64(lane & 15, k_chunk + (lane >> 4)));
        const int b_row = n_warp + ((lane >> 4) << 3) + (lane & 7);
        std::uint32_t b_frag[4];
        h3::kernels::ldmatrix_x4(b_frag, smem_b[cur] + swizzle_k64(b_row, k_chunk + ((lane >> 3) & 1)));
        if (s == 0 && kk == 0) {
          mma_m16n8k32_s8_zero(dot[0], a_frag, b_frag[0], b_frag[1]);
          mma_m16n8k32_s8_zero(dot[1], a_frag, b_frag[2], b_frag[3]);
        } else {
          h3::kernels::mma_m16n8k32_s8(dot[0], a_frag, b_frag[0], b_frag[1]);
          h3::kernels::mma_m16n8k32_s8(dot[1], a_frag, b_frag[2], b_frag[3]);
        }
      }
      if (st + 1 < total_stages) __syncthreads();
    }

    const int r0 = m_cta + g_lane;
    const int r1 = r0 + 8;
    const float as0 = (r0 < m) ? act_scales[static_cast<std::size_t>(r0) * groups + grp] : 0.0f;
    const float as1 = (r1 < m) ? act_scales[static_cast<std::size_t>(r1) * groups + grp] : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = n_cta + n_warp + ni * 8 + 2 * t_lane;
      const int c1 = c0 + 1;
      const float ws0 = (c0 < n) ? weight_scales[static_cast<std::size_t>(c0) * groups + grp] : 0.0f;
      const float ws1 = (c1 < n) ? weight_scales[static_cast<std::size_t>(c1) * groups + grp] : 0.0f;
      acc[ni][0] = fmaf(static_cast<float>(dot[ni][0]), __fmul_rn(as0, ws0), acc[ni][0]);
      acc[ni][1] = fmaf(static_cast<float>(dot[ni][1]), __fmul_rn(as0, ws1), acc[ni][1]);
      acc[ni][2] = fmaf(static_cast<float>(dot[ni][2]), __fmul_rn(as1, ws0), acc[ni][2]);
      acc[ni][3] = fmaf(static_cast<float>(dot[ni][3]), __fmul_rn(as1, ws1), acc[ni][3]);
    }
  }

  auto store_pair = [&](int row, int c0, float v0, float v1) {
    if (row >= m || c0 >= n) return;
    __nv_bfloat16* dst = y_ptr + static_cast<std::size_t>(row) * n + c0;
    if (c0 + 1 < n && (reinterpret_cast<std::uintptr_t>(dst) & 3u) == 0u) {
      *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
    } else {
      dst[0] = __float2bfloat16_rn(v0);
      if (c0 + 1 < n) dst[1] = __float2bfloat16_rn(v1);
    }
  };

  const int r0 = m_cta + g_lane;
  const int r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int c0 = n_cta + n_warp + ni * 8 + 2 * t_lane;
    store_pair(r0, c0, acc[ni][0], acc[ni][1]);
    store_pair(r1, c0, acc[ni][2], acc[ni][3]);
  }
}

void validate_group_dims(int rows, int cols, int group_size, const char* caller) {
  H3_CHECK(rows >= 0 && cols >= 0, std::string(caller) + ": negative rows or cols");
  H3_CHECK(group_size == 64 || group_size == 128, std::string(caller) + ": group_size must be 64 or 128");
  H3_CHECK(cols % group_size == 0, std::string(caller) + ": cols must be divisible by group_size");
}

template <int k_group, bool k_swiglu>
Coded launch_quant(const __nv_bfloat16* x, int rows, int cols, void* mem, cudaStream_t stream) {
  Coded out{};
  out.rows = rows;
  out.cols = cols;
  out.group_size = k_group;
  if (rows == 0 || cols == 0) return out;

  H3_CHECK(x != nullptr && mem != nullptr, "int8_groupwise::quantize: null pointer");
  H3_CHECK(h3::kernels::is_aligned16(mem), "int8_groupwise::quantize: mem must be 16-byte aligned");

  const int groups = cols / k_group;
  const std::size_t codes_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  const std::size_t scale_off = h3::round_up(codes_bytes, k_align_bytes);
  const std::size_t total_out_bytes =
      scale_off + h3::round_up(static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups) * sizeof(float),
                                 k_align_bytes);
  const std::size_t x_bytes =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(k_swiglu ? (cols * 2) : cols) * sizeof(__nv_bfloat16);
  H3_CHECK(!h3::overlaps(mem, total_out_bytes, x, x_bytes), "int8_groupwise::quantize: mem overlaps x");
  auto* codes = static_cast<std::int8_t*>(mem);
  auto* scales = reinterpret_cast<float*>(static_cast<std::uint8_t*>(mem) + scale_off);

  const std::size_t threads_per_row = static_cast<std::size_t>(groups) * static_cast<std::size_t>(k_group / 8);
  const std::size_t blocks_x = h3::div_up(threads_per_row, static_cast<std::size_t>(k_quant_threads));
  const int max_y = std::max(1, std::min(rows, std::min(65535, h3::kernels::device_sm_count() * 8)));
  H3_CHECK(blocks_x <= std::numeric_limits<unsigned>::max(),
             "int8_groupwise::quantize: grid exceeds hardware limits");

  const bool x_aligned16 = h3::kernels::is_aligned16(x);
  const dim3 grid(static_cast<unsigned>(blocks_x), static_cast<unsigned>(max_y));
  quantize_groups_kernel<k_group, k_swiglu><<<grid, k_quant_threads, 0, stream>>>(
      x, rows, cols, groups, x_aligned16, codes, scales);
  CUDA_CHECK(cudaGetLastError());

  out.codes = codes;
  out.scale = scales;
  return out;
}

template <int k_bm, int k_bn, int k_stages, int k_subs, int k_min_blocks, int k_gstride>
void launch_k64_tile(const Coded& x, const Weight& w, __nv_bfloat16* y, int groups, std::int64_t ctas, int scale_vec,
                     cudaStream_t stream) {
  H3_CHECK(ctas > 0 && ctas <= std::numeric_limits<unsigned>::max(),
             "int8_groupwise::multiply: grid exceeds UINT_MAX");
  constexpr int k_smem = static_cast<int>(sizeof(typename TileSmemK64<k_bm, k_bn, k_stages, k_gstride>::Storage));
  auto launch = [&](auto sc_tag) {
    constexpr int k_sc = decltype(sc_tag)::value;
    h3::kernels::configure_smem<grouped_gemm_k64_kernel<k_bm, k_bn, k_stages, k_subs, k_min_blocks, k_sc, k_gstride>>(
        k_smem);
    grouped_gemm_k64_kernel<k_bm, k_bn, k_stages, k_subs, k_min_blocks, k_sc, k_gstride>
        <<<static_cast<unsigned>(ctas), 256, k_smem, stream>>>(
            x.codes, x.scale, w.codes, w.scale, y, x.rows, w.rows, x.cols, groups);
  };
  if (scale_vec == 4) launch(std::integral_constant<int, 4>{});
  else launch(std::integral_constant<int, 1>{});
  CUDA_CHECK(cudaGetLastError());
}

template <int k_subs>
void dispatch_grouped_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, int groups, cudaStream_t stream) {
  const int m = x.rows;
  const int n = w.rows;
  const int k = x.cols;

  if (m < 32) {
    const unsigned gx = static_cast<unsigned>(h3::div_up(m, 16));
    const unsigned gy = static_cast<unsigned>(h3::div_up(n, 64));
    H3_CHECK(gy <= 65535u, "int8_groupwise::multiply: N grid exceeds 65535");
    grouped_gemm_16x64_kernel<k_subs><<<dim3(gx, gy), 128, 0, stream>>>(
        x.codes, x.scale, w.codes, w.scale, y, m, n, k, groups);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int scale_vec =
      ((groups & 3) == 0 && h3::kernels::is_aligned16(x.scale) && h3::kernels::is_aligned16(w.scale)) ? 4 : 1;

  const int sms = h3::kernels::device_sm_count();
  const int smem_optin = h3::kernels::device_smem_per_block_optin();
  constexpr int k_smem_128 = static_cast<int>(sizeof(typename TileSmemK64<128, 128, 4, 12>::Storage));
  const std::int64_t ctas_128x128 = static_cast<std::int64_t>(h3::div_up(m, 128)) * h3::div_up(n, 128);
  if (m >= 128 && smem_optin >= k_smem_128 && ctas_128x128 >= static_cast<std::int64_t>(sms) * 2) {
    launch_k64_tile<128, 128, 4, k_subs, 1, 12>(x, w, y, groups, ctas_128x128, scale_vec, stream);
    return;
  }

  const std::int64_t ctas_64x128 = static_cast<std::int64_t>(h3::div_up(m, 64)) * h3::div_up(n, 128);
  launch_k64_tile<64, 128, 3, k_subs, 1, 12>(x, w, y, groups, ctas_64x128, scale_vec, stream);
}

}  // namespace

std::size_t coded_bytes(int rows, int cols, int group_size) {
  validate_group_dims(rows, cols, group_size, "int8_groupwise::coded_bytes");
  if (rows == 0 || cols == 0) return 0;
  const std::size_t codes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  const std::size_t scales =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / group_size) * sizeof(float);
  return h3::round_up(codes, k_align_bytes) + h3::round_up(scales, k_align_bytes);
}

Coded quantize(const __nv_bfloat16* x, int rows, int cols, int group_size, void* mem, cudaStream_t stream) {
  validate_group_dims(rows, cols, group_size, "int8_groupwise::quantize");
  if (group_size == 64) return launch_quant<64, false>(x, rows, cols, mem, stream);
  return launch_quant<128, false>(x, rows, cols, mem, stream);
}

Coded swiglu_quantize_g64(const __nv_bfloat16* gate_up, int rows, int hidden, void* mem, cudaStream_t stream) {
  validate_group_dims(rows, hidden, 64, "int8_groupwise::swiglu_quantize_g64");
  return launch_quant<64, true>(gate_up, rows, hidden, mem, stream);
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  validate_group_dims(x.rows, x.cols, x.group_size, "int8_groupwise::multiply");
  H3_CHECK(w.rows > 0 && w.cols == x.cols && w.group_size == x.group_size,
             "int8_groupwise::multiply: weight shape or group_size mismatch");
  if (x.rows == 0 || x.cols == 0) return;

  H3_CHECK(x.codes != nullptr && x.scale != nullptr && w.codes != nullptr && w.scale != nullptr && y != nullptr,
             "int8_groupwise::multiply: null pointer");
  H3_CHECK(h3::kernels::is_aligned16(x.codes) && h3::kernels::is_aligned16(w.codes),
             "int8_groupwise::multiply: codes pointers must be 16-byte aligned");

  const int groups = x.cols / x.group_size;
  const std::size_t y_bytes = static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(w.rows) * sizeof(__nv_bfloat16);
  const std::size_t x_codes_bytes = static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(x.cols);
  const std::size_t x_scale_bytes = static_cast<std::size_t>(x.rows) * static_cast<std::size_t>(groups) * sizeof(float);
  const std::size_t w_codes_bytes = static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(w.cols);
  const std::size_t w_scale_bytes = static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(groups) * sizeof(float);
  H3_CHECK(!h3::overlaps(y, y_bytes, x.codes, x_codes_bytes) &&
                 !h3::overlaps(y, y_bytes, x.scale, x_scale_bytes) &&
                 !h3::overlaps(y, y_bytes, w.codes, w_codes_bytes) &&
                 !h3::overlaps(y, y_bytes, w.scale, w_scale_bytes),
             "int8_groupwise::multiply: output overlaps input or weight");

  if (x.group_size == 64) dispatch_grouped_gemm<1>(x, w, y, groups, stream);
  else dispatch_grouped_gemm<2>(x, w, y, groups, stream);
}

}  // namespace h3::linear::int8_groupwise
