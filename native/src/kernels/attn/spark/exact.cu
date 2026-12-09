#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>

namespace h3::attn::spark {
namespace {

constexpr int warps = tile / 16, threads = warps * 32;
constexpr int out_tiles = head_dim / 8;
constexpr int pv_chunks = tile / 32;
constexpr int tile_bytes = tile * head_dim;
constexpr int fp8_flush_tiles = 4;

namespace ptx = h3::attn::ptx;
using ptx::k_i2f_bias;
using ptx::s32_to_f32_biased;

struct ExactParams {
  const std::int8_t* q;
  const float* q_scale;
  const std::int8_t* k;
  const float2* k_scale;
  const std::int8_t* v_t;
  const float* v_scale;
  const std::uint16_t* keys;
  const std::int32_t* key_count;
  const std::int8_t* summary_k;
  const float2* summary_scale;
  const std::int8_t* summary_v;
  const std::uint32_t* unrouted;
  const std::int32_t* query_permutation;
  const std::int32_t* order;
  const float* eff_sink;
  __nv_bfloat16* out;
  __half* split_o;
  float2* split_ml;
  int video_tokens, queries, rows, heads, out_heads, tiles, padded, sink_first, dense_rows, splits;
  float pv_tau;
};

__global__ void __launch_bounds__(256)
    compute_eff_sink_int8_kernel(const std::int8_t* __restrict__ q, const float* __restrict__ q_scale,
                                 const float* __restrict__ k_mean, const float* __restrict__ attn_sinks,
                                 float* __restrict__ eff_sink, int rows) {
  const int h = int(blockIdx.y);
  const int r = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
  const int lane = int(threadIdx.x) & 31;
  if (r >= rows) return;
  const std::size_t row_idx = std::size_t(h) * rows + r;
  const float sc = q_scale[row_idx];
  const std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(q + row_idx * head_dim + permute_dim(4 * lane));
  const float4 km = *reinterpret_cast<const float4*>(k_mean + std::size_t(h) * head_dim + 4 * lane);
  float dot = (float(static_cast<std::int8_t>(w & 0xffu)) * km.x +
               float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * km.y +
               float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * km.z +
               float(static_cast<std::int8_t>(w >> 24)) * km.w) *
              sc;
#pragma unroll
  for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
  if (lane == 0) eff_sink[row_idx] = attn_sinks[h] * 1.4426950408889634f - dot * k_scale_log2;
}

__global__ void __launch_bounds__(256) convert_v_to_e4m3(std::int8_t* __restrict__ data, std::size_t n_uint4) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  uint4* ptr = reinterpret_cast<uint4*>(data);
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n_uint4; i += stride) {
    uint4 v = l2::ld_rw<l2::Evict::first>(ptr + i, pol);
    v.x = s8x4_to_e4m3x4(v.x);
    v.y = s8x4_to_e4m3x4(v.y);
    v.z = s8x4_to_e4m3x4(v.z);
    v.w = s8x4_to_e4m3x4(v.w);
    l2::st16<l2::Evict::first>(ptr + i, v, pol);
  }
}

template <bool UseLdg>
__device__ __forceinline__ float4 load_kb4(const float2* pairs, int off) {
  const auto* ptr = reinterpret_cast<const float4*>(pairs + off);
  if constexpr (UseLdg) return __ldg(ptr);
  return *ptr;
}

template <bool UseLdg>
__device__ __forceinline__ void tile_qk_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                               const float2* pairs, const float (&q_scale)[2], int lane,
                                               float (&p)[k_score_tiles][4], float (&bmax)[2]) {
  const int qd = lane & 3, r = lane & 7, col = lane >> 3;
  uint32_t b0[4], b1[4];
  ptx::ldsm4(b0, sk_base + ptx::swizzle_xor8(r, col, k_row));
#pragma unroll
  for (int np = 0; np < 4; ++np) {
    const int nt0 = 2 * np, nt1 = nt0 + 1;
    std::int32_t s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
    ptx::ldsm4(b1, sk_base + ptx::swizzle_xor8(nt1 * 8 + r, col, k_row));
    ptx::mma_s8_sat(s0, qa[0], b0[0], b0[1]);
    ptx::mma_s8_sat(s1, qa[0], b1[0], b1[1]);
    ptx::mma_s8_sat(s0, qa[1], b0[2], b0[3]);
    ptx::ldsm4(b0, sk_base + ptx::swizzle_xor8(nt0 * 8 + r, 4 + col, k_row));
    ptx::mma_s8_sat(s1, qa[1], b1[2], b1[3]);
    ptx::ldsm4(b1, sk_base + ptx::swizzle_xor8(nt1 * 8 + r, 4 + col, k_row));
    ptx::mma_s8_sat(s0, qa[2], b0[0], b0[1]);
    ptx::mma_s8_sat(s1, qa[2], b1[0], b1[1]);
    ptx::mma_s8_sat(s0, qa[3], b0[2], b0[3]);
    if (np + 1 < 4) ptx::ldsm4(b0, sk_base + ptx::swizzle_xor8((nt0 + 2) * 8 + r, col, k_row));
    ptx::mma_s8_sat(s1, qa[3], b1[2], b1[3]);
    const float4 kb0 = load_kb4<UseLdg>(pairs, nt0 * 8 + qd * 2);
    const float4 kb1 = load_kb4<UseLdg>(pairs, nt1 * 8 + qd * 2);
    const float s0x = q_scale[0] * kb0.x, s0z = q_scale[0] * kb0.z;
    const float s1x = q_scale[1] * kb0.x, s1z = q_scale[1] * kb0.z;
    p[nt0][0] = fmaf(s32_to_f32_biased(s0[0]), s0x, fmaf(-k_i2f_bias, s0x, kb0.y));
    p[nt0][1] = fmaf(s32_to_f32_biased(s0[1]), s0z, fmaf(-k_i2f_bias, s0z, kb0.w));
    p[nt0][2] = fmaf(s32_to_f32_biased(s0[2]), s1x, fmaf(-k_i2f_bias, s1x, kb0.y));
    p[nt0][3] = fmaf(s32_to_f32_biased(s0[3]), s1z, fmaf(-k_i2f_bias, s1z, kb0.w));
    const float t0x = q_scale[0] * kb1.x, t0z = q_scale[0] * kb1.z;
    const float t1x = q_scale[1] * kb1.x, t1z = q_scale[1] * kb1.z;
    p[nt1][0] = fmaf(s32_to_f32_biased(s1[0]), t0x, fmaf(-k_i2f_bias, t0x, kb1.y));
    p[nt1][1] = fmaf(s32_to_f32_biased(s1[1]), t0z, fmaf(-k_i2f_bias, t0z, kb1.w));
    p[nt1][2] = fmaf(s32_to_f32_biased(s1[2]), t1x, fmaf(-k_i2f_bias, t1x, kb1.y));
    p[nt1][3] = fmaf(s32_to_f32_biased(s1[3]), t1z, fmaf(-k_i2f_bias, t1z, kb1.w));
    bmax[0] = fmaxf(bmax[0], fmaxf(fmaxf(p[nt0][0], p[nt0][1]), fmaxf(p[nt1][0], p[nt1][1])));
    bmax[1] = fmaxf(bmax[1], fmaxf(fmaxf(p[nt0][2], p[nt0][3]), fmaxf(p[nt1][2], p[nt1][3])));
  }
}

template <bool UseLdg>
__device__ __forceinline__ void tile_qk_summary_scores(uint32_t sk_base, const uint32_t (&qa)[k_chunks][4],
                                                       const float2* pairs, const float (&q_scale)[2], int lane,
                                                       int base, int tiles, std::uint32_t bits0, std::uint32_t bits1,
                                                       float (&p)[k_score_tiles][4], float (&bmax)[2], bool (&has)[2]) {
  const int qd = lane & 3, r = lane & 7, col = lane >> 3;
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    std::int32_t s_acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t b[4];
      ptx::ldsm4(b, sk_base + ptx::swizzle_xor8(nt * 8 + r, 4 * j + col, k_row));
      ptx::mma_s8_sat(s_acc, qa[2 * j], b[0], b[1]);
      ptx::mma_s8_sat(s_acc, qa[2 * j + 1], b[2], b[3]);
    }
    const int c0 = nt * 8 + qd * 2;
    const float4 kb4 = load_kb4<UseLdg>(pairs, c0);
    const int local0 = key_of(c0), local1 = key_of(c0 + 1);
    const bool is_live0 = (base + local0) < tiles && ((local0 < 32 ? bits0 : bits1) & (1u << (local0 & 31)));
    const bool is_live1 = (base + local1) < tiles && ((local1 < 32 ? bits0 : bits1) & (1u << (local1 & 31)));
    const float k0s = is_live0 ? kb4.x : 0.f, m0 = is_live0 ? kb4.y : k_neg;
    const float k1s = is_live1 ? kb4.z : 0.f, m1 = is_live1 ? kb4.w : k_neg;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int row = e >> 1;
      const float sc = q_scale[row] * ((e & 1) ? k1s : k0s);
      const float m_off = (e & 1) ? m1 : m0;
      const float s = fmaf(s32_to_f32_biased(s_acc[e]), sc, fmaf(-k_i2f_bias, sc, m_off));
      p[nt][e] = s;
      if (s > k_masked) {
        has[row] = true;
        bmax[row] = fmaxf(bmax[row], s);
      }
    }
  }
}

template <bool is_guarded, bool double_buf = true>
__device__ __forceinline__ void tile_softmax_pv_fp8(const float (&p)[k_score_tiles][4], float (&bmax)[2],
                                                    bool (&has)[2], uint32_t sv_base, int lane, float pv_tau,
                                                    float (&m_r)[2], float (&l_r)[2], float (&o_acc)[out_tiles][4],
                                                    uint32_t (&o16)[out_tiles][2], int& acc_n) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    if constexpr (is_guarded) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }
  const bool need0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  const bool up0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0]);
  const bool up1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1]);
  if (__any_sync(0xffffffffu, up0 || up1)) {
    if (acc_n > 0) {
      ptx::flush_f16(o16, o_acc);
      acc_n = 0;
    }
    const float a0 = up0 ? ptx::ex2(m_r[0] - bmax[0]) : 1.f;
    const float a1 = up1 ? ptx::ex2(m_r[1] - bmax[1]) : 1.f;
    m_r[0] = up0 ? bmax[0] : m_r[0];
    m_r[1] = up1 ? bmax[1] : m_r[1];
    l_r[0] *= a0;
    l_r[1] *= a1;
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      o_acc[nt][0] *= a0, o_acc[nt][1] *= a0;
      o_acc[nt][2] *= a1, o_acc[nt][3] *= a1;
    }
  }

  const float ref0 = (is_guarded && !has[0]) ? -3.0e38f : (8.0f - m_r[0]);
  const float ref1 = (is_guarded && !has[1]) ? -3.0e38f : (8.0f - m_r[1]);
  uint32_t pa0[4], pa1[4];
  {
    const float e00 = ptx::ex2(p[0][0] + ref0), e01 = ptx::ex2(p[0][1] + ref0);
    const float e10 = ptx::ex2(p[1][0] + ref0), e11 = ptx::ex2(p[1][1] + ref0);
    const float e20 = ptx::ex2(p[2][0] + ref0), e21 = ptx::ex2(p[2][1] + ref0);
    const float e30 = ptx::ex2(p[3][0] + ref0), e31 = ptx::ex2(p[3][1] + ref0);
    l_r[0] += (e00 + e01) + (e10 + e11) + (e20 + e21) + (e30 + e31);
    pa0[0] = ptx::pack_e4m3(e00, e01, e10, e11);
    pa0[2] = ptx::pack_e4m3(e20, e21, e30, e31);
    const float f02 = ptx::ex2(p[0][2] + ref1), f03 = ptx::ex2(p[0][3] + ref1);
    const float f12 = ptx::ex2(p[1][2] + ref1), f13 = ptx::ex2(p[1][3] + ref1);
    const float f22 = ptx::ex2(p[2][2] + ref1), f23 = ptx::ex2(p[2][3] + ref1);
    const float f32 = ptx::ex2(p[3][2] + ref1), f33 = ptx::ex2(p[3][3] + ref1);
    l_r[1] += (f02 + f03) + (f12 + f13) + (f22 + f23) + (f32 + f33);
    pa0[1] = ptx::pack_e4m3(f02, f03, f12, f13);
    pa0[3] = ptx::pack_e4m3(f22, f23, f32, f33);
  }

  const uint32_t v_lo = sv_base + ptx::swizzle64(lane & 7, (lane >> 3) & 1);
  const uint32_t v_hi = v_lo ^ 32u;
  if constexpr (double_buf) {
    uint32_t b[2][2];
    ptx::ldsm2(b[0], v_lo);
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < out_tiles) ptx::ldsm2(b[cur ^ 1], v_lo + uint32_t((nt + 1) * 8 * tile));
      else ptx::ldsm2(b[cur ^ 1], v_hi);
      ptx::mma_e4m3_f16(o16[nt], pa0, b[cur][0], b[cur][1]);
      if (nt < 8 && (nt & 1) == 0) {
        const int j = nt >> 1;
        const float v0 = ptx::ex2(p[4 + j][0] + ref0);
        const float v1 = ptx::ex2(p[4 + j][1] + ref0);
        l_r[0] += v0 + v1;
        const uint32_t pk = uint32_t(ptx::pack_e4m3x2(v0, v1));
        if (j == 0) pa1[0] = pk;
        else if (j == 1) pa1[0] |= pk << 16;
        else if (j == 2) pa1[2] = pk;
        else pa1[2] |= pk << 16;
      } else if (nt < 8) {
        const int j = nt >> 1;
        const float v2 = ptx::ex2(p[4 + j][2] + ref1);
        const float v3 = ptx::ex2(p[4 + j][3] + ref1);
        l_r[1] += v2 + v3;
        const uint32_t pk = uint32_t(ptx::pack_e4m3x2(v2, v3));
        if (j == 0) pa1[1] = pk;
        else if (j == 1) pa1[1] |= pk << 16;
        else if (j == 2) pa1[3] = pk;
        else pa1[3] |= pk << 16;
      }
    }
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < out_tiles) ptx::ldsm2(b[cur ^ 1], v_hi + uint32_t((nt + 1) * 8 * tile));
      ptx::mma_e4m3_f16(o16[nt], pa1, b[cur][0], b[cur][1]);
    }
  } else {
    uint32_t b[2];
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      ptx::ldsm2(b, v_lo + uint32_t(nt * 8 * tile));
      ptx::mma_e4m3_f16(o16[nt], pa0, b[0], b[1]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v0 = ptx::ex2(p[4 + j][0] + ref0), v1 = ptx::ex2(p[4 + j][1] + ref0);
      const float v2 = ptx::ex2(p[4 + j][2] + ref1), v3 = ptx::ex2(p[4 + j][3] + ref1);
      l_r[0] += v0 + v1;
      l_r[1] += v2 + v3;
      const uint32_t pk0 = uint32_t(ptx::pack_e4m3x2(v0, v1));
      const uint32_t pk1 = uint32_t(ptx::pack_e4m3x2(v2, v3));
      if (j == 0) pa1[0] = pk0, pa1[1] = pk1;
      else if (j == 1) pa1[0] |= pk0 << 16, pa1[1] |= pk1 << 16;
      else if (j == 2) pa1[2] = pk0, pa1[3] = pk1;
      else pa1[2] |= pk0 << 16, pa1[3] |= pk1 << 16;
    }
#pragma unroll
    for (int nt = 0; nt < out_tiles; ++nt) {
      ptx::ldsm2(b, v_hi + uint32_t(nt * 8 * tile));
      ptx::mma_e4m3_f16(o16[nt], pa1, b[0], b[1]);
    }
  }
  if (++acc_n == fp8_flush_tiles) {
    ptx::flush_f16(o16, o_acc);
    acc_n = 0;
  }
}

template <bool is_guarded>
__device__ __forceinline__ void tile_softmax_pv_int8(const float (&p)[k_score_tiles][4], float (&bmax)[2],
                                                     bool (&has)[2], uint32_t sv_base, int lane, float pv_tau,
                                                     float (&m_r)[2], float (&l_r)[2], float (&c_r)[2],
                                                     float (&o_acc)[out_tiles][4]) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    if constexpr (is_guarded) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }
  const bool need0 = (!is_guarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!is_guarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  const float bm0 = (is_guarded && !has[0]) ? c_r[0] : fmaxf(m_r[0] - 20.0f, bmax[0]);
  const float bm1 = (is_guarded && !has[1]) ? c_r[1] : fmaxf(m_r[1] - 20.0f, bmax[1]);
  const float alpha0 = ptx::ex2(c_r[0] - bm0);
  const float alpha1 = ptx::ex2(c_r[1] - bm1);
  c_r[0] = bm0, c_r[1] = bm1;
  m_r[0] = fmaxf(m_r[0], bm0);
  m_r[1] = fmaxf(m_r[1], bm1);
  const float ref0 = (is_guarded && !has[0]) ? -3.0e38f : (7.99435344f - bm0);
  const float ref1 = (is_guarded && !has[1]) ? -3.0e38f : (7.99435344f - bm1);

  uint32_t pa[pv_chunks][4];
  uint32_t li[2] = {0, 0};
#pragma unroll
  for (int kk = 0; kk < pv_chunks; ++kk) {
    const int n = 4 * kk;
    pa[kk][0] = ptx::pack_u8(ptx::ex2(p[n][0] + ref0), ptx::ex2(p[n][1] + ref0),
                             ptx::ex2(p[n + 1][0] + ref0), ptx::ex2(p[n + 1][1] + ref0));
    pa[kk][1] = ptx::pack_u8(ptx::ex2(p[n][2] + ref1), ptx::ex2(p[n][3] + ref1),
                             ptx::ex2(p[n + 1][2] + ref1), ptx::ex2(p[n + 1][3] + ref1));
    pa[kk][2] = ptx::pack_u8(ptx::ex2(p[n + 2][0] + ref0), ptx::ex2(p[n + 2][1] + ref0),
                             ptx::ex2(p[n + 3][0] + ref0), ptx::ex2(p[n + 3][1] + ref0));
    pa[kk][3] = ptx::pack_u8(ptx::ex2(p[n + 2][2] + ref1), ptx::ex2(p[n + 2][3] + ref1),
                             ptx::ex2(p[n + 3][2] + ref1), ptx::ex2(p[n + 3][3] + ref1));
    li[0] = __dp4a(pa[kk][0], 0x01010101u, __dp4a(pa[kk][2], 0x01010101u, li[0]));
    li[1] = __dp4a(pa[kk][1], 0x01010101u, __dp4a(pa[kk][3], 0x01010101u, li[1]));
  }
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    li[0] += __shfl_xor_sync(0xffffffffu, li[0], off);
    li[1] += __shfl_xor_sync(0xffffffffu, li[1], off);
  }
  l_r[0] = fmaf(l_r[0], alpha0, float(std::int32_t(li[0])));
  l_r[1] = fmaf(l_r[1], alpha1, float(std::int32_t(li[1])));

  const uint32_t v_lo = sv_base + ptx::swizzle64(lane & 7, (lane >> 3) & 1);
  const uint32_t v_hi = v_lo ^ 32u;
  uint32_t b0[2], b1[2];
  ptx::ldsm2(b0, v_lo);
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    std::int32_t d[4] = {0, 0, 0, 0};
    ptx::ldsm2(b1, v_hi + uint32_t(nt * 8 * tile));
    ptx::mma_u8s8_sat(d, pa[0], b0[0], b0[1]);
    if (nt + 1 < out_tiles) ptx::ldsm2(b0, v_lo + uint32_t((nt + 1) * 8 * tile));
    ptx::mma_u8s8_sat(d, pa[1], b1[0], b1[1]);
    o_acc[nt][0] = fmaf(o_acc[nt][0], alpha0, s32_to_f32_biased(d[0]) - k_i2f_bias);
    o_acc[nt][1] = fmaf(o_acc[nt][1], alpha0, s32_to_f32_biased(d[1]) - k_i2f_bias);
    o_acc[nt][2] = fmaf(o_acc[nt][2], alpha1, s32_to_f32_biased(d[2]) - k_i2f_bias);
    o_acc[nt][3] = fmaf(o_acc[nt][3], alpha1, s32_to_f32_biased(d[3]) - k_i2f_bias);
  }
}

__device__ __forceinline__ void load_q_frags(const ExactParams& pm, int h, int q_row0, int lane,
                                             uint32_t (&qa)[k_chunks][4], float (&qsc)[2]) {
  const int qd = lane & 3;
  const int r0 = min(q_row0, pm.rows - 1), r1 = min(q_row0 + 8, pm.rows - 1);
  const std::int8_t* p0 = pm.q + (std::size_t(h) * pm.rows + r0) * head_dim + qd * 4;
  const std::int8_t* p1 = pm.q + (std::size_t(h) * pm.rows + r1) * head_dim + qd * 4;
#pragma unroll
  for (int kc = 0; kc < k_chunks; ++kc) {
    qa[kc][0] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32);
    qa[kc][2] = *reinterpret_cast<const uint32_t*>(p0 + kc * 32 + 16);
    qa[kc][1] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32);
    qa[kc][3] = *reinterpret_cast<const uint32_t*>(p1 + kc * 32 + 16);
  }
  qsc[0] = pm.q_scale[std::size_t(h) * pm.rows + r0] * k_scale_log2;
  qsc[1] = pm.q_scale[std::size_t(h) * pm.rows + r1] * k_scale_log2;
}

template <bool use_fp8>
__device__ __forceinline__ void store_epilogue(const ExactParams& pm, int h, int q_row0, int lane,
                                               float (&l_r)[2], const float (&o_acc)[out_tiles][4]) {
  if constexpr (use_fp8) {
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
      l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
    }
  }
  const int qd = lane & 3;
  constexpr float v_rescale = use_fp8 ? (127.0f / k_fp8_v_max) : 1.0f;
  const float inv0 = v_rescale / fmaxf(l_r[0], 1e-30f), inv1 = v_rescale / fmaxf(l_r[1], 1e-30f);
  const int r0_e = q_row0 < pm.rows ? map_row(q_row0, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  const int r1_e =
      q_row0 + 8 < pm.rows ? map_row(q_row0 + 8, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  __nv_bfloat16* orow0 = r0_e < pm.queries ? pm.out + (std::size_t(r0_e) * pm.out_heads + h) * head_dim : nullptr;
  __nv_bfloat16* orow1 = r1_e < pm.queries ? pm.out + (std::size_t(r1_e) * pm.out_heads + h) * head_dim : nullptr;
  const float* vs_h = pm.v_scale + h * head_dim;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    const float2 vs = *reinterpret_cast<const float2*>(vs_h + c);
    if (orow0)
      *reinterpret_cast<__nv_bfloat162*>(orow0 + c) =
          __floats2bfloat162_rn(o_acc[nt][0] * inv0 * vs.x, o_acc[nt][1] * inv0 * vs.y);
    if (orow1)
      *reinterpret_cast<__nv_bfloat162*>(orow1 + c) =
          __floats2bfloat162_rn(o_acc[nt][2] * inv1 * vs.x, o_acc[nt][3] * inv1 * vs.y);
  }
}

template <bool reduce_l = false>
__device__ __forceinline__ void store_split_part_f32(const ExactParams& pm, int sp, int h, int local_row0, int lane,
                                                     const float (&c_r)[2], float (&l_r)[2],
                                                     const float (&o_acc)[out_tiles][4]) {
  if constexpr (reduce_l) {
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
      l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
    }
  }
  const int qd = lane & 3;
  const std::size_t sh_base = (std::size_t(sp) * pm.heads + h) * pm.dense_rows;
  const float inv0 = l_r[0] > 0.f ? (1.f / l_r[0]) : 0.f;
  const float inv1 = l_r[1] > 0.f ? (1.f / l_r[1]) : 0.f;
  if (qd == 0) {
    if (local_row0 < pm.dense_rows) pm.split_ml[sh_base + local_row0] = make_float2(c_r[0], l_r[0]);
    if (local_row0 + 8 < pm.dense_rows) pm.split_ml[sh_base + local_row0 + 8] = make_float2(c_r[1], l_r[1]);
  }
  __half* dst0 = local_row0 < pm.dense_rows ? (pm.split_o + (sh_base + local_row0) * head_dim) : nullptr;
  __half* dst1 = local_row0 + 8 < pm.dense_rows ? (pm.split_o + (sh_base + local_row0 + 8) * head_dim) : nullptr;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    if (dst0) *reinterpret_cast<__half2*>(dst0 + c) = __floats2half2_rn(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
    if (dst1) *reinterpret_cast<__half2*>(dst1 + c) = __floats2half2_rn(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
  }
}

template <bool use_fp8>
__global__ void __launch_bounds__(128) split_kv_reduce_kernel(const ExactParams pm) {
  const int h = int(blockIdx.y);
  const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
  const int local_row = int(blockIdx.x) * 4 + warp;
  if (local_row >= pm.dense_rows) return;
  const int q_row = pm.sink_first * tile + local_row;
  const int r_e = map_row(q_row, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h);
  if (r_e >= pm.queries) return;

  float m_max = k_neg;
  for (int sp = 0; sp < pm.splits; ++sp) {
    const float2 ml = pm.split_ml[(std::size_t(sp) * pm.heads + h) * pm.dense_rows + local_row];
    if (ml.y > 0.f) m_max = fmaxf(m_max, ml.x);
  }

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float w_sum = 0.f;
  for (int sp = 0; sp < pm.splits; ++sp) {
    const std::size_t idx = (std::size_t(sp) * pm.heads + h) * pm.dense_rows + local_row;
    const float2 ml = pm.split_ml[idx];
    if (ml.y <= 0.f) continue;
    const float w = ml.y * ptx::ex2(ml.x - m_max);
    w_sum += w;
    const uint2 raw = *reinterpret_cast<const uint2*>(pm.split_o + idx * head_dim + 4 * lane);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    acc[0] = fmaf(w, lo.x, acc[0]);
    acc[1] = fmaf(w, lo.y, acc[1]);
    acc[2] = fmaf(w, hi.x, acc[2]);
    acc[3] = fmaf(w, hi.y, acc[3]);
  }
  constexpr float v_rescale = use_fp8 ? (127.0f / k_fp8_v_max) : 1.0f;
  const float inv = v_rescale / fmaxf(w_sum, 1e-30f);
  const float4 vs = *reinterpret_cast<const float4*>(pm.v_scale + h * head_dim + 4 * lane);
  __nv_bfloat16* dst = pm.out + (std::size_t(r_e) * pm.out_heads + h) * head_dim + 4 * lane;
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0] * inv * vs.x, acc[1] * inv * vs.y);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2] * inv * vs.z, acc[3] * inv * vs.w);
  *reinterpret_cast<uint2*>(dst) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

template <int d_warps, int min_blocks, bool IsSplit>
__global__ void __launch_bounds__(d_warps * 32, min_blocks) exact_dense_fp8_kernel(const ExactParams pm) {
  constexpr int d_threads = d_warps * 32;
  constexpr bool k_half_ring = (d_warps == 4);
  const int tid = int(threadIdx.x), lane = tid & 31, h = int(blockIdx.y);
  const int local_block_row0 = int(blockIdx.x) * (d_warps * 16);
  const int block_row0 = pm.sink_first * tile + local_block_row0;
  h3::kernels::pdl_wait();

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < d_warps * 16; t += d_threads) {
      const int r = block_row0 + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  __shared__ int kb_range[2];
  if (tid == 0) {
    kb_range[0] = IsSplit ? (int(blockIdx.z) * pm.tiles) / pm.splits : 0;
    kb_range[1] = IsSplit ? ((int(blockIdx.z) + 1) * pm.tiles) / pm.splits : pm.tiles;
  }
  __syncthreads();

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t base = ptx::to_smem(smem);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, block_row0 + (tid >> 5) * 16 + (lane >> 2), lane, qa, qsc);

  float o_acc[out_tiles][4];
  uint32_t o16[out_tiles][2];
  int acc_n = 0;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
    o16[nt][0] = o16[nt][1] = 0u;
  }
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f};
  if (pm.eff_sink != nullptr && (!IsSplit || blockIdx.z == 0)) {
    const int q_r = block_row0 + (tid >> 5) * 16 + (lane >> 2);
    const int r0 = min(q_r, pm.rows - 1), r1 = min(q_r + 8, pm.rows - 1);
    m_r[0] = pm.eff_sink[std::size_t(h) * pm.rows + r0];
    m_r[1] = pm.eff_sink[std::size_t(h) * pm.rows + r1];
    l_r[0] = l_r[1] = exp2f(8.0f - 2.0f);
  }

  if constexpr (k_half_ring) {
    const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
    const uint32_t v_off = ptx::swizzle64(tid >> 2, tid & 3);
    const std::size_t h_tiles = std::size_t(h) * pm.tiles;
    auto copy_k = [&](int kb, int slot) {
      const uint32_t sbase = base + slot * tile_bytes;
      const std::int8_t* ks = pm.k + (h_tiles + kb) * tile_bytes + tid * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i) ptx::cp_async16(sbase + k_off + i * 2048, ks + i * 2048);
    };
    auto copy_v = [&](int kb, int slot) {
      const uint32_t sbase = base + slot * tile_bytes;
      const std::int8_t* vs = pm.v_t + (h_tiles + kb) * tile_bytes + tid * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i) ptx::cp_async16(sbase + v_off + i * 2048, vs + i * 2048);
    };
    const int kb_begin = kb_range[0], kb_end = kb_range[1];
    const int my_tiles = kb_end - kb_begin;
    if (my_tiles > 0) copy_k(kb_end - 1, 0);
    commit_copies();
    if (my_tiles > 0) copy_v(kb_end - 1, 1);
    commit_copies();
    int sk = 0, sv = 1, sf = 2;
#pragma unroll 1
    for (int step = 0; step < my_tiles; ++step) {
      const int cur_kb = kb_end - 1 - step;
      const int nxt_kb = cur_kb - 1;
      wait_copies<1>();
      __syncthreads();
      if (nxt_kb >= kb_begin) copy_k(nxt_kb, sf);
      commit_copies();

      float p[k_score_tiles][4];
      float bmax[2] = {k_neg, k_neg};
      bool has[2] = {true, true};
      tile_qk_scores<true>(base + sk * tile_bytes, qa, pm.k_scale + (h_tiles + cur_kb) * tile, qsc, lane, p, bmax);

      wait_copies<1>();
      __syncthreads();
      if (nxt_kb >= kb_begin) copy_v(nxt_kb, sk);
      commit_copies();

      tile_softmax_pv_fp8<false>(p, bmax, has, base + sv * tile_bytes, lane, pm.pv_tau, m_r, l_r, o_acc, o16, acc_n);
      const int old_sk = sk, old_sv = sv, old_sf = sf;
      sk = old_sf, sv = old_sk, sf = old_sv;
    }
    wait_copies<0>();
  } else {
    constexpr int stage_kv = 2 * tile_bytes;
    constexpr int ss_off = 2 * stage_kv;
    auto stage_tile = [&](int kb, int buf) {
      const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
      const uint32_t v_off = ptx::swizzle64(tid >> 2, tid & 3);
      const std::size_t b = std::size_t(h) * pm.tiles + kb;
      const uint32_t sbase = base + (buf << 14);
      const std::int8_t* ks = pm.k + b * tile_bytes + tid * 16;
      const std::int8_t* vs = pm.v_t + b * tile_bytes + tid * 16;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        ptx::cp_async16(sbase + k_off + i * 4096, ks + i * 4096);
        ptx::cp_async16(sbase + tile_bytes + v_off + i * 4096, vs + i * 4096);
      }
      if (tid < 32) ptx::cp_async16(base + ss_off + (buf << 9) + tid * 16, pm.k_scale + b * tile + tid * 2);
    };
    if (kb_range[1] > kb_range[0]) stage_tile(kb_range[1] - 1, 0);
    commit_copies();
    int cur = 0;
#pragma unroll 1
    for (int kb = kb_range[1] - 1; kb >= kb_range[0]; --kb) {
      wait_copies<0>();
      __syncthreads();
      if (kb > kb_range[0]) stage_tile(kb - 1, cur ^ 1);
      commit_copies();

      const float2* ss = reinterpret_cast<const float2*>(smem + ss_off + (cur << 9));
      const uint32_t sbase = base + (cur << 14);
      float p[k_score_tiles][4];
      float bmax[2] = {k_neg, k_neg};
      bool has[2] = {true, true};
      tile_qk_scores<false>(sbase, qa, ss, qsc, lane, p, bmax);
      tile_softmax_pv_fp8<false>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, o_acc, o16, acc_n);
      cur ^= 1;
    }
    wait_copies<0>();
  }

  if (acc_n > 0) ptx::flush_f16(o16, o_acc);
  h3::kernels::pdl_launch_dependents();
  // Fresh %ctaid.x/%tid.x reads prevent ptxas spilling prologue row0 across the KV loop on sm_120 (0 spills).
  int t_ep, bx_ep;
  asm volatile("mov.u32 %0, %%tid.x; mov.u32 %1, %%ctaid.x;" : "=r"(t_ep), "=r"(bx_ep));
  const int local_row0 = bx_ep * (d_warps * 16) + (t_ep >> 5) * 16 + ((t_ep & 31) >> 2);
  if constexpr (IsSplit)
    store_split_part_f32<true>(pm, int(blockIdx.z), h, local_row0, t_ep & 31, m_r, l_r, o_acc);
  else
    store_epilogue<true>(pm, h, pm.sink_first * tile + local_row0, t_ep & 31, l_r, o_acc);
}

template <int d_warps, bool IsSplit>
__global__ void __launch_bounds__(d_warps * 32, 1) exact_dense_int8_kernel(const ExactParams pm) {
  constexpr int d_threads = d_warps * 32;
  constexpr int chunks = tile_bytes / 16;
  const int tid = int(threadIdx.x), lane = tid & 31, h = int(blockIdx.y);
  const int local_block_row0 = int(blockIdx.x) * (d_warps * 16);
  const int block_row0 = pm.sink_first * tile + local_block_row0;
  h3::kernels::pdl_wait();

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < d_warps * 16; t += d_threads) {
      const int r = block_row0 + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  const int kb_begin = IsSplit ? (int(blockIdx.z) * pm.tiles) / pm.splits : 0;
  const int kb_end = IsSplit ? ((int(blockIdx.z) + 1) * pm.tiles) / pm.splits : pm.tiles;
  const int my_tiles = kb_end - kb_begin;

  extern __shared__ __align__(128) unsigned char smem[];
  const uint32_t base = ptx::to_smem(smem);
  constexpr int stage_kv = 2 * tile_bytes;
  constexpr int ss_off = 2 * stage_kv;
  const int q_row0 = block_row0 + (tid >> 5) * 16 + (lane >> 2);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, q_row0, lane, qa, qsc);

  float o_acc[out_tiles][4];
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};
  if (pm.eff_sink != nullptr && (!IsSplit || blockIdx.z == 0)) {
    const int r0 = min(q_row0, pm.rows - 1), r1 = min(q_row0 + 8, pm.rows - 1);
    m_r[0] = c_r[0] = pm.eff_sink[std::size_t(h) * pm.rows + r0];
    m_r[1] = c_r[1] = pm.eff_sink[std::size_t(h) * pm.rows + r1];
    l_r[0] = l_r[1] = exp2f(7.99435344f);
  }

  const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
  const uint32_t v_off = tile_bytes + ptx::swizzle64(tid >> 2, tid & 3);
  const std::size_t h_tiles = std::size_t(h) * pm.tiles;
  auto stage_tile = [&](int kb, int buf) {
    const std::size_t b = h_tiles + kb;
    const uint32_t sbase = base + (buf << 14);
    const std::int8_t* ks = pm.k + b * tile_bytes + tid * 16;
    const std::int8_t* vs = pm.v_t + b * tile_bytes + tid * 16;
#pragma unroll
    for (int i = 0; i < (chunks + d_threads - 1) / d_threads; ++i) {
      if (chunks % d_threads == 0 || tid + i * d_threads < chunks) {
        ptx::cp_async16(sbase + k_off + i * d_threads * 16, ks + i * d_threads * 16);
        ptx::cp_async16(sbase + v_off + i * d_threads * 16, vs + i * d_threads * 16);
      }
    }
    if (tid < 32) ptx::cp_async16(base + ss_off + (buf << 9) + tid * 16, pm.k_scale + b * tile + tid * 2);
  };

  if (my_tiles > 0) stage_tile(kb_end - 1, 0);
  commit_copies();
#pragma unroll 1
  for (int step = 0; step < my_tiles; ++step) {
    const int cur = step & 1;
    wait_copies<0>();
    __syncthreads();
    const int next_kb = kb_end - 2 - step;
    if (next_kb >= kb_begin) stage_tile(next_kb, cur ^ 1);
    commit_copies();

    const float2* ss = reinterpret_cast<const float2*>(smem + ss_off + (cur << 9));
    const uint32_t sbase = base + (cur << 14);
    float p[k_score_tiles][4];
    float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
    bool has[2] = {true, true};
    tile_qk_scores<false>(sbase, qa, ss, qsc, lane, p, bmax);
    tile_softmax_pv_int8<false>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc);
  }
  wait_copies<0>();
  h3::kernels::pdl_launch_dependents();
  if constexpr (IsSplit)
    store_split_part_f32(pm, int(blockIdx.z), h, q_row0 - pm.sink_first * tile, lane, c_r, l_r, o_acc);
  else
    store_epilogue<false>(pm, h, q_row0, lane, l_r, o_acc);
}

__global__ void __launch_bounds__(threads, 2) exact_sparse_fp8_kernel(const ExactParams pm) {
  const int tid = int(threadIdx.x), lane = tid & 31;
  const int q_block = int(blockIdx.x), h = int(blockIdx.y);
  h3::kernels::pdl_wait();

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += threads) {
      const int r = q_block * tile + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  constexpr int stage_bytes = 2 * tile_bytes;
  __shared__ __align__(128) unsigned char smem[2 * stage_bytes];
  const uint32_t base = ptx::to_smem(smem);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, q_block * tile + (tid >> 5) * 16 + (lane >> 2), lane, qa, qsc);

  float o_acc[out_tiles][4];
  uint32_t o16[out_tiles][2];
  int acc_n = 0;
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) {
    o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
    o16[nt][0] = o16[nt][1] = 0u;
  }
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f};
  if (pm.eff_sink != nullptr) {
    const int q_r = q_block * tile + (tid >> 5) * 16 + (lane >> 2);
    const int r0 = min(q_r, pm.rows - 1), r1 = min(q_r + 8, pm.rows - 1);
    m_r[0] = pm.eff_sink[std::size_t(h) * pm.rows + r0];
    m_r[1] = pm.eff_sink[std::size_t(h) * pm.rows + r1];
    l_r[0] = l_r[1] = exp2f(8.0f - 2.0f);
  }

  const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
  const uint32_t v_off = tile_bytes + ptx::swizzle64(tid >> 2, tid & 3);
  auto copy_kv = [&](const std::int8_t* k_src, const std::int8_t* v_src, int buf) {
    const uint32_t sbase = base + buf * stage_bytes;
    const std::int8_t* ks = k_src + tid * 16;
    const std::int8_t* vs = v_src + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ptx::cp_async16(sbase + k_off + i * 2048, ks + i * 2048);
      ptx::cp_async16(sbase + v_off + i * 2048, vs + i * 2048);
    }
  };

  {
    const std::size_t tile_of_head = std::size_t(h) * pm.tiles + q_block;
    const int n_blocks = pm.key_count[tile_of_head];
    const std::uint16_t* my_keys = pm.keys + tile_of_head * pm.tiles;

    int cur_t = 0;
    if (n_blocks > 0) {
      cur_t = int(my_keys[0]);
      const std::size_t bk = std::size_t(h) * pm.tiles + cur_t;
      copy_kv(pm.k + bk * tile_bytes, pm.v_t + bk * tile_bytes, 0);
    }
    commit_copies();
#pragma unroll 1
    for (int kb = 0; kb < n_blocks; ++kb) {
      const int cur = kb & 1;
      wait_copies<0>();
      __syncthreads();
      int nxt_t = 0;
      if (kb + 1 < n_blocks) {
        nxt_t = int(my_keys[kb + 1]);
        const std::size_t bk = std::size_t(h) * pm.tiles + nxt_t;
        copy_kv(pm.k + bk * tile_bytes, pm.v_t + bk * tile_bytes, cur ^ 1);
      }
      commit_copies();
      const uint32_t sbase = base + cur * stage_bytes;
      float p[k_score_tiles][4];
      float bmax[2] = {k_neg, k_neg};
      bool has[2] = {true, true};
      tile_qk_scores<true>(sbase, qa, pm.k_scale + (std::size_t(h) * pm.tiles + cur_t) * tile, qsc, lane, p, bmax);
      tile_softmax_pv_fp8<false>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, o_acc, o16, acc_n);
      cur_t = nxt_t;
    }
    wait_copies<0>();
    __syncthreads();
  }

  {
    const int hb = int(blockIdx.y), qb = int(blockIdx.x);
    const int words = (pm.tiles + 31) >> 5;
    const std::uint32_t* my_bits = pm.unrouted + (std::size_t(hb) * pm.tiles + qb) * words;
    const int groups = (pm.tiles + tile - 1) / tile;
    auto copy_summary = [&](int g, int buf) {
      const std::size_t sk_off = (std::size_t(hb) * pm.padded + std::size_t(g) * tile) * head_dim;
      const std::size_t sv_off = (std::size_t(hb) * (pm.padded / tile) + g) * tile_bytes;
      copy_kv(pm.summary_k + sk_off, pm.summary_v + sv_off, buf);
    };
    int group = next_summary_group(my_bits, 0, groups, pm.tiles, lane);
    if (group < groups) copy_summary(group, 0);
    commit_copies();
    int cur = 0;
#pragma unroll 1
    while (group < groups) {
      wait_copies<0>();
      __syncthreads();
      const int n_group = next_summary_group(my_bits, group + 1, groups, pm.tiles, lane);
      if (n_group < groups) copy_summary(n_group, cur ^ 1);
      commit_copies();
      const int sum_base = group * tile, word = group * 2;
      const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? my_bits[word] : 0u, 0);
      const std::uint32_t bits1 =
          __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? my_bits[word + 1] : 0u, 0);
      const uint32_t sbase = base + cur * stage_bytes;
      float p[k_score_tiles][4];
      float bmax[2] = {k_neg, k_neg};
      bool has[2] = {false, false};
      tile_qk_summary_scores<true>(sbase, qa, pm.summary_scale + std::size_t(hb) * pm.padded + sum_base, qsc, lane,
                                   sum_base, pm.tiles, bits0, bits1, p, bmax, has);
      tile_softmax_pv_fp8<true, false>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, o_acc, o16, acc_n);
      group = n_group;
      cur ^= 1;
    }
    wait_copies<0>();
  }
  if (acc_n > 0) ptx::flush_f16(o16, o_acc);
  h3::kernels::pdl_launch_dependents();
  {
    // Fresh %ctaid.x/%tid.x reads prevent ptxas spilling prologue q_block*tile across both loops on sm_120 (0 spills).
    int t_ep, qb_ep;
    asm volatile("mov.u32 %0, %%tid.x; mov.u32 %1, %%ctaid.x;" : "=r"(t_ep), "=r"(qb_ep));
    store_epilogue<true>(pm, int(blockIdx.y), qb_ep * tile + (t_ep >> 5) * 16 + ((t_ep & 31) >> 2),
                         t_ep & 31, l_r, o_acc);
  }
}

__global__ void __launch_bounds__(threads, 2) exact_sparse_int8_kernel(const ExactParams pm) {
  const int tid = int(threadIdx.x), lane = tid & 31;
  const int q_block = int(blockIdx.x), h = int(blockIdx.y);
  h3::kernels::pdl_wait();

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += threads) {
      const int r = q_block * tile + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  constexpr int stage_bytes = 2 * tile_bytes + tile * 8;
  __shared__ __align__(128) unsigned char smem[2 * stage_bytes];
  const uint32_t base = ptx::to_smem(smem);
  const int q_row0 = q_block * tile + (tid >> 5) * 16 + (lane >> 2);
  uint32_t qa[k_chunks][4];
  float qsc[2];
  load_q_frags(pm, h, q_row0, lane, qa, qsc);

  float o_acc[out_tiles][4];
#pragma unroll
  for (int nt = 0; nt < out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f}, c_r[2] = {k_neg, k_neg};
  if (pm.eff_sink != nullptr) {
    const int r0 = min(q_row0, pm.rows - 1), r1 = min(q_row0 + 8, pm.rows - 1);
    m_r[0] = c_r[0] = pm.eff_sink[std::size_t(h) * pm.rows + r0];
    m_r[1] = c_r[1] = pm.eff_sink[std::size_t(h) * pm.rows + r1];
    l_r[0] = l_r[1] = exp2f(7.99435344f);
  }

  const uint32_t k_off = ptx::swizzle_xor8(tid >> 3, tid & 7, k_row);
  const uint32_t v_off = tile_bytes + ptx::swizzle64(tid >> 2, tid & 3);
  auto copy_tile = [&](const std::int8_t* k_src, const std::int8_t* v_src, const float2* pair_src, int buf) {
    const uint32_t sbase = base + buf * stage_bytes;
    const std::int8_t* ks = k_src + tid * 16;
    const std::int8_t* vs = v_src + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ptx::cp_async16(sbase + k_off + i * 2048, ks + i * 2048);
      ptx::cp_async16(sbase + v_off + i * 2048, vs + i * 2048);
    }
    if (tid < 32) ptx::cp_async16(sbase + 2 * tile_bytes + tid * 16, pair_src + tid * 2);
  };

  const std::size_t tile_of_head = std::size_t(h) * pm.tiles + q_block;
  const int n_blocks = pm.key_count[tile_of_head];
  const std::uint16_t* my_keys = pm.keys + tile_of_head * pm.tiles;
  const std::size_t h_tiles = std::size_t(h) * pm.tiles;

  if (n_blocks > 0) {
    const std::size_t b0 = h_tiles + my_keys[0];
    copy_tile(pm.k + b0 * tile_bytes, pm.v_t + b0 * tile_bytes, pm.k_scale + b0 * tile, 0);
  }
  commit_copies();
#pragma unroll 1
  for (int kb = 0; kb < n_blocks; ++kb) {
    const int cur = kb & 1;
    wait_copies<0>();
    __syncthreads();
    if (kb + 1 < n_blocks) {
      const std::size_t b_next = h_tiles + my_keys[kb + 1];
      copy_tile(pm.k + b_next * tile_bytes, pm.v_t + b_next * tile_bytes, pm.k_scale + b_next * tile, cur ^ 1);
    }
    commit_copies();
    const uint32_t sbase = base + cur * stage_bytes;
    const float2* ss = reinterpret_cast<const float2*>(smem + cur * stage_bytes + 2 * tile_bytes);
    float p[k_score_tiles][4];
    float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
    bool has[2] = {true, true};
    tile_qk_scores<false>(sbase, qa, ss, qsc, lane, p, bmax);
    tile_softmax_pv_int8<false>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc);
  }
  wait_copies<0>();
  __syncthreads();

  const int words = (pm.tiles + 31) >> 5;
  const std::uint32_t* my_bits = pm.unrouted + tile_of_head * words;
  const int groups = (pm.tiles + tile - 1) / tile;
  const std::size_t h_groups = std::size_t(h) * (pm.padded / tile);
  int group = next_summary_group(my_bits, 0, groups, pm.tiles, lane);
  if (group < groups) {
    const std::size_t g_off = std::size_t(h) * pm.padded + group * tile;
    copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + group) * tile_bytes,
              pm.summary_scale + g_off, 0);
  }
  commit_copies();
  int cur = 0;
#pragma unroll 1
  while (group < groups) {
    wait_copies<0>();
    __syncthreads();
    const int n_group = next_summary_group(my_bits, group + 1, groups, pm.tiles, lane);
    if (n_group < groups) {
      const std::size_t g_off = std::size_t(h) * pm.padded + n_group * tile;
      copy_tile(pm.summary_k + g_off * head_dim, pm.summary_v + (h_groups + n_group) * tile_bytes,
                pm.summary_scale + g_off, cur ^ 1);
    }
    commit_copies();
    const int sum_base = group * tile, word = group * 2;
    const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? my_bits[word] : 0u, 0);
    const std::uint32_t bits1 =
        __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? my_bits[word + 1] : 0u, 0);
    const uint32_t sbase = base + cur * stage_bytes;
    const float2* ss = reinterpret_cast<const float2*>(smem + cur * stage_bytes + 2 * tile_bytes);
    float p[k_score_tiles][4];
    float bmax[2] = {m_r[0] - 20.f, m_r[1] - 20.f};
    bool has[2] = {false, false};
    tile_qk_summary_scores<false>(sbase, qa, ss, qsc, lane, sum_base, pm.tiles, bits0, bits1, p, bmax, has);
    tile_softmax_pv_int8<true>(p, bmax, has, sbase + tile_bytes, lane, pm.pv_tau, m_r, l_r, c_r, o_acc);
    group = n_group;
    cur ^= 1;
  }
  wait_copies<0>();
  h3::kernels::pdl_launch_dependents();
  store_epilogue<false>(pm, h, q_row0, lane, l_r, o_acc);
}

template <bool use_fp8>
void dispatch(const Dims& dims, const Buffers& b, const ExactParams& pm, bool v_already_fp8, cudaStream_t stream) {
  if constexpr (use_fp8) {
    if (!v_already_fp8) {
      const std::size_t v_u4 = std::size_t(dims.heads) * dims.tiles * tile_bytes / 16;
      const std::size_t sv_u4 = std::size_t(dims.heads) * (dims.padded / tile) * tile_bytes / 16;
      const int grid_v = int(std::min<std::size_t>((v_u4 + 255) / 256, 65535));
      const int grid_sv = int(std::min<std::size_t>((sv_u4 + 255) / 256, 65535));
      if (v_u4 > 0) {
        convert_v_to_e4m3<<<grid_v, 256, 0, stream>>>(b.v_t, v_u4);
        CUDA_CHECK(cudaGetLastError());
      }
      if (sv_u4 > 0) {
        convert_v_to_e4m3<<<grid_sv, 256, 0, stream>>>(b.summary_v, sv_u4);
        CUDA_CHECK(cudaGetLastError());
      }
    }
  }
  const int dense_rows = dims.rows - dims.sink_first * tile;
  if (dense_rows > 0) {
    const int sms = ptx::device_sm_count();
    const std::size_t per_split_o = std::size_t(dims.heads) * dense_rows * head_dim * sizeof(__half);
    const std::size_t per_split_ml = std::size_t(dims.heads) * dense_rows * sizeof(float2);
    const std::size_t per_split_bytes = round_up(per_split_o, 256) + round_up(per_split_ml, 256);
    const int max_splits =
        (b.split_scratch != nullptr && per_split_bytes > 0)
            ? std::min(4, int(b.split_scratch_bytes / per_split_bytes))
            : 1;
    ExactParams dpm = pm;
    dpm.dense_rows = dense_rows;
    auto bind_split = [&](int splits) {
      dpm.splits = splits;
      if (splits > 1) {
        const std::size_t o_bytes = round_up(std::size_t(splits) * per_split_o, 256);
        dpm.split_o = reinterpret_cast<__half*>(b.split_scratch);
        dpm.split_ml = reinterpret_cast<float2*>(b.split_scratch + o_bytes);
      }
    };
    if constexpr (use_fp8) {
      constexpr int smem8 = 2 * (2 * tile_bytes + tile * 8);
      constexpr int smem4 = 3 * tile_bytes;
      const int ctas8 = div_up(dense_rows, 128) * dims.heads;
      const int ctas4 = div_up(dense_rows, 64) * dims.heads;
      const int sp8 = ptx::wave_split(ctas8, dims.tiles, sms, 1, max_splits, 64);
      auto wave_eff = [&](int ctas, int mb) {
        const int cap = sms * mb;
        return float(ctas) / float(div_up(ctas, cap) * cap);
      };
      if (sp8 > 1 && wave_eff(ctas8, 1) < 0.85f) {
        bind_split(sp8);
        exact_dense_fp8_kernel<8, 1, true>
            <<<dim3(div_up(dense_rows, 128), dims.heads, sp8), 256, smem8, stream>>>(dpm);
        CUDA_CHECK(cudaGetLastError());
        split_kv_reduce_kernel<true><<<dim3(div_up(dense_rows, 4), dims.heads), 128, 0, stream>>>(dpm);
      } else {
        const float eff8 = wave_eff(ctas8, 1);
        const float eff4 = wave_eff(ctas4, 2);
        if (eff8 < 0.90f && eff4 > eff8 + 0.08f) {
          ptx::configure_smem<exact_dense_fp8_kernel<4, 2, false>, true>(smem4);
          exact_dense_fp8_kernel<4, 2, false><<<dim3(div_up(dense_rows, 64), dims.heads), 128, smem4, stream>>>(dpm);
        } else {
          exact_dense_fp8_kernel<8, 1, false><<<dim3(div_up(dense_rows, 128), dims.heads), 256, smem8, stream>>>(dpm);
        }
      }
    } else {
      constexpr int smem_i8 = 2 * (2 * tile_bytes + tile * 8);
      const int ctas12 = div_up(dense_rows, 192) * dims.heads;
      const int ctas8 = div_up(dense_rows, 128) * dims.heads;
      const int sp8 = ptx::wave_split(ctas8, dims.tiles, sms, 1, max_splits, 64);
      const int cap12 = sms;
      const float eff12 = float(ctas12) / float(div_up(ctas12, cap12) * cap12);
      if (sp8 > 1 && eff12 < 0.85f) {
        bind_split(sp8);
        exact_dense_int8_kernel<8, true>
            <<<dim3(div_up(dense_rows, 128), dims.heads, sp8), 256, smem_i8, stream>>>(dpm);
        CUDA_CHECK(cudaGetLastError());
        split_kv_reduce_kernel<false><<<dim3(div_up(dense_rows, 4), dims.heads), 128, 0, stream>>>(dpm);
      } else {
        exact_dense_int8_kernel<12, false><<<dim3(div_up(dense_rows, 192), dims.heads), 384, smem_i8, stream>>>(dpm);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  }
  if (dims.sink_first > 0) {
    if constexpr (use_fp8) {
      exact_sparse_fp8_kernel<<<dim3(dims.sink_first, dims.heads), threads, 0, stream>>>(pm);
    } else {
      exact_sparse_int8_kernel<<<dim3(dims.sink_first, dims.heads), threads, 0, stream>>>(pm);
    }
    CUDA_CHECK(cudaGetLastError());
  }
}

}

#if !defined(H3_HAVE_SM120_ARCH)
void run_spark_fp4_120a(const Source&, const Dims&, const std::int32_t*, const std::int32_t*, const std::int32_t*,
                        const Buffers&, __nv_bfloat16*, Fp4PvMode, cudaStream_t, int, const float*) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
void run_exact_fp4_from_int8_120a(const Dims&, const std::int32_t*, const std::int32_t*, const Buffers&, __nv_bfloat16*,
                                  Fp4PvMode, cudaStream_t, bool, int, const float*) {
  throw std::runtime_error("mma_fp4 Spark requires a build with Blackwell sm_120/sm_121 support");
}
#endif

void compute_eff_sink_int8(const Dims& dims, const Buffers& b, const float* attn_sinks, cudaStream_t stream) {
  H3_CHECK(attn_sinks != nullptr && b.eff_sink != nullptr, "compute_eff_sink_int8: null buffer");
  compute_eff_sink_int8_kernel<<<dim3(div_up(dims.rows, 8), dims.heads), 256, 0, stream>>>(
      b.q, b.q_scale, b.k_mean, attn_sinks, b.eff_sink, dims.rows);
  CUDA_CHECK(cudaGetLastError());
}

void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& b,
               __nv_bfloat16* out, Path path, cudaStream_t stream, bool v_already_fp8, int out_heads,
               const float* eff_sink) {
  const int eff_out_heads = out_heads > 0 ? out_heads : dims.heads;
  if (path == Path::mma_fp4) {
    run_exact_fp4_from_int8_120a(dims, query_permutation, order, b, out, k_default_fp4_pv_mode, stream, v_already_fp8,
                                 eff_out_heads, eff_sink);
    return;
  }
  const bool use_fp8 = (path == Path::mma_fp8) && ptx::device_has_fp8();
  const ExactParams pm{b.q, b.q_scale, b.k, b.k_scale, b.v_t, b.v_scale, b.keys, b.key_count,
                       b.summary_k, b.summary_scale, b.summary_v, b.unrouted, query_permutation, order, eff_sink,
                       out, nullptr, nullptr, dims.video_tokens, dims.queries, dims.rows, dims.heads, eff_out_heads,
                       dims.tiles, dims.padded, dims.sink_first, 0, 1, k_pv_tau};
  if (use_fp8) dispatch<true>(dims, b, pm, v_already_fp8, stream);
  else dispatch<false>(dims, b, pm, false, stream);
}

}
