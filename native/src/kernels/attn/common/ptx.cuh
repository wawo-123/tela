#pragma once

#include "core/check.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace h3::attn::ptx {

__device__ __forceinline__ std::uint32_t to_smem(const void* p) {
  return h3::kernels::smem_addr(p);
}

using h3::l2::cp_async16;

template <h3::l2::Evict E>
__device__ __forceinline__ void cp_async16_evict(std::uint32_t dst, const void* src, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (h3::l2::k_hinted<E>) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol)
                 : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
  }
#else
  (void)pol;
  cp_async16(dst, src);
#endif
}

__device__ __forceinline__ void cp_async16_z(std::uint32_t dst, const void* src, int src_bytes) {
  h3::kernels::cp_async16(dst, src, src_bytes);
}

__device__ __forceinline__ void cp_commit() { h3::kernels::cp_async_commit(); }

template <int N>
__device__ __forceinline__ void cp_wait() {
  h3::kernels::cp_async_wait<N>();
}

__device__ __forceinline__ void ldsm2(std::uint32_t (&r)[2], std::uint32_t addr) {
  h3::kernels::ldmatrix_x2(r, addr);
}

__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], std::uint32_t addr) {
  h3::kernels::ldmatrix_x4(r, addr);
}

__device__ __forceinline__ void ldsm4_t(std::uint32_t (&r)[4], std::uint32_t addr) {
  h3::kernels::ldmatrix_x4_trans(r, addr);
}

__device__ __forceinline__ void mma_s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  h3::kernels::mma_m16n8k32_s8(d, a, b0, b1);
}

__device__ __forceinline__ void mma_s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                           std::uint32_t b1) {
  h3::kernels::mma_m16n8k32_s8_sat(d, a, b0, b1);
}

__device__ __forceinline__ void mma_u8s8(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(b1));
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_u8s8_sat(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(b1));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(d[2]), "+r"(d[3])
      : "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  h3::kernels::mma_m16n8k16_f16(d, a, b0, b1);
}

__device__ __forceinline__ void mma_f16_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                            std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  h3::kernels::mma_m16n8k16_bf16(d, a, b0, b1);
}

__device__ __forceinline__ void mma_e4m3_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
#if __CUDA_ARCH__ >= 890
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ std::uint32_t pack_u8(float a, float b, float c, float d) {
  std::uint32_t qa, qb, qc, qd, hi, packed;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qa) : "f"(a));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qb) : "f"(b));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qc) : "f"(c));
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(qd) : "f"(d));
  asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;" : "=r"(hi) : "r"(qd), "r"(qc));
  asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(qb), "r"(qa), "r"(hi));
  return packed;
}

__device__ __forceinline__ std::uint32_t pack_f16(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint16_t pack_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 890
  std::uint16_t lo;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
  return lo;
#else
  (void)a;
  (void)b;
  __trap();
  return 0u;
#endif
}

__device__ __forceinline__ std::uint32_t pack_e4m3(float a, float b, float c, float d) {
#if __CUDA_ARCH__ >= 890
  const std::uint16_t lo = pack_e4m3x2(a, b);
  const std::uint16_t hi = pack_e4m3x2(c, d);
  return std::uint32_t(lo) | (std::uint32_t(hi) << 16);
#else
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  __trap();
  return 0u;
#endif
}

// XOR swizzle of 16-byte chunks: 8-row bank-conflict-free layout for >=128-byte rows.
__device__ __forceinline__ std::uint32_t swizzle_xor8(int r, int c, int row_bytes) {
  return static_cast<std::uint32_t>(r * row_bytes + ((c ^ (r & 7)) << 4));
}

// XOR swizzle of 16-byte chunks for 64-byte rows (4 chunks/row; pairs of rows span 128B lines).
__device__ __forceinline__ std::uint32_t swizzle64(int r, int c) {
  return static_cast<std::uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}

template <int N>
__device__ __forceinline__ void flush_f16(std::uint32_t (&o16)[N][2], float (&o)[N][4]) {
#pragma unroll
  for (int nt = 0; nt < N; ++nt) {
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][0]));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][1]));
    o[nt][0] += p0.x, o[nt][1] += p0.y, o[nt][2] += p1.x, o[nt][3] += p1.y;
    o16[nt][0] = 0u, o16[nt][1] = 0u;
  }
}

template <int OutTiles>
__device__ __forceinline__ void rescale_o16(bool up0, bool up1, float top0, float top1, float (&m)[2], float (&l)[2],
                                            std::uint32_t (&o16)[OutTiles][2]) {
  // m16n8k32 quads share a query row across 4 lanes; OR-reduce partial-l overflow to keep m/l/o16 locked.
  unsigned over = (l[0] > 4096.f ? 1u : 0u) | (l[1] > 4096.f ? 2u : 0u);
  over |= __shfl_xor_sync(0xffffffffu, over, 1);
  over |= __shfl_xor_sync(0xffffffffu, over, 2);
  const bool over0 = (over & 1u) != 0u, over1 = (over & 2u) != 0u;
  if (__any_sync(0xffffffffu, up0 || up1 || over0 || over1)) {
    const float a0 = up0 ? ex2(m[0] - top0) : (over0 ? 0.25f : 1.f);
    const float a1 = up1 ? ex2(m[1] - top1) : (over1 ? 0.25f : 1.f);
    m[0] = up0 ? top0 : (over0 ? m[0] + 2.0f : m[0]);
    m[1] = up1 ? top1 : (over1 ? m[1] + 2.0f : m[1]);
    l[0] *= a0;
    l[1] *= a1;
    const __half2 h0 = __float2half2_rn(a0), h1 = __float2half2_rn(a1);
#pragma unroll
    for (int nt = 0; nt < OutTiles; ++nt) {
      *reinterpret_cast<__half2*>(&o16[nt][0]) = __hmul2(*reinterpret_cast<__half2*>(&o16[nt][0]), h0);
      *reinterpret_cast<__half2*>(&o16[nt][1]) = __hmul2(*reinterpret_cast<__half2*>(&o16[nt][1]), h1);
    }
  }
}

template <bool ClampDen, bool AddMean, class ScaleFn>
__device__ __forceinline__ void store_dense_output(const float (&o)[16][4], float (&l)[2], int row0, int gid, int t4,
                                                   int h, int rows, int queries, int out_heads, const std::int32_t* order,
                                                   __nv_bfloat16* out, ScaleFn v_scale2, const float* v_mean = nullptr) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = row0 + gid + 8 * rr, e = r < rows ? (order ? order[std::size_t(h) * rows + r] : r) : -1;
    if (e < 0 || e >= queries) continue;
    const float inv = ClampDen ? (1.f / fmaxf(l[rr], 1e-30f)) : (1.f / l[rr]);
    __nv_bfloat16* dst = out + std::size_t(e) * (out_heads * 128) + h * 128 + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d = nt * 8 + 2 * t4;
      const float2 vs = v_scale2(d);
      float y0 = o[nt][2 * rr] * inv * vs.x;
      float y1 = o[nt][2 * rr + 1] * inv * vs.y;
      if constexpr (AddMean) {
        const float2 vm = *reinterpret_cast<const float2*>(v_mean + h * 128 + d);
        y0 += vm.x;
        y1 += vm.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) = __floats2bfloat162_rn(y0, y1);
    }
  }
}

__device__ __forceinline__ void accumulate_pv_fp8(const float (&p)[8][4], std::uint32_t v, int lane,
                                                  std::uint32_t (&o16)[16][2]) {
  std::uint32_t a[2][4];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int n = 4 * kk;
    a[kk][0] = pack_e4m3(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
    a[kk][1] = pack_e4m3(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
    a[kk][2] = pack_e4m3(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
    a[kk][3] = pack_e4m3(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
  }
  const std::uint32_t v0 = v + swizzle64(lane & 7, lane >> 3);
  std::uint32_t b0[4], b1[4];
  ldsm4(b0, v0);
#pragma unroll
  for (int np = 0; np < 8; ++np) {
    const int nt0 = 2 * np, nt1 = nt0 + 1;
    ldsm4(b1, v0 + std::uint32_t(nt1 * 8 * 64));
    mma_e4m3_f16(o16[nt0], a[0], b0[0], b0[1]);
    mma_e4m3_f16(o16[nt1], a[0], b1[0], b1[1]);
    mma_e4m3_f16(o16[nt0], a[1], b0[2], b0[3]);
    if (np + 1 < 8) ldsm4(b0, v0 + std::uint32_t((nt0 + 2) * 8 * 64));
    mma_e4m3_f16(o16[nt1], a[1], b1[2], b1[3]);
  }
}

template <int o_ntiles>
__device__ __forceinline__ void online_softmax_rescale(const float (&s)[8][4], float scale_log2, float (&m)[2],
                                                       float (&l)[2], float (&o)[o_ntiles][4]) {
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    top[0] = fmaxf(top[0], fmaxf(s[nt][0], s[nt][1]));
    top[1] = fmaxf(top[1], fmaxf(s[nt][2], s[nt][3]));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
    top[r] *= scale_log2;
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
      m[r] = up[r] ? top[r] : m[r];
      l[r] *= alpha;
#pragma unroll
      for (int nt = 0; nt < o_ntiles; ++nt) {
        o[nt][2 * r] *= alpha;
        o[nt][2 * r + 1] *= alpha;
      }
    }
  }
}

template <auto Pack2>
__device__ __forceinline__ void pack_p_chunk(const float (&s)[8][4], int kk, float scale_log2, float ref0, float ref1,
                                             float (&sum)[2], std::uint32_t (&pa)[4]) {
  const int n0 = 2 * kk, n1 = n0 + 1;
  const float p00 = ex2(fmaf(s[n0][0], scale_log2, ref0));
  const float p01 = ex2(fmaf(s[n0][1], scale_log2, ref0));
  const float p02 = ex2(fmaf(s[n0][2], scale_log2, ref1));
  const float p03 = ex2(fmaf(s[n0][3], scale_log2, ref1));
  const float p10 = ex2(fmaf(s[n1][0], scale_log2, ref0));
  const float p11 = ex2(fmaf(s[n1][1], scale_log2, ref0));
  const float p12 = ex2(fmaf(s[n1][2], scale_log2, ref1));
  const float p13 = ex2(fmaf(s[n1][3], scale_log2, ref1));
  sum[0] += p00 + p01;
  sum[0] += p10 + p11;
  sum[1] += p02 + p03;
  sum[1] += p12 + p13;
  pa[0] = Pack2(p00, p01);
  pa[1] = Pack2(p02, p03);
  pa[2] = Pack2(p10, p11);
  pa[3] = Pack2(p12, p13);
}

inline constexpr float k_i2f_bias = 12582912.f;

__device__ __forceinline__ float s32_to_f32_biased(int x) {
  return __int_as_float(int(unsigned(x) + 0x4B400000u));
}

using h3::kernels::configure_smem;
using h3::kernels::device_cc;
using h3::kernels::device_has_fp4;
using h3::kernels::device_has_fp8;
using h3::kernels::device_sm_count;
using h3::kernels::device_smem_per_block_optin;

inline int wave_split(int base_ctas, int k_tiles, int sms, int ctas_per_sm, int max_splits, int min_tiles_per_split) {
  if (base_ctas <= 0 || sms <= 0 || ctas_per_sm <= 0 || max_splits <= 1) return 1;
  const int cap = sms * ctas_per_sm;
  const int max_by_k = k_tiles / (min_tiles_per_split > 0 ? min_tiles_per_split : 1);
  const int limit = max_splits < max_by_k ? max_splits : max_by_k;
  if (limit <= 1) return 1;
  auto score = [&](int sp) {
    const int ctas = base_ctas * sp;
    const int waves = (ctas + cap - 1) / cap;
    const float eff = float(ctas) / float(waves * cap);
    return eff - 0.015f * float(sp - 1);
  };
  int best = 1;
  float best_score = score(1);
  if (best_score >= 0.92f) return 1;
  for (int sp = 2; sp <= limit; ++sp) {
    const float sc = score(sp);
    if (sc > best_score + 0.04f) {
      best_score = sc;
      best = sp;
    }
  }
  return best;
}

}
