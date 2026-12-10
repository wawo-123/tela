#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/int4_common.cuh"
#include "kernels/norm/find_mod.cuh"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::lora {
namespace {

constexpr int k_swiglu_strip = 1536;
constexpr int k_plain_strip = 4096;
constexpr int k_vec = 8;
constexpr int k_max_batched_factors = 4;
constexpr std::size_t k_max_fast_mid_bytes = std::size_t(32) << 20;
using linear::int4::detail::device_supports_pdl;

__device__ __forceinline__ uint4 pack8_bf16(const float (&v)[8]) {
  uint4 raw;
  auto* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  return raw;
}

__device__ __forceinline__ void load_f8(const float* p, float (&v)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(p));
  const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <bool TransW>
__global__ void __launch_bounds__(256)
small_gemm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                       __nv_bfloat16* __restrict__ y, int m, int n, int k, std::int64_t ldx, std::int64_t ldy,
                       float alpha, float beta) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(m) * n) return;
  const int row = int(idx / std::size_t(n)), col = int(idx % std::size_t(n));
  const __nv_bfloat16* xr = x + std::size_t(row) * ldx;
  float acc = 0.f;
  if constexpr (TransW) {
    const __nv_bfloat16* wr = w + std::size_t(col) * k;
    for (int i = 0; i < k; ++i) acc = fmaf(__bfloat162float(xr[i]), __bfloat162float(wr[i]), acc);
  } else {
    for (int i = 0; i < k; ++i) acc = fmaf(__bfloat162float(xr[i]), __bfloat162float(w[std::size_t(i) * n + col]), acc);
  }
  float val = alpha * acc;
  __nv_bfloat16& dst = y[std::size_t(row) * ldy + col];
  if (beta != 0.f) val += beta * __bfloat162float(dst);
  dst = __float2bfloat16_rn(val);
}

struct DownArgs {
  const __nv_bfloat16* x;
  const __nv_bfloat16* a[k_max_batched_factors];
  __nv_bfloat16* dst[k_max_batched_factors];
  float scale[k_max_batched_factors];
  int rank[k_max_batched_factors];
  int r_off[k_max_batched_factors];
  int count;
  int M;
  int K;
  int R_tot;
  bool packed_mid;
};

template <bool IsSwiGLU, int MaxN>
__global__ void __launch_bounds__(256, MaxN <= 64 ? 3 : 2)
lora_down_multi_kernel(DownArgs args) {
  using namespace linear::int4::detail;
  constexpr int kBM = 64, kBK = 64, kNPerWarp = MaxN / 2, kN8 = kNPerWarp / 8;
  const int bm = int(blockIdx.x) * kBM;
  const int bn = int(blockIdx.y) * MaxN;
  if (bm >= args.M || bn >= args.R_tot) return;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int gid = lane >> 2, t4 = lane & 3;
  const int num_k = (args.K + kBK - 1) / kBK;

  __shared__ alignas(128) std::uint8_t sX[2][kBM * kBK * 2];
  __shared__ alignas(128) std::uint8_t sA[2][MaxN * kBK * 2];

  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

  auto load_x_stage = [&](int kt, int st) {
    const int k0 = kt * kBK;
    if constexpr (!IsSwiGLU) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
        const int gr = bm + r, gc = k0 + c * 8;
        const bool pred = (gr < args.M) && (gc < args.K);
        if (pred)
          stage_bf16_for_mma<l2::Evict::first>(sX[st] + swizzle128_offset(r, c),
                                               args.x + std::size_t(gr) * args.K + gc, pf);
        else
          cp_async_cg_16(sX[st] + swizzle128_offset(r, c), args.x, false);
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 3, c = idx & 7;
        const int gr = bm + r, gc = k0 + c * 8;
        uint4 vo = make_uint4(0, 0, 0, 0);
        if (gr < args.M && gc < args.K) {
          const std::size_t base = std::size_t(gr) * (std::size_t(args.K) * 2) + gc;
          float gv[8], uv[8];
          linear::unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(args.x + base, pf), gv);
          linear::unpack_bf16(l2::ld_stream_256b<l2::Evict::first>(args.x + base + args.K, pf), uv);
#pragma unroll
          for (int j = 0; j < 8; ++j) gv[j] = __fdividef(gv[j], 1.f + __expf(-gv[j])) * uv[j];
          vo = pack8_bf16(gv);
        }
        store_bf16_for_mma(sX[st] + swizzle128_offset(r, c), vo);
      }
    }
  };

  auto load_a_stage = [&](int kt, int st) {
    const int k0 = kt * kBK;
    constexpr int kIters = (MaxN * 8) / 256;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int idx = tid + it * 256, r_loc = idx >> 3, c = idx & 7;
      const int r = bn + r_loc, gc = k0 + c * 8;
      const __nv_bfloat16* ap = nullptr;
      int lr = 0;
      if (r < args.R_tot && gc < args.K) {
        if (args.count <= 1 || r < args.r_off[1]) {
          ap = args.a[0]; lr = r;
        } else if (args.count <= 2 || r < args.r_off[2]) {
          ap = args.a[1]; lr = r - args.r_off[1];
        } else if (args.count <= 3 || r < args.r_off[3]) {
          ap = args.a[2]; lr = r - args.r_off[2];
        } else {
          ap = args.a[3]; lr = r - args.r_off[3];
        }
      }
      if (ap)
        stage_bf16_for_mma<l2::Evict::last>(sA[st] + swizzle128_offset(r_loc, c),
                                            ap + std::size_t(lr) * args.K + gc, pl);
      else
        cp_async_cg_16(sA[st] + swizzle128_offset(r_loc, c), args.a[0], false);
    }
  };

  float acc[kN8][4];
#pragma unroll
  for (int ni = 0; ni < kN8; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;

  if (num_k > 0) {
    load_x_stage(0, 0);
    load_a_stage(0, 0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
  }

  for (int kt = 0; kt < num_k; ++kt) {
    const int st = kt & 1;
    if (kt + 1 < num_k) {
      load_x_stage(kt + 1, st ^ 1);
      load_a_stage(kt + 1, st ^ 1);
      cp_async_commit();
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sX[st] + swizzle128_offset(wm * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
      for (int ni2 = 0; ni2 < kN8 / 2; ++ni2) {
        const int br = wn * kNPerWarp + ni2 * 16 + (lane & 7) + ((lane & 16) >> 1);
        std::uint32_t b00, b10, b01, b11;
        ldmatrix_x4(b00, b10, b01, b11, sA[st] + swizzle128_offset(br, ks * 2 + ((lane >> 3) & 1)));
        const int n0 = ni2 * 2, n1 = n0 + 1;
        mma_bf16_staged_m16n8k16(acc[n0][0], acc[n0][1], acc[n0][2], acc[n0][3], a0, a1, a2, a3, b00, b10);
        mma_bf16_staged_m16n8k16(acc[n1][0], acc[n1][1], acc[n1][2], acc[n1][3], a0, a1, a2, a3, b01, b11);
      }
    }
    if (kt + 1 < num_k) cp_async_wait<0>();
    __syncthreads();
  }

  kernels::pdl_launch_dependents();

  const int r0 = bm + wm * 16 + gid, r1 = r0 + 8;
#pragma unroll
  for (int ni = 0; ni < kN8; ++ni) {
    const int c = bn + wn * kNPerWarp + ni * 8 + t4 * 2;
    if (c >= args.R_tot) continue;
    float sc = args.scale[0];
    __nv_bfloat16* dst = args.dst[0];
    int ld = args.packed_mid ? args.R_tot : args.rank[0];
    int dc = c;
    if (args.count > 1 && c >= args.r_off[1]) {
      if (args.count <= 2 || c < args.r_off[2]) {
        sc = args.scale[1];
        if (!args.packed_mid) { dst = args.dst[1]; ld = args.rank[1]; dc = c - args.r_off[1]; }
      } else if (args.count <= 3 || c < args.r_off[3]) {
        sc = args.scale[2];
        if (!args.packed_mid) { dst = args.dst[2]; ld = args.rank[2]; dc = c - args.r_off[2]; }
      } else {
        sc = args.scale[3];
        if (!args.packed_mid) { dst = args.dst[3]; ld = args.rank[3]; dc = c - args.r_off[3]; }
      }
    }
    if (r0 < args.M)
      *reinterpret_cast<__nv_bfloat162*>(dst + std::size_t(r0) * ld + dc) =
          __floats2bfloat162_rn(acc[ni][0] * sc, acc[ni][1] * sc);
    if (r1 < args.M)
      *reinterpret_cast<__nv_bfloat162*>(dst + std::size_t(r1) * ld + dc) =
          __floats2bfloat162_rn(acc[ni][2] * sc, acc[ni][3] * sc);
  }
}

void launch_down_tc(const DownArgs& dargs, bool is_swiglu, cudaStream_t stream) {
  const bool pdl_on = device_supports_pdl();
  const dim3 dblk(256, 1, 1);
  auto go = [&]<bool Swiglu, int MaxN>() {
    const dim3 dgrid(div_up(dargs.M, 64), div_up(dargs.R_tot, MaxN), 1);
    CUDA_CHECK(kernels::pdl_launch(lora_down_multi_kernel<Swiglu, MaxN>, dgrid, dblk, 0, stream, pdl_on, dargs));
  };
  if (dargs.R_tot <= 64) {
    if (is_swiglu) go.template operator()<true, 64>();
    else go.template operator()<false, 64>();
  } else {
    if (is_swiglu) go.template operator()<true, 128>();
    else go.template operator()<false, 128>();
  }
}

struct UpArgs {
  const __nv_bfloat16* mid;
  const __nv_bfloat16* b[k_max_batched_factors];
  int rank[k_max_batched_factors];
  int r_off[k_max_batched_factors];
  int count;
  int M;
  int N;
  int R_tot;
  int row_offset;
  int ldy;
  float scale;
  __nv_bfloat16* y;
  linear::Gate gate;
};

template <bool Gated>
__global__ void __launch_bounds__(256, 2)
lora_up_epilogue_kernel(UpArgs args) {
  using namespace linear::int4::detail;
  constexpr int kBM = 128, kBN = 128, kBK = 32, kOutLD = 136;
  const int bm = int(blockIdx.y) * kBM;
  const int bn = int(blockIdx.x) * kBN;
  if (bm >= args.M || bn >= args.N) return;

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int gid = lane >> 2, t4 = lane & 3;

  __shared__ union {
    struct {
      alignas(128) std::uint8_t mid[2][kBM * kBK * 2];
      alignas(128) std::uint8_t up[2][kBN * kBK * 2];
    } main;
    alignas(128) __nv_bfloat16 out[64 * kOutLD];
  } smem;

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  kernels::pdl_wait();

  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();

#pragma unroll 1
  for (int fi = 0; fi < args.count; ++fi) {
    const __nv_bfloat16* b_ptr = (fi == 0) ? args.b[0] : (fi == 1) ? args.b[1] : (fi == 2) ? args.b[2] : args.b[3];
    const int f_rank = (fi == 0) ? args.rank[0] : (fi == 1) ? args.rank[1] : (fi == 2) ? args.rank[2] : args.rank[3];
    const int f_off = (fi == 0) ? args.r_off[0] : (fi == 1) ? args.r_off[1] : (fi == 2) ? args.r_off[2] : args.r_off[3];
    const int num_rk = (f_rank + kBK - 1) / kBK;

    auto issue_rk = [&](int kt, int st) {
      const int rk = kt * kBK;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        const int gr = bm + r, gc = rk + c * 8;
        if (gr < args.M && gc < f_rank)
          stage_bf16_for_mma<l2::Evict::first>(smem.main.mid[st] + swizzle64_offset(r, c),
                                               args.mid + std::size_t(gr) * args.R_tot + f_off + gc, pf);
        else
          cp_async_cg_16(smem.main.mid[st] + swizzle64_offset(r, c), args.mid, false);
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, r = idx >> 2, c = idx & 3;
        const int gr = bn + r, gc = rk + c * 8;
        if (gr < args.N && gc < f_rank)
          stage_bf16_for_mma<l2::Evict::last>(smem.main.up[st] + swizzle64_offset(r, c),
                                              b_ptr + std::size_t(gr) * f_rank + gc, pl);
        else
          cp_async_cg_16(smem.main.up[st] + swizzle64_offset(r, c), b_ptr, false);
      }
      cp_async_commit();
    };

    if (num_rk > 0) {
      issue_rk(0, 0);
      cp_async_wait<0>();
      __syncthreads();
    }

#pragma unroll 1
    for (int kt = 0; kt < num_rk; ++kt) {
      const int st = kt & 1;
      if (kt + 1 < num_rk) issue_rk(kt + 1, st ^ 1);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi],
                      smem.main.mid[st] + swizzle64_offset(wm * 32 + mi * 16 + (lane & 15), ks * 2 + (lane >> 4)));
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          const int br = wn * 64 + ni2 * 16 + (lane & 7) + ((lane & 16) >> 1);
          std::uint32_t b00, b10, b01, b11;
          ldmatrix_x4(b00, b10, b01, b11,
                      smem.main.up[st] + swizzle64_offset(br, ks * 2 + ((lane >> 3) & 1)));
          const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            mma_bf16_staged_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                                     a0[mi], a1[mi], a2[mi], a3[mi], b00, b10);
            mma_bf16_staged_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                                     a0[mi], a1[mi], a2[mi], a3[mi], b01, b11);
          }
        }
      }
      if (kt + 1 < num_rk) cp_async_wait<0>();
      __syncthreads();
    }
  }

  const bool vec_aligned = (((args.row_offset | args.ldy) & 7) == 0);
  const int sub = lane >> 4, t16 = lane & 15;
  const unsigned hmask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;

#pragma unroll
  for (int half_m = 0; half_m < 2; ++half_m) {
    if ((wm >> 1) == half_m) {
      const int row_base = (wm & 1) * 32;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_base + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int c = wn * 64 + ni * 8 + t4 * 2;
          *reinterpret_cast<__nv_bfloat162*>(smem.out + r0 * kOutLD + c) =
              __floats2bfloat162_rn(acc[mi][ni][0] * args.scale, acc[mi][ni][1] * args.scale);
          *reinterpret_cast<__nv_bfloat162*>(smem.out + r1 * kOutLD + c) =
              __floats2bfloat162_rn(acc[mi][ni][2] * args.scale, acc[mi][ni][3] * args.scale);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r_loc = warp * 2 + sub + it * 16;
      const int g_row = bm + half_m * 64 + r_loc;
      const int c_loc = t16 * 8;
      const int g_col = bn + c_loc;
      int mod = 0;
      if constexpr (Gated) {
        if (t16 == 0 && g_row < args.M)
          mod = norm::find_mod(args.gate.ranges, args.gate.count, args.gate.row_mod, args.gate.begin + g_row);
        mod = __shfl_sync(hmask, mod, sub * 16);
      }
      if (g_row >= args.M || g_col >= args.N) continue;
      const int dst_col = args.row_offset + g_col;
      if (vec_aligned && g_col + 8 <= args.N) {
        const uint4 vo = *reinterpret_cast<const uint4*>(smem.out + r_loc * kOutLD + c_loc);
        if constexpr (Gated) {
          __nv_bfloat16* hp = args.gate.h + std::size_t(args.gate.begin + g_row) * args.ldy + dst_col;
          float yv[8], hv[8], gv[8];
          linear::unpack_bf16(vo, yv);
          linear::unpack_bf16(l2::ld_kv<l2::Evict::first>(hp, pf), hv);
          load_f8(args.gate.table + std::size_t(mod) * args.gate.stride + dst_col, gv);
#pragma unroll
          for (int j = 0; j < 8; ++j) hv[j] = fmaf(yv[j], gv[j], hv[j]);
          const uint4 out_u = pack8_bf16(hv);
          l2::store_f32x4_cs(reinterpret_cast<float*>(hp), *reinterpret_cast<const float4*>(&out_u));
        } else {
          __nv_bfloat16* yp = args.y + std::size_t(g_row) * args.ldy + dst_col;
          float yv[8], dv[8];
          linear::unpack_bf16(l2::ld_kv<l2::Evict::first>(yp, pf), yv);
          linear::unpack_bf16(vo, dv);
#pragma unroll
          for (int j = 0; j < 8; ++j) yv[j] += dv[j];
          const uint4 out_u = pack8_bf16(yv);
          l2::store_f32x4_cs(reinterpret_cast<float*>(yp), *reinterpret_cast<const float4*>(&out_u));
        }
      } else {
        const __nv_bfloat16* sp = smem.out + r_loc * kOutLD + c_loc;
        const int lim = min(8, args.N - g_col);
        for (int j = 0; j < lim; ++j) {
          const float dv = __bfloat162float(sp[j]);
          if constexpr (Gated) {
            __nv_bfloat16& dst = args.gate.h[std::size_t(args.gate.begin + g_row) * args.ldy + dst_col + j];
            const float gval = args.gate.table[std::size_t(mod) * args.gate.stride + dst_col + j];
            dst = __float2bfloat16_rn(fmaf(dv, gval, __bfloat162float(dst)));
          } else {
            __nv_bfloat16& dst = args.y[std::size_t(g_row) * args.ldy + dst_col + j];
            dst = __float2bfloat16_rn(__bfloat162float(dst) + dv);
          }
        }
      }
    }
    if (half_m == 0) __syncthreads();
  }
}

template <int K, int Groups>
__device__ __forceinline__ void kron_dot8(const __nv_bfloat16* x, const __nv_bfloat16* w, int c1, int stride,
                                          std::ptrdiff_t w_stride, float (&sum)[Groups][k_vec]) {
  for (int k = 0; k < (K != 0 ? K : c1); ++k) {
    float v[k_vec];
    linear::unpack_bf16(*reinterpret_cast<const uint4*>(x + std::size_t(k) * stride), v);
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      const float weight = __bfloat162float(w[g * w_stride + k]);
#pragma unroll
      for (int j = 0; j < k_vec; ++j) sum[g][j] = fmaf(weight, v[j], sum[g][j]);
    }
  }
}

template <int K>
__global__ void __launch_bounds__(256)
kron_swiglu(const __nv_bfloat16* __restrict__ mid, const __nv_bfloat16* __restrict__ w1,
            const uint4* __restrict__ fc1, uint4* __restrict__ out,
            int rows, int cols, int c1, int r2, bool swap_halves, float scale) {
  const int vecs = cols / k_vec;
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(rows) * vecs) return;
  const int row = int(i / vecs), vcol = int(i % vecs), col = vcol * k_vec;
  const std::ptrdiff_t half_w = std::ptrdiff_t(cols / r2) * c1;
  const auto* w = w1 + std::size_t(col / r2) * c1 + (swap_halves ? half_w : 0);
  const auto* x = mid + std::size_t(row) * c1 * r2 + col % r2;
  const std::size_t at = std::size_t(row) * (2 * vecs) + vcol;
  float sum[2][k_vec]{};
  kron_dot8<K>(x, w, c1, r2, swap_halves ? -half_w : half_w, sum);
  float gate[k_vec], up[k_vec];
  linear::unpack_bf16(fc1[at], gate);
  linear::unpack_bf16(fc1[at + vecs], up);
#pragma unroll
  for (int j = 0; j < k_vec; ++j) {
    const float g = __bfloat162float(__float2bfloat16_rn(fmaf(scale, sum[0][j], gate[j])));
    const float u = __bfloat162float(__float2bfloat16_rn(fmaf(scale, sum[1][j], up[j])));
    gate[j] = linear::swiglu(g, u);
  }
  out[i] = pack8_bf16(gate);
}

template <int Vec, int K = 0>
__global__ void __launch_bounds__(256)
kron_mix(const __nv_bfloat16* __restrict__ mid, const __nv_bfloat16* __restrict__ w1,
         __nv_bfloat16* __restrict__ y, int rows, int out_rows, int row_offset,
         int ldy, int c1, int r2, int col_shift, float scale, bool accum) {
  const int vecs = out_rows / Vec;
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(rows) * vecs) return;
  const int row = int(i / vecs), col = int(i % vecs) * Vec, dst_col = row_offset + col;
  const int src = col < out_rows - col_shift ? col + col_shift : col - (out_rows - col_shift);
  const auto* w = w1 + std::size_t(src / r2) * c1;
  const auto* x = mid + std::size_t(row) * c1 * r2 + src % r2;
  float sum[1][Vec]{};
  if constexpr (Vec == k_vec) {
    kron_dot8<K>(x, w, c1, r2, 0, sum);
  } else {
    for (int k = 0; k < c1; ++k)
      sum[0][0] = fmaf(__bfloat162float(w[k]), __bfloat162float(x[std::size_t(k) * r2]), sum[0][0]);
  }
  auto* dst = y + std::size_t(row) * ldy + dst_col;
  float base[Vec]{};
  if (accum) {
    if constexpr (Vec == k_vec) linear::unpack_bf16(*reinterpret_cast<const uint4*>(dst), base);
    else base[0] = __bfloat162float(*dst);
  }
#pragma unroll
  for (int j = 0; j < Vec; ++j) base[j] = fmaf(scale, sum[0][j], base[j]);
  if constexpr (Vec == k_vec) *reinterpret_cast<uint4*>(dst) = pack8_bf16(base);
  else *dst = __float2bfloat16_rn(base[0]);
}

bool can_kron_w1_first(const Factors& f, int ldy) noexcept {
  const auto& k = f.kron;
  const std::int64_t w1_mid = std::int64_t(k.r1) * k.c2;
  const std::int64_t w2_mid = std::int64_t(k.c1) * k.r2;
  return f.row_offset == 0 && f.out_rows == ldy && !k.swap_halves &&
         (w1_mid < w2_mid || (w1_mid == w2_mid && k.r1 > k.c1)) &&
         (k.c2 % k_vec == 0 || std::max(k.r1, k.c1) >= 16);
}

bool use_kron_batched(int r1, int c1, int inner, bool swap_halves) noexcept {
  return !swap_halves && (std::max(r1, c1) >= 32 || (inner % k_vec != 0 && std::max(r1, c1) >= 8));
}

void apply_kron_w1(const __nv_bfloat16* x, const __nv_bfloat16* w1, __nv_bfloat16* y, int rows, int r1, int c1,
                   int inner, int row_offset, int ldy, bool swap_halves, float scale, bool accum, void* blas_ws,
                   cudaStream_t stream) {
  if (use_kron_batched(r1, c1, inner, swap_halves)) {
    __nv_bfloat16* dst_ptr = y + row_offset;
    const std::int64_t stride_w = std::int64_t(c1) * inner;
    const std::int64_t stride_y = std::int64_t(ldy);
    const std::uint32_t min_align =
        (((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w1) |
           reinterpret_cast<std::uintptr_t>(dst_ptr)) & 15u) == 0 &&
         (((inner | c1 | stride_w | stride_y) * 2) & 15) == 0)
            ? 16u
            : 2u;
    const linear::DenseGemm g{
        .w = x, .x = w1, .y = dst_ptr, .m = r1, .n = inner, .k = c1,
        .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
        .ldx = c1, .stride_x = 0, .ldy = inner, .stride_y = stride_y, .batches = rows,
        .alpha = scale, .beta = accum ? 1.f : 0.f, .min_align = min_align,
        .workspace = blas_ws, .workspace_bytes = detail::k_blas_ws_bytes,
        .ldw = inner, .stride_w = stride_w, .trans_w = false, .trans_x = false,
    };
    if (linear::try_dense_gemm(g, stream)) return;
  }
  const int out_rows = r1 * inner;
  const int shift = swap_halves ? out_rows / 2 : 0;
  const bool vector = inner % k_vec == 0 && shift % k_vec == 0 && row_offset % k_vec == 0 && ldy % k_vec == 0;
  auto launch = [&]<int Vec, int K>() {
    const std::size_t n = std::size_t(rows) * (out_rows / Vec);
    kron_mix<Vec, K><<<blocks_for(n, 256), 256, 0, stream>>>(
        x, w1, y, rows, out_rows, row_offset, ldy, c1, inner, shift, scale, accum);
  };
  if (!vector) launch.template operator()<1, 0>();
  else if (c1 == 8) launch.template operator()<8, 8>();
  else if (c1 == 16) launch.template operator()<8, 16>();
  else launch.template operator()<8, 0>();
  CUDA_CHECK(cudaGetLastError());
}

void apply_kron(const Factors& f, const __nv_bfloat16* x, int rows, int cols, __nv_bfloat16* y, int ldy, bool accum,
                __nv_bfloat16* mid, void* blas_ws, cudaStream_t stream, __nv_bfloat16* swiglu_out = nullptr) {
  const auto& k = f.kron;
  if (!k.w1 || !k.w2 || k.c1 <= 0 || k.r2 <= 0 || k.c2 <= 0 || k.r1 <= 0 ||
      std::int64_t(k.c1) * k.c2 != cols || std::int64_t(k.r1) * k.r2 != f.out_rows ||
      (k.swap_halves && f.out_rows % 2 != 0))
    throw std::runtime_error("lora branch: invalid kron factor shape");

  if (can_kron_w1_first(f, ldy)) {
    apply_kron_w1(x, k.w1, mid, rows, k.r1, k.c1, k.c2, 0, k.r1 * k.c2, k.swap_halves, 1.f, false, blas_ws, stream);
    detail::bf16_gemm(mid, k.w2, y, rows * k.r1, k.r2, k.c2, k.c2, k.r2, f.scale, accum ? 1.f : 0.f, blas_ws,
                      detail::k_blas_ws_bytes, stream);
    if (swiglu_out) norm::swiglu_strip(y, 0, rows, ldy / 2, swiglu_out, stream);
    return;
  }

  detail::bf16_gemm(x, k.w2, mid, rows * k.c1, k.r2, k.c2, k.c2, k.r2, 1.f, 0.f, blas_ws, detail::k_blas_ws_bytes,
                    stream);
  if (swiglu_out && !use_kron_batched(k.r1, k.c1, k.r2, k.swap_halves)) {
    const std::size_t n = std::size_t(rows) * (ldy / (2 * k_vec));
    auto launch = [&]<int K>() {
      kron_swiglu<K><<<blocks_for(n, 256), 256, 0, stream>>>(
          mid, k.w1, reinterpret_cast<const uint4*>(y), reinterpret_cast<uint4*>(swiglu_out),
          rows, ldy / 2, k.c1, k.r2, k.swap_halves, f.scale);
    };
    if (k.c1 == 8) launch.template operator()<8>();
    else launch.template operator()<0>();
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  apply_kron_w1(mid, k.w1, y, rows, k.r1, k.c1, k.r2, f.row_offset, ldy, k.swap_halves, f.scale, accum, blas_ws, stream);
  if (swiglu_out) norm::swiglu_strip(y, 0, rows, ldy / 2, swiglu_out, stream);
}

void apply_factor(const Factors& f, const __nv_bfloat16* x, int m, int cols, __nv_bfloat16* y, std::int64_t ldy,
                  float beta, __nv_bfloat16* mid_buf, void* blas_ws, cudaStream_t stream) {
  if (f.out_rows <= 0) throw std::runtime_error("lora branch: factor out_rows must be positive");
  if (f.row_offset < 0 || std::int64_t(f.row_offset) + f.out_rows > ldy)
    throw std::out_of_range("lora branch: factor row slice exceeds output width");
  if (f.kind == AdapterKind::kron) {
    apply_kron(f, x, m, cols, y, int(ldy), beta != 0.f, mid_buf, blas_ws, stream);
    return;
  }
  if (!f.lora.a || !f.lora.b) throw std::runtime_error("lora branch: null factor pointer");
  detail::bf16_gemm(x, f.lora.a, mid_buf, m, f.lora.rank, cols, cols, f.lora.rank, 1.f, 0.f, blas_ws,
                    detail::k_blas_ws_bytes, stream);
  detail::bf16_gemm(mid_buf, f.lora.b, y + f.row_offset, m, f.out_rows, f.lora.rank, f.lora.rank, ldy, f.scale, beta,
                    blas_ws, detail::k_blas_ws_bytes, stream);
}

bool is_active(const Factors& f) noexcept {
  if (f.scale == 0.f) return false;
  if (f.kind == AdapterKind::lora) return f.lora.rank > 0;
  return true;
}

int fast_strip_rows(int rows, int batch_rank) noexcept {
  const std::size_t row_bytes = std::size_t(batch_rank) * sizeof(__nv_bfloat16);
  if (row_bytes == 0) return rows;
  const int cap = std::max(64, int(k_max_fast_mid_bytes / row_bytes) & ~63);
  return std::min(rows, cap);
}

template <class Fn>
void for_each_slice_batch(std::span<const Factors> factors, Fn&& fn) {
  const Factors* batch[k_max_batched_factors]{};
  int count = 0, batch_rank = 0;
  for (const Factors& f : factors) {
    if (!is_active(f)) continue;
    batch[count++] = &f;
    batch_rank += f.lora.rank;
    if (count == k_max_batched_factors) {
      fn(batch, count, batch_rank);
      count = 0;
      batch_rank = 0;
    }
  }
  if (count > 0) fn(batch, count, batch_rank);
}

std::size_t mid_bytes_for(std::span<const Factors> factors, int rows) {
  std::size_t mid_bytes = 0;
  for (const Factors& f : factors) {
    if (f.kind != AdapterKind::lora || f.lora.rank <= 0 || f.scale == 0.f) continue;
    mid_bytes += round_up(std::size_t(rows) * std::size_t(f.lora.rank) * sizeof(__nv_bfloat16), detail::k_align);
  }
  return mid_bytes;
}

struct BranchLayout {
  std::size_t mid_cols = 0;
  int max_end = 0;
  int ldy = 0;
  int strip_limit = k_plain_strip;
  bool any_sliced = false;
  bool fast_tc = false;
  bool need_delta = false;
  std::size_t per_row_elems = 0;
  std::size_t act_bytes = 0;
  std::size_t mid_bytes = 0;
};

BranchLayout plan(std::span<const Factors> factors, int rows, int cols, linear::Input input, bool gated, int out_cols) {
  BranchLayout l{};
  if (factors.empty() || rows <= 0) return l;
  bool all_r8 = (cols > 0 && cols % 8 == 0);
  int active_count = 0;
  bool has_kron = false;
  for (const Factors& f : factors) {
    if (!is_active(f)) continue;
    if (f.dora_scale != nullptr || (f.kind != AdapterKind::lora && f.kind != AdapterKind::kron))
      throw std::invalid_argument("lora branch: kernel :branch supports only LoRA and LoKr without DoRA");
    ++active_count;
    has_kron |= (f.kind == AdapterKind::kron);
    if (f.row_offset < 0 || f.out_rows <= 0 || std::int64_t(f.row_offset) + f.out_rows > INT_MAX)
      throw std::invalid_argument("lora branch: invalid factor row slice");
    if (f.kind == AdapterKind::lora) {
      l.mid_cols = std::max(l.mid_cols, std::size_t(f.lora.rank));
      if (f.lora.rank % 8 != 0) all_r8 = false;
    }
    l.max_end = std::max(l.max_end, f.row_offset + f.out_rows);
  }
  if (active_count == 0) return l;
  if (out_cols > 0 && l.max_end > out_cols)
    throw std::out_of_range("lora branch: factor row slice exceeds out_cols");
  l.ldy = out_cols > 0 ? out_cols : l.max_end;
  for (const Factors& f : factors) {
    if (!is_active(f)) continue;
    if (f.row_offset != 0 || f.out_rows != l.ldy) l.any_sliced = true;
    if (f.kind == AdapterKind::kron) {
      const std::size_t mc =
          can_kron_w1_first(f, l.ldy) ? std::size_t(f.kron.r1) * f.kron.c2 : std::size_t(f.kron.c1) * f.kron.r2;
      l.mid_cols = std::max(l.mid_cols, mc);
    }
  }
  if (l.mid_cols == 0) return l;
  l.fast_tc = !has_kron && all_r8;
  if (l.fast_tc) {
    for_each_slice_batch(factors, [&](const Factors* const*, int, int batch_rank) {
      const int strip = fast_strip_rows(rows, batch_rank);
      const std::size_t bytes = round_up(std::size_t(strip) * std::size_t(batch_rank) * sizeof(__nv_bfloat16), detail::k_align);
      l.mid_bytes = std::max(l.mid_bytes, bytes);
    });
    return l;
  }
  if (has_kron) l.strip_limit = k_swiglu_strip;
  const bool is_swiglu = (input == linear::Input::swiglu);
  l.need_delta = gated;
  l.per_row_elems = (is_swiglu ? std::size_t(cols) : 0) + (l.need_delta ? std::size_t(l.ldy) : 0);
  l.act_bytes = l.per_row_elems > 0
                    ? round_up(std::size_t(std::min(rows, k_swiglu_strip)) * l.per_row_elems * sizeof(__nv_bfloat16),
                               detail::k_align)
                    : 0;
  l.mid_bytes = round_up(std::size_t(std::min(rows, l.strip_limit)) * l.mid_cols * sizeof(__nv_bfloat16),
                         detail::k_align);
  return l;
}

void run_branch_fast(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                     __nv_bfloat16* y, const linear::Gate* gate, const BranchLayout& l, __nv_bfloat16* mid,
                     cudaStream_t stream) {
  const bool is_swiglu = (input == linear::Input::swiglu);
  const bool pdl_on = device_supports_pdl();
  const std::size_t x_row_stride = is_swiglu ? (std::size_t(2) * cols) : std::size_t(cols);

  for_each_slice_batch(factors, [&](const Factors* const* batch, int count, int batch_rank) {
    int group_size[k_max_batched_factors]{};
    for (int i = 0; i < count; ++i) {
      if (!batch[i]->lora.a || !batch[i]->lora.b) throw std::runtime_error("lora branch: null factor pointer");
      if (batch[i]->row_offset < 0 || std::int64_t(batch[i]->row_offset) + batch[i]->out_rows > l.ldy)
        throw std::out_of_range("lora branch: factor row slice exceeds output width");
      for (int j = 0; j < count; ++j)
        if (batch[j]->row_offset == batch[i]->row_offset && batch[j]->out_rows == batch[i]->out_rows) ++group_size[i];
    }

    const int strip = fast_strip_rows(rows, batch_rank);
    for (int r0 = 0; r0 < rows; r0 += strip) {
      const int m = std::min(strip, rows - r0);
      DownArgs dargs{};
      dargs.x = x + std::size_t(r0) * x_row_stride;
      dargs.count = count;
      dargs.M = m;
      dargs.K = cols;
      dargs.R_tot = batch_rank;
      dargs.packed_mid = true;
      int r_off = 0;
      for (int i = 0; i < count; ++i) {
        dargs.a[i] = batch[i]->lora.a;
        dargs.dst[i] = mid;
        dargs.scale[i] = (group_size[i] > 1) ? batch[i]->scale : 1.f;
        dargs.rank[i] = batch[i]->lora.rank;
        dargs.r_off[i] = r_off;
        r_off += batch[i]->lora.rank;
      }
      for (int i = count; i < k_max_batched_factors; ++i) dargs.r_off[i] = batch_rank;
      launch_down_tc(dargs, is_swiglu, stream);

      linear::Gate step_gate{};
      if (gate) {
        step_gate = *gate;
        step_gate.begin = gate->begin + r0;
      }
      __nv_bfloat16* y_r = y ? (y + std::size_t(r0) * l.ldy) : nullptr;
      bool done[k_max_batched_factors]{};
      for (int i = 0; i < count; ++i) {
        if (done[i]) continue;
        UpArgs uargs{};
        uargs.mid = mid;
        uargs.M = m;
        uargs.N = batch[i]->out_rows;
        uargs.R_tot = batch_rank;
        uargs.row_offset = batch[i]->row_offset;
        uargs.ldy = l.ldy;
        uargs.scale = (group_size[i] > 1) ? 1.f : batch[i]->scale;
        uargs.y = y_r;
        if (gate) uargs.gate = step_gate;
        int gc = 0;
        for (int j = i; j < count; ++j) {
          if (batch[j]->row_offset != uargs.row_offset || batch[j]->out_rows != uargs.N) continue;
          done[j] = true;
          uargs.b[gc] = batch[j]->lora.b;
          uargs.rank[gc] = batch[j]->lora.rank;
          uargs.r_off[gc] = dargs.r_off[j];
          ++gc;
        }
        uargs.count = gc;
        const dim3 ugrid(div_up(uargs.N, 128), div_up(m, 128), 1);
        const dim3 ublk(256, 1, 1);
        if (gate) CUDA_CHECK(kernels::pdl_launch(lora_up_epilogue_kernel<true>, ugrid, ublk, 0, stream, pdl_on, uargs));
        else CUDA_CHECK(kernels::pdl_launch(lora_up_epilogue_kernel<false>, ugrid, ublk, 0, stream, pdl_on, uargs));
      }
    }
  });
}

void run_branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                __nv_bfloat16* y, const linear::Gate* gate, void* scratch, cudaStream_t stream, int out_cols,
                const Factors* swiglu_tail = nullptr, __nv_bfloat16* swiglu_out = nullptr) {
  const BranchLayout l = plan(factors, rows, cols, input, gate != nullptr, out_cols);
  if (l.mid_cols == 0) return;
  if (!scratch) throw std::runtime_error("lora branch: scratch buffer is null");
  const bool is_swiglu = (input == linear::Input::swiglu);
  if (is_swiglu && cols % 8 != 0) throw std::runtime_error("lora branch: swiglu cols must be divisible by 8");

  auto* base = static_cast<std::byte*>(scratch);
  if (l.fast_tc) {
    run_branch_fast(factors, input, x, rows, cols, y, gate, l, reinterpret_cast<__nv_bfloat16*>(base), stream);
    return;
  }

  auto* act = reinterpret_cast<__nv_bfloat16*>(base);
  auto* mid = reinterpret_cast<__nv_bfloat16*>(base + l.act_bytes);
  void* blas_ws = base + l.act_bytes + l.mid_bytes;
  const int ldy = l.ldy;
  const int strip = l.per_row_elems > 0
                        ? std::min({rows, l.strip_limit, std::max(1, int(l.act_bytes / (l.per_row_elems * sizeof(__nv_bfloat16))))})
                        : std::min(rows, l.strip_limit);

  for (int r0 = 0; r0 < rows; r0 += strip) {
    const int m = std::min(strip, rows - r0);
    const __nv_bfloat16* in = x + std::size_t(r0) * cols;
    if (is_swiglu) {
      norm::swiglu_strip(x, r0, m, cols, act, stream);
      in = act;
    }
    __nv_bfloat16* delta = is_swiglu ? (act + std::size_t(m) * cols) : act;
    if (l.need_delta && l.any_sliced)
      CUDA_CHECK(cudaMemsetAsync(delta, 0, std::size_t(m) * std::size_t(ldy) * sizeof(__nv_bfloat16), stream));
    bool first = true;
    for (const Factors& f : factors) {
      if (!is_active(f)) continue;
      if (&f == swiglu_tail) {
        const std::size_t at = std::size_t(r0) * ldy;
        apply_kron(f, in, m, cols, y + at, ldy, true, mid, blas_ws, stream, swiglu_out + at / 2);
      } else if (l.need_delta) {
        apply_factor(f, in, m, cols, delta, ldy, (l.any_sliced || !first) ? 1.f : 0.f, mid, blas_ws, stream);
      } else {
        apply_factor(f, in, m, cols, y + std::size_t(r0) * std::size_t(ldy), ldy, 1.f, mid, blas_ws, stream);
      }
      first = false;
    }
    if (l.need_delta && !first) {
      norm::gate_broadcast(gate->h + std::size_t(gate->begin + r0) * ldy, delta, gate->table, m, ldy, stream,
                           gate->stride, gate->ranges, gate->count, gate->begin + r0, gate->row_mod);
    }
  }
}

}

namespace detail {

void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_bytes,
               cudaStream_t stream, bool trans_w) {
  if (m == 0 || n == 0 || k == 0) return;
  const std::int64_t ldw = trans_w ? k : n;
  const bool aligned16 = ((k * 2) % 16 == 0) && ((ldw * 2) % 16 == 0) && ((ldx * 2) % 16 == 0) &&
                         ((ldy * 2) % 16 == 0) && ((reinterpret_cast<std::uintptr_t>(y) & 15u) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0);
  const linear::DenseGemm g{
      .w = w, .x = x, .y = y, .m = m, .n = n, .k = k,
      .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
      .ldx = ldx, .ldy = ldy, .alpha = alpha, .beta = beta,
      .min_align = aligned16 ? 16u : 2u, .workspace = ws, .workspace_bytes = ws_bytes,
      .ldw = ldw, .trans_w = trans_w, .trans_x = false,
  };
  if (linear::try_dense_gemm(g, stream)) return;
  perf::state().note("lora_scalar_gemm", "cublasLt heuristic missed; scalar small_gemm_bf16_kernel");
  const unsigned blocks = blocks_for(std::size_t(m) * n, 256);
  if (trans_w)
    small_gemm_bf16_kernel<true><<<blocks, 256, 0, stream>>>(x, w, y, m, n, k, ldx, ldy, alpha, beta);
  else
    small_gemm_bf16_kernel<false><<<blocks, 256, 0, stream>>>(x, w, y, m, n, k, ldx, ldy, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows, int cols, linear::Input input,
                                 bool gated, int out_cols) {
  const BranchLayout l = plan(factors, rows, cols, input, gated, out_cols);
  if (l.mid_cols == 0) return 0;
  return l.fast_tc ? l.mid_bytes : (l.act_bytes + l.mid_bytes + detail::k_blas_ws_bytes);
}

std::size_t down_scratch_bytes(std::span<const Factors> factors, int rows) {
  if (factors.empty() || rows <= 0) return 0;
  const std::size_t mid_bytes = mid_bytes_for(factors, rows);
  return mid_bytes > 0 ? (mid_bytes + detail::k_blas_ws_bytes) : 0;
}

int branch_down(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                void* scratch, linear::SwiGLUBranch* out, int max_out, cudaStream_t stream) {
  if (factors.empty() || rows <= 0) return 0;
  const std::size_t total_mid = mid_bytes_for(factors, rows);
  if (total_mid == 0) return 0;
  auto* base = static_cast<std::byte*>(scratch);
  void* blas_ws = base + total_mid;

  DownArgs dargs{};
  dargs.x = x;
  dargs.M = rows;
  dargs.K = cols;
  dargs.packed_mid = false;
  bool fast_down = (cols > 0 && cols % 8 == 0);
  std::size_t off = 0;
  int count = 0, r_tot = 0;
  for (const Factors& f : factors) {
    if (f.scale == 0.f) continue;
    if (f.kind != AdapterKind::lora || f.dora_scale != nullptr)
      throw std::invalid_argument("lora branch_down: only LoRA without DoRA is supported");
    if (f.lora.rank <= 0) continue;
    if (f.row_offset != 0)
      throw std::invalid_argument("lora branch_down: sliced factor (row_offset != 0) is not supported");
    if (count >= max_out) throw std::runtime_error("lora branch_down: factor count exceeds limit");
    auto* mid = reinterpret_cast<__nv_bfloat16*>(base + off);
    off += round_up(std::size_t(rows) * std::size_t(f.lora.rank) * sizeof(__nv_bfloat16), detail::k_align);
    out[count] = {.mid = mid, .up = f.lora.b, .rank = f.lora.rank};
    if (count < k_max_batched_factors && (f.lora.rank % 8 == 0)) {
      dargs.a[count] = f.lora.a;
      dargs.dst[count] = mid;
      dargs.scale[count] = f.scale;
      dargs.rank[count] = f.lora.rank;
      dargs.r_off[count] = r_tot;
      r_tot += f.lora.rank;
    } else {
      fast_down = false;
    }
    ++count;
  }
  if (fast_down && count > 0 && count <= k_max_batched_factors) {
    dargs.count = count;
    dargs.R_tot = r_tot;
    for (int i = count; i < k_max_batched_factors; ++i) dargs.r_off[i] = r_tot;
    launch_down_tc(dargs, false, stream);
    return count;
  }

  int idx = 0;
  for (const Factors& f : factors) {
    if (f.kind != AdapterKind::lora || f.lora.rank <= 0 || f.scale == 0.f) continue;
    detail::bf16_gemm(x, f.lora.a, const_cast<__nv_bfloat16*>(out[idx].mid), rows, f.lora.rank, cols, cols, f.lora.rank,
                      f.scale, 0.f, blas_ws, detail::k_blas_ws_bytes, stream);
    ++idx;
  }
  return count;
}

void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream, int out_cols) {
  run_branch(factors, input, x, rows, cols, y, nullptr, scratch, stream, out_cols);
}

bool try_branch_swiglu(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                       __nv_bfloat16* fc1, __nv_bfloat16* out, void* scratch, cudaStream_t stream, int out_cols) {
  const auto tail = std::find_if(factors.rbegin(), factors.rend(), is_active);
  if (tail == factors.rend() || tail->kind != AdapterKind::kron || tail->dora_scale != nullptr ||
      tail->row_offset != 0 || tail->out_rows != out_cols ||
      tail->kron.r1 % 2 != 0 || tail->kron.r2 % k_vec != 0 || rows <= 0)
    return false;
  run_branch(factors, linear::Input::plain, x, rows, cols, fc1, nullptr, scratch, stream, out_cols, &*tail, out);
  return true;
}

void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream, int out_cols) {
  run_branch(factors, input, x, rows, cols, nullptr, &gate, scratch, stream, out_cols);
}

}
