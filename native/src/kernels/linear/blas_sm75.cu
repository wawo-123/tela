#include "kernels/linear/blas.h"

#include "core/check.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace h3::linear {
namespace {

constexpr int k_bk = 32;

__device__ __forceinline__ int swz_f16_32(int r, int c8) {
  return (r << 5) | ((c8 ^ ((r >> 1) & 3)) << 3);
}

__device__ __forceinline__ uint4 load_bf16x8_slow(const __nv_bfloat16* base, int row, int k0, int c8, int rows,
                                                  int k, std::int64_t ld, bool col_major) {
  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  if (row >= rows) return raw;
  auto* dst = reinterpret_cast<__nv_bfloat16*>(&raw);
  const int gk0 = k0 + c8 * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int gk = gk0 + i;
    if (gk < k) dst[i] = col_major ? base[std::size_t(gk) * ld + row] : base[std::size_t(row) * ld + gk];
  }
  return raw;
}

// SWAR BF16->FP16 (Turing has no BF16 MMA). The mask saturates |x| >= 2^14 into the rescaled path above and
// flushes |x| < 2^-14 to zero, which is FP16-subnormal loss only: magnitudes that small are below the FP32
// accumulation floor here, and the overflow flag makes the caller rewrite the tile with an exact scale.
__device__ __forceinline__ std::uint32_t bf16x2_to_f16x2_swar(std::uint32_t u, std::uint32_t& ovf_bits) {
  const std::uint32_t abs2 = u & 0x7fff7fffu;
  ovf_bits |= (abs2 + 0x397f397fu);
  const std::uint32_t ge = (abs2 + 0x47804780u) & 0x80008000u;
  const std::uint32_t mask = (ge - (ge >> 15)) | ge;
  const std::uint32_t body = (((abs2 | 0x80008000u) - 0x38003800u) << 3) & 0x7fff7fffu;
  return ((u & 0x80008000u) | body) & mask;
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 raw, std::uint32_t& ovf_bits) {
  return make_uint4(bf16x2_to_f16x2_swar(raw.x, ovf_bits), bf16x2_to_f16x2_swar(raw.y, ovf_bits),
                    bf16x2_to_f16x2_swar(raw.z, ovf_bits), bf16x2_to_f16x2_swar(raw.w, ovf_bits));
}

__device__ __forceinline__ float bf16x8_amax(uint4 raw) {
  const auto* src = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(src[i]);
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  return amax;
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_scaled(uint4 raw, float scale) {
  const auto* src = reinterpret_cast<const __nv_bfloat162*>(&raw);
  uint4 out;
  auto* dst = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(src[i]);
    dst[i] = __floats2half2_rn(f.x * scale, f.y * scale);
  }
  return out;
}

template <int kBM, int kBN, int kThreads, int kMinBlocks, bool FastPath>
__global__ void __launch_bounds__(kThreads, kMinBlocks)
    sm75_bf16_gemm_kernel(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                          __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                          int m, int n, int k, std::int64_t ldw, std::int64_t ldx, std::int64_t ldy,
                          std::int64_t stride_w, std::int64_t stride_x, std::int64_t stride_y, float alpha, float beta,
                          bool trans_w, bool trans_x, int log_tile) {
  constexpr int k_warps = kThreads / 32;
  constexpr int k_wm_tiles = 2;
  constexpr int k_wn_tiles = (kBN == 128) ? 8 : 4;
  constexpr int k_wn_pairs = k_wn_tiles / 2;
  constexpr int k_wn_stride = (kBN == 128) ? 64 : 32;
  static_assert(kBM == kBN && (kBM == 128 || kBM == 64));

  struct Smem {
    alignas(128) __half a[2][kBM * k_bk];
    alignas(128) __half b[2][kBN * k_bk];
  };
  __shared__ Smem sm;
  __shared__ float red[2 * k_warps];

  const int batch = static_cast<int>(blockIdx.z);
  const int tile_m = static_cast<int>(blockIdx.x) >> log_tile;
  const int tile_n = (static_cast<int>(blockIdx.y) << log_tile) + (static_cast<int>(blockIdx.x) & ((1 << log_tile) - 1));
  const int bm = tile_m * kBM;
  const int bn = tile_n * kBN;
  if (bm >= m || bn >= n) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int gid = lane >> 2, t4 = lane & 3;

  const __nv_bfloat16* wb = w + std::size_t(batch) * stride_w;
  const __nv_bfloat16* xb = x + std::size_t(batch) * stride_x;
  __nv_bfloat16* yb = y + std::size_t(batch) * stride_y;

  constexpr int k_half_r = kBM / 2;
  const int r0 = tid >> 2, c8 = tid & 3;
  const int w_off0 = swz_f16_32(r0, c8);
  const int w_off_step = k_half_r * k_bk;
  const bool valid_a0 = (bm + r0) < m, valid_a1 = (bm + r0 + k_half_r) < m;
  const bool valid_b0 = (bn + r0) < n, valid_b1 = (bn + r0 + k_half_r) < n;
  const __nv_bfloat16* a_ptr0 = valid_a0 ? (xb + std::size_t(bm + r0) * ldx + c8 * 8) : nullptr;
  const __nv_bfloat16* a_ptr1 = valid_a1 ? (xb + std::size_t(bm + r0 + k_half_r) * ldx + c8 * 8) : nullptr;
  const __nv_bfloat16* b_ptr0 = valid_b0 ? (wb + std::size_t(bn + r0) * ldw + c8 * 8) : nullptr;
  const __nv_bfloat16* b_ptr1 = valid_b1 ? (wb + std::size_t(bn + r0 + k_half_r) * ldw + c8 * 8) : nullptr;

  auto load_tile = [&](int k0, uint4 (&pa)[2], uint4 (&pb)[2]) {
    if constexpr (FastPath) {
      pa[0] = valid_a0 ? *reinterpret_cast<const uint4*>(a_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
      pa[1] = valid_a1 ? *reinterpret_cast<const uint4*>(a_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
      pb[0] = valid_b0 ? *reinterpret_cast<const uint4*>(b_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
      pb[1] = valid_b1 ? *reinterpret_cast<const uint4*>(b_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    } else {
      pa[0] = load_bf16x8_slow(xb, bm + r0, k0, c8, m, k, ldx, trans_x);
      pa[1] = load_bf16x8_slow(xb, bm + r0 + k_half_r, k0, c8, m, k, ldx, trans_x);
      pb[0] = load_bf16x8_slow(wb, bn + r0, k0, c8, n, k, ldw, !trans_w);
      pb[1] = load_bf16x8_slow(wb, bn + r0 + k_half_r, k0, c8, n, k, ldw, !trans_w);
    }
  };

  auto commit_stage = [&](int st, const uint4 (&pa)[2], const uint4 (&pb)[2], float& stage_scale) {
    std::uint32_t ovf_bits = 0u;
    *reinterpret_cast<uint4*>(&sm.a[st][w_off0]) = bf16x8_to_f16x8(pa[0], ovf_bits);
    *reinterpret_cast<uint4*>(&sm.a[st][w_off0 + w_off_step]) = bf16x8_to_f16x8(pa[1], ovf_bits);
    *reinterpret_cast<uint4*>(&sm.b[st][w_off0]) = bf16x8_to_f16x8(pb[0], ovf_bits);
    *reinterpret_cast<uint4*>(&sm.b[st][w_off0 + w_off_step]) = bf16x8_to_f16x8(pb[1], ovf_bits);
    if (!__syncthreads_or((ovf_bits & 0x80008000u) != 0u)) {
      stage_scale = 1.f;
      return;
    }
    float amax_a = fmaxf(bf16x8_amax(pa[0]), bf16x8_amax(pa[1]));
    float amax_b = fmaxf(bf16x8_amax(pb[0]), bf16x8_amax(pb[1]));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, mask));
      amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, mask));
    }
    if (lane == 0) {
      red[warp] = amax_a;
      red[k_warps + warp] = amax_b;
    }
    __syncthreads();
    float blk_a = 0.f, blk_b = 0.f;
#pragma unroll
    for (int wi = 0; wi < k_warps; ++wi) {
      blk_a = fmaxf(blk_a, red[wi]);
      blk_b = fmaxf(blk_b, red[k_warps + wi]);
    }
    __syncthreads();
    const bool sca = blk_a > 16384.f;
    const bool scb = blk_b > 16384.f;
    const float sa = sca ? (16384.f / blk_a) : 1.f;
    const float sb = scb ? (16384.f / blk_b) : 1.f;
    stage_scale = (sca ? (blk_a * (1.f / 16384.f)) : 1.f) * (scb ? (blk_b * (1.f / 16384.f)) : 1.f);
    *reinterpret_cast<uint4*>(&sm.a[st][w_off0]) = bf16x8_to_f16x8_scaled(pa[0], sa);
    *reinterpret_cast<uint4*>(&sm.a[st][w_off0 + w_off_step]) = bf16x8_to_f16x8_scaled(pa[1], sa);
    *reinterpret_cast<uint4*>(&sm.b[st][w_off0]) = bf16x8_to_f16x8_scaled(pb[0], sb);
    *reinterpret_cast<uint4*>(&sm.b[st][w_off0 + w_off_step]) = bf16x8_to_f16x8_scaled(pb[1], sb);
    __syncthreads();
  };

  const int a_ld_off0 = swz_f16_32(wm * 32 + (lane & 15), lane >> 4);
  const int b_ld_off0 = swz_f16_32(wn * k_wn_stride + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);

  float acc[k_wm_tiles][k_wn_tiles][4] = {};
  uint4 pa[2], pb[2];
  float cur_scale = 1.f;
  if (k > 0) {
    load_tile(0, pa, pb);
    commit_stage(0, pa, pb, cur_scale);
  }

  int stage = 0;
  for (int k0 = 0; k0 < k; k0 += k_bk) {
    const int next_k0 = k0 + k_bk;
    const bool has_next = next_k0 < k;
    if (has_next) load_tile(next_k0, pa, pb);

    const __half* sa = sm.a[stage];
    const __half* sb = sm.b[stage];
    if (cur_scale == 1.f) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_xor = ks << 4;
        std::uint32_t fa[k_wm_tiles][4];
        kernels::ldmatrix_x4(fa[0], &sa[a_ld_off0 ^ k_xor]);
        kernels::ldmatrix_x4(fa[1], &sa[(a_ld_off0 + 512) ^ k_xor]);
#pragma unroll
        for (int ni2 = 0; ni2 < k_wn_pairs; ++ni2) {
          std::uint32_t fb[4];
          kernels::ldmatrix_x4(fb, &sb[(b_ld_off0 + ni2 * 512) ^ k_xor]);
#pragma unroll
          for (int mi = 0; mi < k_wm_tiles; ++mi) {
            kernels::mma_m16n8k16_f16(acc[mi][2 * ni2], fa[mi], fb[0], fb[1]);
            kernels::mma_m16n8k16_f16(acc[mi][2 * ni2 + 1], fa[mi], fb[2], fb[3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int k_xor = ks << 4;
        std::uint32_t fa[k_wm_tiles][4];
        kernels::ldmatrix_x4(fa[0], &sa[a_ld_off0 ^ k_xor]);
        kernels::ldmatrix_x4(fa[1], &sa[(a_ld_off0 + 512) ^ k_xor]);
#pragma unroll
        for (int ni2 = 0; ni2 < k_wn_pairs; ++ni2) {
          std::uint32_t fb[4];
          kernels::ldmatrix_x4(fb, &sb[(b_ld_off0 + ni2 * 512) ^ k_xor]);
#pragma unroll
          for (int mi = 0; mi < k_wm_tiles; ++mi) {
            float t0[4] = {}, t1[4] = {};
            kernels::mma_m16n8k16_f16(t0, fa[mi], fb[0], fb[1]);
            kernels::mma_m16n8k16_f16(t1, fa[mi], fb[2], fb[3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              acc[mi][2 * ni2][j] = fmaf(t0[j], cur_scale, acc[mi][2 * ni2][j]);
              acc[mi][2 * ni2 + 1][j] = fmaf(t1[j], cur_scale, acc[mi][2 * ni2 + 1][j]);
            }
          }
        }
      }
    }

    if (has_next) {
      const int next_stage = stage ^ 1;
      commit_stage(next_stage, pa, pb, cur_scale);
      stage = next_stage;
    }
  }

  const bool vec2_y = (ldy & 1) == 0 && (reinterpret_cast<std::uintptr_t>(yb) & 3u) == 0u &&
                      (bias == nullptr || (reinterpret_cast<std::uintptr_t>(bias) & 3u) == 0u);
#pragma unroll
  for (int mi = 0; mi < k_wm_tiles; ++mi) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int gr = bm + wm * 32 + mi * 16 + gid + 8 * rr;
      if (gr >= m) continue;
#pragma unroll
      for (int ni = 0; ni < k_wn_tiles; ++ni) {
        const int gn = bn + wn * k_wn_stride + ni * 8 + 2 * t4;
        if (gn >= n) continue;
        if (vec2_y && gn + 1 < n) {
          const float2 bp = bias != nullptr
                                ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + gn))
                                : make_float2(0.f, 0.f);
          float v0 = alpha * (acc[mi][ni][2 * rr] + bp.x);
          float v1 = alpha * (acc[mi][ni][2 * rr + 1] + bp.y);
          auto* dst2 = reinterpret_cast<__nv_bfloat162*>(yb + std::size_t(gr) * ldy + gn);
          if (beta != 0.f) {
            const float2 prev = __bfloat1622float2(*dst2);
            v0 += beta * prev.x;
            v1 += beta * prev.y;
          }
          *dst2 = __floats2bfloat162_rn(v0, v1);
        } else {
          __nv_bfloat16& dst0 = yb[std::size_t(gr) * ldy + gn];
          float v0 = alpha * (acc[mi][ni][2 * rr] + (bias != nullptr ? __bfloat162float(bias[gn]) : 0.f));
          if (beta != 0.f) v0 += beta * __bfloat162float(dst0);
          dst0 = __float2bfloat16_rn(v0);
          if (gn + 1 < n) {
            __nv_bfloat16& dst1 = yb[std::size_t(gr) * ldy + gn + 1];
            float v1 =
                alpha * (acc[mi][ni][2 * rr + 1] + (bias != nullptr ? __bfloat162float(bias[gn + 1]) : 0.f));
            if (beta != 0.f) v1 += beta * __bfloat162float(dst1);
            dst1 = __float2bfloat16_rn(v1);
          }
        }
      }
    }
  }
}

template <int kBM, int kBN, int kThreads, int kMinBlocks>
void launch_sm75_bf16(const DenseGemm& g, std::int64_t ldw, std::int64_t ldx, std::int64_t ldy, bool fast_path,
                      cudaStream_t stream) {
  const int tiles_m = (g.m + kBM - 1) / kBM;
  const int tiles_n = (g.n + kBN - 1) / kBN;
  const int log_tile = (tiles_n >= 4) ? 2 : ((tiles_n >= 2) ? 1 : 0);
  const int grp = 1 << log_tile;
  const dim3 grid(static_cast<unsigned>(tiles_m * grp), static_cast<unsigned>((tiles_n + grp - 1) / grp),
                  static_cast<unsigned>(g.batches));
  kernels::dispatch_bool(fast_path, [&](auto tag) {
    constexpr auto fn = sm75_bf16_gemm_kernel<kBM, kBN, kThreads, kMinBlocks, decltype(tag)::value>;
    kernels::configure_smem<fn, true>(0);
    fn<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(g.w), static_cast<const __nv_bfloat16*>(g.x),
        static_cast<__nv_bfloat16*>(g.y), static_cast<const __nv_bfloat16*>(g.bias), g.m, g.n, g.k, ldw, ldx, ldy,
        g.stride_w, g.stride_x, g.stride_y, g.alpha, g.beta, g.trans_w, g.trans_x, log_tile);
  });
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void sm75_bf16_dense_gemm(const DenseGemm& g, cudaStream_t stream) {
  if (g.m <= 0 || g.n <= 0 || g.k <= 0 || g.batches <= 0) return;
  const int w_rows = g.trans_w ? g.k : g.n;
  const int x_rows = g.trans_x ? g.m : g.k;
  const std::int64_t ldw = g.ldw > 0 ? g.ldw : w_rows;
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : x_rows;
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;
  const bool fast_path = !g.trans_x && g.trans_w && (g.k & 31) == 0 && (ldx & 7) == 0 && (ldw & 7) == 0 &&
                         kernels::is_aligned16(g.x) && kernels::is_aligned16(g.w);
  if (g.m >= 64 && g.n >= 96) {
    launch_sm75_bf16<128, 128, 256, 1>(g, ldw, ldx, ldy, fast_path, stream);
  } else {
    launch_sm75_bf16<64, 64, 128, 2>(g, ldw, ldx, ldy, fast_path, stream);
  }
}

}  // namespace h3::linear
