#include "kernels/linear/int8_sm75.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/norm/find_mod.cuh"

#include <cutlass/cutlass.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

#include <cstdint>

namespace h3::linear::int8_sm75 {
namespace {

enum class Sm75Int8Mode : std::uint8_t { plain, gate, dual_swiglu };

__device__ __forceinline__ int swz_s8_64(int r, int c16) {
  return (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
}

union Sm75Int8Smem {
  struct {
    alignas(128) std::int8_t a[2][128 * 64];
    alignas(128) std::int8_t b[2][128 * 64];
  } main;
  alignas(128) __nv_bfloat16 epi[64 * 136];
};
static_assert(sizeof(Sm75Int8Smem) == 32768);

__device__ __forceinline__ uint4 load_s8x16_safe(const std::int8_t* ptr, int gk, int k, bool aligned16) {
  if (aligned16 && gk + 16 <= k) return *reinterpret_cast<const uint4*>(ptr);
  const int rem = k - gk;
  auto load_u32 = [&](int off) -> std::uint32_t {
    std::uint32_t v = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (off + i < rem) v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(ptr[off + i])) << (i * 8);
    }
    return v;
  };
  return make_uint4(load_u32(0), load_u32(4), load_u32(8), load_u32(12));
}

template <Sm75Int8Mode Mode, bool FastK>
__global__ void __launch_bounds__(256, (FastK && Mode != Sm75Int8Mode::dual_swiglu) ? 2 : 1)
    sm75_int8_gemm_kernel(int m, int n, int k, const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                          const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                          const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y, Gate gate,
                          int swizzle_log_tile) {
  __shared__ Sm75Int8Smem sm;
  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4> swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  constexpr int k_bn = (Mode == Sm75Int8Mode::dual_swiglu) ? 64 : 128;
  const int h = n >> 1;
  const int n_eff = (Mode == Sm75Int8Mode::dual_swiglu) ? h : n;
  const int bm = tile.m() * 128;
  const int bn = tile.n() * k_bn;
  if (bm >= m || bn >= n_eff) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int gid = lane >> 2, t4 = lane & 3;
  const bool k_aligned16 = FastK || ((k & 15) == 0 && kernels::is_aligned16(a) && kernels::is_aligned16(w));

  const int r0 = tid >> 2, c16 = tid & 3;
  const int w_off0 = swz_s8_64(r0, c16);
  const int gk_off = c16 * 16;
  const bool valid_a0 = (bm + r0) < m;
  const bool valid_a1 = (bm + r0 + 64) < m;
  const std::int8_t* a_ptr0 = valid_a0 ? (a + std::size_t(bm + r0) * k + gk_off) : nullptr;
  const std::int8_t* a_ptr1 = valid_a1 ? (a + std::size_t(bm + r0 + 64) * k + gk_off) : nullptr;

  bool valid_b0 = false, valid_b1 = false;
  int gn0 = 0, gn1 = 0;
  if constexpr (Mode == Sm75Int8Mode::dual_swiglu) {
    gn0 = bn + r0;
    gn1 = h + bn + r0;
    valid_b0 = (bn + r0) < h;
    valid_b1 = valid_b0;
  } else {
    gn0 = bn + r0;
    gn1 = bn + r0 + 64;
    valid_b0 = gn0 < n;
    valid_b1 = gn1 < n;
  }
  const std::int8_t* b_ptr0 = valid_b0 ? (w + std::size_t(gn0) * k + gk_off) : nullptr;
  const std::int8_t* b_ptr1 = valid_b1 ? (w + std::size_t(gn1) * k + gk_off) : nullptr;

  auto load_tile = [&](int k0, uint4 (&pa)[2], uint4 (&pb)[2]) {
    if constexpr (FastK) {
      pa[0] = valid_a0 ? *reinterpret_cast<const uint4*>(a_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
      pa[1] = valid_a1 ? *reinterpret_cast<const uint4*>(a_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
      pb[0] = valid_b0 ? *reinterpret_cast<const uint4*>(b_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
      pb[1] = valid_b1 ? *reinterpret_cast<const uint4*>(b_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    } else {
      const int gk = k0 + gk_off;
      pa[0] = (valid_a0 && gk < k) ? load_s8x16_safe(a_ptr0 + k0, gk, k, k_aligned16) : make_uint4(0u, 0u, 0u, 0u);
      pa[1] = (valid_a1 && gk < k) ? load_s8x16_safe(a_ptr1 + k0, gk, k, k_aligned16) : make_uint4(0u, 0u, 0u, 0u);
      pb[0] = (valid_b0 && gk < k) ? load_s8x16_safe(b_ptr0 + k0, gk, k, k_aligned16) : make_uint4(0u, 0u, 0u, 0u);
      pb[1] = (valid_b1 && gk < k) ? load_s8x16_safe(b_ptr1 + k0, gk, k, k_aligned16) : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const int a_ld_off0 = swz_s8_64(wm * 32 + (lane & 15), lane >> 4);
  const int b_ld_off0 = swz_s8_64(((Mode == Sm75Int8Mode::dual_swiglu) ? (wn * 32) : (wn * 64)) +
                                      (lane & 7) + ((lane & 16) >> 1),
                                  (lane >> 3) & 1);

  std::int32_t acc[2][8][4] = {};

  uint4 pa[2], pb[2];
  if (k > 0) {
    load_tile(0, pa, pb);
    *reinterpret_cast<uint4*>(&sm.main.a[0][w_off0]) = pa[0];
    *reinterpret_cast<uint4*>(&sm.main.a[0][w_off0 + 4096]) = pa[1];
    *reinterpret_cast<uint4*>(&sm.main.b[0][w_off0]) = pb[0];
    *reinterpret_cast<uint4*>(&sm.main.b[0][w_off0 + 4096]) = pb[1];
    __syncthreads();
  }

  int stage = 0;
  for (int k0 = 0; k0 < k; k0 += 64) {
    const int next_k0 = k0 + 64;
    const bool has_next = next_k0 < k;
    if (has_next) load_tile(next_k0, pa, pb);

    const std::int8_t* sa = sm.main.a[stage];
    const std::int8_t* sb = sm.main.b[stage];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_xor = ks << 5;
      std::uint32_t fa[2][4];
      kernels::ldmatrix_x4(fa[0], &sa[a_ld_off0 ^ k_xor]);
      kernels::ldmatrix_x4(fa[1], &sa[(a_ld_off0 + 1024) ^ k_xor]);
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int b_step = (Mode == Sm75Int8Mode::dual_swiglu)
                               ? ((ni2 < 2) ? (ni2 * 1024) : (4096 + (ni2 - 2) * 1024))
                               : (ni2 * 1024);
        std::uint32_t fb[4];
        kernels::ldmatrix_x4(fb, &sb[(b_ld_off0 + b_step) ^ k_xor]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          kernels::mma_m16n8k32_s8_sat(acc[mi][2 * ni2], fa[mi], fb[0], fb[1]);
          kernels::mma_m16n8k32_s8_sat(acc[mi][2 * ni2 + 1], fa[mi], fb[2], fb[3]);
        }
      }
    }

    if (has_next) {
      const int next_stage = stage ^ 1;
      *reinterpret_cast<uint4*>(&sm.main.a[next_stage][w_off0]) = pa[0];
      *reinterpret_cast<uint4*>(&sm.main.a[next_stage][w_off0 + 4096]) = pa[1];
      *reinterpret_cast<uint4*>(&sm.main.b[next_stage][w_off0]) = pb[0];
      *reinterpret_cast<uint4*>(&sm.main.b[next_stage][w_off0 + 4096]) = pb[1];
      __syncthreads();
      stage = next_stage;
    }
  }

  if constexpr (Mode == Sm75Int8Mode::dual_swiglu) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int gr = bm + wm * 32 + mi * 16 + gid + 8 * rr;
        if (gr >= m) continue;
        const float xs = x_scale[gr];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int gc = bn + wn * 32 + ni * 8 + 2 * t4;
          if (gc >= h) continue;
          const float2 wsg = *reinterpret_cast<const float2*>(w_scale + gc);
          const float2 wsu = *reinterpret_cast<const float2*>(w_scale + h + gc);
          const float2 bg = bias ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + gc))
                                 : make_float2(0.f, 0.f);
          const float2 bu = bias ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + h + gc))
                                 : make_float2(0.f, 0.f);
          const float g0 = float(acc[mi][ni][2 * rr]) * xs * wsg.x + bg.x;
          const float g1 = float(acc[mi][ni][2 * rr + 1]) * xs * wsg.y + bg.y;
          const float u0 = float(acc[mi][ni + 4][2 * rr]) * xs * wsu.x + bu.x;
          const float u1 = float(acc[mi][ni + 4][2 * rr + 1]) * xs * wsu.y + bu.y;
          *reinterpret_cast<__nv_bfloat162*>(y + std::size_t(gr) * h + gc) =
              __floats2bfloat162_rn(swiglu(g0, u0), swiglu(g1, u1));
        }
      }
    }
  } else if constexpr (Mode == Sm75Int8Mode::plain) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int gr = bm + wm * 32 + mi * 16 + gid + 8 * rr;
        if (gr >= m) continue;
        const float xs = x_scale[gr];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
          const int gc = bn + wn * 64 + ni * 8 + 2 * t4;
          if (gc >= n) continue;
          const float v0 = float(acc[mi][ni][2 * rr]) * xs * w_scale[gc] + (bias ? __bfloat162float(bias[gc]) : 0.f);
          if (gc + 1 < n) {
            const float v1 = float(acc[mi][ni][2 * rr + 1]) * xs * w_scale[gc + 1] +
                             (bias ? __bfloat162float(bias[gc + 1]) : 0.f);
            *reinterpret_cast<__nv_bfloat162*>(y + std::size_t(gr) * n + gc) = __floats2bfloat162_rn(v0, v1);
          } else {
            y[std::size_t(gr) * n + gc] = __float2bfloat16_rn(v0);
          }
        }
      }
    }
  } else {
    constexpr int k_ld = 136;
    __syncthreads();
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if ((wm >> 1) == half) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int lr = (wm & 1) * 32 + mi * 16 + gid + 8 * rr;
            const int gr = bm + half * 64 + lr;
            const float xs = (gr < m) ? x_scale[gr] : 0.f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
              const int lc = wn * 64 + ni * 8 + 2 * t4;
              const int gc = bn + lc;
              float v0 = 0.f, v1 = 0.f;
              if (gc + 1 < n) {
                v0 = float(acc[mi][ni][2 * rr]) * xs * w_scale[gc] + (bias ? __bfloat162float(bias[gc]) : 0.f);
                v1 = float(acc[mi][ni][2 * rr + 1]) * xs * w_scale[gc + 1] +
                     (bias ? __bfloat162float(bias[gc + 1]) : 0.f);
              }
              *reinterpret_cast<__nv_bfloat162*>(&sm.epi[lr * k_ld + lc]) = __floats2bfloat162_rn(v0, v1);
            }
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 4, c = (idx & 15) * 8;
        const int gr = bm + half * 64 + r, gc = bn + c;
        if (gr >= m || gc >= n) continue;
        const int h_row = gate.begin + gr;
        const int mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, h_row);
        const float* g_ptr = gate.table + std::size_t(mod) * gate.stride + gc;
        __nv_bfloat16* h_ptr = gate.h + std::size_t(h_row) * n + gc;
        float yv[8], hv[8], gv[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(&sm.epi[r * k_ld + c]), yv);
        unpack_bf16(*reinterpret_cast<const uint4*>(h_ptr), hv);
        load_floats8(g_ptr, gv);
#pragma unroll
        for (int j = 0; j < 8; ++j) hv[j] += yv[j] * gv[j];
        uint4 out_u;
        pack_bf16_8(hv, out_u);
        *reinterpret_cast<uint4*>(h_ptr) = out_u;
      }
      if (half == 0) __syncthreads();
    }
  }
}

template <Sm75Int8Mode Mode>
void launch_sm75_int8_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, const Gate& gate, cudaStream_t stream) {
  constexpr int k_bn = (Mode == Sm75Int8Mode::dual_swiglu) ? 64 : 128;
  const int n_eff = (Mode == Sm75Int8Mode::dual_swiglu) ? (w.rows / 2) : w.rows;
  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4> swizzle;
  const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({x.rows, n_eff, w.cols}, {128, k_bn, 64}, 1);
  const dim3 grid = swizzle.get_grid_shape(grid_shape);
  const int log_tile = swizzle.get_log_tile(grid_shape);
  const bool fast_k = (w.cols & 63) == 0 && kernels::is_aligned16(x.codes) && kernels::is_aligned16(w.codes);
  kernels::dispatch_bool(fast_k, [&](auto tag) {
    constexpr auto fn = sm75_int8_gemm_kernel<Mode, decltype(tag)::value>;
    kernels::configure_smem<fn, true>(0);
    fn<<<grid, 256, 0, stream>>>(x.rows, w.rows, w.cols, static_cast<const std::int8_t*>(x.codes), x.scale,
                                 static_cast<const std::int8_t*>(w.codes), w.scale, w.bias, y, gate, log_tile);
  });
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_sm75_int8_gemm<Sm75Int8Mode::plain>(x, w, y, Gate{}, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  launch_sm75_int8_gemm<Sm75Int8Mode::gate>(x, w, nullptr, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  launch_sm75_int8_gemm<Sm75Int8Mode::dual_swiglu>(x, w, y, Gate{}, stream);
}

}  // namespace h3::linear::int8_sm75
