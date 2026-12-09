#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/w4a8_signmag_common.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace h3::kernels::moe {
namespace {

enum class GemmDir : std::uint8_t { up, down };

constexpr int k_tn = 128;
constexpr int k_nt = 256;
constexpr int k_bf16_bk = 64;
constexpr int k_i8_bk = 64;
constexpr int k_sm_bk = 128;
constexpr int k_sm_wstride = 80;

__device__ __forceinline__ float gelu_exact_f32(float x) {
  constexpr float k_inv_sqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + erff(x * k_inv_sqrt2));
}

__device__ __forceinline__ std::uint32_t swizzle64_i8(int r, int c) {
  return static_cast<std::uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}

template <GemmDir k_dir>
__device__ __forceinline__ void store_pair_out(__nv_bfloat16* out, int pb, int row, int r_idx, int r_count, int ne,
                                               int col0, float c0, float c1, const RouteWork& work, bool u32_ok) {
  if constexpr (k_dir == GemmDir::up) {
    const int stride = r_count * ne;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(pb + row) * stride + r_idx * ne + col0;
    linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, gelu_exact_f32(c0), gelu_exact_f32(c1), u32_ok);
  } else {
    const int dst_row = work.pair_dst[pb + row];
    __nv_bfloat16* dst = out + static_cast<std::size_t>(dst_row) * ne + col0;
    linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, c0, c1, u32_ok);
  }
}

__device__ __forceinline__ void store_swiglu7_pair(__nv_bfloat16* out, int pb, int row, int r_idx, int r_count, int ne,
                                                   int col0, float g0, float u0, float g1, float u1, bool u32_ok) {
  const int stride = r_count * ne;
  __nv_bfloat16* dst = out + static_cast<std::size_t>(pb + row) * stride + r_idx * ne + col0;
  linear::w4a8_signmag::store_bf16_pair(dst, col0, ne, swiglu7_f32(g0, u0), swiglu7_f32(g1, u1), u32_ok);
}

struct Bf16Args {
  const __nv_bfloat16* w;
  const __nv_bfloat16* w_up;
  const __nv_bfloat16* a;
  __nv_bfloat16* out;
  RouteWork work;
  int ne;
  int k_cols;
  int in_row_stride;
  int r_count;
};

template <GemmDir k_dir, int k_tm>
__global__ void __launch_bounds__(k_nt, 2) bf16_grouped_kernel(const Bf16Args g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_bf16_bk * sizeof(__nv_bfloat16);
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_bf16_bk * sizeof(__nv_bfloat16);

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_b_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_b_stage_u32 = static_cast<std::uint32_t>(k_b_stage_bytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = (g.k_cols + k_bf16_bk - 1) / k_bf16_bk;
  const std::size_t exp_elems = static_cast<std::size_t>(g.ne) * g.k_cols;
  const __nv_bfloat16* w_exp =
      g.w + (static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert) * exp_elems;

  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(b_row, (lane >> 3) & 1));
  const int ch = tid & 7;
  const int r0 = tid >> 3;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      const std::uint32_t b_base = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const int k_col = ks * k_bf16_bk + ch * 8;
      const int safe_k = k_col < g.k_cols ? k_col : 0;
#pragma unroll
      for (int i = 0; i < k_tm / 32; ++i) {
        const int r = r0 + 32 * i;
        const int safe_r = r < n ? r : 0;
        const int src_row = (k_dir == GemmDir::up) ? g.work.pair_token[pb + safe_r] : (pb + safe_r);
        const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        cp_async16(dst, g.a + static_cast<std::size_t>(src_row) * g.in_row_stride + safe_k,
                   (r < n && k_col < g.k_cols) ? 16 : 0);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r0 + 32 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::uint32_t dst = b_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        cp_async16(dst, w_exp + static_cast<std::size_t>(safe_n) * g.k_cols + safe_k,
                   (gn < g.ne && k_col < g.k_cols) ? 16 : 0);
      }
    };

    float acc[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t b_stage = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        std::uint32_t b_frag[4];
        ldmatrix_x4(b_frag, b_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_bf16_bk * 2));
          mma_m16n8k16_bf16(acc[mt][0], a_frag, b_frag[0], b_frag[1]);
          mma_m16n8k16_bf16(acc[mt][1], a_frag, b_frag[2], b_frag[3]);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = mt * 16 + grp + half * 8;
        if (row >= n) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          if (col0 >= g.ne) continue;
          store_pair_out<k_dir>(g.out, pb, row, r_idx, g.r_count, g.ne, col0, acc[mt][nt][2 * half],
                                acc[mt][nt][2 * half + 1], g.work, u32_ok);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(k_nt, 1) bf16_gate_up_kernel(const Bf16Args g) {
  constexpr int k_tm = 32;
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_bf16_bk * sizeof(__nv_bfloat16);
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_bf16_bk * sizeof(__nv_bfloat16);

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_bg_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_bu_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes + 2 * k_b_stage_bytes);
  constexpr std::uint32_t k_b_stage_u32 = static_cast<std::uint32_t>(k_b_stage_bytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = (g.k_cols + k_bf16_bk - 1) / k_bf16_bk;
  const std::size_t exp_off = (static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert) *
                              static_cast<std::size_t>(g.ne) * g.k_cols;
  const __nv_bfloat16* wg_exp = g.w + exp_off;
  const __nv_bfloat16* wu_exp = g.w_up + exp_off;

  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(b_row, (lane >> 3) & 1));
  const int ch = tid & 7;
  const int r0 = tid >> 3;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      const std::uint32_t bg_base = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const std::uint32_t bu_base = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const int k_col = ks * k_bf16_bk + ch * 8;
      const int safe_k = k_col < g.k_cols ? k_col : 0;
      const int safe_r = r0 < n ? r0 : 0;
      const int src_row = g.work.pair_token[pb + safe_r];
      cp_async16(a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r0, ch)),
                 g.a + static_cast<std::size_t>(src_row) * g.in_row_stride + safe_k,
                 (r0 < n && k_col < g.k_cols) ? 16 : 0);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = r0 + 32 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::uint32_t sw = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, ch));
        const int bytes = (gn < g.ne && k_col < g.k_cols) ? 16 : 0;
        cp_async16(bg_base + sw, wg_exp + static_cast<std::size_t>(safe_n) * g.k_cols + safe_k, bytes);
        cp_async16(bu_base + sw, wu_exp + static_cast<std::size_t>(safe_n) * g.k_cols + safe_k, bytes);
      }
    };

    float acc_g[k_mt][2][4];
    float acc_u[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0.0f;
        acc_u[mt][nt][0] = acc_u[mt][nt][1] = acc_u[mt][nt][2] = acc_u[mt][nt][3] = 0.0f;
      }
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t bg_stage = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
      const std::uint32_t bu_stage = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        std::uint32_t bg_frag[4];
        std::uint32_t bu_frag[4];
        ldmatrix_x4(bg_frag, bg_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        ldmatrix_x4(bu_frag, bu_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_bf16_bk * 2));
          mma_m16n8k16_bf16(acc_g[mt][0], a_frag, bg_frag[0], bg_frag[1]);
          mma_m16n8k16_bf16(acc_g[mt][1], a_frag, bg_frag[2], bg_frag[3]);
          mma_m16n8k16_bf16(acc_u[mt][0], a_frag, bu_frag[0], bu_frag[1]);
          mma_m16n8k16_bf16(acc_u[mt][1], a_frag, bu_frag[2], bu_frag[3]);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = mt * 16 + grp + half * 8;
        if (row >= n) continue;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          if (col0 >= g.ne) continue;
          store_swiglu7_pair(g.out, pb, row, r_idx, g.r_count, g.ne, col0, acc_g[mt][nt][2 * half],
                             acc_u[mt][nt][2 * half], acc_g[mt][nt][2 * half + 1], acc_u[mt][nt][2 * half + 1],
                             u32_ok);
        }
      }
    }
  }
}

template <bool k_gather, int k_group_size>
__global__ void __launch_bounds__(256)
quantize_grouped_tile_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ inv_smooth,
                             RouteWork work, std::int8_t* __restrict__ q_out, float* __restrict__ s_out,
                             int total_pairs, int cols, int padded_cols, int in_row_stride, int r_count,
                             bool row_sharded) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= *work.tiles_n) return;

  const TileDesc tile = work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int inv_rank = row_sharded ? r_idx : 0;
  const float* inv_e = inv_smooth
                           ? (inv_smooth + (static_cast<std::size_t>(inv_rank) * work.shape.experts + tile.expert) *
                                               padded_cols)
                           : nullptr;
  const int x_stride = k_gather ? in_row_stride : (row_sharded ? (r_count * cols) : cols);
  const int x_col_off = (!k_gather && row_sharded) ? (r_idx * cols) : 0;

  for (int row = warp; row < tile.pairs; row += 8) {
    const int p = tile.pair_begin + row;
    const int src_row = k_gather ? work.pair_token[p] : p;
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(src_row) * x_stride + x_col_off;
    const std::size_t dst_row = static_cast<std::size_t>(r_idx) * total_pairs + p;
    std::int8_t* q_row = q_out + dst_row * padded_cols;

    if constexpr (k_group_size == 0) {
      float amax = 0.0f;
      for (int col = lane; col < cols; col += 32) {
        const float v = __bfloat162float(x_row[col]) * (inv_e ? __ldg(inv_e + col) : 1.0f);
        amax = fmaxf(amax, fabsf(v));
      }
      amax = warp_reduce_max(amax);
      const float scale = fmaxf(amax, 1.0e-8f) * (1.0f / 127.0f);
      if (lane == 0) s_out[dst_row] = scale;

      for (int col = lane; col < cols; col += 32) {
        const float v = __bfloat162float(x_row[col]) * (inv_e ? __ldg(inv_e + col) : 1.0f);
        q_row[col] = linear::w4a8_signmag::quant_f32_to_i8(v, scale);
      }
      for (int col = cols + lane; col < padded_cols; col += 32) q_row[col] = 0;
    } else {
      constexpr int k_per_lane = k_group_size / 32;
      const int groups = padded_cols / k_group_size;
      float* s_row = s_out + dst_row * groups;
      for (int gr = 0; gr < groups; ++gr) {
        float vals[k_per_lane];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < k_per_lane; ++j) {
          const int col = gr * k_group_size + j * 32 + lane;
          const float v = (col < cols) ? (__bfloat162float(x_row[col]) * (inv_e ? __ldg(inv_e + col) : 1.0f)) : 0.0f;
          vals[j] = v;
          amax = fmaxf(amax, fabsf(v));
        }
        amax = warp_reduce_max(amax);
        const float scale = fmaxf(amax, 1.0e-6f) * (1.0f / 127.0f);
        if (lane == 0) s_row[gr] = scale;
#pragma unroll
        for (int j = 0; j < k_per_lane; ++j) {
          const int col = gr * k_group_size + j * 32 + lane;
          q_row[col] = (col < cols) ? linear::w4a8_signmag::quant_f32_to_i8(vals[j], scale) : 0;
        }
      }
    }
  }
}

struct Int8Args {
  const std::int8_t* w;
  const float* w_scale;
  const std::int8_t* w_up;
  const float* w_up_scale;
  const std::int8_t* q_a;
  const float* s_a;
  const std::int8_t* q_a_up;
  const float* s_a_up;
  __nv_bfloat16* out;
  RouteWork work;
  int total_pairs;
  int ne;
  int padded_k;
  int r_count;
};

template <GemmDir k_dir, int k_tm, bool k_row_sharded, int k_group_size>
__global__ void __launch_bounds__(k_nt, (k_row_sharded && k_tm == 64) || k_group_size > 0 ? 1 : 2)
int8_grouped_kernel(const Int8Args g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_i8_bk;
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_i8_bk;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_b_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_b_stage_u32 = static_cast<std::uint32_t>(k_b_stage_bytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = g.padded_k / k_i8_bk;
  const int experts = g.work.shape.experts;
  const int groups = k_group_size > 0 ? (g.padded_k / k_group_size) : 1;
  const std::uint32_t a_off0 = swizzle64_i8(lane & 15, lane >> 4);
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = swizzle64_i8(b_row, (lane >> 3) & 1);
  const int ch = tid & 3;
  const int r0 = tid >> 2;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    constexpr bool k_need_facc = k_row_sharded || (k_group_size > 0);
    float out_acc[k_need_facc ? k_mt : 1][2][4];
    if constexpr (k_need_facc) {
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          out_acc[mt][nt][0] = out_acc[mt][nt][1] = out_acc[mt][nt][2] = out_acc[mt][nt][3] = 0.0f;
        }
      }
    }

    const int ranks_n = k_row_sharded ? g.r_count : 1;
    const int block_r_idx = k_row_sharded ? 0 : static_cast<int>(blockIdx.y);

    for (int ri = 0; ri < ranks_n; ++ri) {
      if constexpr (k_row_sharded) {
        if (ri > 0) __syncthreads();
      }
      const int r_idx = k_row_sharded ? ri : block_r_idx;
      const int q_rank_idx = k_row_sharded ? ri : 0;
      const std::int8_t* q_rank = g.q_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs * g.padded_k;
      const float* rs_rank = g.s_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs * groups;
      const std::size_t rank_exp = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const std::int8_t* w_exp = g.w + rank_exp * static_cast<std::size_t>(g.ne) * g.padded_k;
      const float* cs_exp = g.w_scale + rank_exp * static_cast<std::size_t>(g.ne) * groups;

      auto load_stage = [&](int stage, int ks) {
        const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
        const std::uint32_t b_base = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
        if (r0 < k_tm) {
          const int safe_r = r0 < n ? r0 : 0;
          cp_async16(a_base + swizzle64_i8(r0, ch),
                     q_rank + static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_i8_bk + ch * 16,
                     r0 < n ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = r0 + 64 * i;
          const int gn = n0 + r;
          const int safe_n = gn < g.ne ? gn : (g.ne - 1);
          cp_async16(b_base + swizzle64_i8(r, ch),
                     w_exp + static_cast<std::size_t>(safe_n) * g.padded_k + ks * k_i8_bk + ch * 16,
                     gn < g.ne ? 16 : 0);
        }
      };

      std::int32_t iacc[k_mt][2][4];
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) iacc[mt][nt][0] = iacc[mt][nt][1] = iacc[mt][nt][2] = iacc[mt][nt][3] = 0;
      }

      load_stage(0, 0);
      cp_async_commit();

#pragma unroll 1
      for (int ks = 0; ks < n_ks; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < n_ks) {
          load_stage(cur ^ 1, ks + 1);
          cp_async_commit();
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
        const std::uint32_t b_stage = smem_base + k_b_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          std::uint32_t b_frag[4];
          ldmatrix_x4(b_frag, b_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
          const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
            std::uint32_t a_frag[4];
            ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_i8_bk));
            mma_m16n8k32_s8(iacc[mt][0], a_frag, b_frag[0], b_frag[1]);
            mma_m16n8k32_s8(iacc[mt][1], a_frag, b_frag[2], b_frag[3]);
          }
        }
        if constexpr (k_group_size > 0) {
          constexpr int k_stages_per_group = k_group_size / k_i8_bk;
          if (((ks + 1) % k_stages_per_group) == 0) {
            const int gr = ks / k_stages_per_group;
            float cs[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
              cs[nt][0] = col0 < g.ne ? __ldg(cs_exp + static_cast<std::size_t>(col0) * groups + gr) : 0.0f;
              cs[nt][1] = col0 + 1 < g.ne ? __ldg(cs_exp + static_cast<std::size_t>(col0 + 1) * groups + gr) : 0.0f;
            }
#pragma unroll
            for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                const int row = mt * 16 + grp + half * 8;
                const float rs = row < n ? __ldg(rs_rank + static_cast<std::size_t>(pb + row) * groups + gr) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                  out_acc[mt][nt][2 * half] =
                      fmaf(static_cast<float>(iacc[mt][nt][2 * half]) * rs, cs[nt][0], out_acc[mt][nt][2 * half]);
                  out_acc[mt][nt][2 * half + 1] =
                      fmaf(static_cast<float>(iacc[mt][nt][2 * half + 1]) * rs, cs[nt][1], out_acc[mt][nt][2 * half + 1]);
                  iacc[mt][nt][2 * half] = 0;
                  iacc[mt][nt][2 * half + 1] = 0;
                }
              }
            }
          }
        }
        if (ks + 1 < n_ks) __syncthreads();
      }

      if constexpr (k_group_size == 0) {
        float cs[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          cs[nt][0] = col0 < g.ne ? __ldg(cs_exp + col0) : 0.0f;
          cs[nt][1] = col0 + 1 < g.ne ? __ldg(cs_exp + col0 + 1) : 0.0f;
        }
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + grp + half * 8;
            if (row >= n) continue;
            const float rs = __ldg(rs_rank + pb + row);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
              if (col0 >= g.ne) continue;
              const int acc_mt = k_row_sharded ? mt : 0;
              const float2 v = linear::w4a8_signmag::dequant_pair<k_row_sharded>(
                  iacc[mt][nt][2 * half], iacc[mt][nt][2 * half + 1], rs, cs[nt][0], cs[nt][1],
                  out_acc[acc_mt][nt][2 * half], out_acc[acc_mt][nt][2 * half + 1]);
              if (!k_row_sharded || ri + 1 == ranks_n) {
                store_pair_out<k_dir>(g.out, pb, row, k_row_sharded ? 0 : r_idx, k_row_sharded ? 1 : g.r_count, g.ne,
                                      col0, v.x, v.y, g.work, u32_ok);
              }
            }
          }
        }
      } else if (!k_row_sharded || ri + 1 == ranks_n) {
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int row = mt * 16 + grp + half * 8;
            if (row >= n) continue;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
              if (col0 >= g.ne) continue;
              store_pair_out<k_dir>(g.out, pb, row, k_row_sharded ? 0 : r_idx, k_row_sharded ? 1 : g.r_count, g.ne,
                                    col0, out_acc[mt][nt][2 * half], out_acc[mt][nt][2 * half + 1], g.work, u32_ok);
            }
          }
        }
      }
    }
  }
}

template <int k_group_size, bool k_shared_a>
__global__ void __launch_bounds__(k_nt, k_group_size > 0 ? 1 : 2) int8_gate_up_kernel(const Int8Args g) {
  constexpr int k_tm = 32;
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_i8_bk;
  constexpr std::size_t k_b_stage_bytes = static_cast<std::size_t>(k_tn) * k_i8_bk;
  constexpr std::size_t k_a_total = (k_shared_a ? 2u : 4u) * k_a_stage_bytes;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_au_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  constexpr std::uint32_t k_bg_off_u32 = static_cast<std::uint32_t>(k_a_total);
  constexpr std::uint32_t k_bu_off_u32 = static_cast<std::uint32_t>(k_a_total + 2 * k_b_stage_bytes);
  constexpr std::uint32_t k_b_stage_u32 = static_cast<std::uint32_t>(k_b_stage_bytes);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = g.padded_k / k_i8_bk;
  const int groups = k_group_size > 0 ? (g.padded_k / k_group_size) : 1;
  const std::size_t rank_exp = static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert;
  const std::int8_t* wg_exp = g.w + rank_exp * static_cast<std::size_t>(g.ne) * g.padded_k;
  const std::int8_t* wu_exp = g.w_up + rank_exp * static_cast<std::size_t>(g.ne) * g.padded_k;
  const float* csg_exp = g.w_scale + rank_exp * static_cast<std::size_t>(g.ne) * groups;
  const float* csu_exp = g.w_up_scale + rank_exp * static_cast<std::size_t>(g.ne) * groups;

  const std::uint32_t a_off0 = swizzle64_i8(lane & 15, lane >> 4);
  const int b_row = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
  const std::uint32_t b_off0 = swizzle64_i8(b_row, (lane >> 3) & 1);
  const int ch = tid & 3;
  const int r0 = tid >> 2;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t ag_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      const std::uint32_t bg_base = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      const std::uint32_t bu_base = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(stage) * k_b_stage_u32;
      if (r0 < k_tm) {
        const int safe_r = r0 < n ? r0 : 0;
        const std::uint32_t sw = swizzle64_i8(r0, ch);
        const std::size_t a_off = static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_i8_bk + ch * 16;
        cp_async16(ag_base + sw, g.q_a + a_off, r0 < n ? 16 : 0);
        if constexpr (!k_shared_a) {
          const std::uint32_t au_base = smem_base + k_au_off_u32 + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
          cp_async16(au_base + sw, g.q_a_up + a_off, r0 < n ? 16 : 0);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = r0 + 64 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::uint32_t sw = swizzle64_i8(r, ch);
        const std::size_t w_off = static_cast<std::size_t>(safe_n) * g.padded_k + ks * k_i8_bk + ch * 16;
        const int bytes = gn < g.ne ? 16 : 0;
        cp_async16(bg_base + sw, wg_exp + w_off, bytes);
        cp_async16(bu_base + sw, wu_exp + w_off, bytes);
      }
    };

    float fg[k_group_size > 0 ? k_mt : 1][2][4];
    float fu[k_group_size > 0 ? k_mt : 1][2][4];
    std::int32_t ig[k_mt][2][4];
    std::int32_t iu[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        ig[mt][nt][0] = ig[mt][nt][1] = ig[mt][nt][2] = ig[mt][nt][3] = 0;
        iu[mt][nt][0] = iu[mt][nt][1] = iu[mt][nt][2] = iu[mt][nt][3] = 0;
        if constexpr (k_group_size > 0) {
          fg[mt][nt][0] = fg[mt][nt][1] = fg[mt][nt][2] = fg[mt][nt][3] = 0.0f;
          fu[mt][nt][0] = fu[mt][nt][1] = fu[mt][nt][2] = fu[mt][nt][3] = 0.0f;
        }
      }
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t ag_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t au_stage =
          k_shared_a ? ag_stage : (smem_base + k_au_off_u32 + static_cast<std::uint32_t>(cur) * k_a_stage_u32);
      const std::uint32_t bg_stage = smem_base + k_bg_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
      const std::uint32_t bu_stage = smem_base + k_bu_off_u32 + static_cast<std::uint32_t>(cur) * k_b_stage_u32;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        std::uint32_t bg_frag[4];
        std::uint32_t bu_frag[4];
        ldmatrix_x4(bg_frag, bg_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        ldmatrix_x4(bu_frag, bu_stage + (b_off0 ^ static_cast<std::uint32_t>(kk << 5)));
        const std::uint32_t ag_kk = ag_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
        const std::uint32_t au_kk = au_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, ag_kk + static_cast<std::uint32_t>(mt * 16 * k_i8_bk));
          mma_m16n8k32_s8(ig[mt][0], a_frag, bg_frag[0], bg_frag[1]);
          mma_m16n8k32_s8(ig[mt][1], a_frag, bg_frag[2], bg_frag[3]);
          if constexpr (!k_shared_a) {
            ldmatrix_x4(a_frag, au_kk + static_cast<std::uint32_t>(mt * 16 * k_i8_bk));
          }
          mma_m16n8k32_s8(iu[mt][0], a_frag, bu_frag[0], bu_frag[1]);
          mma_m16n8k32_s8(iu[mt][1], a_frag, bu_frag[2], bu_frag[3]);
        }
      }

      if constexpr (k_group_size > 0) {
        constexpr int k_stages_per_group = k_group_size / k_i8_bk;
        if (((ks + 1) % k_stages_per_group) == 0) {
          const int gr = ks / k_stages_per_group;
          float csg[2][2], csu[2][2];
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
            csg[nt][0] = col0 < g.ne ? __ldg(csg_exp + static_cast<std::size_t>(col0) * groups + gr) : 0.0f;
            csg[nt][1] = col0 + 1 < g.ne ? __ldg(csg_exp + static_cast<std::size_t>(col0 + 1) * groups + gr) : 0.0f;
            csu[nt][0] = col0 < g.ne ? __ldg(csu_exp + static_cast<std::size_t>(col0) * groups + gr) : 0.0f;
            csu[nt][1] = col0 + 1 < g.ne ? __ldg(csu_exp + static_cast<std::size_t>(col0 + 1) * groups + gr) : 0.0f;
          }
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const int row = mt * 16 + grp + half * 8;
              const std::size_t s_idx = static_cast<std::size_t>(pb + row) * groups + gr;
              const float rsg = row < n ? __ldg(g.s_a + s_idx) : 0.0f;
              const float rsu = k_shared_a ? rsg : (row < n ? __ldg(g.s_a_up + s_idx) : 0.0f);
#pragma unroll
              for (int nt = 0; nt < 2; ++nt) {
                fg[mt][nt][2 * half] =
                    fmaf(static_cast<float>(ig[mt][nt][2 * half]) * rsg, csg[nt][0], fg[mt][nt][2 * half]);
                fg[mt][nt][2 * half + 1] =
                    fmaf(static_cast<float>(ig[mt][nt][2 * half + 1]) * rsg, csg[nt][1], fg[mt][nt][2 * half + 1]);
                fu[mt][nt][2 * half] =
                    fmaf(static_cast<float>(iu[mt][nt][2 * half]) * rsu, csu[nt][0], fu[mt][nt][2 * half]);
                fu[mt][nt][2 * half + 1] =
                    fmaf(static_cast<float>(iu[mt][nt][2 * half + 1]) * rsu, csu[nt][1], fu[mt][nt][2 * half + 1]);
                ig[mt][nt][2 * half] = ig[mt][nt][2 * half + 1] = 0;
                iu[mt][nt][2 * half] = iu[mt][nt][2 * half + 1] = 0;
              }
            }
          }
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

    if constexpr (k_group_size == 0) {
      float csg[2][2], csu[2][2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
        csg[nt][0] = col0 < g.ne ? __ldg(csg_exp + col0) : 0.0f;
        csg[nt][1] = col0 + 1 < g.ne ? __ldg(csg_exp + col0 + 1) : 0.0f;
        csu[nt][0] = col0 < g.ne ? __ldg(csu_exp + col0) : 0.0f;
        csu[nt][1] = col0 + 1 < g.ne ? __ldg(csu_exp + col0 + 1) : 0.0f;
      }
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = mt * 16 + grp + half * 8;
          if (row >= n) continue;
          const float rsg = __ldg(g.s_a + pb + row);
          const float rsu = k_shared_a ? rsg : __ldg(g.s_a_up + pb + row);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
            if (col0 >= g.ne) continue;
            const float g0 = __fmul_rn(__fmul_rn(static_cast<float>(ig[mt][nt][2 * half]), rsg), csg[nt][0]);
            const float g1 = __fmul_rn(__fmul_rn(static_cast<float>(ig[mt][nt][2 * half + 1]), rsg), csg[nt][1]);
            const float u0 = __fmul_rn(__fmul_rn(static_cast<float>(iu[mt][nt][2 * half]), rsu), csu[nt][0]);
            const float u1 = __fmul_rn(__fmul_rn(static_cast<float>(iu[mt][nt][2 * half + 1]), rsu), csu[nt][1]);
            store_swiglu7_pair(g.out, pb, row, r_idx, g.r_count, g.ne, col0, g0, u0, g1, u1, u32_ok);
          }
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = mt * 16 + grp + half * 8;
          if (row >= n) continue;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
            if (col0 >= g.ne) continue;
            store_swiglu7_pair(g.out, pb, row, r_idx, g.r_count, g.ne, col0, fg[mt][nt][2 * half],
                               fu[mt][nt][2 * half], fg[mt][nt][2 * half + 1], fu[mt][nt][2 * half + 1], u32_ok);
          }
        }
      }
    }
  }
}

struct SignMagArgs {
  const std::uint8_t* packed;
  const std::uint8_t* group_scale;
  const float* channel_scale;
  const std::uint8_t* packed_up;
  const std::uint8_t* group_scale_up;
  const float* channel_scale_up;
  const std::int8_t* q_a;
  const float* s_a;
  const std::int8_t* q_a_up;
  const float* s_a_up;
  __nv_bfloat16* out;
  RouteWork work;
  int total_pairs;
  int ne;
  int padded_k;
  int r_count;
};

template <GemmDir k_dir, int k_tm, bool k_row_sharded>
__global__ void __launch_bounds__(k_nt, (k_row_sharded && k_tm == 64) ? 1 : 2)
signmag_grouped_kernel(const SignMagArgs g) {
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_sm_bk;
  constexpr std::size_t k_w_stage_bytes = static_cast<std::size_t>(k_tn) * k_sm_wstride;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  std::uint8_t* const w_smem_base = smem + 2 * k_a_stage_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = g.padded_k / k_sm_bk;
  const int code_row_bytes = g.padded_k >> 1;
  const int gs_row_bytes = g.padded_k >> 4;
  const int experts = g.work.shape.experts;
  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int a_ch = tid & 7;
  const int a_r0 = tid >> 3;
  const int w_r0 = tid >> 2;
  const int w_ch = tid & 3;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    float out_acc[k_row_sharded ? k_mt : 1][2][4];
    if constexpr (k_row_sharded) {
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          out_acc[mt][nt][0] = out_acc[mt][nt][1] = out_acc[mt][nt][2] = out_acc[mt][nt][3] = 0.0f;
        }
      }
    }

    const int ranks_n = k_row_sharded ? g.r_count : 1;
    const int block_r_idx = k_row_sharded ? 0 : static_cast<int>(blockIdx.y);

    for (int ri = 0; ri < ranks_n; ++ri) {
      if constexpr (k_row_sharded) {
        if (ri > 0) __syncthreads();
      }
      const int r_idx = k_row_sharded ? ri : block_r_idx;
      const int q_rank_idx = k_row_sharded ? ri : 0;
      const std::int8_t* q_rank = g.q_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs * g.padded_k;
      const std::size_t rank_exp_ld = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const std::uint8_t* w_exp = g.packed + rank_exp_ld * static_cast<std::size_t>(g.ne) * code_row_bytes;
      const std::uint8_t* gs_exp = g.group_scale + rank_exp_ld * static_cast<std::size_t>(g.ne) * gs_row_bytes;

      auto load_stage = [&](int stage, int ks) {
        const std::uint32_t a_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
        std::uint8_t* w_slot = w_smem_base + static_cast<std::size_t>(stage) * k_w_stage_bytes;
#pragma unroll
        for (int i = 0; i < k_tm / 32; ++i) {
          const int r = a_r0 + 32 * i;
          const int safe_r = r < n ? r : 0;
          const std::uint32_t dst = a_base + static_cast<std::uint32_t>(2 * swizzle_chunk<8>(r, a_ch));
          cp_async16(dst, q_rank + static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_sm_bk + a_ch * 16,
                     r < n ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int r = w_r0 + 64 * i;
          const int gn = n0 + r;
          const int safe_n = gn < g.ne ? gn : (g.ne - 1);
          cp_async16(w_slot + r * k_sm_wstride + w_ch * 16,
                     w_exp + static_cast<std::size_t>(safe_n) * code_row_bytes + ks * 64 + w_ch * 16,
                     gn < g.ne ? 16 : 0);
        }
        if (tid < k_tn) {
          std::uint8_t* gs_dst = w_slot + tid * k_sm_wstride + 64;
          if (n0 + tid < g.ne) {
            cp_async8(gs_dst, gs_exp + static_cast<std::size_t>(n0 + tid) * gs_row_bytes + ks * 8);
          } else {
            *reinterpret_cast<uint2*>(gs_dst) = make_uint2(0u, 0u);
          }
        }
      };

      std::int32_t iacc[k_mt][2][4];
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) iacc[mt][nt][0] = iacc[mt][nt][1] = iacc[mt][nt][2] = iacc[mt][nt][3] = 0;
      }

      load_stage(0, 0);
      cp_async_commit();

#pragma unroll 1
      for (int ks = 0; ks < n_ks; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < n_ks) {
          load_stage(cur ^ 1, ks + 1);
          cp_async_commit();
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        const std::uint32_t a_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
        const std::uint8_t* w_stage = w_smem_base + static_cast<std::size_t>(cur) * k_w_stage_bytes;
        const std::uint8_t* wr0 = w_stage + (warp * 16 + grp) * k_sm_wstride;
        const std::uint8_t* wr1 = w_stage + (warp * 16 + 8 + grp) * k_sm_wstride;
        const uint2 gs0 = *reinterpret_cast<const uint2*>(wr0 + 64);
        const uint2 gs1 = *reinterpret_cast<const uint2*>(wr1 + 64);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int p_off = (kk & 1) * 32 + c * 4;
          const bool upper = kk >= 2;
          const std::uint32_t gw0 = upper ? gs0.y : gs0.x;
          const std::uint32_t gw1 = upper ? gs1.y : gs1.x;
          const int gsh = (kk & 1) * 16;
          const std::uint32_t b00 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr0 + p_off), (gw0 >> gsh) & 0xFFu, upper);
          const std::uint32_t b01 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr0 + p_off + 16), (gw0 >> (gsh + 8)) & 0xFFu, upper);
          const std::uint32_t b10 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr1 + p_off), (gw1 >> gsh) & 0xFFu, upper);
          const std::uint32_t b11 = linear::w4a8_signmag::unpack_signmag_4(
              *reinterpret_cast<const std::uint32_t*>(wr1 + p_off + 16), (gw1 >> (gsh + 8)) & 0xFFu, upper);
          const std::uint32_t a_kk = a_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
            std::uint32_t a_frag[4];
            ldmatrix_x4(a_frag, a_kk + static_cast<std::uint32_t>(mt * 16 * k_sm_bk));
            mma_m16n8k32_s8(iacc[mt][0], a_frag, b00, b01);
            mma_m16n8k32_s8(iacc[mt][1], a_frag, b10, b11);
          }
        }
        if (ks + 1 < n_ks) __syncthreads();
      }

      const std::size_t rank_exp_ep = static_cast<std::size_t>(r_idx) * experts + tile.expert;
      const float* cs_exp = g.channel_scale + rank_exp_ep * g.ne;
      const float* rs_rank = g.s_a + static_cast<std::size_t>(q_rank_idx) * g.total_pairs;
      const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);
      float cs[2][2];
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
        cs[nt][0] = col0 < g.ne ? __ldg(cs_exp + col0) : 0.0f;
        cs[nt][1] = col0 + 1 < g.ne ? __ldg(cs_exp + col0 + 1) : 0.0f;
      }

#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = mt * 16 + grp + half * 8;
          if (row >= n) continue;
          const float rs = __ldg(rs_rank + pb + row);
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
            if (col0 >= g.ne) continue;
            const int acc_mt = k_row_sharded ? mt : 0;
            const float2 v = linear::w4a8_signmag::dequant_pair<k_row_sharded>(
                iacc[mt][nt][2 * half], iacc[mt][nt][2 * half + 1], rs, cs[nt][0], cs[nt][1],
                out_acc[acc_mt][nt][2 * half], out_acc[acc_mt][nt][2 * half + 1]);
            if (!k_row_sharded || ri + 1 == ranks_n) {
              store_pair_out<k_dir>(g.out, pb, row, k_row_sharded ? 0 : r_idx, k_row_sharded ? 1 : g.r_count, g.ne,
                                    col0, v.x, v.y, g.work, u32_ok);
            }
          }
        }
      }
    }
  }
}

template <bool k_shared_a>
__global__ void __launch_bounds__(k_nt, 1) signmag_gate_up_kernel(const SignMagArgs g) {
  constexpr int k_tm = 32;
  constexpr int k_mt = k_tm / 16;
  constexpr std::size_t k_a_stage_bytes = static_cast<std::size_t>(k_tm) * k_sm_bk;
  constexpr std::size_t k_w_stage_bytes = static_cast<std::size_t>(k_tn) * k_sm_wstride;
  constexpr std::size_t k_a_total = (k_shared_a ? 2u : 4u) * k_a_stage_bytes;

  extern __shared__ __align__(128) std::uint8_t smem[];
  const std::uint32_t smem_base = smem_addr(smem);
  constexpr std::uint32_t k_a_stage_u32 = static_cast<std::uint32_t>(k_a_stage_bytes);
  constexpr std::uint32_t k_au_off_u32 = static_cast<std::uint32_t>(2 * k_a_stage_bytes);
  std::uint8_t* const wg_smem_base = smem + k_a_total;
  std::uint8_t* const wu_smem_base = wg_smem_base + 2 * k_w_stage_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int grp = lane >> 2;
  const int c = lane & 3;

  const int ntiles_n = (g.ne + k_tn - 1) / k_tn;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *g.work.tiles_n) return;

  const TileDesc tile = g.work.tiles[tile_idx];
  const int r_idx = static_cast<int>(blockIdx.y);
  const int n0 = (blk % ntiles_n) * k_tn;
  const int n_ks = g.padded_k / k_sm_bk;
  const int code_row_bytes = g.padded_k >> 1;
  const int gs_row_bytes = g.padded_k >> 4;
  const std::size_t rank_exp = static_cast<std::size_t>(r_idx) * g.work.shape.experts + tile.expert;
  const std::uint8_t* wg_exp = g.packed + rank_exp * static_cast<std::size_t>(g.ne) * code_row_bytes;
  const std::uint8_t* gsg_exp = g.group_scale + rank_exp * static_cast<std::size_t>(g.ne) * gs_row_bytes;
  const std::uint8_t* wu_exp = g.packed_up + rank_exp * static_cast<std::size_t>(g.ne) * code_row_bytes;
  const std::uint8_t* gsu_exp = g.group_scale_up + rank_exp * static_cast<std::size_t>(g.ne) * gs_row_bytes;

  const std::uint32_t a_off0 = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(lane & 15, lane >> 4));
  const int a_ch = tid & 7;
  const int a_r0 = tid >> 3;
  const int w_r0 = tid >> 2;
  const int w_ch = tid & 3;
  const bool u32_ok = ((g.ne & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(g.out) & 3u) == 0u);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t ag_base = smem_base + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
      std::uint8_t* wg_slot = wg_smem_base + static_cast<std::size_t>(stage) * k_w_stage_bytes;
      std::uint8_t* wu_slot = wu_smem_base + static_cast<std::size_t>(stage) * k_w_stage_bytes;
      const int safe_r = a_r0 < n ? a_r0 : 0;
      const std::uint32_t a_sw = static_cast<std::uint32_t>(2 * swizzle_chunk<8>(a_r0, a_ch));
      const std::size_t a_off = static_cast<std::size_t>(pb + safe_r) * g.padded_k + ks * k_sm_bk + a_ch * 16;
      cp_async16(ag_base + a_sw, g.q_a + a_off, a_r0 < n ? 16 : 0);
      if constexpr (!k_shared_a) {
        const std::uint32_t au_base = smem_base + k_au_off_u32 + static_cast<std::uint32_t>(stage) * k_a_stage_u32;
        cp_async16(au_base + a_sw, g.q_a_up + a_off, a_r0 < n ? 16 : 0);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = w_r0 + 64 * i;
        const int gn = n0 + r;
        const int safe_n = gn < g.ne ? gn : (g.ne - 1);
        const std::size_t w_off = static_cast<std::size_t>(safe_n) * code_row_bytes + ks * 64 + w_ch * 16;
        const int bytes = gn < g.ne ? 16 : 0;
        cp_async16(wg_slot + r * k_sm_wstride + w_ch * 16, wg_exp + w_off, bytes);
        cp_async16(wu_slot + r * k_sm_wstride + w_ch * 16, wu_exp + w_off, bytes);
      }
      if (tid < k_tn) {
        std::uint8_t* gsg_dst = wg_slot + tid * k_sm_wstride + 64;
        std::uint8_t* gsu_dst = wu_slot + tid * k_sm_wstride + 64;
        if (n0 + tid < g.ne) {
          const std::size_t g_off = static_cast<std::size_t>(n0 + tid) * gs_row_bytes + ks * 8;
          cp_async8(gsg_dst, gsg_exp + g_off);
          cp_async8(gsu_dst, gsu_exp + g_off);
        } else {
          *reinterpret_cast<uint2*>(gsg_dst) = make_uint2(0u, 0u);
          *reinterpret_cast<uint2*>(gsu_dst) = make_uint2(0u, 0u);
        }
      }
    };

    std::int32_t ig[k_mt][2][4];
    std::int32_t iu[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        ig[mt][nt][0] = ig[mt][nt][1] = ig[mt][nt][2] = ig[mt][nt][3] = 0;
        iu[mt][nt][0] = iu[mt][nt][1] = iu[mt][nt][2] = iu[mt][nt][3] = 0;
      }
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < n_ks; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < n_ks) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      const std::uint32_t ag_stage = smem_base + static_cast<std::uint32_t>(cur) * k_a_stage_u32;
      const std::uint32_t au_stage =
          k_shared_a ? ag_stage : (smem_base + k_au_off_u32 + static_cast<std::uint32_t>(cur) * k_a_stage_u32);
      const std::uint8_t* wg_stage = wg_smem_base + static_cast<std::size_t>(cur) * k_w_stage_bytes;
      const std::uint8_t* wu_stage = wu_smem_base + static_cast<std::size_t>(cur) * k_w_stage_bytes;
      const std::uint8_t* wgr0 = wg_stage + (warp * 16 + grp) * k_sm_wstride;
      const std::uint8_t* wgr1 = wg_stage + (warp * 16 + 8 + grp) * k_sm_wstride;
      const std::uint8_t* wur0 = wu_stage + (warp * 16 + grp) * k_sm_wstride;
      const std::uint8_t* wur1 = wu_stage + (warp * 16 + 8 + grp) * k_sm_wstride;
      const uint2 gsg0 = *reinterpret_cast<const uint2*>(wgr0 + 64);
      const uint2 gsg1 = *reinterpret_cast<const uint2*>(wgr1 + 64);
      const uint2 gsu0 = *reinterpret_cast<const uint2*>(wur0 + 64);
      const uint2 gsu1 = *reinterpret_cast<const uint2*>(wur1 + 64);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int p_off = (kk & 1) * 32 + c * 4;
        const bool upper = kk >= 2;
        const int gsh = (kk & 1) * 16;
        const std::uint32_t gwg0 = upper ? gsg0.y : gsg0.x;
        const std::uint32_t gwg1 = upper ? gsg1.y : gsg1.x;
        const std::uint32_t gwu0 = upper ? gsu0.y : gsu0.x;
        const std::uint32_t gwu1 = upper ? gsu1.y : gsu1.x;
        const std::uint32_t bg00 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr0 + p_off), (gwg0 >> gsh) & 0xFFu, upper);
        const std::uint32_t bg01 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr0 + p_off + 16), (gwg0 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t bg10 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr1 + p_off), (gwg1 >> gsh) & 0xFFu, upper);
        const std::uint32_t bg11 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wgr1 + p_off + 16), (gwg1 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t bu00 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur0 + p_off), (gwu0 >> gsh) & 0xFFu, upper);
        const std::uint32_t bu01 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur0 + p_off + 16), (gwu0 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t bu10 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur1 + p_off), (gwu1 >> gsh) & 0xFFu, upper);
        const std::uint32_t bu11 = linear::w4a8_signmag::unpack_signmag_4(
            *reinterpret_cast<const std::uint32_t*>(wur1 + p_off + 16), (gwu1 >> (gsh + 8)) & 0xFFu, upper);
        const std::uint32_t ag_kk = ag_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
        const std::uint32_t au_kk = au_stage + (a_off0 ^ static_cast<std::uint32_t>(kk << 5));
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          std::uint32_t a_frag[4];
          ldmatrix_x4(a_frag, ag_kk + static_cast<std::uint32_t>(mt * 16 * k_sm_bk));
          mma_m16n8k32_s8(ig[mt][0], a_frag, bg00, bg01);
          mma_m16n8k32_s8(ig[mt][1], a_frag, bg10, bg11);
          if constexpr (!k_shared_a) {
            ldmatrix_x4(a_frag, au_kk + static_cast<std::uint32_t>(mt * 16 * k_sm_bk));
          }
          mma_m16n8k32_s8(iu[mt][0], a_frag, bu00, bu01);
          mma_m16n8k32_s8(iu[mt][1], a_frag, bu10, bu11);
        }
      }
      if (ks + 1 < n_ks) __syncthreads();
    }

    const float* csg_exp = g.channel_scale + rank_exp * g.ne;
    const float* csu_exp = g.channel_scale_up + rank_exp * g.ne;
    float csg[2][2], csu[2][2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
      csg[nt][0] = col0 < g.ne ? __ldg(csg_exp + col0) : 0.0f;
      csg[nt][1] = col0 + 1 < g.ne ? __ldg(csg_exp + col0 + 1) : 0.0f;
      csu[nt][0] = col0 < g.ne ? __ldg(csu_exp + col0) : 0.0f;
      csu[nt][1] = col0 + 1 < g.ne ? __ldg(csu_exp + col0 + 1) : 0.0f;
    }

#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = mt * 16 + grp + half * 8;
        if (row >= n) continue;
        const float rsg = __ldg(g.s_a + pb + row);
        const float rsu = k_shared_a ? rsg : __ldg(g.s_a_up + pb + row);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col0 = n0 + warp * 16 + nt * 8 + c * 2;
          if (col0 >= g.ne) continue;
          const float g0 = __fmul_rn(__fmul_rn(static_cast<float>(ig[mt][nt][2 * half]), rsg), csg[nt][0]);
          const float g1 = __fmul_rn(__fmul_rn(static_cast<float>(ig[mt][nt][2 * half + 1]), rsg), csg[nt][1]);
          const float u0 = __fmul_rn(__fmul_rn(static_cast<float>(iu[mt][nt][2 * half]), rsu), csu[nt][0]);
          const float u1 = __fmul_rn(__fmul_rn(static_cast<float>(iu[mt][nt][2 * half + 1]), rsu), csu[nt][1]);
          store_swiglu7_pair(g.out, pb, row, r_idx, g.r_count, g.ne, col0, g0, u0, g1, u1, u32_ok);
        }
      }
    }
  }
}

template <GemmDir k_dir>
void launch_bf16(const ExpertWeight& weight, const __nv_bfloat16* x, const RouteWork& work, __nv_bfloat16* out,
                 int tr, int grid_x, int r_count, int in_row_stride, cudaStream_t stream, const char* tag) {
  H3_CHECK(!weight.row_sharded || r_count == 1, std::string(tag) + ": bf16 weight cannot be multi-rank row_sharded");
  H3_CHECK((weight.cols & 7) == 0 && (in_row_stride & 7) == 0,
           std::string(tag) + ": bf16 weight cols and in_row_stride must be multiples of 8");
  H3_CHECK((reinterpret_cast<std::uintptr_t>(weight.weights) & 15u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u,
           std::string(tag) + ": bf16 weights and input must be 16-byte aligned");
  const unsigned grid_y = static_cast<unsigned>(k_dir == GemmDir::up ? r_count : 1);
  H3_CHECK(grid_y <= 65535u, std::string(tag) + ": bf16 grid.y exceeds 65535");
  const Bf16Args g{static_cast<const __nv_bfloat16*>(weight.weights),
                   nullptr,
                   x,
                   out,
                   work,
                   weight.rows,
                   weight.cols,
                   in_row_stride,
                   r_count};
  const dim3 grid(static_cast<unsigned>(grid_x), grid_y);
  dispatch_bool(tr == 32, [&](auto tr32_c) {
    constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
    constexpr int k_smem = 2 * (k_tm * k_bf16_bk * 2 + k_tn * k_bf16_bk * 2);
    configure_smem<bf16_grouped_kernel<k_dir, k_tm>>(k_smem);
    bf16_grouped_kernel<k_dir, k_tm><<<grid, k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
  });
}

void validate_int8_weight(const ExpertWeight& w, const char* tag, int& padded_cols, int& gs) {
  gs = w.group_size;
  H3_CHECK(gs == 0 || gs == 64 || gs == 128, std::string(tag) + ": int8 group_size must be 0, 64, or 128");
  const int align_k = gs > 0 ? gs : 64;
  padded_cols = w.padded_cols > 0 ? w.padded_cols : h3::round_up(w.cols, align_k);
  H3_CHECK(padded_cols >= w.cols && (padded_cols % align_k) == 0,
           std::string(tag) + ": int8 padded_cols must be >= cols and aligned to group/64");
  H3_CHECK(w.weights != nullptr && w.channel_scale != nullptr,
           std::string(tag) + ": int8 null weights or channel_scale");
  H3_CHECK((reinterpret_cast<std::uintptr_t>(w.weights) & 15u) == 0u,
           std::string(tag) + ": int8 weights must be 16-byte aligned");
}

template <bool k_gather>
void launch_int8_quantize(const __nv_bfloat16* x, const float* inv_smooth, const RouteWork& work, std::int8_t* q_a,
                          float* s_a, int total_pairs, int cols, int padded_cols, int in_row_stride, int row_tiles,
                          int q_ranks, int r_count, bool row_sharded, int gs, cudaStream_t stream) {
  const dim3 q_grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(q_ranks));
  if (gs == 0) {
    quantize_grouped_tile_kernel<k_gather, 0><<<q_grid, 256, 0, stream>>>(
        x, inv_smooth, work, q_a, s_a, total_pairs, cols, padded_cols, in_row_stride, r_count, row_sharded);
  } else if (gs == 64) {
    quantize_grouped_tile_kernel<k_gather, 64><<<q_grid, 256, 0, stream>>>(
        x, inv_smooth, work, q_a, s_a, total_pairs, cols, padded_cols, in_row_stride, r_count, row_sharded);
  } else {
    quantize_grouped_tile_kernel<k_gather, 128><<<q_grid, 256, 0, stream>>>(
        x, inv_smooth, work, q_a, s_a, total_pairs, cols, padded_cols, in_row_stride, r_count, row_sharded);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <GemmDir k_dir>
void launch_int8(const ExpertWeight& weight, const __nv_bfloat16* x, std::int64_t pairs, std::size_t x_bytes,
                 std::size_t out_bytes, const RouteWork& work, __nv_bfloat16* out, void* workspace, int tr,
                 int row_tiles, int grid_x, int r_count, int in_row_stride, cudaStream_t stream, const char* tag) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  int padded_cols = 0, gs = 0;
  validate_int8_weight(weight, tag, padded_cols, gs);
  H3_CHECK(workspace != nullptr && (reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u,
           std::string(tag) + ": int8 workspace must be non-null and 16-byte aligned");
  H3_CHECK(pairs <= std::numeric_limits<int>::max(), std::string(tag) + ": tokens * top_k exceeds INT_MAX");

  const int total_pairs = static_cast<int>(pairs);
  const int q_ranks = weight.row_sharded ? r_count : 1;
  H3_CHECK(static_cast<unsigned>(q_ranks) <= 65535u, std::string(tag) + ": int8 quantize grid.y exceeds 65535");
  const int groups = gs > 0 ? (padded_cols / gs) : 1;
  const std::size_t q_bytes =
      h3::round_up(static_cast<std::size_t>(q_ranks) * pairs * static_cast<std::size_t>(padded_cols),
                   k_workspace_align_bytes);
  const std::size_t s_bytes =
      h3::round_up(static_cast<std::size_t>(q_ranks) * pairs * static_cast<std::size_t>(groups) * sizeof(float),
                   k_workspace_align_bytes);
  const std::size_t ws_bytes = q_bytes + s_bytes;
  H3_CHECK(!h3::overlaps(workspace, ws_bytes, x, x_bytes) && !h3::overlaps(workspace, ws_bytes, out, out_bytes),
           std::string(tag) + ": int8 workspace overlaps x or out");

  auto* q_a = static_cast<std::int8_t*>(workspace);
  auto* s_a = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + q_bytes);
  launch_int8_quantize<k_is_up>(x, weight.inv_smooth, work, q_a, s_a, total_pairs, weight.cols, padded_cols,
                                in_row_stride, row_tiles, q_ranks, r_count, weight.row_sharded, gs, stream);

  const Int8Args g{static_cast<const std::int8_t*>(weight.weights),
                   weight.channel_scale,
                   nullptr,
                   nullptr,
                   q_a,
                   s_a,
                   nullptr,
                   nullptr,
                   out,
                   work,
                   total_pairs,
                   weight.rows,
                   padded_cols,
                   r_count};
  const unsigned grid_y = static_cast<unsigned>(weight.row_sharded ? 1 : r_count);
  H3_CHECK(grid_y <= 65535u, std::string(tag) + ": int8 GEMM grid.y exceeds 65535");
  const dim3 grid(static_cast<unsigned>(grid_x), grid_y);
  auto run_gs = [&](auto rsh_c, auto gs_c) {
    constexpr bool k_rsh = std::decay_t<decltype(rsh_c)>::value;
    constexpr int k_gs = std::decay_t<decltype(gs_c)>::value;
    const bool use_tm32 = (tr == 32) || (k_gs > 0);
    dispatch_bool(use_tm32, [&](auto tm32_c) {
      constexpr int k_tm = std::decay_t<decltype(tm32_c)>::value ? 32 : 64;
      constexpr int k_smem = 2 * (k_tm * k_i8_bk + k_tn * k_i8_bk);
      configure_smem<int8_grouped_kernel<k_dir, k_tm, k_rsh, k_gs>>(k_smem);
      int8_grouped_kernel<k_dir, k_tm, k_rsh, k_gs><<<grid, k_nt, k_smem, stream>>>(g);
      CUDA_CHECK(cudaGetLastError());
    });
  };
  auto run_rsh = [&](auto rsh_c) {
    if (gs == 0) run_gs(rsh_c, std::integral_constant<int, 0>{});
    else if (gs == 64) run_gs(rsh_c, std::integral_constant<int, 64>{});
    else run_gs(rsh_c, std::integral_constant<int, 128>{});
  };
  if constexpr (k_is_up) {
    run_rsh(std::false_type{});
  } else {
    dispatch_bool(weight.row_sharded && r_count > 1, run_rsh);
  }
}

template <GemmDir k_dir>
void launch_signmag(const ExpertWeight& weight, const __nv_bfloat16* x, std::int64_t pairs, std::size_t x_bytes,
                    std::size_t out_bytes, const RouteWork& work, __nv_bfloat16* out, void* workspace, int tr,
                    int row_tiles, int grid_x, int r_count, int in_row_stride, cudaStream_t stream, const char* tag) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  const int padded_cols = weight.padded_cols > 0 ? weight.padded_cols : h3::round_up(weight.cols, 128);
  H3_CHECK(padded_cols >= weight.cols && (padded_cols % 128) == 0,
           std::string(tag) + ": signmag padded_cols must be >= cols and multiple of 128");
  H3_CHECK(workspace != nullptr && weight.group_scale != nullptr && weight.channel_scale != nullptr &&
               weight.inv_smooth != nullptr,
           std::string(tag) + ": signmag null workspace or scale pointer");
  H3_CHECK((reinterpret_cast<std::uintptr_t>(weight.weights) & 15u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(weight.group_scale) & 7u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u,
           std::string(tag) + ": signmag weights/workspace must be 16-byte aligned and group_scale 8-byte aligned");

  H3_CHECK(pairs <= std::numeric_limits<int>::max(), std::string(tag) + ": tokens * top_k exceeds INT_MAX");
  const int total_pairs = static_cast<int>(pairs);
  const int q_ranks = weight.row_sharded ? r_count : 1;
  H3_CHECK(static_cast<unsigned>(q_ranks) <= 65535u, std::string(tag) + ": signmag quantize grid.y exceeds 65535");
  const std::size_t ws_bytes = linear::w4a8_signmag::workspace_bytes(
      static_cast<std::size_t>(pairs), weight.cols, padded_cols, r_count, weight.row_sharded);
  const std::size_t inv_bytes = static_cast<std::size_t>(q_ranks) * static_cast<std::size_t>(work.shape.experts) *
                                static_cast<std::size_t>(padded_cols) * sizeof(float);
  H3_CHECK(!h3::overlaps(workspace, ws_bytes, x, x_bytes) && !h3::overlaps(workspace, ws_bytes, out, out_bytes) &&
               !h3::overlaps(workspace, ws_bytes, weight.inv_smooth, inv_bytes),
           std::string(tag) + ": signmag workspace overlaps x, out, or inv_smooth");

  const std::size_t q_bytes =
      linear::w4a8_signmag::signmag_q_bytes(static_cast<std::size_t>(pairs), padded_cols, q_ranks);
  auto* q_a = static_cast<std::int8_t*>(workspace);
  auto* s_a = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + q_bytes);

  const dim3 q_grid(static_cast<unsigned>(row_tiles), static_cast<unsigned>(q_ranks));
  quantize_grouped_tile_kernel<k_is_up, 0><<<q_grid, 256, 0, stream>>>(
      x, weight.inv_smooth, work, q_a, s_a, total_pairs, weight.cols, padded_cols, in_row_stride, r_count,
      weight.row_sharded);
  CUDA_CHECK(cudaGetLastError());

  const SignMagArgs g{static_cast<const std::uint8_t*>(weight.weights),
                      weight.group_scale,
                      weight.channel_scale,
                      nullptr,
                      nullptr,
                      nullptr,
                      q_a,
                      s_a,
                      nullptr,
                      nullptr,
                      out,
                      work,
                      total_pairs,
                      weight.rows,
                      padded_cols,
                      r_count};
  const unsigned grid_y = static_cast<unsigned>(weight.row_sharded ? 1 : r_count);
  H3_CHECK(grid_y <= 65535u, std::string(tag) + ": signmag GEMM grid.y exceeds 65535");
  const dim3 grid(static_cast<unsigned>(grid_x), grid_y);
  auto run_cfg = [&](auto rsh_c) {
    constexpr bool k_rsh = std::decay_t<decltype(rsh_c)>::value;
    dispatch_bool(tr == 32, [&](auto tr32_c) {
      constexpr int k_tm = std::decay_t<decltype(tr32_c)>::value ? 32 : 64;
      constexpr int k_smem = 2 * (k_tm * k_sm_bk + k_tn * k_sm_wstride);
      configure_smem<signmag_grouped_kernel<k_dir, k_tm, k_rsh>>(k_smem);
      signmag_grouped_kernel<k_dir, k_tm, k_rsh><<<grid, k_nt, k_smem, stream>>>(g);
      CUDA_CHECK(cudaGetLastError());
    });
  };
  if constexpr (k_is_up) {
    run_cfg(std::false_type{});
  } else {
    dispatch_bool(weight.row_sharded && r_count > 1, [&](auto rsh_c) { run_cfg(rsh_c); });
  }
}

template <GemmDir k_dir>
void run_grouped(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
                 __nv_bfloat16* out, void* workspace, cudaStream_t stream, int in_row_stride, const char* tag) {
  constexpr bool k_is_up = (k_dir == GemmDir::up);
  H3_CHECK(tokens >= 0, std::string(tag) + ": negative tokens");
  if (tokens == 0) return;

  const Shape& s = work.shape;
  H3_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, std::string(tag) + ": invalid shape");
  if constexpr (k_is_up) {
    H3_CHECK(s.act == ActKind::gelu_exact, std::string(tag) + ": use wgemm_gate_up for swiglu7");
  }
  H3_CHECK(weight.weights != nullptr && x != nullptr && out != nullptr && work.tiles_n != nullptr &&
               work.tiles != nullptr && (k_is_up ? work.pair_token != nullptr : work.pair_dst != nullptr),
           std::string(tag) + ": null pointer");
  H3_CHECK(weight.rows > 0 && weight.cols > 0 && weight.num_ranks > 0, std::string(tag) + ": invalid weight dims");

  const int r_count = weight.num_ranks;
  const int eff_in_stride = k_is_up ? (in_row_stride > 0 ? in_row_stride : s.hidden) : s.inter;
  if constexpr (k_is_up) {
    H3_CHECK(in_row_stride == 0 || in_row_stride >= s.hidden, std::string(tag) + ": in_row_stride < hidden");
    H3_CHECK(!weight.row_sharded && weight.cols == s.hidden,
             std::string(tag) + ": up weight must be col-sharded with cols == hidden");
    H3_CHECK(weight.num_ranks * weight.rows == s.inter,
             std::string(tag) + ": up weight rows mismatch activation dim");
  } else {
    H3_CHECK(weight.rows == s.hidden, std::string(tag) + ": down weight rows must equal hidden");
    if (weight.row_sharded) {
      H3_CHECK(weight.num_ranks * weight.cols == s.inter,
               std::string(tag) + ": row-sharded down weight cols must sum to inter");
    } else {
      H3_CHECK(weight.cols == s.inter && r_count == 1,
               std::string(tag) + ": unsharded down weight must have cols == inter and r_count == 1");
    }
  }

  const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
  H3_CHECK(tr == 32 || tr == 128, std::string(tag) + ": tile_rows must be 32 or 128");
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(s.top_k);
  const std::int64_t row_tiles_64 = (pairs + tr - 1) / tr + s.experts;
  H3_CHECK(row_tiles_64 <= std::numeric_limits<int>::max() &&
               (work.max_tiles == 0 || row_tiles_64 <= work.max_tiles),
           std::string(tag) + ": row_tiles exceeds capacity");
  const int row_tiles = static_cast<int>(row_tiles_64);
  const std::int64_t grid_x_64 = static_cast<std::int64_t>(h3::div_up(weight.rows, k_tn)) * row_tiles_64;
  H3_CHECK(grid_x_64 <= std::numeric_limits<int>::max(), std::string(tag) + ": grid_x exceeds INT_MAX");
  const int grid_x = static_cast<int>(grid_x_64);
  const std::size_t x_bytes =
      k_is_up ? ((static_cast<std::size_t>(tokens - 1) * static_cast<std::size_t>(eff_in_stride) +
                  static_cast<std::size_t>(s.hidden)) *
                 sizeof(__nv_bfloat16))
              : (static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16));
  const std::size_t out_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(k_is_up ? s.inter : s.hidden) *
      sizeof(__nv_bfloat16);
  H3_CHECK(!h3::overlaps(out, out_bytes, x, x_bytes), std::string(tag) + ": out overlaps x");

  if (s.fmt == Format::bf16) {
    launch_bf16<k_dir>(weight, x, work, out, tr, grid_x, r_count, eff_in_stride, stream, tag);
  } else if (s.fmt == Format::int8) {
    launch_int8<k_dir>(weight, x, pairs, x_bytes, out_bytes, work, out, workspace, tr, row_tiles, grid_x, r_count,
                       eff_in_stride, stream, tag);
  } else {
    launch_signmag<k_dir>(weight, x, pairs, x_bytes, out_bytes, work, out, workspace, tr, row_tiles, grid_x, r_count,
                          eff_in_stride, stream, tag);
  }
}

}

void wgemm_up(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
              __nv_bfloat16* act, void* workspace, cudaStream_t stream, int in_row_stride) {
  run_grouped<GemmDir::up>(weight, x, tokens, work, act, workspace, stream, in_row_stride, "moe::wgemm_up");
}

void wgemm_gate_up(const ExpertWeight& gate, const ExpertWeight& up, const __nv_bfloat16* x, int tokens,
                   const RouteWork& work, __nv_bfloat16* act, void* workspace, cudaStream_t stream,
                   int in_row_stride) {
  constexpr const char* tag = "moe::wgemm_gate_up";
  H3_CHECK(tokens >= 0, "moe::wgemm_gate_up: negative tokens");
  if (tokens == 0) return;

  const Shape& s = work.shape;
  H3_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, "moe::wgemm_gate_up: invalid shape");
  H3_CHECK(s.act == ActKind::swiglu7, "moe::wgemm_gate_up: requires ActKind::swiglu7");
  H3_CHECK(in_row_stride == 0 || in_row_stride >= s.hidden, "moe::wgemm_gate_up: in_row_stride < hidden");
  H3_CHECK(gate.weights != nullptr && up.weights != nullptr && x != nullptr && act != nullptr &&
               work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr,
           "moe::wgemm_gate_up: null pointer");
  H3_CHECK(!gate.row_sharded && !up.row_sharded && gate.cols == s.hidden && up.cols == s.hidden,
           "moe::wgemm_gate_up: gate/up must be col-sharded with cols == hidden");
  H3_CHECK(gate.rows > 0 && gate.rows == up.rows && gate.num_ranks > 0 && gate.num_ranks == up.num_ranks &&
               gate.num_ranks * gate.rows == s.inter,
           "moe::wgemm_gate_up: gate/up dim mismatch");

  const int r_count = gate.num_ranks;
  const int eff_in_stride = in_row_stride > 0 ? in_row_stride : s.hidden;
  const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
  H3_CHECK(tr == 32 || tr == 128, "moe::wgemm_gate_up: tile_rows must be 32 or 128");
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(s.top_k);
  H3_CHECK(pairs <= std::numeric_limits<int>::max(), "moe::wgemm_gate_up: tokens * top_k exceeds INT_MAX");
  const std::int64_t row_tiles_64 = (pairs + tr - 1) / tr + s.experts;
  H3_CHECK(row_tiles_64 <= std::numeric_limits<int>::max() &&
               (work.max_tiles == 0 || row_tiles_64 <= work.max_tiles),
           "moe::wgemm_gate_up: row_tiles exceeds capacity");
  const int row_tiles = static_cast<int>(row_tiles_64);
  const std::int64_t grid_x_64 = static_cast<std::int64_t>(h3::div_up(gate.rows, k_tn)) * row_tiles_64;
  H3_CHECK(grid_x_64 <= std::numeric_limits<int>::max(), "moe::wgemm_gate_up: grid_x exceeds INT_MAX");
  const unsigned grid_x = static_cast<unsigned>(grid_x_64);
  const unsigned grid_y = static_cast<unsigned>(r_count);
  H3_CHECK(grid_y <= 65535u, "moe::wgemm_gate_up: grid.y exceeds 65535");
  const std::size_t x_bytes =
      (static_cast<std::size_t>(tokens - 1) * static_cast<std::size_t>(eff_in_stride) +
       static_cast<std::size_t>(s.hidden)) *
      sizeof(__nv_bfloat16);
  const std::size_t out_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  H3_CHECK(!h3::overlaps(act, out_bytes, x, x_bytes), "moe::wgemm_gate_up: act overlaps x");

  if (s.fmt == Format::bf16) {
    H3_CHECK((gate.cols & 7) == 0 && (eff_in_stride & 7) == 0,
             "moe::wgemm_gate_up: bf16 cols and in_row_stride must be multiples of 8");
    H3_CHECK((reinterpret_cast<std::uintptr_t>(gate.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(up.weights) & 15u) == 0u &&
                 (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u,
             "moe::wgemm_gate_up: bf16 weights and input must be 16-byte aligned");
    const Bf16Args g{static_cast<const __nv_bfloat16*>(gate.weights),
                     static_cast<const __nv_bfloat16*>(up.weights),
                     x,
                     act,
                     work,
                     gate.rows,
                     gate.cols,
                     eff_in_stride,
                     r_count};
    constexpr int k_smem = 2 * (32 * k_bf16_bk * 2 + 2 * k_tn * k_bf16_bk * 2);
    configure_smem<bf16_gate_up_kernel>(k_smem);
    bf16_gate_up_kernel<<<dim3(grid_x, grid_y), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
    return;
  }

  const int total_pairs = static_cast<int>(pairs);
  if (s.fmt == Format::int8) {
    int pcols_g = 0, gs_g = 0, pcols_u = 0, gs_u = 0;
    validate_int8_weight(gate, tag, pcols_g, gs_g);
    validate_int8_weight(up, tag, pcols_u, gs_u);
    H3_CHECK(pcols_g == pcols_u && gs_g == gs_u, "moe::wgemm_gate_up: int8 gate/up padded_cols or group_size mismatch");
    H3_CHECK(workspace != nullptr && (reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u,
             "moe::wgemm_gate_up: int8 workspace must be non-null and 16-byte aligned");
    const bool shared_a = (up.inv_smooth == gate.inv_smooth) || (up.inv_smooth == nullptr);
    const int groups = gs_g > 0 ? (pcols_g / gs_g) : 1;
    const std::size_t q_bytes =
        h3::round_up(static_cast<std::size_t>(pairs) * static_cast<std::size_t>(pcols_g), k_workspace_align_bytes);
    const std::size_t s_bytes =
        h3::round_up(static_cast<std::size_t>(pairs) * static_cast<std::size_t>(groups) * sizeof(float),
                     k_workspace_align_bytes);
    const std::size_t single_ws = q_bytes + s_bytes;
    const std::size_t ws_bytes = shared_a ? single_ws : (2u * single_ws);
    H3_CHECK(!h3::overlaps(workspace, ws_bytes, x, x_bytes) && !h3::overlaps(workspace, ws_bytes, act, out_bytes),
             "moe::wgemm_gate_up: int8 workspace overlaps x or act");

    auto* q_ag = static_cast<std::int8_t*>(workspace);
    auto* s_ag = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + q_bytes);
    launch_int8_quantize<true>(x, gate.inv_smooth, work, q_ag, s_ag, total_pairs, gate.cols, pcols_g, eff_in_stride,
                               row_tiles, 1, r_count, false, gs_g, stream);
    std::int8_t* q_au = q_ag;
    float* s_au = s_ag;
    if (!shared_a) {
      auto* ws2 = static_cast<std::uint8_t*>(workspace) + single_ws;
      q_au = reinterpret_cast<std::int8_t*>(ws2);
      s_au = reinterpret_cast<float*>(ws2 + q_bytes);
      launch_int8_quantize<true>(x, up.inv_smooth, work, q_au, s_au, total_pairs, up.cols, pcols_g, eff_in_stride,
                                 row_tiles, 1, r_count, false, gs_g, stream);
    }

    const Int8Args g{static_cast<const std::int8_t*>(gate.weights),
                     gate.channel_scale,
                     static_cast<const std::int8_t*>(up.weights),
                     up.channel_scale,
                     q_ag,
                     s_ag,
                     q_au,
                     s_au,
                     act,
                     work,
                     total_pairs,
                     gate.rows,
                     pcols_g,
                     r_count};
    auto run_k = [&](auto gs_c) {
      constexpr int k_gs = std::decay_t<decltype(gs_c)>::value;
      dispatch_bool(shared_a, [&](auto sh_c) {
        constexpr bool k_sh = std::decay_t<decltype(sh_c)>::value;
        constexpr int k_smem = 2 * ((k_sh ? 1 : 2) * 32 * k_i8_bk + 2 * k_tn * k_i8_bk);
        configure_smem<int8_gate_up_kernel<k_gs, k_sh>>(k_smem);
        int8_gate_up_kernel<k_gs, k_sh><<<dim3(grid_x, grid_y), k_nt, k_smem, stream>>>(g);
        CUDA_CHECK(cudaGetLastError());
      });
    };
    if (gs_g == 0) run_k(std::integral_constant<int, 0>{});
    else if (gs_g == 64) run_k(std::integral_constant<int, 64>{});
    else run_k(std::integral_constant<int, 128>{});
    return;
  }

  const int padded_cols = gate.padded_cols > 0 ? gate.padded_cols : h3::round_up(gate.cols, 128);
  const int up_padded = up.padded_cols > 0 ? up.padded_cols : h3::round_up(up.cols, 128);
  H3_CHECK(padded_cols == up_padded && padded_cols >= gate.cols && (padded_cols % 128) == 0,
           "moe::wgemm_gate_up: signmag padded_cols mismatch or invalid");
  H3_CHECK(workspace != nullptr && gate.group_scale != nullptr && gate.channel_scale != nullptr &&
               gate.inv_smooth != nullptr && up.group_scale != nullptr && up.channel_scale != nullptr,
           "moe::wgemm_gate_up: signmag null workspace or scale pointer");
  H3_CHECK((reinterpret_cast<std::uintptr_t>(gate.weights) & 15u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(up.weights) & 15u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(gate.group_scale) & 7u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(up.group_scale) & 7u) == 0u &&
               (reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u,
           "moe::wgemm_gate_up: signmag unaligned pointer");

  const bool shared_a = (up.inv_smooth == nullptr) || (up.inv_smooth == gate.inv_smooth);
  const std::size_t single_ws =
      linear::w4a8_signmag::workspace_bytes(static_cast<std::size_t>(pairs), gate.cols, padded_cols, r_count, false);
  const std::size_t ws_bytes = shared_a ? single_ws : (2u * single_ws);
  H3_CHECK(!h3::overlaps(workspace, ws_bytes, x, x_bytes) && !h3::overlaps(workspace, ws_bytes, act, out_bytes),
           "moe::wgemm_gate_up: signmag workspace overlaps x or act");

  const std::size_t q_bytes = linear::w4a8_signmag::signmag_q_bytes(static_cast<std::size_t>(pairs), padded_cols, 1);
  auto* q_ag = static_cast<std::int8_t*>(workspace);
  auto* s_ag = reinterpret_cast<float*>(static_cast<std::uint8_t*>(workspace) + q_bytes);
  const dim3 q_grid(static_cast<unsigned>(row_tiles), 1u);
  quantize_grouped_tile_kernel<true, 0><<<q_grid, 256, 0, stream>>>(
      x, gate.inv_smooth, work, q_ag, s_ag, total_pairs, gate.cols, padded_cols, eff_in_stride, r_count, false);
  CUDA_CHECK(cudaGetLastError());

  std::int8_t* q_au = q_ag;
  float* s_au = s_ag;
  if (!shared_a) {
    auto* ws2 = static_cast<std::uint8_t*>(workspace) + single_ws;
    q_au = reinterpret_cast<std::int8_t*>(ws2);
    s_au = reinterpret_cast<float*>(ws2 + q_bytes);
    quantize_grouped_tile_kernel<true, 0><<<q_grid, 256, 0, stream>>>(
        x, up.inv_smooth, work, q_au, s_au, total_pairs, up.cols, padded_cols, eff_in_stride, r_count, false);
    CUDA_CHECK(cudaGetLastError());
  }

  const SignMagArgs g{static_cast<const std::uint8_t*>(gate.weights),
                      gate.group_scale,
                      gate.channel_scale,
                      static_cast<const std::uint8_t*>(up.weights),
                      up.group_scale,
                      up.channel_scale,
                      q_ag,
                      s_ag,
                      q_au,
                      s_au,
                      act,
                      work,
                      total_pairs,
                      gate.rows,
                      padded_cols,
                      r_count};
  dispatch_bool(shared_a, [&](auto sh_c) {
    constexpr bool k_sh = std::decay_t<decltype(sh_c)>::value;
    constexpr int k_smem = 2 * ((k_sh ? 1 : 2) * 32 * k_sm_bk + 2 * k_tn * k_sm_wstride);
    configure_smem<signmag_gate_up_kernel<k_sh>>(k_smem);
    signmag_gate_up_kernel<k_sh><<<dim3(grid_x, grid_y), k_nt, k_smem, stream>>>(g);
    CUDA_CHECK(cudaGetLastError());
  });
}

void wgemm_down(const ExpertWeight& weight, const __nv_bfloat16* act, int tokens, const RouteWork& work,
                __nv_bfloat16* down, void* workspace, cudaStream_t stream) {
  run_grouped<GemmDir::down>(weight, act, tokens, work, down, workspace, stream, 0, "moe::wgemm_down");
}

}
