#include "kernels/attn/common/fp4_ptx.cuh"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace h3::attn::spark {
namespace {

namespace ptx = h3::attn::ptx;
namespace fp4 = h3::attn::fp4;

constexpr int k_gather_warps = 8;
constexpr int k_gather_threads = k_gather_warps * 32;
constexpr int k_exact_warps = tile / 16;
constexpr int k_exact_threads = k_exact_warps * 32;
constexpr int k_out_tiles = head_dim / 8;
constexpr int k_tile_slot_bytes = tile * head_dim;
constexpr int k_k_bytes = tile * fp4::k_row_bytes;
constexpr int k_ks_off = k_k_bytes;
constexpr int k_ks2_off = k_k_bytes + 2 * tile * 4;
constexpr int k_v4_bytes = head_dim * fp4::k_vt_row_bytes;
constexpr int k_vsf_off = k_v4_bytes;
constexpr int k_vt8_stride = tile / 4 + 1;
constexpr int k_vt4_stride = tile / 8 + 1;
constexpr int k_sample_target = 32;

template <Fp4PvMode PvMode>
struct SparkFp4Traits;

template <>
struct SparkFp4Traits<Fp4PvMode::fp8> {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr int vs_bytes = 0;
  static constexpr bool has_v_sf = false;
  static constexpr float slack = 0.75f;
  static constexpr float shift = 7.0f;

  __device__ __forceinline__ static int map_slot(int key) { return slot_of(key); }
  __device__ __forceinline__ static int unmap_slot(int slot) { return key_of(slot); }
  __device__ __forceinline__ static std::uint32_t v_dst(int tid) { return ptx::swizzle64(tid >> 2, tid & 3); }
};

template <>
struct SparkFp4Traits<Fp4PvMode::fp4> {
  static constexpr int v_bytes = k_v4_bytes;
  static constexpr int vs_bytes = head_dim * 4;
  static constexpr bool has_v_sf = true;
  static constexpr float slack = 0.75f;
  static constexpr float shift = 10.0f;

  __device__ __forceinline__ static int map_slot(int key) { return fp4::slot_fp4(key); }
  __device__ __forceinline__ static int unmap_slot(int slot) { return fp4::slot_fp4(slot); }
  __device__ __forceinline__ static std::uint32_t v_dst(int tid) { return fp4::swizzle32(tid >> 1, tid & 1); }
};

template <bool IsQkv, Fp4PvMode PvMode>
__global__ void __launch_bounds__(k_gather_threads, 4)
    quantize_q_fp4_spark_kernel(const Source src, Buffers b, const std::int32_t* query_perm,
                                const std::int32_t* order, int rows, int queries, int tiles, int padded,
                                int video_tokens, int k_stride) {
  __shared__ __align__(16) __nv_bfloat16 staged[tile * head_dim];
  __shared__ float v_red[4][head_dim];
  __shared__ __align__(16) float scratch[head_dim];
  h3::kernels::pdl_wait();

  const int h = blockIdx.x, qb = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = qb * tile, len = min(tile, rows - t0);
  const bool do_k = (k_stride <= 1) || (qb % k_stride == 0);

  float vtop[4] = {0.f, 0.f, 0.f, 0.f};
  float vsum[4] = {0.f, 0.f, 0.f, 0.f};
  float ksum[4] = {0.f, 0.f, 0.f, 0.f};
  for (int t = warp; t < len; t += k_gather_warps) {
    const int e = map_row(t0 + t, query_perm, order, rows, video_tokens, h);
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 packed = make_uint2(0u, 0u);
    if constexpr (IsQkv) {
      if (e < queries) load_head_row(src.q, src.q_norm, src, e, h, lane, x);
      packed = pack_bf16x4(x);
      unpack_bf16x4(packed, x);
    } else {
      if (e < queries) {
        packed = *reinterpret_cast<const uint2*>(src.q + std::size_t(e) * src.row_stride + h * src.head_stride +
                                                 4 * lane);
        unpack_bf16x4(packed, x);
      }
    }
    *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = packed;

    rotate(x, lane);
    const float amax = warp_absmax4(x);
    const float s2 = amax > 0.f ? fmaxf(amax / fp4::k_s2_denom, 1e-12f) : 0.f;
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = fp4::quantize_row_128(x, s2, sf0, sf1);
    const std::size_t dst_row = std::size_t(h) * rows + (t0 + t);
    auto* q_row = reinterpret_cast<std::uint8_t*>(b.q) + dst_row * head_dim;
    fp4::store_row_64(q_row, q4, lane);
    if (lane == 0) {
      *reinterpret_cast<uint2*>(q_row + fp4::k_row_bytes) = make_uint2(sf0, sf1);
      b.q_scale[dst_row] = s2;
    }

    float v[4];
    unpack_bf16x4(
        l2::load_u32x2_cs(src.v + std::size_t(t0 + t) * kv_stride_of(src) + h * src.head_stride + 4 * lane),
        v);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      vtop[c] = fmaxf(vtop[c], fabsf(v[c]));
      if constexpr (PvMode == Fp4PvMode::fp4) vsum[c] += v[c];
    }

    if (do_k) {
      float kx[4];
      if constexpr (IsQkv) {
        load_head_row(src.k, src.k_norm, src, e, h, lane, kx);
        unpack_bf16x4(pack_bf16x4(kx), kx);
      } else {
        unpack_bf16x4(
            *reinterpret_cast<const uint2*>(src.k + std::size_t(e) * kv_stride_of(src) + h * src.head_stride + 4 * lane),
            kx);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) ksum[c] += kx[c];
    }
  }

  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_red[warp][4 * lane + c] = vtop[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_red[warp - 4][4 * lane + c] = fmaxf(v_red[warp - 4][4 * lane + c], vtop[c]);
  }
  __syncthreads();
  if (tid < head_dim) {
    const float peak = fmaxf(fmaxf(v_red[0][tid], v_red[1][tid]), fmaxf(v_red[2][tid], v_red[3][tid]));
    if (peak > b.v_scale[h * head_dim + tid])
      atomicMax(reinterpret_cast<unsigned int*>(&b.v_scale[h * head_dim + tid]), __float_as_uint(peak));
  }

  if constexpr (PvMode == Fp4PvMode::fp4) {
    __syncthreads();
    if (warp < 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) v_red[warp][4 * lane + c] = vsum[c];
    }
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) v_red[warp - 4][4 * lane + c] += vsum[c];
    }
    __syncthreads();
    if (tid < head_dim) {
      const float sum = v_red[0][tid] + v_red[1][tid] + v_red[2][tid] + v_red[3][tid];
      reinterpret_cast<float*>(b.k_scale)[(std::size_t(h) * tiles + qb) * head_dim + tid] = sum;
    }
  }

  if (do_k) reduce_warp8_to_pool(v_red, ksum, warp, lane, tid, len, h, qb, k_stride, padded, b.pool_mean);

  store_tile_centroid(staged, scratch, len, tid, h, qb, tiles, padded, b);
  h3::kernels::pdl_launch_dependents();
}

template <Fp4PvMode PvMode>
__global__ void __launch_bounds__(head_dim)
    reduce_stats_fp4_spark_kernel(Buffers b, int rows, int tiles, int video_tokens, int padded, int n_samples,
                                  bool center_v) {
  h3::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  for (int s = 0; s < n_samples; ++s) ksum += b.pool_mean[(std::size_t(h) * padded + s) * head_dim + d];
  b.k_mean[h * head_dim + d] = ksum / static_cast<float>(n_samples);

  const float vpeak = b.v_scale[h * head_dim + d];
  if constexpr (PvMode == Fp4PvMode::fp4) {
    float vsum = 0.f;
    if (center_v) {
      const auto* v_tile_sums = reinterpret_cast<const float*>(b.k_scale);
      for (int t = 0; t < tiles; ++t) vsum += v_tile_sums[(std::size_t(h) * tiles + t) * head_dim + d];
    }
    b.v_scale[h * head_dim + d] =
        vpeak > 0.f ? fmaxf((vpeak * (center_v ? 2.0f : 1.0f)) / fp4::k_s2_denom, 1e-12f) : 1.f;
    b.pool_mean[(std::size_t(h) * padded) * head_dim + d] = (center_v && rows > 0) ? vsum / float(rows) : 0.f;
  } else {
    b.v_scale[h * head_dim + d] = fmaxf(vpeak / 127.0f, 1e-8f);
  }

  reduce_anchor(b.centroid_mean, b.anchor, h, d, video_tokens, padded);
  zero_pool_pad(b, h, d, tiles, padded);
  h3::kernels::pdl_launch_dependents();
}

template <bool IsQkv>
__global__ void __launch_bounds__(256)
    compute_eff_sink_fp4_spark_kernel(const Source src, const float* __restrict__ k_mean,
                                      const float* __restrict__ attn_sinks, float* __restrict__ eff_sink,
                                      const std::int32_t* query_perm, const std::int32_t* order, int rows, int queries,
                                      int video_tokens) {
  const int h = int(blockIdx.y);
  const int r = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
  const int lane = int(threadIdx.x) & 31;
  if (r >= rows) return;
  const int e = map_row(r, query_perm, order, rows, video_tokens, h);
  float x[4] = {0.f, 0.f, 0.f, 0.f};
  if constexpr (IsQkv) {
    if (e < queries) load_head_row(src.q, src.q_norm, src, e, h, lane, x);
    unpack_bf16x4(pack_bf16x4(x), x);
  } else {
    if (e < queries) {
      unpack_bf16x4(*reinterpret_cast<const uint2*>(src.q + std::size_t(e) * src.row_stride + h * src.head_stride +
                                                    4 * lane),
                    x);
    }
  }
  const float4 km = *reinterpret_cast<const float4*>(k_mean + std::size_t(h) * head_dim + 4 * lane);
  float dot = x[0] * km.x + x[1] * km.y + x[2] * km.z + x[3] * km.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
  if (lane == 0) eff_sink[std::size_t(h) * rows + r] = attn_sinks[h] * 1.4426950408889634f - dot * k_scale_log2;
}

template <bool IsQkv, Fp4PvMode PvMode>
__global__ void __launch_bounds__(k_gather_threads, 3)
    summarize_kv_fp4_spark_kernel(const Source src, Buffers b, const std::int32_t* key_perm, const std::int32_t* order,
                                  int rows, int tiles, int padded, int video_tokens) {
  using T = SparkFp4Traits<PvMode>;
  __shared__ __align__(16) union {
    __nv_bfloat16 bf16[tile * head_dim];
    std::uint32_t vt8[head_dim * k_vt8_stride];
    std::uint32_t vt4[head_dim * k_vt4_stride];
  } smem;
  __shared__ float scores[tile];
  __shared__ int e_row[tile];
  __shared__ float k_mean_s[head_dim];
  __shared__ float anchor_s[head_dim];
  __shared__ float reduce[2 * head_dim];
  __shared__ float warp_max[k_gather_warps];
  __shared__ float smax, sden, slm;
  h3::kernels::pdl_wait();

  const int h = blockIdx.x, kb = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = kb * tile, len = min(tile, rows - t0);
  const int ch = tid & (head_dim - 1), half_t = tid >> 7;

  float km_d = 0.f, a_d = 0.f;
  const float vs_ch = b.v_scale[h * head_dim + ch];
  const float vm_ch = (PvMode == Fp4PvMode::fp4) ? b.pool_mean[(std::size_t(h) * padded) * head_dim + ch] : 0.f;
  if (!half_t) {
    km_d = b.k_mean[h * head_dim + ch];
    a_d = b.anchor[h * head_dim + ch];
    k_mean_s[ch] = km_d;
    anchor_s[ch] = a_d;
  }
  __syncthreads();

  for (int s = warp; s < len; s += k_gather_warps) {
    const int e = map_row(t0 + s, key_perm, order, rows, video_tokens, h);
    if (lane == 0) e_row[s] = e;
    uint2 packed;
    if constexpr (IsQkv) {
      float x[4];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      packed = pack_bf16x4(x);
    } else {
      packed =
          *reinterpret_cast<const uint2*>(src.k + std::size_t(e) * kv_stride_of(src) + h * src.head_stride + 4 * lane);
    }
    *reinterpret_cast<uint2*>(smem.bf16 + s * head_dim + 4 * lane) = packed;
  }
  __syncthreads();

  float pm_acc = 0.f;
  __nv_bfloat16 sk_bf = __float2bfloat16(0.f);
  summarize_tile_keys<k_gather_warps, true>(smem.bf16, anchor_s, scores, reduce, smax, sden, slm, len, tid, warp, lane,
                                            a_d, sk_bf, pm_acc);

  const float pscale = quantize_row_s8_128(
      pm_acc / static_cast<float>(len) - km_d, reduce, tid, 1e-12f,
      b.pool_k + (std::size_t(h) * padded + kb) * head_dim);
  if (tid == 0) b.pool_scale[std::size_t(h) * padded + kb] = pscale;
  __syncthreads();

  if (tid < head_dim) {
    b.centroid_mean[(std::size_t(h) * padded + kb) * head_dim + tid] = __bfloat162float(sk_bf) - km_d;
  }
  if (tid == 0) {
    const int physical = (kb / tile) * tile + T::map_slot(kb % tile);
    b.summary_scale[std::size_t(h) * padded + physical] = make_float2(0.f, slm);
  }
  __syncthreads();

  float r_k[tile / k_gather_warps][4];
  float wmax = 0.f;
#pragma unroll
  for (int it = 0; it < tile / k_gather_warps; ++it) {
    const int s = warp + it * k_gather_warps;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (s < len) {
      unpack_bf16x4(*reinterpret_cast<const uint2*>(smem.bf16 + s * head_dim + 4 * lane), x);
#pragma unroll
      for (int c = 0; c < 4; ++c) x[c] -= k_mean_s[4 * lane + c];
      rotate(x, lane);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      r_k[it][c] = x[c];
      wmax = fmaxf(wmax, fabsf(x[c]));
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) warp_max[warp] = wmax;
  __syncthreads();

  float tile_max = 0.f;
#pragma unroll
  for (int w = 0; w < k_gather_warps; ++w) tile_max = fmaxf(tile_max, warp_max[w]);
  const float k_s2 = tile_max > 0.f ? fmaxf(tile_max / fp4::k_s2_denom, 1e-12f) : 0.f;

  auto* k_tile = reinterpret_cast<std::uint8_t*>(b.k) + (std::size_t(h) * tiles + kb) * k_tile_slot_bytes;
  auto* ks_tile = reinterpret_cast<std::uint32_t*>(k_tile + k_ks_off);
  if (tid == 0) *reinterpret_cast<float*>(k_tile + k_ks2_off) = k_s2;

#pragma unroll
  for (int it = 0; it < tile / k_gather_warps; ++it) {
    const int s = warp + it * k_gather_warps;
    const int slot = T::map_slot(s);
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = (s < len) ? fp4::quantize_row_128(r_k[it], k_s2, sf0, sf1) : 0u;
    fp4::store_row_64(k_tile + slot * fp4::k_row_bytes, q4, lane);
    if (lane == 0) {
      ks_tile[slot] = (s < len) ? sf0 : 0u;
      ks_tile[tile + slot] = (s < len) ? sf1 : 0u;
    }
  }
  __syncthreads();

  for (int i = warp; i < len; i += k_gather_warps) {
    const int e = e_row[i];
    *reinterpret_cast<uint2*>(smem.bf16 + i * head_dim + 4 * lane) =
        l2::load_u32x2_cs(src.v + std::size_t(e) * kv_stride_of(src) + h * src.head_stride + 4 * lane);
  }
  __syncthreads();

  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  if constexpr (PvMode == Fp4PvMode::fp8) {
    const float inv_vs_ch = 1.f / vs_ch;
    constexpr int half_g = tile / 8;
    std::uint32_t vq[half_g];
    float sv = 0.f;
#pragma unroll
    for (int g = 0; g < half_g; ++g) {
      std::uint32_t word = 0u;
      const int i_base = (half_t * half_g + g) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = i_base + j;
        if (i < len) {
          const float vf = __bfloat162float(smem.bf16[i * head_dim + ch]);
          sv = fmaf(scores[i], vf, sv);
          const std::uint32_t q = static_cast<std::uint32_t>(static_cast<std::uint8_t>(to_int8(vf, inv_vs_ch)));
          word |= q << (j * 8);
        }
      }
      vq[g] = s8x4_to_e4m3x4(word);
    }
    if (half_t) reduce[ch] = sv;
    __syncthreads();
    if (!half_t) {
      const float sv_tot = (sv + reduce[ch]) / sden;
      const __nv_bfloat16 sv_bf = __float2bfloat16(sv_tot);
      const std::int8_t sv_q = s8_to_e4m3(to_int8(__bfloat162float(sv_bf), inv_vs_ch));
      std::int8_t* sv_row = b.summary_v + ((std::size_t(h) * (padded / tile) + (kb / tile)) * head_dim + ch) * tile;
      sv_row[kb % tile] = sv_q;
      if (kb == tiles - 1) {
        const int rem = tiles % tile;
        if (rem != 0) {
          for (int col = rem; col < tile; ++col) sv_row[col] = 0;
        }
      }
    }
#pragma unroll
    for (int g = 0; g < half_g; ++g) smem.vt8[ch * k_vt8_stride + half_t * half_g + g] = vq[g];
    __syncthreads();
    std::int8_t* v_dst = b.v_t + (std::size_t(h) * tiles + kb) * k_tile_slot_bytes;
    const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int c_out = rep * 64 + c_sub;
      const std::uint32_t* p = smem.vt8 + c_out * k_vt8_stride + q4 * 4;
      l2::st16<l2::Evict::first>(v_dst + c_out * tile + q4 * 16, make_uint4(p[0], p[1], p[2], p[3]), pol);
    }
  } else {
    std::uint32_t vq[4];
    auto* v_tile = reinterpret_cast<std::uint8_t*>(b.v_t) + (std::size_t(h) * tiles + kb) * k_tile_slot_bytes;
    auto* vsf_tile = reinterpret_cast<std::uint32_t*>(v_tile + k_vsf_off);
    const float inv_vs2 = vs_ch > 0.f ? fp4::rcp_approx(fp4::k_e2m1_max * vs_ch) : 0.f;
    float sv = 0.f;
    std::uint32_t sf_half = 0u;
#pragma unroll
    for (int b_loc = 0; b_loc < 2; ++b_loc) {
      const int blk = half_t * 2 + b_loc;
      float vf[16];
      float bmax = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int i = blk * 16 + j;
        float val = 0.f;
        if (i < len) {
          const float raw = __bfloat162float(smem.bf16[i * head_dim + ch]);
          sv = fmaf(scores[i], raw, sv);
          val = raw - vm_ch;
        }
        vf[j] = val;
        bmax = fmaxf(bmax, fabsf(val));
      }
      const std::uint8_t sf = fp4::encode_ue4m3(bmax * inv_vs2);
      const float eff = fp4::decode_ue4m3(sf) * vs_ch;
      const float inv = eff > 0.f ? fp4::rcp_approx(eff) : 0.f;
      vq[2 * b_loc] = fp4::pack_e2m1x8(vf[0] * inv, vf[1] * inv, vf[2] * inv, vf[3] * inv, vf[4] * inv, vf[5] * inv,
                                       vf[6] * inv, vf[7] * inv);
      vq[2 * b_loc + 1] = fp4::pack_e2m1x8(vf[8] * inv, vf[9] * inv, vf[10] * inv, vf[11] * inv, vf[12] * inv,
                                           vf[13] * inv, vf[14] * inv, vf[15] * inv);
      sf_half |= std::uint32_t(sf) << (b_loc * 8);
    }
    if (half_t) {
      reduce[ch] = sv;
      reinterpret_cast<std::uint32_t*>(reduce + head_dim)[ch] = sf_half;
    }
    __syncthreads();
    if (!half_t) {
      vsf_tile[ch] = sf_half | (reinterpret_cast<std::uint32_t*>(reduce + head_dim)[ch] << 16);
      const float sv_tot = (sv + reduce[ch]) / sden;
      // Aliasing invariant: b.k_scale doubles as summary V storage (requires >= heads * tiles * 512 B).
      reinterpret_cast<float*>(b.k_scale)[(std::size_t(h) * tiles + kb) * head_dim + ch] =
          __bfloat162float(__float2bfloat16(sv_tot)) - vm_ch;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) smem.vt4[ch * k_vt4_stride + half_t * 4 + g] = vq[g];
    __syncthreads();
    const int c_out = tid >> 1, half = tid & 1;
    const std::uint32_t* p = smem.vt4 + c_out * k_vt4_stride + half * 4;
    l2::st16<l2::Evict::first>(v_tile + c_out * fp4::k_vt_row_bytes + half * 16, make_uint4(p[0], p[1], p[2], p[3]),
                               pol);
  }
  h3::kernels::pdl_launch_dependents();
}

template <Fp4PvMode PvMode>
__global__ void __launch_bounds__(k_gather_threads)
    quantize_summary_group_fp4_kernel(Buffers b, int tiles, int padded) {
  using T = SparkFp4Traits<PvMode>;
  __shared__ __align__(16) union {
    float kf[tile * head_dim];
    std::uint32_t vt4[head_dim * k_vt4_stride];
  } smem;
  __shared__ float warp_max[k_gather_warps];

  const int g = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int groups = padded / tile;
  const int base_kb = g * tile, len = min(tile, tiles - base_kb);

  float wmax = 0.f;
  for (int i = warp; i < tile; i += k_gather_warps) {
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (i < len) {
      const float4 f = *reinterpret_cast<const float4*>(
          b.centroid_mean + (std::size_t(h) * padded + base_kb + i) * head_dim + 4 * lane);
      x[0] = f.x, x[1] = f.y, x[2] = f.z, x[3] = f.w;
      rotate(x, lane);
    }
    *reinterpret_cast<float4*>(smem.kf + i * head_dim + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
    wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) warp_max[warp] = wmax;
  __syncthreads();

  float gmax = 0.f;
#pragma unroll
  for (int w = 0; w < k_gather_warps; ++w) gmax = fmaxf(gmax, warp_max[w]);
  const float k_s2 = gmax > 0.f ? fmaxf(gmax / fp4::k_s2_denom, 1e-12f) : 0.f;

  auto* sk_tile = reinterpret_cast<std::uint8_t*>(b.summary_k) + (std::size_t(h) * groups + g) * k_tile_slot_bytes;
  auto* sks_tile = reinterpret_cast<std::uint32_t*>(sk_tile + k_ks_off);
  if (tid == 0) *reinterpret_cast<float*>(sk_tile + k_ks2_off) = k_s2;

  for (int i = warp; i < tile; i += k_gather_warps) {
    const int slot = T::map_slot(i);
    const float4 xf = *reinterpret_cast<const float4*>(smem.kf + i * head_dim + 4 * lane);
    const float x[4] = {xf.x, xf.y, xf.z, xf.w};
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = (i < len) ? fp4::quantize_row_128(x, k_s2, sf0, sf1) : 0u;
    fp4::store_row_64(sk_tile + slot * fp4::k_row_bytes, q4, lane);
    if (lane == 0) {
      sks_tile[slot] = (i < len) ? sf0 : 0u;
      sks_tile[tile + slot] = (i < len) ? sf1 : 0u;
    }
  }

  if constexpr (PvMode == Fp4PvMode::fp4) {
    __syncthreads();
    const auto* sv_src = reinterpret_cast<const float*>(b.k_scale);
    for (int i = warp; i < tile; i += k_gather_warps) {
      float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
      if (i < len) {
        f = *reinterpret_cast<const float4*>(sv_src + (std::size_t(h) * tiles + base_kb + i) * head_dim + 4 * lane);
      }
      *reinterpret_cast<float4*>(smem.kf + i * head_dim + 4 * lane) = f;
    }
    __syncthreads();
    std::uint32_t vq[8];
    auto* sv_tile = reinterpret_cast<std::uint8_t*>(b.summary_v) + (std::size_t(h) * groups + g) * k_tile_slot_bytes;
    auto* svsf_tile = reinterpret_cast<std::uint32_t*>(sv_tile + k_vsf_off);
    if (tid < head_dim) {
      const float vs_d = b.v_scale[h * head_dim + tid];
      const float inv_vs2 = vs_d > 0.f ? (1.f / (fp4::k_e2m1_max * vs_d)) : 0.f;
      std::uint32_t sf_pack = 0u;
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        float vf[16];
        float bmax = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int i = blk * 16 + j;
          const float val = i < len ? smem.kf[i * head_dim + tid] : 0.f;
          vf[j] = val;
          bmax = fmaxf(bmax, fabsf(val));
        }
        const std::uint8_t sf = fp4::encode_ue4m3(bmax * inv_vs2);
        const float eff = fp4::decode_ue4m3(sf) * vs_d;
        const float inv = eff > 0.f ? (1.f / eff) : 0.f;
        vq[2 * blk] = fp4::pack_e2m1x8(vf[0] * inv, vf[1] * inv, vf[2] * inv, vf[3] * inv, vf[4] * inv, vf[5] * inv,
                                       vf[6] * inv, vf[7] * inv);
        vq[2 * blk + 1] = fp4::pack_e2m1x8(vf[8] * inv, vf[9] * inv, vf[10] * inv, vf[11] * inv, vf[12] * inv,
                                           vf[13] * inv, vf[14] * inv, vf[15] * inv);
        sf_pack |= std::uint32_t(sf) << (blk * 8);
      }
      svsf_tile[tid] = sf_pack;
    }
    __syncthreads();
    if (tid < head_dim) {
#pragma unroll
      for (int q = 0; q < 8; ++q) smem.vt4[tid * k_vt4_stride + q] = vq[q];
    }
    __syncthreads();
    const int ch = tid >> 1, half = tid & 1;
    const std::uint32_t* p = smem.vt4 + ch * k_vt4_stride + half * 4;
    *reinterpret_cast<uint4*>(sv_tile + ch * fp4::k_vt_row_bytes + half * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

struct ExactFp4Params {
  const std::uint8_t* q;
  const float* q_scale;
  const std::uint8_t* k;
  const std::uint8_t* v_t;
  const float* v_scale;
  const float* v_mean;
  const std::uint16_t* keys;
  const std::int32_t* key_count;
  const std::uint8_t* summary_k;
  const float2* summary_scale;
  const std::uint8_t* summary_v;
  const std::uint32_t* unrouted;
  const std::int32_t* query_permutation;
  const std::int32_t* order;
  const float* eff_sink;
  __nv_bfloat16* out;
  int video_tokens, queries, rows, heads, out_heads, tiles, padded, sink_first;
  float pv_tau;
};

__device__ __forceinline__ void load_q_fp4_frags(const ExactFp4Params& pm, int h, int q_row_warp0, int lane,
                                                 std::uint8_t* q_smem, std::uint32_t (&qa)[2][4],
                                                 std::uint32_t (&sfa)[2], float (&qsc)[2]) {
  const int gid = lane >> 2;
  auto* q_sf0 = reinterpret_cast<std::uint32_t*>(q_smem + 16 * fp4::k_row_bytes);
  auto* q_sf1 = q_sf0 + 16;
  for (int i = 0; i < 16; ++i) {
    const int r = min(q_row_warp0 + i, pm.rows - 1);
    const std::uint8_t* row_p = pm.q + (std::size_t(h) * pm.rows + r) * head_dim;
    if ((lane & 1) == 0) {
      *reinterpret_cast<std::uint32_t*>(q_smem + ptx::swizzle64(i, lane >> 3) + 4 * ((lane >> 1) & 3)) =
          *reinterpret_cast<const std::uint32_t*>(row_p + 2 * lane);
    }
    if (lane == 0) {
      const uint2 sf2 = *reinterpret_cast<const uint2*>(row_p + fp4::k_row_bytes);
      q_sf0[i] = sf2.x;
      q_sf1[i] = sf2.y;
    }
  }
  __syncwarp();
  const std::uint32_t q_off0 = ptx::swizzle64(lane & 15, lane >> 4);
  ptx::ldsm4(qa[0], ptx::to_smem(q_smem) + q_off0);
  ptx::ldsm4(qa[1], ptx::to_smem(q_smem) + (q_off0 ^ 32u));
  const int sfa_l = fp4::sf_a_row(lane);
  sfa[0] = q_sf0[sfa_l];
  sfa[1] = q_sf1[sfa_l];
  const int r0 = min(q_row_warp0 + gid, pm.rows - 1);
  const int r1 = min(q_row_warp0 + gid + 8, pm.rows - 1);
  qsc[0] = pm.q_scale[std::size_t(h) * pm.rows + r0] * k_scale_log2;
  qsc[1] = pm.q_scale[std::size_t(h) * pm.rows + r1] * k_scale_log2;
}

__device__ __forceinline__ void tile_qk_fp4_scores(std::uint32_t sk_base, const std::uint32_t* ks0,
                                                   const std::uint32_t* ks1, const std::uint32_t (&qa)[2][4],
                                                   const std::uint32_t (&sfa)[2], int lane, float (&p)[8][4]) {
  const int sfb_l = fp4::sf_b_row(lane);
  const std::uint32_t k_off0 = ptx::swizzle64((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t kb0[4], kb1[4];
  ptx::ldsm4(kb0, sk_base + k_off0);
  ptx::ldsm4(kb1, sk_base + (k_off0 ^ 32u));
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int n0 = 2 * ni2, n1 = n0 + 1;
    p[n0][0] = p[n0][1] = p[n0][2] = p[n0][3] = 0.f;
    p[n1][0] = p[n1][1] = p[n1][2] = p[n1][3] = 0.f;
    const std::uint32_t sfb0_0 = ks0[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1_0 = ks0[ni2 * 16 + 8 + sfb_l];
    const std::uint32_t sfb0_1 = ks1[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1_1 = ks1[ni2 * 16 + 8 + sfb_l];
    fp4::mma_nvfp4(p[n0], qa[0], kb0[0], kb0[1], sfa[0], sfb0_0);
    fp4::mma_nvfp4(p[n1], qa[0], kb0[2], kb0[3], sfa[0], sfb1_0);
    fp4::mma_nvfp4(p[n0], qa[1], kb1[0], kb1[1], sfa[1], sfb0_1);
    fp4::mma_nvfp4(p[n1], qa[1], kb1[2], kb1[3], sfa[1], sfb1_1);
    if (ni2 + 1 < 4) {
      const std::uint32_t nxt = k_off0 + std::uint32_t((ni2 + 1) * 16 * fp4::k_row_bytes);
      ptx::ldsm4(kb0, sk_base + nxt);
      ptx::ldsm4(kb1, sk_base + (nxt ^ 32u));
    }
  }
}

template <bool IsGuarded>
__device__ __forceinline__ void tile_softmax_pv_fp4_mode(const float (&p)[8][4], const float (&q_eff)[2],
                                                         bool (&has)[2], std::uint32_t sv_base,
                                                         const std::uint32_t* vsf, int lane, float pv_tau,
                                                         float (&m_r)[2], float (&l_r)[2],
                                                         float (&o_acc)[k_out_tiles][4]) {
  using T = SparkFp4Traits<Fp4PvMode::fp4>;
  float b0_lo = fmaxf(fmaxf(fmaxf(p[0][0], p[0][1]), fmaxf(p[1][0], p[1][1])),
                      fmaxf(fmaxf(p[2][0], p[2][1]), fmaxf(p[3][0], p[3][1])));
  float b0_hi = fmaxf(fmaxf(fmaxf(p[4][0], p[4][1]), fmaxf(p[5][0], p[5][1])),
                      fmaxf(fmaxf(p[6][0], p[6][1]), fmaxf(p[7][0], p[7][1])));
  float b1_lo = fmaxf(fmaxf(fmaxf(p[0][2], p[0][3]), fmaxf(p[1][2], p[1][3])),
                      fmaxf(fmaxf(p[2][2], p[2][3]), fmaxf(p[3][2], p[3][3])));
  float b1_hi = fmaxf(fmaxf(fmaxf(p[4][2], p[4][3]), fmaxf(p[5][2], p[5][3])),
                      fmaxf(fmaxf(p[6][2], p[6][3]), fmaxf(p[7][2], p[7][3])));
  b0_lo = fmaxf(b0_lo, __shfl_xor_sync(0xffffffffu, b0_lo, 1));
  b0_hi = fmaxf(b0_hi, __shfl_xor_sync(0xffffffffu, b0_hi, 1));
  b1_lo = fmaxf(b1_lo, __shfl_xor_sync(0xffffffffu, b1_lo, 1));
  b1_hi = fmaxf(b1_hi, __shfl_xor_sync(0xffffffffu, b1_hi, 1));
  float bmax[2] = {fmaxf(b0_lo, b0_hi), fmaxf(b1_lo, b1_hi)};
  bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], 2)) * q_eff[0];
  bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], 2)) * q_eff[1];
  if constexpr (IsGuarded) {
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }
  const bool need0 = (!IsGuarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!IsGuarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  const bool up0 = (!IsGuarded || has[0]) && (bmax[0] > m_r[0] + T::slack);
  const bool up1 = (!IsGuarded || has[1]) && (bmax[1] > m_r[1] + T::slack);
  if (__any_sync(0xffffffffu, up0 || up1)) {
    const float a0 = up0 ? ptx::ex2(m_r[0] - bmax[0]) : 1.f;
    const float a1 = up1 ? ptx::ex2(m_r[1] - bmax[1]) : 1.f;
    m_r[0] = up0 ? bmax[0] : m_r[0];
    m_r[1] = up1 ? bmax[1] : m_r[1];
    l_r[0] *= a0;
    l_r[1] *= a1;
#pragma unroll
    for (int nt = 0; nt < k_out_tiles; ++nt) {
      o_acc[nt][0] *= a0, o_acc[nt][1] *= a0;
      o_acc[nt][2] *= a1, o_acc[nt][3] *= a1;
    }
  }

  const std::uint32_t v_off0 = fp4::swizzle32((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t vb[2][4];
  ptx::ldsm4(vb[0], sv_base + v_off0);

  const float ref0 = (IsGuarded && !has[0]) ? -3.0e38f : (T::shift - m_r[0]);
  const float ref1 = (IsGuarded && !has[1]) ? -3.0e38f : (T::shift - m_r[1]);
  const std::uint8_t sf0_lo = fp4::encode_ue4m3(ptx::ex2(fmaf(b0_lo, q_eff[0], ref0)) * (1.f / fp4::k_e2m1_max));
  const std::uint8_t sf0_hi = fp4::encode_ue4m3(ptx::ex2(fmaf(b0_hi, q_eff[0], ref0)) * (1.f / fp4::k_e2m1_max));
  const std::uint8_t sf1_lo = fp4::encode_ue4m3(ptx::ex2(fmaf(b1_lo, q_eff[1], ref1)) * (1.f / fp4::k_e2m1_max));
  const std::uint8_t sf1_hi = fp4::encode_ue4m3(ptx::ex2(fmaf(b1_hi, q_eff[1], ref1)) * (1.f / fp4::k_e2m1_max));

  const float inv0_lo = sf0_lo ? fp4::rcp_approx(fp4::decode_ue4m3(sf0_lo)) : 0.f;
  const float inv0_hi = sf0_hi ? fp4::rcp_approx(fp4::decode_ue4m3(sf0_hi)) : 0.f;
  const float inv1_lo = sf1_lo ? fp4::rcp_approx(fp4::decode_ue4m3(sf1_lo)) : 0.f;
  const float inv1_hi = sf1_hi ? fp4::rcp_approx(fp4::decode_ue4m3(sf1_hi)) : 0.f;

  auto exp_pack8 = [&](int n0, int e_off, float qe, float ref, float inv, float& sum_acc) -> std::uint32_t {
    const float e0 = ptx::ex2(fmaf(p[n0 + 0][e_off + 0], qe, ref));
    const float e1 = ptx::ex2(fmaf(p[n0 + 0][e_off + 1], qe, ref));
    const float e2 = ptx::ex2(fmaf(p[n0 + 1][e_off + 0], qe, ref));
    const float e3 = ptx::ex2(fmaf(p[n0 + 1][e_off + 1], qe, ref));
    const float e4 = ptx::ex2(fmaf(p[n0 + 2][e_off + 0], qe, ref));
    const float e5 = ptx::ex2(fmaf(p[n0 + 2][e_off + 1], qe, ref));
    const float e6 = ptx::ex2(fmaf(p[n0 + 3][e_off + 0], qe, ref));
    const float e7 = ptx::ex2(fmaf(p[n0 + 3][e_off + 1], qe, ref));
    sum_acc += (e0 + e1) + (e2 + e3) + (e4 + e5) + (e6 + e7);
    return fp4::pack_e2m1x8(e0 * inv, e1 * inv, e2 * inv, e3 * inv, e4 * inv, e5 * inv, e6 * inv, e7 * inv);
  };

  float sum0 = 0.f, sum1 = 0.f;
  std::uint32_t pa[4];
  pa[0] = exp_pack8(0, 0, q_eff[0], ref0, inv0_lo, sum0);
  pa[1] = exp_pack8(0, 2, q_eff[1], ref1, inv1_lo, sum1);
  pa[2] = exp_pack8(4, 0, q_eff[0], ref0, inv0_hi, sum0);
  pa[3] = exp_pack8(4, 2, q_eff[1], ref1, inv1_hi, sum1);
  l_r[0] += sum0;
  l_r[1] += sum1;

  fp4::accumulate_pv_fp4(pa, vb, sv_base, v_off0, vsf, sf0_lo, sf0_hi, sf1_lo, sf1_hi, lane, o_acc);
}

template <bool IsGuarded>
__device__ __forceinline__ void tile_softmax_pv_fp8_mode(const float (&p)[8][4], const float (&q_eff)[2],
                                                         float (&bmax)[2], bool (&has)[2], std::uint32_t sv_base,
                                                         int lane, float pv_tau, float (&m_r)[2], float (&l_r)[2],
                                                         std::uint32_t (&o16)[k_out_tiles][2]) {
  using T = SparkFp4Traits<Fp4PvMode::fp8>;
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    bmax[0] = fmaxf(bmax[0], __shfl_xor_sync(0xffffffffu, bmax[0], off));
    bmax[1] = fmaxf(bmax[1], __shfl_xor_sync(0xffffffffu, bmax[1], off));
    if constexpr (IsGuarded) {
      has[0] |= __shfl_xor_sync(0xffffffffu, int(has[0]), off);
      has[1] |= __shfl_xor_sync(0xffffffffu, int(has[1]), off);
    }
  }
  bmax[0] *= q_eff[0];
  bmax[1] *= q_eff[1];

  const bool need0 = (!IsGuarded || has[0]) && (bmax[0] > m_r[0] + pv_tau);
  const bool need1 = (!IsGuarded || has[1]) && (bmax[1] > m_r[1] + pv_tau);
  if (!__any_sync(0xffffffffu, need0 || need1)) return;

  const bool up0 = (!IsGuarded || has[0]) && (bmax[0] > m_r[0] + T::slack);
  const bool up1 = (!IsGuarded || has[1]) && (bmax[1] > m_r[1] + T::slack);
  ptx::rescale_o16(up0, up1, bmax[0], bmax[1], m_r, l_r, o16);

  const float ref0 = (IsGuarded && !has[0]) ? -3.0e38f : (T::shift - m_r[0]);
  const float ref1 = (IsGuarded && !has[1]) ? -3.0e38f : (T::shift - m_r[1]);
  float sum0 = 0.f, sum1 = 0.f;
  std::uint32_t pa0[4], pa1[4];
  {
    const float e00 = ptx::ex2(fmaf(p[0][0], q_eff[0], ref0)), e01 = ptx::ex2(fmaf(p[0][1], q_eff[0], ref0));
    const float e10 = ptx::ex2(fmaf(p[1][0], q_eff[0], ref0)), e11 = ptx::ex2(fmaf(p[1][1], q_eff[0], ref0));
    const float e20 = ptx::ex2(fmaf(p[2][0], q_eff[0], ref0)), e21 = ptx::ex2(fmaf(p[2][1], q_eff[0], ref0));
    const float e30 = ptx::ex2(fmaf(p[3][0], q_eff[0], ref0)), e31 = ptx::ex2(fmaf(p[3][1], q_eff[0], ref0));
    sum0 += (e00 + e01) + (e10 + e11) + (e20 + e21) + (e30 + e31);
    pa0[0] = ptx::pack_e4m3(e00, e01, e10, e11);
    pa0[2] = ptx::pack_e4m3(e20, e21, e30, e31);
    const float f02 = ptx::ex2(fmaf(p[0][2], q_eff[1], ref1)), f03 = ptx::ex2(fmaf(p[0][3], q_eff[1], ref1));
    const float f12 = ptx::ex2(fmaf(p[1][2], q_eff[1], ref1)), f13 = ptx::ex2(fmaf(p[1][3], q_eff[1], ref1));
    const float f22 = ptx::ex2(fmaf(p[2][2], q_eff[1], ref1)), f23 = ptx::ex2(fmaf(p[2][3], q_eff[1], ref1));
    const float f32 = ptx::ex2(fmaf(p[3][2], q_eff[1], ref1)), f33 = ptx::ex2(fmaf(p[3][3], q_eff[1], ref1));
    sum1 += (f02 + f03) + (f12 + f13) + (f22 + f23) + (f32 + f33);
    pa0[1] = ptx::pack_e4m3(f02, f03, f12, f13);
    pa0[3] = ptx::pack_e4m3(f22, f23, f32, f33);
  }
  const std::uint32_t v_lo = sv_base + ptx::swizzle64(lane & 7, (lane >> 3) & 1);
  const std::uint32_t v_hi = v_lo ^ 32u;
  std::uint32_t b[2][2];
  ptx::ldsm2(b[0], v_lo);
#pragma unroll
  for (int nt = 0; nt < k_out_tiles; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < k_out_tiles) ptx::ldsm2(b[cur ^ 1], v_lo + std::uint32_t((nt + 1) * 8 * tile));
    else ptx::ldsm2(b[cur ^ 1], v_hi);
    ptx::mma_e4m3_f16(o16[nt], pa0, b[cur][0], b[cur][1]);
    if (nt < 8 && (nt & 1) == 0) {
      const int j = nt >> 1;
      const float v0 = ptx::ex2(fmaf(p[4 + j][0], q_eff[0], ref0));
      const float v1 = ptx::ex2(fmaf(p[4 + j][1], q_eff[0], ref0));
      sum0 += v0 + v1;
      const std::uint32_t pk = std::uint32_t(ptx::pack_e4m3x2(v0, v1));
      if (j == 0) pa1[0] = pk;
      else if (j == 1) pa1[0] |= pk << 16;
      else if (j == 2) pa1[2] = pk;
      else pa1[2] |= pk << 16;
    } else if (nt < 8) {
      const int j = nt >> 1;
      const float v2 = ptx::ex2(fmaf(p[4 + j][2], q_eff[1], ref1));
      const float v3 = ptx::ex2(fmaf(p[4 + j][3], q_eff[1], ref1));
      sum1 += v2 + v3;
      const std::uint32_t pk = std::uint32_t(ptx::pack_e4m3x2(v2, v3));
      if (j == 0) pa1[1] = pk;
      else if (j == 1) pa1[1] |= pk << 16;
      else if (j == 2) pa1[3] = pk;
      else pa1[3] |= pk << 16;
    }
  }
  l_r[0] += sum0;
  l_r[1] += sum1;
#pragma unroll
  for (int nt = 0; nt < k_out_tiles; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < k_out_tiles) ptx::ldsm2(b[cur ^ 1], v_hi + std::uint32_t((nt + 1) * 8 * tile));
    ptx::mma_e4m3_f16(o16[nt], pa1, b[cur][0], b[cur][1]);
  }
}

__device__ __forceinline__ void store_epilogue_fp8_o16(const ExactFp4Params& pm, int h, int q_row0, int lane,
                                                       float (&l_r)[2], const std::uint32_t (&o16)[k_out_tiles][2]) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
    l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
  }
  const int qd = lane & 3;
  constexpr float v_rescale = 127.0f / k_fp8_v_max;
  const float inv0 = v_rescale / fmaxf(l_r[0], 1e-30f), inv1 = v_rescale / fmaxf(l_r[1], 1e-30f);
  const int r0_e =
      q_row0 < pm.rows ? map_row(q_row0, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  const int r1_e = q_row0 + 8 < pm.rows
                       ? map_row(q_row0 + 8, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h)
                       : pm.queries;
  __nv_bfloat16* orow0 = r0_e < pm.queries ? pm.out + (std::size_t(r0_e) * pm.out_heads + h) * head_dim : nullptr;
  __nv_bfloat16* orow1 = r1_e < pm.queries ? pm.out + (std::size_t(r1_e) * pm.out_heads + h) * head_dim : nullptr;
  const float* vs_h = pm.v_scale + h * head_dim;
#pragma unroll
  for (int nt = 0; nt < k_out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    const float2 vs = *reinterpret_cast<const float2*>(vs_h + c);
    if (orow0) {
      const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][0]));
      *reinterpret_cast<__nv_bfloat162*>(orow0 + c) = __floats2bfloat162_rn(ov.x * inv0 * vs.x, ov.y * inv0 * vs.y);
    }
    if (orow1) {
      const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][1]));
      *reinterpret_cast<__nv_bfloat162*>(orow1 + c) = __floats2bfloat162_rn(ov.x * inv1 * vs.x, ov.y * inv1 * vs.y);
    }
  }
}

template <Fp4PvMode PvMode>
__device__ __forceinline__ void store_epilogue_fp4(const ExactFp4Params& pm, int h, int q_row0, int lane,
                                                   float (&l_r)[2], const float (&o_acc)[k_out_tiles][4]) {
#pragma unroll
  for (int off = 1; off <= 2; off <<= 1) {
    l_r[0] += __shfl_xor_sync(0xffffffffu, l_r[0], off);
    l_r[1] += __shfl_xor_sync(0xffffffffu, l_r[1], off);
  }
  const int qd = lane & 3;
  constexpr float v_rescale = (PvMode == Fp4PvMode::fp8) ? (127.0f / k_fp8_v_max) : 1.0f;
  const float inv0 = v_rescale / fmaxf(l_r[0], 1e-30f), inv1 = v_rescale / fmaxf(l_r[1], 1e-30f);
  const int r0_e =
      q_row0 < pm.rows ? map_row(q_row0, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) : pm.queries;
  const int r1_e = q_row0 + 8 < pm.rows
                       ? map_row(q_row0 + 8, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h)
                       : pm.queries;
  __nv_bfloat16* orow0 = r0_e < pm.queries ? pm.out + (std::size_t(r0_e) * pm.out_heads + h) * head_dim : nullptr;
  __nv_bfloat16* orow1 = r1_e < pm.queries ? pm.out + (std::size_t(r1_e) * pm.out_heads + h) * head_dim : nullptr;
  const float* vs_h = pm.v_scale + h * head_dim;
  const float* vm_h =
      (PvMode == Fp4PvMode::fp4 && pm.v_mean != nullptr && pm.eff_sink == nullptr)
          ? (pm.v_mean + std::size_t(h) * pm.padded * head_dim)
          : nullptr;
#pragma unroll
  for (int nt = 0; nt < k_out_tiles; ++nt) {
    const int c = nt * 8 + qd * 2;
    const float2 vs = *reinterpret_cast<const float2*>(vs_h + c);
    float2 vm = make_float2(0.f, 0.f);
    if constexpr (PvMode == Fp4PvMode::fp4) {
      if (vm_h) vm = *reinterpret_cast<const float2*>(vm_h + c);
    }
    if (orow0)
      *reinterpret_cast<__nv_bfloat162*>(orow0 + c) =
          __floats2bfloat162_rn(o_acc[nt][0] * inv0 * vs.x + vm.x, o_acc[nt][1] * inv0 * vs.y + vm.y);
    if (orow1)
      *reinterpret_cast<__nv_bfloat162*>(orow1 + c) =
          __floats2bfloat162_rn(o_acc[nt][2] * inv1 * vs.x + vm.x, o_acc[nt][3] * inv1 * vs.y + vm.y);
  }
}

template <Fp4PvMode PvMode, int DWarps, int MinBlocks>
__global__ void __launch_bounds__(DWarps * 32, MinBlocks) exact_dense_fp4_kernel(const ExactFp4Params pm) {
  using T = SparkFp4Traits<PvMode>;
  constexpr int d_threads = DWarps * 32;
  constexpr int stage_bytes = k_k_bytes + T::v_bytes + 512 + T::vs_bytes;
  h3::kernels::pdl_wait();
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, t4 = lane & 3;
  const int h = int(blockIdx.y);

  if (pm.queries < pm.rows) {
    const int block_row0 = pm.sink_first * tile + int(blockIdx.x) * (DWarps * 16);
    bool any_active = false;
    for (int t = tid; t < DWarps * 16; t += d_threads) {
      const int r = block_row0 + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  extern __shared__ __align__(128) unsigned char smem[];
  const std::uint32_t base = ptx::to_smem(smem);

  std::uint32_t qa[2][4];
  std::uint32_t sfa[2];
  float qsc[2];
  const int q_row_warp0 = pm.sink_first * tile + int(blockIdx.x) * (DWarps * 16) + warp * 16;
  load_q_fp4_frags(pm, h, q_row_warp0, lane, smem + warp * (16 * fp4::k_row_bytes + 128), qa, sfa, qsc);
  __syncthreads();

  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f};
  if (pm.eff_sink != nullptr) {
    const int q_r = q_row_warp0 + (lane >> 2);
    const int r0 = min(q_r, pm.rows - 1), r1 = min(q_r + 8, pm.rows - 1);
    m_r[0] = pm.eff_sink[std::size_t(h) * pm.rows + r0];
    m_r[1] = pm.eff_sink[std::size_t(h) * pm.rows + r1];
    l_r[0] = l_r[1] = exp2f(T::shift - 2.0f);
  }

  const std::uint32_t k_off = ptx::swizzle64(tid >> 2, tid & 3);
  const std::uint32_t v_off = k_k_bytes + T::v_dst(tid);
  auto stage_tile = [&](int kb, int buf) {
    const std::size_t b_idx = std::size_t(h) * pm.tiles + kb;
    const std::uint32_t sbase = base + buf * stage_bytes;
    const std::uint8_t* k_src = pm.k + b_idx * k_tile_slot_bytes;
    const std::uint8_t* v_src = pm.v_t + b_idx * k_tile_slot_bytes;
    constexpr int kc = k_k_bytes / 16, vc = T::v_bytes / 16;
#pragma unroll
    for (int n = 0; n < (kc + d_threads - 1) / d_threads; ++n)
      if (kc % d_threads == 0 || tid + n * d_threads < kc)
        ptx::cp_async16(sbase + k_off + 16 * d_threads * n, k_src + 16 * (tid + n * d_threads));
#pragma unroll
    for (int n = 0; n < (vc + d_threads - 1) / d_threads; ++n)
      if (vc % d_threads == 0 || tid + n * d_threads < vc)
        ptx::cp_async16(sbase + v_off + 16 * d_threads * n, v_src + 16 * (tid + n * d_threads));
    if (tid < 32) ptx::cp_async16(sbase + k_k_bytes + T::v_bytes + 16 * tid, k_src + k_ks_off + 16 * tid);
    if constexpr (T::has_v_sf) {
      if (tid >= 32 && tid < 64)
        ptx::cp_async16(sbase + k_k_bytes + T::v_bytes + 512 + 16 * (tid - 32), v_src + k_vsf_off + 16 * (tid - 32));
    }
  };

  auto kb_of = [&](int step) { return pm.tiles - 1 - step; };
  if (pm.tiles > 0) stage_tile(kb_of(0), 0);
  commit_copies();
  const int tail_rem = pm.rows - (pm.tiles - 1) * tile;

  if constexpr (PvMode == Fp4PvMode::fp4) {
    float o_acc[k_out_tiles][4];
#pragma unroll
    for (int nt = 0; nt < k_out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
#pragma unroll 1
    for (int step = 0; step < pm.tiles; ++step) {
      const int cur = step & 1, kb = kb_of(step);
      wait_copies<0>();
      __syncthreads();
      if (step + 1 < pm.tiles) stage_tile(kb_of(step + 1), cur ^ 1);
      commit_copies();
      const std::uint32_t sbase = base + cur * stage_bytes;
      const unsigned char* sc_ptr = smem + cur * stage_bytes + k_k_bytes + T::v_bytes;
      const auto* ks0 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
      const auto* ks1 = ks0 + tile;
      const auto* vsf = reinterpret_cast<const std::uint32_t*>(sc_ptr + 512);
      float p[8][4];
      tile_qk_fp4_scores(sbase, ks0, ks1, qa, sfa, lane, p);
      const float k_s2 = __ldg(reinterpret_cast<const float*>(
          pm.k + (std::size_t(h) * pm.tiles + kb) * k_tile_slot_bytes + k_ks2_off));
      float q_eff[2] = {qsc[0] * k_s2, qsc[1] * k_s2};
      if (kb == pm.tiles - 1 && tail_rem < tile) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int s0 = nt * 8 + 2 * t4;
          const bool v0 = T::unmap_slot(s0) < tail_rem, v1 = T::unmap_slot(s0 + 1) < tail_rem;
          p[nt][0] = v0 ? (p[nt][0] * q_eff[0]) : k_neg;
          p[nt][1] = v1 ? (p[nt][1] * q_eff[0]) : k_neg;
          p[nt][2] = v0 ? (p[nt][2] * q_eff[1]) : k_neg;
          p[nt][3] = v1 ? (p[nt][3] * q_eff[1]) : k_neg;
        }
        q_eff[0] = 1.f;
        q_eff[1] = 1.f;
      }
      bool has[2] = {true, true};
      tile_softmax_pv_fp4_mode<false>(p, q_eff, has, sbase + k_k_bytes, vsf, lane, pm.pv_tau, m_r, l_r, o_acc);
    }
    wait_copies<0>();
    h3::kernels::pdl_launch_dependents();
    store_epilogue_fp4<Fp4PvMode::fp4>(pm, h, q_row_warp0 + (lane >> 2), lane, l_r, o_acc);
  } else {
    std::uint32_t o16[k_out_tiles][2];
#pragma unroll
    for (int nt = 0; nt < k_out_tiles; ++nt) o16[nt][0] = o16[nt][1] = 0u;
#pragma unroll 1
    for (int step = 0; step < pm.tiles; ++step) {
      const int cur = step & 1, kb = kb_of(step);
      wait_copies<0>();
      __syncthreads();
      if (step + 1 < pm.tiles) stage_tile(kb_of(step + 1), cur ^ 1);
      commit_copies();
      const std::uint32_t sbase = base + cur * stage_bytes;
      const unsigned char* sc_ptr = smem + cur * stage_bytes + k_k_bytes + T::v_bytes;
      const auto* ks0 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
      const auto* ks1 = ks0 + tile;
      float p[8][4];
      tile_qk_fp4_scores(sbase, ks0, ks1, qa, sfa, lane, p);
      const float k_s2 = __ldg(reinterpret_cast<const float*>(
          pm.k + (std::size_t(h) * pm.tiles + kb) * k_tile_slot_bytes + k_ks2_off));
      float q_eff[2] = {qsc[0] * k_s2, qsc[1] * k_s2};
      if (kb == pm.tiles - 1 && tail_rem < tile) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int s0 = nt * 8 + 2 * t4;
          const bool v0 = T::unmap_slot(s0) < tail_rem, v1 = T::unmap_slot(s0 + 1) < tail_rem;
          p[nt][0] = v0 ? (p[nt][0] * q_eff[0]) : k_neg;
          p[nt][1] = v1 ? (p[nt][1] * q_eff[0]) : k_neg;
          p[nt][2] = v0 ? (p[nt][2] * q_eff[1]) : k_neg;
          p[nt][3] = v1 ? (p[nt][3] * q_eff[1]) : k_neg;
        }
        q_eff[0] = 1.f;
        q_eff[1] = 1.f;
      }
      float bmax[2] = {k_neg, k_neg};
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        bmax[0] = fmaxf(bmax[0], fmaxf(p[nt][0], p[nt][1]));
        bmax[1] = fmaxf(bmax[1], fmaxf(p[nt][2], p[nt][3]));
      }
      bool has[2] = {true, true};
      tile_softmax_pv_fp8_mode<false>(p, q_eff, bmax, has, sbase + k_k_bytes, lane, pm.pv_tau, m_r, l_r, o16);
    }
    wait_copies<0>();
    h3::kernels::pdl_launch_dependents();
    store_epilogue_fp8_o16(pm, h, q_row_warp0 + (lane >> 2), lane, l_r, o16);
  }
}

template <Fp4PvMode PvMode, int MinBlocks>
__global__ void __launch_bounds__(k_exact_threads, MinBlocks) exact_sparse_fp4_kernel(const ExactFp4Params pm) {
  using T = SparkFp4Traits<PvMode>;
  h3::kernels::pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t4 = lane & 3;
  const int q_block = int(blockIdx.x), h = blockIdx.y;

  if (pm.queries < pm.rows) {
    bool any_active = false;
    for (int t = tid; t < tile; t += k_exact_threads) {
      const int r = q_block * tile + t;
      if (r < pm.rows && map_row(r, pm.query_permutation, pm.order, pm.rows, pm.video_tokens, h) < pm.queries)
        any_active = true;
    }
    if (!__syncthreads_or(any_active)) return;
  }

  constexpr int stages = 2;
  constexpr int stage_bytes = k_k_bytes + T::v_bytes + 512 + T::vs_bytes;
  __shared__ __align__(128) unsigned char smem[stages * stage_bytes];
  const std::uint32_t base = ptx::to_smem(smem);

  std::uint32_t qa[2][4];
  std::uint32_t sfa[2];
  float qsc[2];
  const int q_row_warp0 = q_block * tile + warp * 16;
  load_q_fp4_frags(pm, h, q_row_warp0, lane, smem + warp * (16 * fp4::k_row_bytes + 128), qa, sfa, qsc);
  __syncthreads();

  float o_acc[PvMode == Fp4PvMode::fp4 ? k_out_tiles : 1][4];
  std::uint32_t o16[PvMode == Fp4PvMode::fp8 ? k_out_tiles : 1][2];
  if constexpr (PvMode == Fp4PvMode::fp4) {
#pragma unroll
    for (int nt = 0; nt < k_out_tiles; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.f;
  } else {
#pragma unroll
    for (int nt = 0; nt < k_out_tiles; ++nt) o16[nt][0] = o16[nt][1] = 0u;
  }
  float m_r[2] = {k_neg, k_neg}, l_r[2] = {0.f, 0.f};
  if (pm.eff_sink != nullptr) {
    const int q_r = q_row_warp0 + (lane >> 2);
    const int r0 = min(q_r, pm.rows - 1), r1 = min(q_r + 8, pm.rows - 1);
    m_r[0] = pm.eff_sink[std::size_t(h) * pm.rows + r0];
    m_r[1] = pm.eff_sink[std::size_t(h) * pm.rows + r1];
    l_r[0] = l_r[1] = exp2f(T::shift - 2.0f);
  }

  const std::uint32_t k_off = ptx::swizzle64(tid >> 2, tid & 3);
  const std::uint32_t v_off = k_k_bytes + T::v_dst(tid);
  auto copy_tile = [&](const std::uint8_t* k_src, const std::uint8_t* v_src, int buf) {
    const std::uint32_t sbase = base + buf * stage_bytes;
    constexpr int kc = k_k_bytes / 16, vc = T::v_bytes / 16;
#pragma unroll
    for (int n = 0; n < kc / k_exact_threads; ++n)
      ptx::cp_async16(sbase + k_off + 16 * k_exact_threads * n, k_src + 16 * (tid + n * k_exact_threads));
#pragma unroll
    for (int n = 0; n < vc / k_exact_threads; ++n)
      ptx::cp_async16(sbase + v_off + 16 * k_exact_threads * n, v_src + 16 * (tid + n * k_exact_threads));
    if (tid < 32) ptx::cp_async16(sbase + k_k_bytes + T::v_bytes + 16 * tid, k_src + k_ks_off + 16 * tid);
    if constexpr (T::has_v_sf) {
      if (tid >= 32 && tid < 64)
        ptx::cp_async16(sbase + k_k_bytes + T::v_bytes + 512 + 16 * (tid - 32), v_src + k_vsf_off + 16 * (tid - 32));
    }
  };

  const std::size_t tile_of_head = std::size_t(h) * pm.tiles + q_block;
  const int n_blocks = pm.key_count[tile_of_head];
  const std::uint16_t* my_keys = pm.keys + tile_of_head * pm.tiles;
  const std::size_t h_tiles = std::size_t(h) * pm.tiles;
  const int tail_rem = pm.rows - (pm.tiles - 1) * tile;

  if (n_blocks > 0) {
    const std::size_t b0 = h_tiles + my_keys[0];
    copy_tile(pm.k + b0 * k_tile_slot_bytes, pm.v_t + b0 * k_tile_slot_bytes, 0);
  }
  commit_copies();
#pragma unroll 1
  for (int kb = 0; kb < n_blocks; ++kb) {
    const int cur = kb & 1;
    const int key_tile = my_keys[kb];
    wait_copies<0>();
    __syncthreads();
    if (kb + 1 < n_blocks) {
      const std::size_t b_next = h_tiles + my_keys[kb + 1];
      copy_tile(pm.k + b_next * k_tile_slot_bytes, pm.v_t + b_next * k_tile_slot_bytes, cur ^ 1);
    }
    commit_copies();

    const std::uint32_t sbase = base + cur * stage_bytes;
    const unsigned char* sc_ptr = smem + cur * stage_bytes + k_k_bytes + T::v_bytes;
    const auto* ks0 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
    const auto* ks1 = ks0 + tile;
    const auto* vsf = reinterpret_cast<const std::uint32_t*>(sc_ptr + 512);

    float p[8][4];
    tile_qk_fp4_scores(sbase, ks0, ks1, qa, sfa, lane, p);
    const float k_s2 = __ldg(reinterpret_cast<const float*>(
        pm.k + (h_tiles + key_tile) * k_tile_slot_bytes + k_ks2_off));
    float q_eff[2] = {qsc[0] * k_s2, qsc[1] * k_s2};
    if (key_tile == pm.tiles - 1 && tail_rem < tile) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int s0 = nt * 8 + 2 * t4;
        const bool v0 = T::unmap_slot(s0) < tail_rem, v1 = T::unmap_slot(s0 + 1) < tail_rem;
        p[nt][0] = v0 ? (p[nt][0] * q_eff[0]) : k_neg;
        p[nt][1] = v1 ? (p[nt][1] * q_eff[0]) : k_neg;
        p[nt][2] = v0 ? (p[nt][2] * q_eff[1]) : k_neg;
        p[nt][3] = v1 ? (p[nt][3] * q_eff[1]) : k_neg;
      }
      q_eff[0] = 1.f;
      q_eff[1] = 1.f;
    }
    bool has[2] = {true, true};
    if constexpr (PvMode == Fp4PvMode::fp4) {
      tile_softmax_pv_fp4_mode<false>(p, q_eff, has, sbase + k_k_bytes, vsf, lane, pm.pv_tau, m_r, l_r, o_acc);
    } else {
      float bmax[2] = {k_neg, k_neg};
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        bmax[0] = fmaxf(bmax[0], fmaxf(p[nt][0], p[nt][1]));
        bmax[1] = fmaxf(bmax[1], fmaxf(p[nt][2], p[nt][3]));
      }
      tile_softmax_pv_fp8_mode<false>(p, q_eff, bmax, has, sbase + k_k_bytes, lane, pm.pv_tau, m_r, l_r, o16);
    }
  }

  wait_copies<0>();
  __syncthreads();
  const int words = (pm.tiles + 31) >> 5;
  const std::uint32_t* my_bits = pm.unrouted + tile_of_head * words;
  const int groups = (pm.tiles + tile - 1) / tile;
  const std::size_t h_groups = std::size_t(h) * (pm.padded / tile);
  int group = next_summary_group(my_bits, 0, groups, pm.tiles, lane);
  if (group < groups) {
    copy_tile(pm.summary_k + (h_groups + group) * k_tile_slot_bytes,
              pm.summary_v + (h_groups + group) * k_tile_slot_bytes, 0);
  }
  commit_copies();
  int cur = 0;
#pragma unroll 1
  while (group < groups) {
    wait_copies<0>();
    __syncthreads();
    const int n_group = next_summary_group(my_bits, group + 1, groups, pm.tiles, lane);
    if (n_group < groups) {
      copy_tile(pm.summary_k + (h_groups + n_group) * k_tile_slot_bytes,
                pm.summary_v + (h_groups + n_group) * k_tile_slot_bytes, cur ^ 1);
    }
    commit_copies();

    const int sum_base = group * tile, word = group * 2;
    const std::uint32_t bits0 = __shfl_sync(0xffffffffu, lane == 0 ? my_bits[word] : 0u, 0);
    const std::uint32_t bits1 =
        __shfl_sync(0xffffffffu, (lane == 0 && sum_base + 32 < pm.tiles) ? my_bits[word + 1] : 0u, 0);
    const std::uint32_t sbase = base + cur * stage_bytes;
    const unsigned char* sc_ptr = smem + cur * stage_bytes + k_k_bytes + T::v_bytes;
    const auto* ks0 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
    const auto* ks1 = ks0 + tile;
    const auto* vsf = reinterpret_cast<const std::uint32_t*>(sc_ptr + 512);

    float p[8][4];
    tile_qk_fp4_scores(sbase, ks0, ks1, qa, sfa, lane, p);
    const float k_s2 = __ldg(reinterpret_cast<const float*>(
        pm.summary_k + (h_groups + group) * k_tile_slot_bytes + k_ks2_off));
    const float qs0 = qsc[0] * k_s2, qs1 = qsc[1] * k_s2;
    const float2* sum_sc = pm.summary_scale + std::size_t(h) * pm.padded + sum_base;
    float bmax[2] = {k_neg, k_neg};
    bool has[2] = {false, false};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = nt * 8 + 2 * t4;
      const int local0 = T::unmap_slot(c0), local1 = T::unmap_slot(c0 + 1);
      const bool live0 = (sum_base + local0) < pm.tiles && ((local0 < 32 ? bits0 : bits1) & (1u << (local0 & 31)));
      const bool live1 = (sum_base + local1) < pm.tiles && ((local1 < 32 ? bits0 : bits1) & (1u << (local1 & 31)));
      const float4 sb4 = *reinterpret_cast<const float4*>(sum_sc + c0);
      const float s00 = live0 ? fmaf(p[nt][0], qs0, sb4.y) : k_neg;
      const float s01 = live1 ? fmaf(p[nt][1], qs0, sb4.w) : k_neg;
      const float s10 = live0 ? fmaf(p[nt][2], qs1, sb4.y) : k_neg;
      const float s11 = live1 ? fmaf(p[nt][3], qs1, sb4.w) : k_neg;
      p[nt][0] = s00, p[nt][1] = s01, p[nt][2] = s10, p[nt][3] = s11;
      if (s00 > k_masked) has[0] = true, bmax[0] = fmaxf(bmax[0], s00);
      if (s01 > k_masked) has[0] = true, bmax[0] = fmaxf(bmax[0], s01);
      if (s10 > k_masked) has[1] = true, bmax[1] = fmaxf(bmax[1], s10);
      if (s11 > k_masked) has[1] = true, bmax[1] = fmaxf(bmax[1], s11);
    }
    const float q_one[2] = {1.f, 1.f};
    if constexpr (PvMode == Fp4PvMode::fp4) {
      tile_softmax_pv_fp4_mode<true>(p, q_one, has, sbase + k_k_bytes, vsf, lane, pm.pv_tau, m_r, l_r, o_acc);
    } else {
      tile_softmax_pv_fp8_mode<true>(p, q_one, bmax, has, sbase + k_k_bytes, lane, pm.pv_tau, m_r, l_r, o16);
    }
    group = n_group;
    cur ^= 1;
  }
  wait_copies<0>();
  h3::kernels::pdl_launch_dependents();
  if constexpr (PvMode == Fp4PvMode::fp4)
    store_epilogue_fp4<Fp4PvMode::fp4>(pm, h, q_row_warp0 + (lane >> 2), lane, l_r, o_acc);
  else
    store_epilogue_fp8_o16(pm, h, q_row_warp0 + (lane >> 2), lane, l_r, o16);
}

__global__ void __launch_bounds__(k_gather_threads)
    repack_q_int8_to_fp4_kernel(std::int8_t* q, float* q_scale, int rows) {
  const int h = blockIdx.y;
  const int r = blockIdx.x * k_gather_warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const std::size_t row_idx = std::size_t(h) * rows + r;
  auto* row_p = q + row_idx * head_dim;
  const float sc = q_scale[row_idx];
  float x[4];
  unpack_s8x4(*reinterpret_cast<const std::uint32_t*>(row_p + permute_dim(4 * lane)), sc, x);
  rotate(x, lane);
  const float amax = warp_absmax4(x);
  const float s2 = amax > 0.f ? fmaxf(amax / fp4::k_s2_denom, 1e-12f) : 0.f;
  std::uint32_t sf0 = 0u, sf1 = 0u;
  const std::uint16_t q4 = fp4::quantize_row_128(x, s2, sf0, sf1);
  __syncwarp();
  fp4::store_row_64(reinterpret_cast<std::uint8_t*>(row_p), q4, lane);
  if (lane == 0) {
    *reinterpret_cast<uint2*>(row_p + fp4::k_row_bytes) = make_uint2(sf0, sf1);
    q_scale[row_idx] = s2;
  }
}

template <Fp4PvMode PvMode, bool IsSummary>
__global__ void __launch_bounds__(k_gather_threads)
    repack_k_int8_to_fp4_kernel(std::int8_t* k_buf, float2* k_scale, int rows, int tiles, int padded) {
  using T = SparkFp4Traits<PvMode>;
  __shared__ float kf[tile * head_dim];
  __shared__ float slm_s[tile];
  __shared__ float warp_max[k_gather_warps];

  const int tb = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int count = IsSummary ? (padded / tile) : tiles;
  const int total_items = IsSummary ? tiles : rows;
  const int len = min(tile, total_items - tb * tile);
  auto* tile_p = k_buf + (std::size_t(h) * count + tb) * k_tile_slot_bytes;
  float2* sc_p = k_scale + (std::size_t(h) * (IsSummary ? padded : tiles * tile) + tb * tile);

  float wmax = 0.f;
  for (int p = warp; p < tile; p += k_gather_warps) {
    const int logical = key_of(p);
    const float2 sc = sc_p[p];
    if (lane == 0 && IsSummary) slm_s[logical] = sc.y;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (logical < len) {
      unpack_s8x4(*reinterpret_cast<const std::uint32_t*>(tile_p + p * head_dim + permute_dim(4 * lane)), sc.x, x);
      rotate(x, lane);
    }
    *reinterpret_cast<float4*>(kf + logical * head_dim + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
    wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) warp_max[warp] = wmax;
  __syncthreads();

  float tmax = 0.f;
#pragma unroll
  for (int w = 0; w < k_gather_warps; ++w) tmax = fmaxf(tmax, warp_max[w]);
  const float k_s2 = tmax > 0.f ? fmaxf(tmax / fp4::k_s2_denom, 1e-12f) : 0.f;

  auto* dst_u8 = reinterpret_cast<std::uint8_t*>(tile_p);
  auto* ks_dst = reinterpret_cast<std::uint32_t*>(dst_u8 + k_ks_off);
  if (tid == 0) *reinterpret_cast<float*>(dst_u8 + k_ks2_off) = k_s2;

  for (int logical = warp; logical < tile; logical += k_gather_warps) {
    const int slot = T::map_slot(logical);
    const float4 xf = *reinterpret_cast<const float4*>(kf + logical * head_dim + 4 * lane);
    const float x[4] = {xf.x, xf.y, xf.z, xf.w};
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = (logical < len) ? fp4::quantize_row_128(x, k_s2, sf0, sf1) : 0u;
    fp4::store_row_64(dst_u8 + slot * fp4::k_row_bytes, q4, lane);
    if (lane == 0) {
      ks_dst[slot] = (logical < len) ? sf0 : 0u;
      ks_dst[tile + slot] = (logical < len) ? sf1 : 0u;
      if constexpr (IsSummary) sc_p[slot] = make_float2(0.f, slm_s[logical]);
    }
  }
}

template <Fp4PvMode PvMode>
void launch_exact_fp4(const Dims& dims, const ExactFp4Params& pm, cudaStream_t stream) {
  using T = SparkFp4Traits<PvMode>;
  const int dense_rows = dims.rows - dims.sink_first * tile;
  if (dense_rows > 0) {
    const int sms = ptx::device_sm_count();
    constexpr int mb4 = 3;
    constexpr int stage_bytes = k_k_bytes + T::v_bytes + 512 + T::vs_bytes;
    auto wave_eff = [&](int d_warps, int mb) {
      const int ctas = div_up(dense_rows, d_warps * 16) * dims.heads;
      const int cap = sms * mb;
      return double(ctas) / double(div_up(ctas, cap) * cap);
    };
    if constexpr (PvMode == Fp4PvMode::fp4) {
      const bool use_w4 = wave_eff(4, mb4) > wave_eff(12, 1) * 1.04;
      if (use_w4) {
        constexpr int q_smem = 4 * (16 * fp4::k_row_bytes + 128);
        constexpr int dense_smem = (2 * stage_bytes > q_smem) ? (2 * stage_bytes) : q_smem;
        ptx::configure_smem<exact_dense_fp4_kernel<PvMode, 4, mb4>>(dense_smem);
        exact_dense_fp4_kernel<PvMode, 4, mb4>
            <<<dim3(div_up(dense_rows, 4 * 16), dims.heads), 4 * 32, dense_smem, stream>>>(pm);
      } else {
        constexpr int q_smem = 12 * (16 * fp4::k_row_bytes + 128);
        constexpr int dense_smem = (2 * stage_bytes > q_smem) ? (2 * stage_bytes) : q_smem;
        ptx::configure_smem<exact_dense_fp4_kernel<PvMode, 12, 1>>(dense_smem);
        exact_dense_fp4_kernel<PvMode, 12, 1>
            <<<dim3(div_up(dense_rows, 12 * 16), dims.heads), 12 * 32, dense_smem, stream>>>(pm);
      }
    } else {
      const bool use_w4 = wave_eff(4, mb4) > wave_eff(8, 2) * 1.08;
      if (use_w4) {
        constexpr int q_smem = 4 * (16 * fp4::k_row_bytes + 128);
        constexpr int dense_smem = (2 * stage_bytes > q_smem) ? (2 * stage_bytes) : q_smem;
        ptx::configure_smem<exact_dense_fp4_kernel<PvMode, 4, mb4>>(dense_smem);
        exact_dense_fp4_kernel<PvMode, 4, mb4>
            <<<dim3(div_up(dense_rows, 4 * 16), dims.heads), 4 * 32, dense_smem, stream>>>(pm);
      } else {
        constexpr int q_smem = 8 * (16 * fp4::k_row_bytes + 128);
        constexpr int dense_smem = (2 * stage_bytes > q_smem) ? (2 * stage_bytes) : q_smem;
        ptx::configure_smem<exact_dense_fp4_kernel<PvMode, 8, 2>>(dense_smem);
        exact_dense_fp4_kernel<PvMode, 8, 2>
            <<<dim3(div_up(dense_rows, 8 * 16), dims.heads), 8 * 32, dense_smem, stream>>>(pm);
      }
    }
    CUDA_CHECK(cudaGetLastError());
  }
  if (dims.sink_first > 0) {
    exact_sparse_fp4_kernel<PvMode, 3><<<dim3(dims.sink_first, dims.heads), k_exact_threads, 0, stream>>>(pm);
    CUDA_CHECK(cudaGetLastError());
  }
}

template <Fp4PvMode PvMode>
void run_spark_fp4_typed(const Source& src, const Dims& dims, const std::int32_t* query_permutation,
                         const std::int32_t* key_permutation, const std::int32_t* order, const Buffers& b,
                         __nv_bfloat16* out, cudaStream_t stream, int out_heads, const float* attn_sinks) {
  const int k_stride = dims.tiles > k_sample_target ? std::max(1, dims.tiles / k_sample_target) : 1;
  const int n_samples = (dims.tiles + k_stride - 1) / k_stride;
  CUDA_CHECK(cudaMemsetAsync(b.v_scale, 0, std::size_t(dims.heads) * head_dim * sizeof(float), stream));
  if (src.input == Input::qkv) {
    quantize_q_fp4_spark_kernel<true, PvMode><<<dim3(dims.heads, dims.tiles), k_gather_threads, 0, stream>>>(
        src, b, query_permutation, order, dims.rows, dims.queries, dims.tiles, dims.padded, dims.video_tokens, k_stride);
  } else {
    quantize_q_fp4_spark_kernel<false, PvMode><<<dim3(dims.heads, dims.tiles), k_gather_threads, 0, stream>>>(
        src, b, query_permutation, order, dims.rows, dims.queries, dims.tiles, dims.padded, dims.video_tokens, k_stride);
  }
  CUDA_CHECK(cudaGetLastError());
  reduce_stats_fp4_spark_kernel<PvMode><<<dims.heads, head_dim, 0, stream>>>(
      b, dims.rows, dims.tiles, dims.video_tokens, dims.padded, n_samples, attn_sinks == nullptr);
  CUDA_CHECK(cudaGetLastError());
  if (attn_sinks != nullptr) {
    if (src.input == Input::qkv) {
      compute_eff_sink_fp4_spark_kernel<true><<<dim3(div_up(dims.rows, 8), dims.heads), 256, 0, stream>>>(
          src, b.k_mean, attn_sinks, b.eff_sink, query_permutation, order, dims.rows, dims.queries, dims.video_tokens);
    } else {
      compute_eff_sink_fp4_spark_kernel<false><<<dim3(div_up(dims.rows, 8), dims.heads), 256, 0, stream>>>(
          src, b.k_mean, attn_sinks, b.eff_sink, query_permutation, order, dims.rows, dims.queries, dims.video_tokens);
    }
    CUDA_CHECK(cudaGetLastError());
  }
  if (src.input == Input::qkv) {
    summarize_kv_fp4_spark_kernel<true, PvMode><<<dim3(dims.heads, dims.tiles), k_gather_threads, 0, stream>>>(
        src, b, key_permutation, order, dims.rows, dims.tiles, dims.padded, dims.video_tokens);
  } else {
    summarize_kv_fp4_spark_kernel<false, PvMode><<<dim3(dims.heads, dims.tiles), k_gather_threads, 0, stream>>>(
        src, b, key_permutation, order, dims.rows, dims.tiles, dims.padded, dims.video_tokens);
  }
  CUDA_CHECK(cudaGetLastError());
  const int groups = dims.padded / tile;
  quantize_summary_group_fp4_kernel<PvMode><<<dim3(groups, dims.heads), k_gather_threads, 0, stream>>>(
      b, dims.tiles, dims.padded);
  CUDA_CHECK(cudaGetLastError());

  route(dims, b, stream);

  const ExactFp4Params pm{
      reinterpret_cast<const std::uint8_t*>(b.q),
      b.q_scale,
      reinterpret_cast<const std::uint8_t*>(b.k),
      reinterpret_cast<const std::uint8_t*>(b.v_t),
      b.v_scale,
      b.pool_mean,
      b.keys,
      b.key_count,
      reinterpret_cast<const std::uint8_t*>(b.summary_k),
      b.summary_scale,
      reinterpret_cast<const std::uint8_t*>(b.summary_v),
      b.unrouted,
      query_permutation,
      order,
      attn_sinks != nullptr ? b.eff_sink : nullptr,
      out,
      dims.video_tokens,
      dims.queries,
      dims.rows,
      dims.heads,
      out_heads > 0 ? out_heads : dims.heads,
      dims.tiles,
      dims.padded,
      dims.sink_first,
      k_pv_tau,
  };
  launch_exact_fp4<PvMode>(dims, pm, stream);
}

}

void run_spark_fp4_120a(const Source& src, const Dims& dims, const std::int32_t* query_permutation,
                        const std::int32_t* key_permutation, const std::int32_t* order, const Buffers& b,
                        __nv_bfloat16* out, Fp4PvMode pv_mode, cudaStream_t stream, int out_heads,
                        const float* attn_sinks) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 Spark requires Blackwell (sm_120 / sm_121)");
  if (pv_mode == Fp4PvMode::fp4) {
    run_spark_fp4_typed<Fp4PvMode::fp4>(src, dims, query_permutation, key_permutation, order, b, out, stream, out_heads,
                                        attn_sinks);
  } else {
    run_spark_fp4_typed<Fp4PvMode::fp8>(src, dims, query_permutation, key_permutation, order, b, out, stream, out_heads,
                                        attn_sinks);
  }
}

void run_exact_fp4_from_int8_120a(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order,
                                  const Buffers& b, __nv_bfloat16* out, Fp4PvMode, cudaStream_t stream,
                                  bool v_already_fp8, int out_heads, const float* eff_sink) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 Spark requires Blackwell (sm_120 / sm_121)");
  H3_CHECK(v_already_fp8, "run_exact_fp4_from_int8_120a requires fp8 V");
  repack_q_int8_to_fp4_kernel<<<dim3(div_up(dims.rows, k_gather_warps), dims.heads), k_gather_threads, 0, stream>>>(
      b.q, b.q_scale, dims.rows);
  CUDA_CHECK(cudaGetLastError());
  repack_k_int8_to_fp4_kernel<Fp4PvMode::fp8, false>
      <<<dim3(dims.tiles, dims.heads), k_gather_threads, 0, stream>>>(b.k, b.k_scale, dims.rows, dims.tiles,
                                                                      dims.padded);
  CUDA_CHECK(cudaGetLastError());
  const int groups = dims.padded / tile;
  repack_k_int8_to_fp4_kernel<Fp4PvMode::fp8, true>
      <<<dim3(groups, dims.heads), k_gather_threads, 0, stream>>>(b.summary_k, b.summary_scale, dims.rows, dims.tiles,
                                                                  dims.padded);
  CUDA_CHECK(cudaGetLastError());

  const ExactFp4Params pm{
      reinterpret_cast<const std::uint8_t*>(b.q),
      b.q_scale,
      reinterpret_cast<const std::uint8_t*>(b.k),
      reinterpret_cast<const std::uint8_t*>(b.v_t),
      b.v_scale,
      nullptr,
      b.keys,
      b.key_count,
      reinterpret_cast<const std::uint8_t*>(b.summary_k),
      b.summary_scale,
      reinterpret_cast<const std::uint8_t*>(b.summary_v),
      b.unrouted,
      query_permutation,
      order,
      eff_sink,
      out,
      dims.video_tokens,
      dims.queries,
      dims.rows,
      dims.heads,
      out_heads > 0 ? out_heads : dims.heads,
      dims.tiles,
      dims.padded,
      dims.sink_first,
      k_pv_tau,
  };
  launch_exact_fp4<Fp4PvMode::fp8>(dims, pm, stream);
}

}
