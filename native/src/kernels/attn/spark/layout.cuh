#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"

#include <cstdint>

namespace h3::attn::spark {

constexpr float k_neg = -3.0e38f;
constexpr float k_fp8_v_max = 0.98f;
constexpr float k_masked = -1.0e37f;
constexpr float k_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
constexpr float k_pv_tau = -11.0f;

__host__ __device__ __forceinline__ int permute_dim(int d) {
  const int chunk = d >> 5, rem = d & 31, half = rem >> 4, r2 = rem & 15;
  return chunk * 32 + 8 * (r2 >> 2) + 4 * half + (r2 & 3);
}

// XOR swizzle of a staged pooled-K tile (64 rows of 128 B), in 16-byte chunks.
__device__ __forceinline__ int swizzle_k(int row) { return (row & 3) * 2; }

__device__ __forceinline__ std::int8_t to_int8(float x, float inverse) {
  return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * inverse))));
}

__device__ __forceinline__ uint32_t pack_clamped_s8x4(float a, float b, float c, float d, float inv) {
  const uint32_t qa = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(a, inv)));
  const uint32_t qb = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(b, inv)));
  const uint32_t qc = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(c, inv)));
  const uint32_t qd = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(d, inv)));
  return qa | (qb << 8) | (qc << 16) | (qd << 24);
}

__device__ __forceinline__ uint32_t s8x4_to_e4m3x4(uint32_t w) {
#if __CUDA_ARCH__ >= 890
  constexpr float s = k_fp8_v_max / 127.0f;
  return ptx::pack_e4m3(float(static_cast<std::int8_t>(w & 0xffu)) * s,
                        float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * s,
                        float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * s,
                        float(static_cast<std::int8_t>(w >> 24)) * s);
#else
  (void)w;
  __trap();
  return 0;
#endif
}

__device__ __forceinline__ std::int8_t s8_to_e4m3(std::int8_t q) {
#if __CUDA_ARCH__ >= 890
  constexpr float s = k_fp8_v_max / 127.0f;
  return static_cast<std::int8_t>(ptx::pack_e4m3(float(q) * s, 0.f, 0.f, 0.f) & 0xffu);
#else
  (void)q;
  __trap();
  return 0;
#endif
}

__device__ __forceinline__ int map_row(int t, const std::int32_t* permutation, const std::int32_t* order, int rows,
                                       int video_tokens, int head) {
  const int s = t < video_tokens ? permutation[std::size_t(head) * video_tokens + t] : t;
  return order ? order[std::size_t(head) * rows + s] : s;
}

__device__ __forceinline__ float max_of_block(float x, float* scratch) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  if (lane == 0) scratch[warp] = x;
  __syncthreads();
  const float out = fmaxf(fmaxf(scratch[0], scratch[1]), fmaxf(scratch[2], scratch[3]));
  __syncthreads();
  return out;
}

constexpr int k_chunks = head_dim / 32;
constexpr int k_score_tiles = tile / 8;
constexpr int k_row = head_dim;

__device__ __forceinline__ void tile_qk(const std::int8_t* k_tile, const uint32_t (&qa)[k_chunks][4], int g, int qd,
                                        std::int32_t (&s_acc)[k_score_tiles][4]) {
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    s_acc[nt][0] = 0, s_acc[nt][1] = 0, s_acc[nt][2] = 0, s_acc[nt][3] = 0;
    const int r = nt * 8 + g;
    const std::int8_t* krow = k_tile + r * k_row + ((qd & 1) << 3);
    const int swizzle = swizzle_k(r), high = qd >> 1;
#pragma unroll
    for (int kc = 0; kc < k_chunks; ++kc) {
      const uint2 kb = *reinterpret_cast<const uint2*>(krow + (((kc * 2 + high) ^ swizzle) << 4));
      ptx::mma_s8_sat(s_acc[nt], qa[kc], kb.x, kb.y);
    }
  }
}

__device__ __forceinline__ void copy_async16_cached(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src));
#else
  *static_cast<uint4*>(dst) = *static_cast<const uint4*>(src);
#endif
}
__device__ __forceinline__ void commit_copies() { h3::kernels::cp_async_commit(); }
template <int N>
__device__ __forceinline__ void wait_copies() {
  h3::kernels::cp_async_wait<N>();
}

struct SummaryScratch {
  float scores[tile];
  int e_row[tile];
  float k_mean[head_dim];
  float anchor[head_dim];
  float reduce[2 * head_dim];
  float smax, sden, slm;
};

__device__ __forceinline__ float quantize_row_s8_128(float val, float* reduce, int tid, float min_scale,
                                                     std::int8_t* dst) {
  if (tid < head_dim) {
    float m = fabsf(val);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) reduce[tid >> 5] = m;
  }
  __syncthreads();
  const float scale = fmaxf(fmaxf(fmaxf(reduce[0], reduce[1]), fmaxf(reduce[2], reduce[3])) / 127.0f, min_scale);
  __syncthreads();
  char* bytes = reinterpret_cast<char*>(reduce);
  if (tid < head_dim) bytes[permute_dim(tid)] = static_cast<char>(to_int8(val, 1.f / scale));
  __syncthreads();
  if (tid < head_dim / 16) {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    l2::st16<l2::Evict::first>(dst + tid * 16, reinterpret_cast<const uint4*>(bytes)[tid], pol);
  }
  return scale;
}

template <int Warps, bool FusePool>
__device__ __forceinline__ void summarize_tile_keys(const __nv_bfloat16* bf16, const float* anchor_s, float* scores,
                                                    float* reduce, float& smax, float& sden, float& slm, int len,
                                                    int tid, int warp, int lane, float a_d, __nv_bfloat16& sk_bf,
                                                    float& pm_acc) {
  for (int i = warp; i < len; i += Warps) {
    float dot = 0.f;
    const __nv_bfloat16* row = bf16 + i * head_dim;
#pragma unroll
    for (int c = lane; c < head_dim; c += 32) dot = fmaf(__bfloat162float(row[c]), anchor_s[c], dot);
#pragma unroll
    for (int off = 16; off; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) scores[i] = dot * k_scale_log2;
  }
  __syncthreads();
  if (tid < 32) {
    const float s0 = tid < len ? scores[tid] : k_neg;
    const float s1 = tid + 32 < len ? scores[tid + 32] : k_neg;
    float m = fmaxf(s0, s1);
#pragma unroll
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    const float e0 = tid < len ? exp2f(s0 - m) : 0.f;
    const float e1 = tid + 32 < len ? exp2f(s1 - m) : 0.f;
    if (tid < len) scores[tid] = e0;
    if (tid + 32 < len) scores[tid + 32] = e1;
    float den = e0 + e1;
#pragma unroll
    for (int off = 16; off; off >>= 1) den += __shfl_xor_sync(0xffffffffu, den, off);
    if (tid == 0) smax = m, sden = den;
  }
  __syncthreads();

  const int ch = tid & (head_dim - 1), half = tid >> 7;
  const int i_beg = half ? 32 : 0;
  const int i_end = half ? len : min(32, len);
  float sk = 0.f, pm = 0.f;
#pragma unroll 4
  for (int i = i_beg; i < i_end; ++i) {
    const float kf = __bfloat162float(bf16[i * head_dim + ch]);
    sk = fmaf(scores[i], kf, sk);
    if constexpr (FusePool) pm += kf;
  }
  if (half) {
    reduce[ch] = sk;
    if constexpr (FusePool) reduce[head_dim + ch] = pm;
  }
  __syncthreads();

  pm_acc = 0.f;
  sk_bf = __float2bfloat16(0.f);
  float prod = 0.f;
  if (!half) {
    sk = (sk + reduce[ch]) / sden;
    if constexpr (FusePool) pm_acc = pm + reduce[head_dim + ch];
    sk_bf = __float2bfloat16(sk);
    prod = a_d * sk;
#pragma unroll
    for (int off = 16; off; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
  }
  __syncthreads();
  if (!half && lane == 0) reduce[warp] = prod;
  __syncthreads();
  if (tid == 0) slm = smax + log2f(sden) - (reduce[0] + reduce[1] + reduce[2] + reduce[3]) * k_scale_log2;
  __syncthreads();
}

__device__ __forceinline__ void reduce_warp8_to_pool(float (&v_red)[4][head_dim], const float (&ksum)[4], int warp,
                                                     int lane, int tid, int len, int h, int qb, int k_stride,
                                                     int padded, float* pool_mean) {
  __syncthreads();
  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_red[warp][4 * lane + c] = ksum[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_red[warp - 4][4 * lane + c] += ksum[c];
  }
  __syncthreads();
  if (tid < head_dim) {
    const float sum = v_red[0][tid] + v_red[1][tid] + v_red[2][tid] + v_red[3][tid];
    const int slot = (k_stride <= 1) ? qb : (qb / k_stride);
    pool_mean[(std::size_t(h) * padded + slot) * head_dim + tid] = sum / static_cast<float>(len);
  }
}

__device__ __forceinline__ void store_tile_centroid(const __nv_bfloat16* staged, float* scratch, int len, int tid,
                                                    int h, int qb, int tiles, int padded, const Buffers& b) {
  const int ch = tid & (head_dim - 1), half = tid >> 7;
  const int t_beg = half ? 32 : 0;
  const int t_end = half ? len : min(32, len);
  float c = 0.f;
#pragma unroll 4
  for (int t = t_beg; t < t_end; ++t) c += __bfloat162float(staged[t * head_dim + ch]);
  if (half) scratch[ch] = c;
  __syncthreads();
  float m = 0.f;
  if (!half) {
    c = (c + scratch[ch]) / static_cast<float>(len);
    m = fabsf(c);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  }
  __syncthreads();
  if (!half && (tid & 31) == 0) scratch[tid >> 5] = m;
  __syncthreads();
  const float cscale = fmaxf(fmaxf(fmaxf(scratch[0], scratch[1]), fmaxf(scratch[2], scratch[3])) / 127.0f, 1e-8f);
  __syncthreads();
  char* bytes = reinterpret_cast<char*>(scratch);
  if (!half) bytes[permute_dim(tid)] = static_cast<char>(to_int8(c, 1.f / cscale));
  __syncthreads();
  const std::size_t tile_of_head = std::size_t(h) * tiles + qb;
  if (tid < head_dim / 16) {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    l2::st16<l2::Evict::first>(b.centroid + tile_of_head * head_dim + tid * 16,
                               reinterpret_cast<const uint4*>(bytes)[tid], pol);
  }
  if (tid == 0) b.centroid_scale[tile_of_head] = cscale;
  if (!half) b.centroid_mean[(std::size_t(h) * padded + qb) * head_dim + tid] = c;
}

__device__ __forceinline__ int next_summary_group(const std::uint32_t* my_bits, int start, int groups, int tiles,
                                                  int lane) {
  for (int g = start; g < groups; ++g) {
    const int sb = g * tile, word = g * 2;
    const std::uint32_t w0 = lane == 0 ? my_bits[word] : 0u;
    const std::uint32_t w1 = lane == 0 && sb + 32 < tiles ? my_bits[word + 1] : 0u;
    if (__shfl_sync(0xffffffffu, w0 | w1, 0) != 0u) return g;
  }
  return groups;
}

__device__ __forceinline__ void reduce_anchor(const float* centroid_mean, float* anchor, int h, int d,
                                              int video_tokens, int padded) {
  float qsum = 0.f;
  const int vtiles = (video_tokens + tile - 1) / tile;
  for (int qb = 0; qb < vtiles; ++qb) {
    const int len = min(tile, video_tokens - qb * tile);
    qsum = fmaf(centroid_mean[(std::size_t(h) * padded + qb) * head_dim + d], static_cast<float>(len), qsum);
  }
  anchor[h * head_dim + d] = qsum / static_cast<float>(video_tokens);
}

__device__ __forceinline__ void zero_pool_pad(const Buffers& b, int h, int d, int tiles, int padded) {
  for (int n = tiles; n < padded; ++n) {
    b.pool_k[(std::size_t(h) * padded + n) * head_dim + d] = 0;
    if (d == 0) b.pool_scale[std::size_t(h) * padded + n] = 0.f;
  }
}

}
