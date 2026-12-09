#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>

namespace h3::attn::spark {
namespace {

constexpr int threads = head_dim;
constexpr int gather_warps = 8, gather_threads = gather_warps * 32;
constexpr int k_sample_target = 32;

template <bool is_qkv>
__global__ void __launch_bounds__(gather_threads)
    reduce_kv(const Source src, float* pool_mean, float* v_scale, int rows, int padded,
              const std::int32_t* key_permutation, const std::int32_t* order, int video_tokens) {
  const int h = blockIdx.x, n = blockIdx.y, tid = threadIdx.x;
  h3::kernels::pdl_wait();
  const int t0 = n * tile, len = min(tile, rows - t0);
  if constexpr (!is_qkv) {
    if (tid >= head_dim) return;
    float sum = 0.f, peak = 0.f;
    for (int i = 0; i < len; ++i) {
      const long long e = map_row(t0 + i, key_permutation, order, rows, video_tokens, h);
      sum += __bfloat162float(src.k[e * kv_stride_of(src) + h * src.head_stride + tid]);
      peak = fmaxf(peak, fabsf(__bfloat162float(src.v[e * kv_stride_of(src) + h * src.head_stride + tid])));
    }
    pool_mean[(std::size_t(h) * padded + n) * head_dim + tid] = sum / static_cast<float>(len);
    if (peak > v_scale[h * head_dim + tid])
      atomicMax(reinterpret_cast<unsigned int*>(&v_scale[h * head_dim + tid]), __float_as_uint(peak));
  } else {
    __shared__ __align__(16) __nv_bfloat16 staged_k[tile * head_dim];
    __shared__ float v_peak[4][head_dim];
    const int warp = tid >> 5, lane = tid & 31;
    float top[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = warp; i < len; i += gather_warps) {
      const int e = map_row(t0 + i, key_permutation, order, rows, video_tokens, h);
      float x[4];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      *reinterpret_cast<uint2*>(staged_k + i * head_dim + 4 * lane) = pack_bf16x4(x);
      float v[4];
      unpack_bf16x4(l2::load_u32x2_cs(src.v + std::size_t(e) * kv_stride_of(src) + h * src.head_stride + 4 * lane), v);
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
    }
    if (warp < 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) v_peak[warp][4 * lane + c] = top[c];
    }
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) v_peak[warp - 4][4 * lane + c] = fmaxf(v_peak[warp - 4][4 * lane + c], top[c]);
    }
    __syncthreads();
    if (tid < head_dim) {
      float sum = 0.f;
#pragma unroll 4
      for (int i = 0; i < len; ++i) sum += __bfloat162float(staged_k[i * head_dim + tid]);
      pool_mean[(std::size_t(h) * padded + n) * head_dim + tid] = sum / static_cast<float>(len);
      const float peak = fmaxf(fmaxf(v_peak[0][tid], v_peak[1][tid]), fmaxf(v_peak[2][tid], v_peak[3][tid]));
      if (peak > v_scale[h * head_dim + tid])
        atomicMax(reinterpret_cast<unsigned int*>(&v_scale[h * head_dim + tid]), __float_as_uint(peak));
    }
  }
  h3::kernels::pdl_launch_dependents();
}

template <bool is_qkv>
__global__ void __launch_bounds__(gather_threads)
    quantize_q(const Source src, Buffers b, const std::int32_t* query_permutation, const std::int32_t* order,
               int rows, int queries, int padded, int video_tokens) {
  __shared__ __align__(16) __nv_bfloat16 staged[tile * head_dim];
  __shared__ __align__(16) float scratch[head_dim];
  const int h = blockIdx.x, qb = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = qb * tile, len = min(tile, rows - t0);
  for (int t = warp; t < len; t += gather_warps) {
    const int e = map_row(t0 + t, query_permutation, order, rows, video_tokens, h);
    uint2 packed;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (is_qkv) {
      if (e < queries) load_head_row(src.q, src.q_norm, src, e, h, lane, x);
      packed = pack_bf16x4(x);
      unpack_bf16x4(packed, x);
    } else {
      if (e < queries) {
        packed = l2::load_u32x2_cs(src.q + std::size_t(e) * src.row_stride + h * src.head_stride + 4 * lane);
        unpack_bf16x4(packed, x);
      } else {
        packed = make_uint2(0u, 0u);
      }
    }
    *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = packed;
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float scale = fmaxf(a / 127.0f, 1e-8f);
    if (lane == 0) b.q_scale[std::size_t(h) * rows + (t0 + t)] = scale;
    const float inv = 1.f / scale;
    l2::store_u32_cs(b.q + (std::size_t(h) * rows + (t0 + t)) * head_dim + permute_dim(4 * lane),
                     pack_clamped_s8x4(x[0], x[1], x[2], x[3], inv));
  }
  __syncthreads();
  store_tile_centroid(staged, scratch, len, tid, h, qb, gridDim.y, padded, b);
  h3::kernels::pdl_launch_dependents();
}

__global__ void reduce_pool_and_anchor(const float* pool_mean, const float* centroid_mean, float* k_mean, float* v_scale,
                                       float* anchor, int tiles, int video_tokens, int padded) {
  h3::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  for (int n = 0; n < tiles; ++n) ksum += pool_mean[(std::size_t(h) * padded + n) * head_dim + d];
  k_mean[h * head_dim + d] = ksum / static_cast<float>(tiles);
  v_scale[h * head_dim + d] = fmaxf(v_scale[h * head_dim + d] / 127.0f, 1e-8f);
  reduce_anchor(centroid_mean, anchor, h, d, video_tokens, padded);
  h3::kernels::pdl_launch_dependents();
}

__global__ void quantize_pool(const float* pool_mean, const float* k_mean, std::int8_t* pool_k, float* pool_scale, int tiles,
                              int padded) {
  __shared__ float scratch[head_dim];
  h3::kernels::pdl_wait();
  const int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const std::size_t o = (std::size_t(h) * padded + n) * head_dim + d;
  const bool is_live = n < tiles;
  const float x = is_live ? (pool_mean[o] - k_mean[h * head_dim + d]) : 0.f;
  const float scale = fmaxf(max_of_block(fabsf(x), scratch) / 127.0f, 1e-12f);
  if (d == 0) pool_scale[std::size_t(h) * padded + n] = is_live ? scale : 0.f;
  pool_k[(std::size_t(h) * padded + n) * head_dim + permute_dim(d)] = is_live ? to_int8(x, 1.f / scale) : std::int8_t(0);
  h3::kernels::pdl_launch_dependents();
}

template <bool is_qkv>
__global__ void __launch_bounds__(gather_threads)
    quantize_q_vpeak_samplek_kernel(const Source src, Buffers b, const std::int32_t* query_permutation,
                                    const std::int32_t* order, int rows, int queries, int tiles, int padded,
                                    int video_tokens, int k_stride) {
  __shared__ __align__(16) __nv_bfloat16 staged[tile * head_dim];
  __shared__ float v_peak[4][head_dim];
  __shared__ __align__(16) float scratch[head_dim];
  h3::kernels::pdl_wait();

  const int h = blockIdx.x, qb = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = qb * tile, len = min(tile, rows - t0);
  const bool do_k = (k_stride <= 1) || (qb % k_stride == 0);

  float top[4] = {0.f, 0.f, 0.f, 0.f};
  float ksum[4] = {0.f, 0.f, 0.f, 0.f};
  for (int t = warp; t < len; t += gather_warps) {
    const int e = map_row(t0 + t, query_permutation, order, rows, video_tokens, h);
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 packed;
    if constexpr (is_qkv) {
      if (e < queries) load_head_row(src.q, src.q_norm, src, e, h, lane, x);
      packed = pack_bf16x4(x);
      unpack_bf16x4(packed, x);
    } else {
      packed = (e < queries)
                   ? l2::load_u32x2_cs(src.q + std::size_t(e) * src.row_stride + h * src.head_stride + 4 * lane)
                   : make_uint2(0u, 0u);
      unpack_bf16x4(packed, x);
    }
    *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = packed;

    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float scale = fmaxf(a / 127.0f, 1e-8f);
    if (lane == 0) b.q_scale[std::size_t(h) * rows + (t0 + t)] = scale;
    const float inv = 1.f / scale;
    l2::store_u32_cs(b.q + (std::size_t(h) * rows + (t0 + t)) * head_dim + permute_dim(4 * lane),
                     pack_clamped_s8x4(x[0], x[1], x[2], x[3], inv));

    float v[4];
    unpack_bf16x4(
        l2::load_u32x2_cs(src.v + std::size_t(t0 + t) * kv_stride_of(src) + h * src.head_stride + 4 * lane), v);
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));

    if (do_k) {
      float kx[4];
      if constexpr (is_qkv) {
        load_head_row(src.k, src.k_norm, src, e, h, lane, kx);
        unpack_bf16x4(pack_bf16x4(kx), kx);
      } else {
        unpack_bf16x4(
            l2::load_u32x2_cs(src.k + std::size_t(e) * kv_stride_of(src) + h * src.head_stride + 4 * lane),
            kx);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) ksum[c] += kx[c];
    }
  }

  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_peak[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_peak[warp - 4][4 * lane + c] = fmaxf(v_peak[warp - 4][4 * lane + c], top[c]);
  }
  __syncthreads();
  if (tid < head_dim) {
    const float peak = fmaxf(fmaxf(v_peak[0][tid], v_peak[1][tid]), fmaxf(v_peak[2][tid], v_peak[3][tid]));
    if (peak > b.v_scale[h * head_dim + tid])
      atomicMax(reinterpret_cast<unsigned int*>(&b.v_scale[h * head_dim + tid]), __float_as_uint(peak));
  }

  if (do_k) reduce_warp8_to_pool(v_peak, ksum, warp, lane, tid, len, h, qb, k_stride, padded, b.pool_mean);

  store_tile_centroid(staged, scratch, len, tid, h, qb, tiles, padded, b);
  h3::kernels::pdl_launch_dependents();
}

__global__ void reduce_anchor_kmean_vscale(Buffers b, int tiles, int video_tokens, int padded, int n_samples) {
  h3::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  for (int s = 0; s < n_samples; ++s) ksum += b.pool_mean[(std::size_t(h) * padded + s) * head_dim + d];
  b.k_mean[h * head_dim + d] = ksum / static_cast<float>(n_samples);
  b.v_scale[h * head_dim + d] = fmaxf(b.v_scale[h * head_dim + d] / 127.0f, 1e-8f);
  reduce_anchor(b.centroid_mean, b.anchor, h, d, video_tokens, padded);
  zero_pool_pad(b, h, d, tiles, padded);
  h3::kernels::pdl_launch_dependents();
}

}

void quantize(const Source& src, const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* key_permutation,
              const std::int32_t* order, const Buffers& b, cudaStream_t stream) {
  const dim3 per_tile(dims.heads, dims.tiles);
  CUDA_CHECK(cudaMemsetAsync(b.v_scale, 0, std::size_t(dims.heads) * head_dim * sizeof(float), stream));
  if (src.input == Input::qkv) {
    reduce_kv<true><<<per_tile, gather_threads, 0, stream>>>(src, b.pool_mean, b.v_scale, dims.rows, dims.padded,
                                                             key_permutation, order, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
    quantize_q<true><<<per_tile, gather_threads, 0, stream>>>(src, b, query_permutation, order, dims.rows, dims.queries,
                                                              dims.padded, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
  } else {
    reduce_kv<false><<<per_tile, threads, 0, stream>>>(src, b.pool_mean, b.v_scale, dims.rows, dims.padded,
                                                       key_permutation, order, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
    quantize_q<false><<<per_tile, gather_threads, 0, stream>>>(src, b, query_permutation, order, dims.rows, dims.queries,
                                                               dims.padded, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
  }
  reduce_pool_and_anchor<<<dims.heads, threads, 0, stream>>>(b.pool_mean, b.centroid_mean, b.k_mean, b.v_scale, b.anchor,
                                                             dims.tiles, dims.video_tokens, dims.padded);
  CUDA_CHECK(cudaGetLastError());
  quantize_pool<<<dim3(dims.padded, dims.heads), threads, 0, stream>>>(b.pool_mean, b.k_mean, b.pool_k, b.pool_scale,
                                                                       dims.tiles, dims.padded);
  CUDA_CHECK(cudaGetLastError());
}

void quantize_qkv_fast(const Source& src, const Dims& dims, const std::int32_t* query_permutation,
                       const std::int32_t* order, const Buffers& b, cudaStream_t stream) {
  const int k_stride = dims.tiles > k_sample_target ? std::max(1, dims.tiles / k_sample_target) : 1;
  const int n_samples = (dims.tiles + k_stride - 1) / k_stride;
  if (src.input == Input::qkv) {
    quantize_q_vpeak_samplek_kernel<true><<<dim3(dims.heads, dims.tiles), gather_threads, 0, stream>>>(
        src, b, query_permutation, order, dims.rows, dims.queries, dims.tiles, dims.padded, dims.video_tokens, k_stride);
  } else {
    quantize_q_vpeak_samplek_kernel<false><<<dim3(dims.heads, dims.tiles), gather_threads, 0, stream>>>(
        src, b, query_permutation, order, dims.rows, dims.queries, dims.tiles, dims.padded, dims.video_tokens, k_stride);
  }
  CUDA_CHECK(cudaGetLastError());
  reduce_anchor_kmean_vscale<<<dims.heads, threads, 0, stream>>>(b, dims.tiles, dims.video_tokens, dims.padded, n_samples);
  CUDA_CHECK(cudaGetLastError());
}

}
