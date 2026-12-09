#include "models/qwen35/kernels/gdn.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace h3::qwen35::gdn {
namespace {

using h3::kernels::bf16_hi_to_f32;
using h3::kernels::bf16_lo_to_f32;
using h3::kernels::dispatch_bool;
using h3::kernels::ldmatrix_x4;
using h3::kernels::ldmatrix_x4_trans;
using h3::kernels::mma_m16n8k16_f16;
using h3::kernels::pack_bf16x2;
using h3::kernels::sigmoid_f32;
using h3::kernels::silu_f32;
using h3::kernels::warp_reduce_max;
using h3::kernels::warp_reduce_sum;

constexpr int k_head_dim = 128, k_chunk = 32, k_v_tile = 32, k_threads = 128;
constexpr int k_kp = k_head_dim + 8, k_pp = k_chunk + 8, k_k_exp = 14, k_q_exp = 17;
constexpr int k_conv_threads = 256, k_conv_tile_t = 32, k_gate_threads = 256;
constexpr int k_rec_rows_per_warp = 2, k_rec_cta_rows = 8, k_rec_threads = 128;
constexpr int k_norm_warps = 4;
constexpr float k_min_log_decay = -1.0e6f;

__device__ __forceinline__ float4 gdn_load_bf16x4(const __nv_bfloat16* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return make_float4(bf16_lo_to_f32(u.x), bf16_hi_to_f32(u.x), bf16_lo_to_f32(u.y), bf16_hi_to_f32(u.y));
}

__device__ __forceinline__ void gdn_store_bf16x4(__nv_bfloat16* p, float4 v) {
  *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

template <class T>
__device__ __forceinline__ float4 gdn_load4_f32(const T* p) {
  if constexpr (std::is_same_v<T, float>) return *reinterpret_cast<const float4*>(p);
  else return gdn_load_bf16x4(p);
}

__device__ __forceinline__ float gdn_dot4(float4 a, float4 b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float gdn_half_warp_sum(float v) {
  const unsigned mask = 0xFFFFu << (threadIdx.x & 16);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(mask, v, off);
  return v;
}

__device__ __forceinline__ float gdn_log_decay(float neg_a, float x) {
  const float sp = x > 20.0f ? x : log1pf(expf(x));
  return fmaxf(neg_a * sp, k_min_log_decay);
}

template <bool k_tiled_heads>
__device__ __forceinline__ int key_head_of(int v_head, int k_heads, int v_per_k) {
  if constexpr (k_tiled_heads) return v_head % k_heads;
  else return v_head / v_per_k;
}

template <class OutT>
__device__ __forceinline__ void store_out(OutT* dst, float v) {
  if constexpr (std::is_same_v<OutT, float>) *dst = v;
  else *dst = __float2bfloat16_rn(v);
}

template <class OutT>
__device__ __forceinline__ void store_out_pair(OutT* dst, float v0, float v1) {
  if constexpr (std::is_same_v<OutT, float>) *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
  else *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
}

void validate_delta_shape(const Shape& s, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const void* out, int tokens) {
  H3_CHECK(s.k_heads > 0 && s.v_heads > 0 && (s.v_heads % s.k_heads) == 0, "gdn: invalid head counts");
  H3_CHECK(s.head_dim == 128 || s.head_dim == 64, "gdn: head_dim must be 64 or 128");
  H3_CHECK(tokens >= 0, "gdn: negative token count");
  if (tokens == 0) return;
  H3_CHECK(q && k && v && out, "gdn: null q, k, v, or out pointer");
  H3_CHECK(q_stride >= s.key_dim() && k_stride >= s.key_dim() && v_stride >= s.value_dim(),
           "gdn: stride smaller than head projection dim");
  H3_CHECK((q_stride & 3) == 0 && (k_stride & 3) == 0 && (v_stride & 3) == 0, "gdn: strides must be multiples of 4");
}

template <class WeightT, int k_conv>
__device__ __forceinline__ void load_conv_weights(const WeightT* __restrict__ weight, int c, float (&w)[k_conv]) {
  if constexpr (k_conv == 4 && std::is_same_v<WeightT, float>) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(c) * 4));
    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
  } else if constexpr (k_conv == 4 && std::is_same_v<WeightT, __nv_bfloat16>) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(weight + static_cast<std::size_t>(c) * 4));
    w[0] = bf16_lo_to_f32(u.x); w[1] = bf16_hi_to_f32(u.x);
    w[2] = bf16_lo_to_f32(u.y); w[3] = bf16_hi_to_f32(u.y);
  } else {
    const std::size_t base = static_cast<std::size_t>(c) * k_conv;
#pragma unroll
    for (int j = 0; j < k_conv; ++j) w[j] = h3::to_f32(weight[base + j]);
  }
}

template <class WeightT, int k_conv>
__global__ void __launch_bounds__(k_conv_threads)
conv1d_prefill_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride, const WeightT* __restrict__ weight,
                      const float* __restrict__ state_in, __nv_bfloat16* __restrict__ out, int tokens, int channels) {
  const int c = static_cast<int>(blockIdx.x) * k_conv_threads + static_cast<int>(threadIdx.x);
  if (c >= channels) return;
  const int t_base = static_cast<int>(blockIdx.y) * k_conv_tile_t;
  const int t_end = t_base + k_conv_tile_t < tokens ? t_base + k_conv_tile_t : tokens;
  float w[k_conv], hist[k_conv - 1];
  load_conv_weights<WeightT, k_conv>(weight, c, w);
#pragma unroll
  for (int j = 0; j < k_conv - 1; ++j) {
    const int src_t = t_base - (k_conv - 1) + j;
    hist[j] = src_t < 0 ? (state_in ? state_in[static_cast<std::size_t>(src_t + (k_conv - 1)) * channels + c] : 0.0f)
                        : __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
  }
  for (int t = t_base; t < t_end; ++t) {
    const float xt = __bfloat162float(x[static_cast<std::size_t>(t) * x_row_stride + c]);
    float acc = w[0] * hist[0];
#pragma unroll
    for (int j = 1; j < k_conv - 1; ++j) acc = fmaf(w[j], hist[j], acc);
    out[static_cast<std::size_t>(t) * channels + c] = __float2bfloat16_rn(silu_f32(fmaf(w[k_conv - 1], xt, acc)));
#pragma unroll
    for (int j = 0; j < k_conv - 2; ++j) hist[j] = hist[j + 1];
    hist[k_conv - 2] = xt;
  }
}

template <int k_conv>
__global__ void __launch_bounds__(k_conv_threads)
conv1d_state_epilogue_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride, const float* state_in,
                             float* state_out, int channels, int tokens) {
  const int c = static_cast<int>(blockIdx.x) * k_conv_threads + static_cast<int>(threadIdx.x);
  if (c >= channels) return;
  float next_s[k_conv - 1];
#pragma unroll
  for (int j = 0; j < k_conv - 1; ++j) {
    const int src_t = tokens - (k_conv - 1) + j;
    next_s[j] = src_t < 0 ? (state_in ? state_in[static_cast<std::size_t>(src_t + (k_conv - 1)) * channels + c] : 0.0f)
                          : __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
  }
#pragma unroll
  for (int j = 0; j < k_conv - 1; ++j) state_out[static_cast<std::size_t>(j) * channels + c] = next_s[j];
}

template <class WeightT, int k_conv>
void launch_conv1d_k(const __nv_bfloat16* x, int stride, const WeightT* weight, const float* state_in,
                     float* state_out, __nv_bfloat16* out, int tokens, int channels, cudaStream_t stream) {
  const int grid_c = h3::div_up(channels, k_conv_threads);
  if (out) {
    const dim3 grid(static_cast<unsigned>(grid_c), static_cast<unsigned>(h3::div_up(tokens, k_conv_tile_t)));
    conv1d_prefill_kernel<WeightT, k_conv><<<grid, k_conv_threads, 0, stream>>>(
        x, stride, weight, state_in, out, tokens, channels);
    CUDA_CHECK(cudaGetLastError());
  }
  if (state_out) {
    conv1d_state_epilogue_kernel<k_conv><<<grid_c, k_conv_threads, 0, stream>>>(
        x, stride, state_in, state_out, channels, tokens);
    CUDA_CHECK(cudaGetLastError());
  }
}

template <class WeightT>
void launch_conv1d(const __nv_bfloat16* x, int x_row_stride, const WeightT* weight, const float* state_in,
                   float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k, cudaStream_t stream) {
  const int stride = x_row_stride > 0 ? x_row_stride : channels;
  H3_CHECK(tokens >= 0 && channels > 0 && stride >= channels, "gdn::conv1d_silu: invalid dims");
  H3_CHECK(conv_k >= 2 && conv_k <= 4, "gdn::conv1d_silu: conv_k must be in [2, 4]");
  if (tokens == 0) return;
  H3_CHECK(x && weight, "gdn::conv1d_silu: null x or weight pointer");
  switch (conv_k) {
    case 2: launch_conv1d_k<WeightT, 2>(x, stride, weight, state_in, state_out, out, tokens, channels, stream); break;
    case 3: launch_conv1d_k<WeightT, 3>(x, stride, weight, state_in, state_out, out, tokens, channels, stream); break;
    case 4: launch_conv1d_k<WeightT, 4>(x, stride, weight, state_in, state_out, out, tokens, channels, stream); break;
  }
}

__global__ void __launch_bounds__(k_gate_threads)
compute_gates_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                     const float* __restrict__ a_log, const float* __restrict__ dt_bias, int total, int v_heads,
                     bool a_is_neg_exp, float* __restrict__ g_out, float* __restrict__ beta_out) {
  const int idx = static_cast<int>(blockIdx.x) * k_gate_threads + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int h = idx % v_heads;
  g_out[idx] = gdn_log_decay(a_is_neg_exp ? a_log[h] : -expf(a_log[h]), __bfloat162float(a[idx]) + dt_bias[h]);
  beta_out[idx] = sigmoid_f32(__bfloat162float(b[idx]));
}

template <int k_hd>
struct VecTraits;

template <>
struct VecTraits<128> {
  using Vec = float4;
  static constexpr int k_elems = 4;
  __device__ __forceinline__ static Vec zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
  __device__ __forceinline__ static Vec load_state(const float* p) { return h3::l2::load_f32x4_cs(p); }
  __device__ __forceinline__ static void store_state(float* p, Vec v) { h3::l2::store_f32x4_cs(p, v); }
  __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) { return gdn_load_bf16x4(p); }
  __device__ __forceinline__ static float dot(Vec a, Vec b) { return gdn_dot4(a, b); }
  __device__ __forceinline__ static Vec scale(Vec v, float s) { return make_float4(v.x * s, v.y * s, v.z * s, v.w * s); }
  __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
  }
};

template <>
struct VecTraits<64> {
  using Vec = float2;
  static constexpr int k_elems = 2;
  __device__ __forceinline__ static Vec zero() { return make_float2(0.0f, 0.0f); }
  __device__ __forceinline__ static Vec load_state(const float* p) { return h3::l2::load_f32x2_cs(p); }
  __device__ __forceinline__ static void store_state(float* p, Vec v) { h3::l2::store_f32x2_cs(p, v); }
  __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    return make_float2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
  }
  __device__ __forceinline__ static float dot(Vec a, Vec b) { return fmaf(a.x, b.x, a.y * b.y); }
  __device__ __forceinline__ static Vec scale(Vec v, float s) { return make_float2(v.x * s, v.y * s); }
  __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) { return make_float2(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y)); }
};

template <int k_hd, class OutT, bool k_tiled_heads, bool k_fused_gates>
__global__ void __launch_bounds__(k_rec_threads, 6)
recurrent_step_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                      const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
                      const float* __restrict__ g, const float* __restrict__ beta,
                      const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                      const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
                      int gate_stride, const float* state_in, float* state_out, OutT* __restrict__ out,
                      int k_heads, int v_heads, int v_per_k, int tokens, float eps) {
  using V = VecTraits<k_hd>;
  using Vec = typename V::Vec;
  const float inv_sqrt_d = rsqrtf(static_cast<float>(k_hd));
  const int h = static_cast<int>(blockIdx.x);
  const int hk = key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
  const int wid = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int j0 = static_cast<int>(blockIdx.y) * k_rec_cta_rows + wid * k_rec_rows_per_warp;
  const int i0 = lane * V::k_elems;
  const std::size_t off0 = (static_cast<std::size_t>(h) * k_hd + j0) * k_hd + i0;
  const std::size_t off1 = off0 + static_cast<std::size_t>(k_hd);

  Vec s0 = state_in ? V::load_state(state_in + off0) : V::zero();
  Vec s1 = state_in ? V::load_state(state_in + off1) : V::zero();
  const float neg_a = k_fused_gates ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
  const float dt_b = k_fused_gates ? dt_bias[h] : 0.0f;

  for (int t = 0; t < tokens; ++t) {
    Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride + static_cast<std::size_t>(hk) * k_hd + i0);
    Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride + static_cast<std::size_t>(hk) * k_hd + i0);
    qv = V::scale(qv, rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d);
    kv = V::scale(kv, rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps));

    const std::size_t gh = static_cast<std::size_t>(t) * gate_stride + h;
    const float decay = k_fused_gates ? expf(gdn_log_decay(neg_a, __bfloat162float(a[gh]) + dt_b)) : expf(g[gh]);
    const float beta_t = k_fused_gates ? sigmoid_f32(__bfloat162float(b[gh])) : beta[gh];
    s0 = V::scale(s0, decay);
    s1 = V::scale(s1, decay);
    const float km0 = warp_reduce_sum(V::dot(s0, kv)), km1 = warp_reduce_sum(V::dot(s1, kv));
    const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
        v + static_cast<std::size_t>(t) * v_stride + static_cast<std::size_t>(h) * k_hd + j0));
    s0 = V::fma(kv, (vf.x - km0) * beta_t, s0);
    s1 = V::fma(kv, (vf.y - km1) * beta_t, s1);
    const float o0 = warp_reduce_sum(V::dot(s0, qv)), o1 = warp_reduce_sum(V::dot(s1, qv));
    if (lane == 0) store_out_pair<OutT>(out + (static_cast<std::size_t>(t) * v_heads + h) * k_hd + j0, o0, o1);
  }
  if (state_out) { V::store_state(state_out + off0, s0); V::store_state(state_out + off1, s1); }
}

template <class OutT, bool k_fused_gates>
void launch_recurrent(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                      const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
                      const float* beta, const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                      const float* dt_bias, bool a_is_neg_exp, int gate_stride, const float* state_in,
                      float* state_out, OutT* out, int tokens, cudaStream_t stream) {
  validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
  if (tokens == 0) return;
  if constexpr (k_fused_gates) H3_CHECK(a && b && a_log && dt_bias, "gdn::recurrent_step_fused: null gate");
  else H3_CHECK(g && beta, "gdn::recurrent_step: null g or beta");
  const int eff_stride = gate_stride > 0 ? gate_stride : shape.v_heads;
  H3_CHECK(eff_stride >= shape.v_heads, "gdn::recurrent_step: gate stride smaller than v_heads");
  const dim3 grid(static_cast<unsigned>(shape.v_heads), static_cast<unsigned>(shape.head_dim / k_rec_cta_rows));
  dispatch_bool(shape.head_map == HeadMap::tiled, [&](auto tiled_c) {
    constexpr bool k_tiled = decltype(tiled_c)::value;
    if (shape.head_dim == 128) {
      recurrent_step_kernel<128, OutT, k_tiled, k_fused_gates><<<grid, k_rec_threads, 0, stream>>>(
          q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log, dt_bias, a_is_neg_exp, eff_stride,
          state_in, state_out, out, shape.k_heads, shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    } else {
      recurrent_step_kernel<64, OutT, k_tiled, k_fused_gates><<<grid, k_rec_threads, 0, stream>>>(
          q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, a_log, dt_bias, a_is_neg_exp, eff_stride,
          state_in, state_out, out, shape.k_heads, shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    }
  });
  CUDA_CHECK(cudaGetLastError());
}

struct alignas(16) ChunkWy {
  uint16_t t_hi[k_chunk][k_chunk], t_lo[k_chunk][k_chunk], p_hi[k_chunk][k_chunk], p_lo[k_chunk][k_chunk];
  float beta[k_chunk], exp_cg[k_chunk], exp_dec[k_chunk], k_inv[k_chunk], q_inv[k_chunk];
  float inv_st, inv_sp, chunk_decay, pad;
};
static_assert((sizeof(ChunkWy) & 15u) == 0u);

struct alignas(16) PrepWySmem {
  uint16_t k_hi[k_chunk][k_kp], k_lo[k_chunk][k_kp], q_hi[k_chunk][k_kp], q_lo[k_chunk][k_kp];
  float raw_kk[k_chunk][k_chunk + 1], raw_qk[k_chunk][k_chunk + 1], k_inv[k_chunk], q_inv[k_chunk];
};
static_assert(sizeof(PrepWySmem) <= 48 * 1024);

struct alignas(16) ScanWySmem {
  uint16_t k_hi[k_chunk][k_kp], k_lo[k_chunk][k_kp];
  __nv_bfloat16 v[k_chunk][k_v_tile + 1];
  uint16_t dd_hi[k_v_tile][k_pp], dd_lo[k_v_tile][k_pp];
  float beta[k_chunk], exp_cg[k_chunk], exp_dec[k_chunk], k_inv[k_chunk], q_inv[k_chunk];
  float inv_st, inv_sp, chunk_decay, inv_sdd[2];
  alignas(16) union {
    struct { uint16_t hi[k_chunk][k_kp], lo[k_chunk][k_kp]; } q;
    struct {
      float x_red[k_v_tile][k_chunk], qs_red[k_v_tile][k_chunk];
      uint16_t t_hi[k_chunk][k_pp], t_lo[k_chunk][k_pp], p_hi[k_chunk][k_pp], p_lo[k_chunk][k_pp];
    } p2;
  } u;
};
static_assert(sizeof(ScanWySmem) <= 48 * 1024);

__device__ __forceinline__ int fp16_scale_exp(float amax) {
  if (!(amax > 1e-30f)) return 0;
  return max(-110, min(110, 14 - (static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127)));
}
__device__ __forceinline__ float pow2_f32(int e) { return __uint_as_float(static_cast<uint32_t>(e + 127) << 23); }

__device__ __forceinline__ void split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
  const __half2 h = __floats2half2_rn(x0, x1);
  hi = *reinterpret_cast<const uint32_t*>(&h);
  const float2 r = __half22float2(h);
  const __half2 l = __floats2half2_rn(x0 - r.x, x1 - r.y);
  lo = *reinterpret_cast<const uint32_t*>(&l);
}

// 3-pass split FP16 (lo*hi + hi*lo + hi*hi) gives 22-bit mantissa precision on m16n8k16 MMA.
__device__ __forceinline__ void mma3_f16(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                         uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
  mma_m16n8k16_f16(c, al, bh0, bh1);
  mma_m16n8k16_f16(c, ah, bl0, bl1);
  mma_m16n8k16_f16(c, ah, bh0, bh1);
}

__device__ __forceinline__ void split_store8(uint16_t* hi, uint16_t* lo, uint4 u, float scale) {
  uint32_t h0, l0, h1, l1, h2, l2, h3, l3;
  split_f16x2(bf16_lo_to_f32(u.x) * scale, bf16_hi_to_f32(u.x) * scale, h0, l0);
  split_f16x2(bf16_lo_to_f32(u.y) * scale, bf16_hi_to_f32(u.y) * scale, h1, l1);
  split_f16x2(bf16_lo_to_f32(u.z) * scale, bf16_hi_to_f32(u.z) * scale, h2, l2);
  split_f16x2(bf16_lo_to_f32(u.w) * scale, bf16_hi_to_f32(u.w) * scale, h3, l3);
  *reinterpret_cast<uint4*>(hi) = make_uint4(h0, h1, h2, h3);
  *reinterpret_cast<uint4*>(lo) = make_uint4(l0, l1, l2, l3);
}

__device__ __forceinline__ void split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
  uint32_t h0, l0, h1, l1;
  split_f16x2(v.x * scale, v.y * scale, h0, l0);
  split_f16x2(v.z * scale, v.w * scale, h1, l1);
  *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
  *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ void load_norm_split_chunk(uint16_t (&dst_hi)[k_chunk][k_kp],
                                                      uint16_t (&dst_lo)[k_chunk][k_kp],
                                                      const __nv_bfloat16* __restrict__ src, int stride, int hk,
                                                      int chunk_start, int valid, float eps, float extra_scale,
                                                      int hw, int hl, float* inv_out) {
  const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
  for (int rep = 0; rep < 4; ++rep) {
    const int r = hw + rep * 8;
    if (r < valid) {
      const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                 static_cast<std::size_t>(hk) * k_head_dim;
      const float4 v0 = gdn_load_bf16x4(row + hl * 4), v1 = gdn_load_bf16x4(row + 64 + hl * 4);
      const float inv = rsqrtf(gdn_half_warp_sum(gdn_dot4(v0, v0) + gdn_dot4(v1, v1)) + eps) * extra_scale;
      if (hl == 0) inv_out[r] = inv;
      split_store4(&dst_hi[r][hl * 4], &dst_lo[r][hl * 4], v0, inv);
      split_store4(&dst_hi[r][64 + hl * 4], &dst_lo[r][64 + hl * 4], v1, inv);
    } else {
      if (hl == 0) inv_out[r] = 0.0f;
      *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = zero2;
      *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = zero2;
      *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = zero2;
      *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = zero2;
    }
  }
}

__device__ __forceinline__ void load_split_chunk_prescaled(uint16_t (&dst_hi)[k_chunk][k_kp],
                                                           uint16_t (&dst_lo)[k_chunk][k_kp],
                                                           const __nv_bfloat16* __restrict__ src, int stride, int hk,
                                                           int chunk_start, int valid, const float (&inv_arr)[k_chunk],
                                                           int hw, int hl) {
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) && ((stride & 7) == 0);
#pragma unroll
  for (int rep = 0; rep < 4; ++rep) {
    const int r = hw + rep * 8;
    if (r < valid) {
      const __nv_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                 static_cast<std::size_t>(hk) * k_head_dim + hl * 8;
      uint4 u;
      if (aligned16) u = *reinterpret_cast<const uint4*>(row);
      else {
        const uint2 u0 = *reinterpret_cast<const uint2*>(row), u1 = *reinterpret_cast<const uint2*>(row + 4);
        u = make_uint4(u0.x, u0.y, u1.x, u1.y);
      }
      split_store8(&dst_hi[r][hl * 8], &dst_lo[r][hl * 8], u, inv_arr[r]);
    } else {
      *reinterpret_cast<uint4*>(&dst_hi[r][hl * 8]) = zero4;
      *reinterpret_cast<uint4*>(&dst_lo[r][hl * 8]) = zero4;
    }
  }
}

__device__ __forceinline__ void prod_reg16x32_tril(const float (&a)[4][4], float s_a,
                                                   const uint16_t (&bh_m)[k_chunk][k_pp],
                                                   const uint16_t (&bl_m)[k_chunk][k_pp], int lane, float (&c)[4][4]) {
  const int b_row = 8 * (lane >> 4) + (lane & 7), b_col = 8 * ((lane >> 3) & 1);
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t ah[4], al[4];
    split_f16x2(a[2 * kk][0] * s_a, a[2 * kk][1] * s_a, ah[0], al[0]);
    split_f16x2(a[2 * kk][2] * s_a, a[2 * kk][3] * s_a, ah[1], al[1]);
    split_f16x2(a[2 * kk + 1][0] * s_a, a[2 * kk + 1][1] * s_a, ah[2], al[2]);
    split_f16x2(a[2 * kk + 1][2] * s_a, a[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
    for (int np = kk; np < 2; ++np) {
      uint32_t bh[4], bl[4];
      ldmatrix_x4(bh, &bh_m[16 * np + b_row][16 * kk + b_col]);
      ldmatrix_x4(bl, &bl_m[16 * np + b_row][16 * kk + b_col]);
      mma3_f16(c[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
      mma3_f16(c[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
    }
  }
}

__device__ __forceinline__ void load_state_tile(const float* state_in, std::size_t off, int j0, int v0, int k0,
                                                int gid, int tig, float (&s)[8][4]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (state_in) {
      const int col = k0 + 8 * j + 2 * tig;
      const float2 f0 = *reinterpret_cast<const float2*>(state_in + off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + col);
      const float2 f1 = *reinterpret_cast<const float2*>(state_in + off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + col);
      s[j][0] = f0.x; s[j][1] = f0.y; s[j][2] = f1.x; s[j][3] = f1.y;
    } else {
      s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
    }
  }
}

__device__ __forceinline__ void store_state_tile(float* state_out, std::size_t off, int j0, int v0, int k0,
                                                 int gid, int tig, const float (&s)[8][4]) {
  if (!state_out) return;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = k0 + 8 * j + 2 * tig;
    *reinterpret_cast<float2*>(state_out + off + static_cast<std::size_t>(j0 + v0 + gid) * k_head_dim + col) = make_float2(s[j][0], s[j][1]);
    *reinterpret_cast<float2*>(state_out + off + static_cast<std::size_t>(j0 + v0 + gid + 8) * k_head_dim + col) = make_float2(s[j][2], s[j][3]);
  }
}

__device__ __forceinline__ float split_store_col32(const float (&v)[k_chunk], const float (&m4)[4],
                                                   uint16_t (&hi_dst)[k_chunk][k_chunk],
                                                   uint16_t (&lo_dst)[k_chunk][k_chunk], int lane) {
  const int e = fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]))));
  const float sc = pow2_f32(e);
#pragma unroll
  for (int t = 0; t < k_chunk; ++t) {
    const float x = v[t] * sc;
    const __half hi = __float2half_rn(x);
    hi_dst[t][lane] = __half_as_ushort(hi);
    lo_dst[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
  }
  return pow2_f32(-e);
}

__device__ __forceinline__ void mma_state_kq(const float (&s)[8][4], const uint16_t (&k_hi)[k_chunk][k_kp],
                                             const uint16_t (&k_lo)[k_chunk][k_kp], const uint16_t (&q_hi)[k_chunk][k_kp],
                                             const uint16_t (&q_lo)[k_chunk][k_kp], int k0, int b_row_ld, int b_col_ld,
                                             float (&xt)[4][4], float (&qs)[4][4]) {
  float ms[4] = {};
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) ms[qi] = fmaxf(ms[qi], fabsf(s[j][qi]));
  const int es = fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(ms[0], ms[1]), fmaxf(ms[2], ms[3]))));
  const float s_a = pow2_f32(es);
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    uint32_t ah[4], al[4];
    split_f16x2(s[2 * kk][0] * s_a, s[2 * kk][1] * s_a, ah[0], al[0]);
    split_f16x2(s[2 * kk][2] * s_a, s[2 * kk][3] * s_a, ah[1], al[1]);
    split_f16x2(s[2 * kk + 1][0] * s_a, s[2 * kk + 1][1] * s_a, ah[2], al[2]);
    split_f16x2(s[2 * kk + 1][2] * s_a, s[2 * kk + 1][3] * s_a, ah[3], al[3]);
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bh[4], bl[4];
      ldmatrix_x4(bh, &k_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
      ldmatrix_x4(bl, &k_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
      mma3_f16(xt[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
      mma3_f16(xt[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
      ldmatrix_x4(bh, &q_hi[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
      ldmatrix_x4(bl, &q_lo[16 * np + b_row_ld][k0 + 16 * kk + b_col_ld]);
      mma3_f16(qs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
      mma3_f16(qs[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
    }
  }
  const float dx = pow2_f32(-(k_k_exp + es)), dq = pow2_f32(-(k_q_exp + es));
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) { xt[nt][qi] *= dx; qs[nt][qi] *= dq; }
}

template <class OutT>
__device__ __forceinline__ void emit_chunk_outputs(
    int valid, int chunk_start, int h, int v_heads, int j0, int v0, int gid, int tig, int lane,
    const float (&xt)[4][4], float (&qs)[4][4], const float (&x_red)[k_v_tile][k_chunk],
    const float (&qs_red)[k_v_tile][k_chunk], const __nv_bfloat16 (&v)[k_chunk][k_v_tile + 1],
    const float (&beta)[k_chunk], const float (&exp_cg)[k_chunk], const float (&exp_dec)[k_chunk],
    const uint16_t (&t_hi)[k_chunk][k_pp], const uint16_t (&t_lo)[k_chunk][k_pp],
    const uint16_t (&p_hi)[k_chunk][k_pp], const uint16_t (&p_lo)[k_chunk][k_pp], float inv_st,
    float inv_sp, OutT* __restrict__ out, uint16_t (&dd_hi)[k_v_tile][k_pp],
    uint16_t (&dd_lo)[k_v_tile][k_pp], float& inv_sdd) {
  float yt[4][4], my[4] = {};
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int t0 = 8 * nt + 2 * tig, t1 = t0 + 1;
    const float b0 = beta[t0], b1 = beta[t1], e0 = exp_cg[t0], e1 = exp_cg[t1];
    qs[nt][0] += qs_red[v0 + gid][t0]; qs[nt][1] += qs_red[v0 + gid][t1];
    qs[nt][2] += qs_red[v0 + gid + 8][t0]; qs[nt][3] += qs_red[v0 + gid + 8][t1];
    yt[nt][0] = b0 * fmaf(-e0, xt[nt][0] + x_red[v0 + gid][t0], __bfloat162float(v[t0][v0 + gid]));
    yt[nt][1] = b1 * fmaf(-e1, xt[nt][1] + x_red[v0 + gid][t1], __bfloat162float(v[t1][v0 + gid]));
    yt[nt][2] = b0 * fmaf(-e0, xt[nt][2] + x_red[v0 + gid + 8][t0], __bfloat162float(v[t0][v0 + gid + 8]));
    yt[nt][3] = b1 * fmaf(-e1, xt[nt][3] + x_red[v0 + gid + 8][t1], __bfloat162float(v[t1][v0 + gid + 8]));
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) my[qi] = fmaxf(my[qi], fabsf(yt[nt][qi]));
  }
  const int ey = fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(my[0], my[1]), fmaxf(my[2], my[3]))));
  float dt[4][4] = {}, md[4] = {};
  prod_reg16x32_tril(yt, pow2_f32(ey), t_hi, t_lo, lane, dt);
  const float s_yt = pow2_f32(-ey) * inv_st;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) { dt[nt][qi] *= s_yt; md[qi] = fmaxf(md[qi], fabsf(dt[nt][qi])); }
  const int ed = fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(md[0], md[1]), fmaxf(md[2], md[3]))));
  float intra[4][4] = {}, dd[4][4], mdd[4] = {};
  prod_reg16x32_tril(dt, pow2_f32(ed), p_hi, p_lo, lane, intra);
  const float s_dp = pow2_f32(-ed) * inv_sp;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int t0 = 8 * nt + 2 * tig, t1 = t0 + 1;
    if (t0 < valid) {
      const std::size_t base0 = (static_cast<std::size_t>(chunk_start + t0) * v_heads + h) * k_head_dim + j0 + v0 + gid;
      store_out<OutT>(out + base0, fmaf(intra[nt][0], s_dp, exp_cg[t0] * qs[nt][0]));
      store_out<OutT>(out + base0 + 8, fmaf(intra[nt][2], s_dp, exp_cg[t0] * qs[nt][2]));
    }
    if (t1 < valid) {
      const std::size_t base1 = (static_cast<std::size_t>(chunk_start + t1) * v_heads + h) * k_head_dim + j0 + v0 + gid;
      store_out<OutT>(out + base1, fmaf(intra[nt][1], s_dp, exp_cg[t1] * qs[nt][1]));
      store_out<OutT>(out + base1 + 8, fmaf(intra[nt][3], s_dp, exp_cg[t1] * qs[nt][3]));
    }
    const float d0 = exp_dec[t0], d1 = exp_dec[t1];
    dd[nt][0] = dt[nt][0] * d0; dd[nt][1] = dt[nt][1] * d1;
    dd[nt][2] = dt[nt][2] * d0; dd[nt][3] = dt[nt][3] * d1;
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) mdd[qi] = fmaxf(mdd[qi], fabsf(dd[nt][qi]));
  }
  const int edd = fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(mdd[0], mdd[1]), fmaxf(mdd[2], mdd[3]))));
  const float s_dd = pow2_f32(edd);
  if (lane == 0) inv_sdd = pow2_f32(-edd);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int t0 = 8 * nt + 2 * tig;
    uint32_t ph0, pl0, ph1, pl1;
    split_f16x2(dd[nt][0] * s_dd, dd[nt][1] * s_dd, ph0, pl0);
    split_f16x2(dd[nt][2] * s_dd, dd[nt][3] * s_dd, ph1, pl1);
    *reinterpret_cast<uint32_t*>(&dd_hi[v0 + gid][t0]) = ph0;
    *reinterpret_cast<uint32_t*>(&dd_lo[v0 + gid][t0]) = pl0;
    *reinterpret_cast<uint32_t*>(&dd_hi[v0 + gid + 8][t0]) = ph1;
    *reinterpret_cast<uint32_t*>(&dd_lo[v0 + gid + 8][t0]) = pl1;
  }
}

__device__ __forceinline__ void update_state_tile(
    const uint16_t (&dd_hi)[k_v_tile][k_pp], const uint16_t (&dd_lo)[k_v_tile][k_pp],
    const uint16_t (&k_hi)[k_chunk][k_kp], const uint16_t (&k_lo)[k_chunk][k_kp], int v0, int k0,
    int a_row_ld, int a_col_ld, float inv_sdd, float chunk_decay, float (&s)[8][4]) {
  float upd[8][4] = {};
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    uint32_t ah[4], al[4];
    ldmatrix_x4(ah, &dd_hi[v0 + a_row_ld][16 * kk + a_col_ld]);
    ldmatrix_x4(al, &dd_lo[v0 + a_row_ld][16 * kk + a_col_ld]);
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t bh[4], bl[4];
      ldmatrix_x4_trans(bh, &k_hi[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
      ldmatrix_x4_trans(bl, &k_lo[16 * kk + a_row_ld][k0 + 16 * np + a_col_ld]);
      mma3_f16(upd[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
      mma3_f16(upd[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
    }
  }
  const float s_upd = inv_sdd * pow2_f32(-k_k_exp);
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) s[j][qi] = fmaf(upd[j][qi], s_upd, s[j][qi] * chunk_decay);
}

template <bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_prep_wy_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, int q_stride,
                       int k_stride, const float* __restrict__ g, const float* __restrict__ beta,
                       ChunkWy* __restrict__ wy_buf, int k_heads, int v_heads, int v_per_k, int tokens,
                       int num_chunks, float eps) {
  const int hk = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y);
  const int chunk_start = c * k_chunk;
  const int valid = tokens - chunk_start < k_chunk ? tokens - chunk_start : k_chunk;
  const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
  const int gid = lane >> 2, tig = lane & 3, hw = tid >> 4, hl = tid & 15;
  __shared__ PrepWySmem smem;
  load_norm_split_chunk(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, eps, pow2_f32(k_k_exp), hw, hl, smem.k_inv);
  load_norm_split_chunk(smem.q_hi, smem.q_lo, q, q_stride, hk, chunk_start, valid, eps,
                        rsqrtf(static_cast<float>(k_head_dim)) * pow2_f32(k_q_exp), hw, hl, smem.q_inv);
  __syncthreads();

  const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1), a_col_ld = 8 * (lane >> 4);
  const int b_row_ld = 8 * (lane >> 4) + (lane & 7), b_col_ld = 8 * ((lane >> 3) & 1);
  {
    const int pr = wid >> 1, mt = wid & 1;
    const uint16_t (&ah_m)[k_chunk][k_kp] = pr ? smem.q_hi : smem.k_hi;
    const uint16_t (&al_m)[k_chunk][k_kp] = pr ? smem.q_lo : smem.k_lo;
    const float descale = pr ? pow2_f32(-(k_q_exp + k_k_exp)) : pow2_f32(-2 * k_k_exp);
    for (int np = 0; np <= mt; ++np) {
      float c0[4] = {}, c1[4] = {};
#pragma unroll
      for (int kk = 0; kk < k_head_dim / 16; ++kk) {
        uint32_t ah[4], al[4], bh[4], bl[4];
        ldmatrix_x4(ah, &ah_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
        ldmatrix_x4(al, &al_m[16 * mt + a_row_ld][16 * kk + a_col_ld]);
        ldmatrix_x4(bh, &smem.k_hi[16 * np + b_row_ld][16 * kk + b_col_ld]);
        ldmatrix_x4(bl, &smem.k_lo[16 * np + b_row_ld][16 * kk + b_col_ld]);
        mma3_f16(c0, ah, al, bh[0], bh[1], bl[0], bl[1]);
        mma3_f16(c1, ah, al, bh[2], bh[3], bl[2], bl[3]);
      }
      const float* cs[2] = {c0, c1};
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
          const int t = 16 * mt + gid + 8 * (qi >> 1), i = 16 * np + 8 * nt + 2 * tig + (qi & 1);
          if (pr == 0) { if (i < t) smem.raw_kk[t][i] = cs[nt][qi] * descale; }
          else if (i <= t) smem.raw_qk[t][i] = cs[nt][qi] * descale;
        }
    }
  }
  __syncthreads();

  const int hp = wid >> 1, is_p = wid & 1;
  for (int pk = 0; pk < v_per_k; pk += 2) {
    if (pk + hp >= v_per_k) break;
    const int h = k_tiled_heads ? ((pk + hp) * k_heads + hk) : (hk * v_per_k + pk + hp);
    const std::size_t gh = static_cast<std::size_t>(chunk_start + lane) * v_heads + h;
    const float g_val = lane < valid ? g[gh] : 0.0f, b_val = lane < valid ? beta[gh] : 0.0f;
    float cg = g_val;
#pragma unroll
    for (int off = 1; off < k_chunk; off <<= 1) {
      const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
      if (lane >= off) cg += prev;
    }
    const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
    ChunkWy& dst = wy_buf[static_cast<std::size_t>(h) * num_chunks + c];
    if (is_p == 0) {
      dst.beta[lane] = b_val; dst.exp_cg[lane] = expf(cg);
      dst.exp_dec[lane] = lane < valid ? expf(g_end - cg) : 0.0f;
      dst.k_inv[lane] = smem.k_inv[lane]; dst.q_inv[lane] = smem.q_inv[lane];
      float tv[k_chunk]; tv[0] = lane == 0 ? 1.0f : 0.0f;
#pragma unroll
      for (int t = 1; t < k_chunk; ++t) {
        const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t), b_t = __shfl_sync(0xFFFFFFFFu, b_val, t);
        const float a_lane = lane < t ? (b_t * expf(cg_t - cg) * smem.raw_kk[t][lane]) : 0.0f;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < t; ++j) acc = fmaf(-__shfl_sync(0xFFFFFFFFu, a_lane, j), tv[j], acc);
        tv[t] = lane < t ? acc : (lane == t ? 1.0f : 0.0f);
      }
      float mt4[4] = {};
#pragma unroll
      for (int t = 0; t < k_chunk; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
      const float inv_st = split_store_col32(tv, mt4, dst.t_hi, dst.t_lo, lane);
      if (lane == 0) { dst.inv_st = inv_st; dst.chunk_decay = expf(g_end); }
    } else {
      float pv[k_chunk], mp4[4] = {};
#pragma unroll
      for (int t = 0; t < k_chunk; ++t) {
        const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t);
        const float val = lane <= t ? (expf(cg_t - cg) * smem.raw_qk[t][lane]) : 0.0f;
        pv[t] = val; mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
      }
      const float inv_sp = split_store_col32(pv, mp4, dst.p_hi, dst.p_lo, lane);
      if (lane == 0) dst.inv_sp = inv_sp;
    }
  }
}

template <class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_scan_wy_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                       const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
                       const ChunkWy* __restrict__ wy_buf, const float* state_in, float* state_out,
                       OutT* __restrict__ out, int k_heads, int v_heads, int v_per_k, int tokens, int num_chunks) {
  const int h = static_cast<int>(blockIdx.x), hk = key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
  const int j0 = static_cast<int>(blockIdx.y) * k_v_tile, tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
  const int hw = tid >> 4, hl = tid & 15, w_v = wid >> 1, w_k = wid & 1;
  const int v0 = w_v * 16, k0 = w_k * 64;
  const std::size_t state_head_off = static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

  float s[8][4];
  load_state_tile(state_in, state_head_off, j0, v0, k0, gid, tig, s);
  __shared__ ScanWySmem smem;
  const int a_row_ld = (lane & 7) + 8 * ((lane >> 3) & 1), a_col_ld = 8 * (lane >> 4);
  const int b_row_ld = 8 * (lane >> 4) + (lane & 7), b_col_ld = 8 * ((lane >> 3) & 1);
  const int cp_r = tid >> 2, cp_c = (tid & 3) * 8;
  const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);

  for (int c = 0; c < num_chunks; ++c) {
    const int chunk_start = c * k_chunk;
    const int valid = tokens - chunk_start < k_chunk ? tokens - chunk_start : k_chunk;
    const ChunkWy& wy = wy_buf[static_cast<std::size_t>(h) * num_chunks + c];
    if (tid < k_chunk) {
      smem.beta[tid] = wy.beta[tid]; smem.exp_cg[tid] = wy.exp_cg[tid];
      smem.exp_dec[tid] = wy.exp_dec[tid]; smem.k_inv[tid] = wy.k_inv[tid]; smem.q_inv[tid] = wy.q_inv[tid];
    }
    if (tid == 0) { smem.inv_st = wy.inv_st; smem.inv_sp = wy.inv_sp; smem.chunk_decay = wy.chunk_decay; }
    __syncthreads();

    load_split_chunk_prescaled(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, smem.k_inv, hw, hl);
    load_split_chunk_prescaled(smem.u.q.hi, smem.u.q.lo, q, q_stride, hk, chunk_start, valid, smem.q_inv, hw, hl);
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) {
      const int idx = tid + rep * k_threads, vr = idx >> 5, vc = idx & 31;
      smem.v[vr][vc] = vr < valid ? v[static_cast<std::size_t>(chunk_start + vr) * v_stride +
                                      static_cast<std::size_t>(h) * k_head_dim + j0 + vc] : zero_bf;
    }
    __syncthreads();

    float xt[4][4] = {}, qs[4][4] = {};
    mma_state_kq(s, smem.k_hi, smem.k_lo, smem.u.q.hi, smem.u.q.lo, k0, b_row_ld, b_col_ld, xt, qs);
    __syncthreads();

    *reinterpret_cast<uint4*>(&smem.u.p2.t_hi[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.t_hi[cp_r][cp_c]);
    *reinterpret_cast<uint4*>(&smem.u.p2.t_lo[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.t_lo[cp_r][cp_c]);
    *reinterpret_cast<uint4*>(&smem.u.p2.p_hi[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.p_hi[cp_r][cp_c]);
    *reinterpret_cast<uint4*>(&smem.u.p2.p_lo[cp_r][cp_c]) = *reinterpret_cast<const uint4*>(&wy.p_lo[cp_r][cp_c]);
    if (w_k == 1) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int t0 = 8 * nt + 2 * tig;
        smem.u.p2.x_red[v0 + gid][t0] = xt[nt][0]; smem.u.p2.x_red[v0 + gid][t0 + 1] = xt[nt][1];
        smem.u.p2.x_red[v0 + gid + 8][t0] = xt[nt][2]; smem.u.p2.x_red[v0 + gid + 8][t0 + 1] = xt[nt][3];
        smem.u.p2.qs_red[v0 + gid][t0] = qs[nt][0]; smem.u.p2.qs_red[v0 + gid][t0 + 1] = qs[nt][1];
        smem.u.p2.qs_red[v0 + gid + 8][t0] = qs[nt][2]; smem.u.p2.qs_red[v0 + gid + 8][t0 + 1] = qs[nt][3];
      }
    }
    __syncthreads();
    if (w_k == 0) {
      emit_chunk_outputs(valid, chunk_start, h, v_heads, j0, v0, gid, tig, lane, xt, qs, smem.u.p2.x_red,
                         smem.u.p2.qs_red, smem.v, smem.beta, smem.exp_cg, smem.exp_dec, smem.u.p2.t_hi,
                         smem.u.p2.t_lo, smem.u.p2.p_hi, smem.u.p2.p_lo, smem.inv_st, smem.inv_sp, out,
                         smem.dd_hi, smem.dd_lo, smem.inv_sdd[w_v]);
    }
    __syncthreads();
    update_state_tile(smem.dd_hi, smem.dd_lo, smem.k_hi, smem.k_lo, v0, k0, a_row_ld, a_col_ld,
                      smem.inv_sdd[w_v], smem.chunk_decay, s);
    if (c + 1 < num_chunks) __syncthreads();
  }
  store_state_tile(state_out, state_head_off, j0, v0, k0, gid, tig, s);
}

template <class OutT>
void launch_prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                    int q_stride, int k_stride, int v_stride, const float* g, const float* beta,
                    const float* state_in, float* state_out, OutT* out, int tokens, cudaStream_t stream,
                    void* workspace, std::size_t workspace_bytes) {
  validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
  if (tokens == 0) return;
  H3_CHECK(g && beta, "gdn::prefill: null g or beta pointer");
  const std::size_t need = prefill_workspace_bytes(shape, tokens);
  if (shape.head_dim == k_head_dim && need > 0 && workspace != nullptr && workspace_bytes >= need &&
      ((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u)) {
    const int num_chunks = h3::div_up(tokens, k_chunk);
    auto* wy_buf = static_cast<ChunkWy*>(workspace);
    dispatch_bool(shape.head_map == HeadMap::tiled, [&](auto tiled_c) {
      constexpr bool k_tiled = decltype(tiled_c)::value;
      const dim3 prep_grid(static_cast<unsigned>(shape.k_heads), static_cast<unsigned>(num_chunks));
      prefill_prep_wy_kernel<k_tiled><<<prep_grid, k_threads, 0, stream>>>(
          q, k, q_stride, k_stride, g, beta, wy_buf, shape.k_heads, shape.v_heads, shape.v_per_k(),
          tokens, num_chunks, shape.rms_eps);
      CUDA_CHECK(cudaGetLastError());
      const dim3 scan_grid(static_cast<unsigned>(shape.v_heads), static_cast<unsigned>(k_head_dim / k_v_tile));
      prefill_scan_wy_kernel<OutT, k_tiled><<<scan_grid, k_threads, 0, stream>>>(
          q, k, v, q_stride, k_stride, v_stride, wy_buf, state_in, state_out, out, shape.k_heads,
          shape.v_heads, shape.v_per_k(), tokens, num_chunks);
      CUDA_CHECK(cudaGetLastError());
    });
    return;
  }
  launch_recurrent<OutT, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr, nullptr,
                                nullptr, nullptr, false, 0, state_in, state_out, out, tokens, stream);
}

template <class ActT>
__global__ void __launch_bounds__(k_norm_warps * 32)
rms_norm_gated_silu_128_kernel(const ActT* __restrict__ x, const __nv_bfloat16* __restrict__ z,
                               const float* __restrict__ weight, int rows, float eps, __nv_bfloat16* __restrict__ out) {
  const int wid = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * k_norm_warps + wid;
  if (row >= rows) return;
  const std::size_t base = static_cast<std::size_t>(row) * 128, col = static_cast<std::size_t>(lane) * 4;
  const float4 xv = gdn_load4_f32(x + base + col);
  const float inv = rsqrtf(warp_reduce_sum(gdn_dot4(xv, xv)) * (1.0f / 128.0f) + eps);
  const float4 zv = gdn_load_bf16x4(z + base + col), wv = *reinterpret_cast<const float4*>(weight + col);
  gdn_store_bf16x4(out + base + col,
                   make_float4(xv.x * inv * wv.x * silu_f32(zv.x), xv.y * inv * wv.y * silu_f32(zv.y),
                               xv.z * inv * wv.z * silu_f32(zv.z), xv.w * inv * wv.w * silu_f32(zv.w)));
}

template <class ActT>
__global__ void __launch_bounds__(k_norm_warps * 32)
rms_norm_gated_silu_generic_kernel(const ActT* __restrict__ x, const __nv_bfloat16* __restrict__ z,
                                   const float* __restrict__ weight, int rows, int head_dim, float eps,
                                   __nv_bfloat16* __restrict__ out) {
  const int wid = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * k_norm_warps + wid;
  if (row >= rows) return;
  const std::size_t base = static_cast<std::size_t>(row) * head_dim;
  float ss = 0.0f;
  for (int d = lane; d < head_dim; d += 32) { const float v = h3::to_f32(x[base + d]); ss = fmaf(v, v, ss); }
  const float inv = rsqrtf(warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);
  for (int d = lane; d < head_dim; d += 32) {
    out[base + d] = __float2bfloat16_rn(h3::to_f32(x[base + d]) * inv * weight[d] * silu_f32(__bfloat162float(z[base + d])));
  }
}

template <class ActT>
void launch_rms_norm_gated_silu(const ActT* x, const __nv_bfloat16* z, const float* weight, int rows, int head_dim,
                                float eps, __nv_bfloat16* out, cudaStream_t stream) {
  H3_CHECK(rows >= 0 && head_dim > 0, "gdn::rms_norm_gated_silu: invalid dims");
  if (rows == 0) return;
  H3_CHECK(x && z && weight && out, "gdn::rms_norm_gated_silu: null pointer");
  const int blocks = h3::div_up(rows, k_norm_warps);
  const bool fast_128 = (head_dim == 128) && ((reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(x) & (sizeof(ActT) * 4u - 1u)) == 0u);
  if (fast_128) rms_norm_gated_silu_128_kernel<ActT><<<blocks, k_norm_warps * 32, 0, stream>>>(x, z, weight, rows, eps, out);
  else rms_norm_gated_silu_generic_kernel<ActT><<<blocks, k_norm_warps * 32, 0, stream>>>(x, z, weight, rows, head_dim, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
split_q_gate_kernel(const __nv_bfloat16* __restrict__ q_gate, __nv_bfloat16* __restrict__ q,
                    __nv_bfloat16* __restrict__ gate, int total_heads, int head_dim) {
  const std::size_t total = static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(head_dim);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
  if (idx >= total) return;
  const std::size_t head = idx / static_cast<std::size_t>(head_dim), d = idx - head * static_cast<std::size_t>(head_dim);
  const std::size_t src = head * (static_cast<std::size_t>(head_dim) * 2u) + d;
  q[idx] = q_gate[src];
  gate[idx] = q_gate[src + static_cast<std::size_t>(head_dim)];
}

__global__ void __launch_bounds__(256)
mul_sigmoid_inplace_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate, std::size_t count) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
  if (idx >= count) return;
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) * sigmoid_f32(__bfloat162float(gate[idx])));
}

__global__ void __launch_bounds__(256)
silu_mul_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                __nv_bfloat16* __restrict__ out, std::size_t count) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256u + static_cast<std::size_t>(threadIdx.x);
  if (idx >= count) return;
  out[idx] = __float2bfloat16_rn(silu_f32(__bfloat162float(gate[idx])) * __bfloat162float(up[idx]));
}

}  // namespace

void conv1d_silu(const __nv_bfloat16* x, const float* weight, const float* state_in, float* state_out,
                 __nv_bfloat16* out, int tokens, int channels, int conv_k, cudaStream_t stream, int x_row_stride) {
  launch_conv1d<float>(x, x_row_stride, weight, state_in, state_out, out, tokens, channels, conv_k, stream);
}
void conv1d_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* state_in, float* state_out,
                 __nv_bfloat16* out, int tokens, int channels, int conv_k, cudaStream_t stream, int x_row_stride) {
  launch_conv1d<__nv_bfloat16>(x, x_row_stride, weight, state_in, state_out, out, tokens, channels, conv_k, stream);
}
void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                   int tokens, int v_heads, float* g_out, float* beta_out, cudaStream_t stream, bool a_is_neg_exp) {
  H3_CHECK(tokens >= 0 && v_heads > 0, "gdn::compute_gates: invalid dims");
  if (tokens == 0) return;
  H3_CHECK(a && b && a_log && dt_bias && g_out && beta_out, "gdn::compute_gates: null pointer");
  const int total = tokens * v_heads;
  compute_gates_kernel<<<h3::div_up(total, k_gate_threads), k_gate_threads, 0, stream>>>(
      a, b, a_log, dt_bias, total, v_heads, a_is_neg_exp, g_out, beta_out);
  CUDA_CHECK(cudaGetLastError());
}
std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept {
  if (shape.head_dim != k_head_dim || tokens <= 0 || shape.v_heads <= 0) return 0;
  return static_cast<std::size_t>(shape.v_heads) * static_cast<std::size_t>(h3::div_up(tokens, k_chunk)) * sizeof(ChunkWy);
}
void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
             int q_stride, int k_stride, int v_stride, const float* g, const float* beta, const float* state_in,
             float* state_out, float* out, int tokens, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
  launch_prefill<float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, tokens, stream, workspace, workspace_bytes);
}
void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
             int q_stride, int k_stride, int v_stride, const float* g, const float* beta, const float* state_in,
             float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
  launch_prefill<__nv_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, tokens, stream, workspace, workspace_bytes);
}
void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                          int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
                          const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream, int ba_stride) {
  launch_recurrent<float, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log, dt_bias,
                                a_is_neg_exp, ba_stride, state_in, state_out, out, tokens, stream);
}
void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                          int q_stride, int k_stride, int v_stride, const __nv_bfloat16* a, const __nv_bfloat16* b,
                          const float* a_log, const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream, int ba_stride) {
  launch_recurrent<__nv_bfloat16, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a, b, a_log,
                                        dt_bias, a_is_neg_exp, ba_stride, state_in, state_out, out, tokens, stream);
}
void rms_norm_gated_silu(const float* x, const __nv_bfloat16* z, const float* weight, int rows, int head_dim,
                         float eps, __nv_bfloat16* out, cudaStream_t stream) {
  launch_rms_norm_gated_silu<float>(x, z, weight, rows, head_dim, eps, out, stream);
}
void rms_norm_gated_silu(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight, int rows, int head_dim,
                         float eps, __nv_bfloat16* out, cudaStream_t stream) {
  launch_rms_norm_gated_silu<__nv_bfloat16>(x, z, weight, rows, head_dim, eps, out, stream);
}
void split_q_gate(const __nv_bfloat16* q_gate, __nv_bfloat16* q, __nv_bfloat16* gate, int tokens, int q_heads,
                  int head_dim, cudaStream_t stream) {
  H3_CHECK(tokens >= 0 && q_heads > 0 && head_dim > 0, "gdn::split_q_gate: invalid dims");
  if (tokens == 0) return;
  H3_CHECK(q_gate && q && gate, "gdn::split_q_gate: null pointer");
  const int total_heads = tokens * q_heads;
  const std::size_t total = static_cast<std::size_t>(total_heads) * static_cast<std::size_t>(head_dim);
  split_q_gate_kernel<<<h3::blocks_for(total, 256), 256, 0, stream>>>(q_gate, q, gate, total_heads, head_dim);
  CUDA_CHECK(cudaGetLastError());
}
void mul_sigmoid_inplace(__nv_bfloat16* x, const __nv_bfloat16* gate, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  H3_CHECK(x && gate, "gdn::mul_sigmoid_inplace: null pointer");
  mul_sigmoid_inplace_kernel<<<h3::blocks_for(count, 256), 256, 0, stream>>>(x, gate, count);
  CUDA_CHECK(cudaGetLastError());
}
void silu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
              cudaStream_t stream) {
  if (count == 0) return;
  H3_CHECK(gate && up && out, "gdn::silu_mul: null pointer");
  silu_mul_kernel<<<h3::blocks_for(count, 256), 256, 0, stream>>>(gate, up, out, count);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::qwen35::gdn
