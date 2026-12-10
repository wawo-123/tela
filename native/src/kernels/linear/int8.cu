#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"
#include "kernels/norm/find_mod.cuh"

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

#include <stdexcept>
#include <string>

namespace h3::linear {

namespace {

constexpr int group = 256;
constexpr int warps = 7;
constexpr int half_warps = warps * 2;
constexpr int max_passes = 8;
constexpr int norm_warps = 7;
constexpr int norm_half_warps = norm_warps * 2;
constexpr int max_norm_passes = 4;
constexpr int smem_group_stride = k_convrot_group16_smem_stride;
constexpr unsigned all_lanes = 0xffffffffu;

__device__ __forceinline__ void unpack_bf16_ptr(uint4 raw, float* dst) {
  const auto* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 pair = __bfloat1622float2(p[i]);
    dst[2 * i] = pair.x;
    dst[2 * i + 1] = pair.y;
  }
}

template <Input In>
struct Activations {
  const __nv_bfloat16* x;
  template <bool Hint = true>
  __device__ void load_impl(int row, int col, int cols, float (&v)[16]) const {
    if constexpr (Hint) {
      const std::uint64_t pol = l2::policy<l2::Evict::first>();
      if constexpr (In == Input::plain) {
        const __nv_bfloat16* base = x + std::size_t(row) * cols + col;
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base, pol), v);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
      } else if constexpr (In == Input::gelu_tanh) {
        const __nv_bfloat16* base = x + std::size_t(row) * cols + col;
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base, pol), v);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
#pragma unroll
        for (int k = 0; k < 16; ++k) v[k] = gelu_tanh_f32(v[k]);
      } else {
        const __nv_bfloat16* r = x + std::size_t(row) * 2 * cols;
        float up[8];
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + col, pol), v);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + cols + col, pol), up);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = swiglu(v[k], up[k]);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + col + 8, pol), v + 8);
        unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(r + cols + col + 8, pol), up);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k + 8] = swiglu(v[k + 8], up[k]);
      }
    } else {
      float a[8], b[8];
      read_input8(In, x, row, col, cols, a);
      read_input8(In, x, row, col + 8, cols, b);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = a[i], v[i + 8] = b[i];
    }
  }
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const { load_impl<true>(row, col, cols, v); }
};
template <class T>
inline constexpr bool k_is_activations = false;
template <Input In>
inline constexpr bool k_is_activations<Activations<In>> = true;

struct Weights {
  const float* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const float4* p = reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = p[i];
      v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
  }
};
struct WeightsF16 {
  const __half* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    const __half* base = w + std::size_t(row) * cols + col;
    auto unpack8 = [](uint4 raw, float* dst) {
      const auto* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 pair = __half22float2(p[i]);
        dst[2 * i] = pair.x;
        dst[2 * i + 1] = pair.y;
      }
    };
    unpack8(l2::ld_stream<l2::Evict::first>(base, pol), v);
    unpack8(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
  }
};
struct WeightsBf16 {
  const __nv_bfloat16* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    const __nv_bfloat16* base = w + std::size_t(row) * cols + col;
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base, pol), v);
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(base + 8, pol), v + 8);
  }
};

__device__ float noise(std::uint64_t i, std::uint64_t seed) {
  const std::uint64_t key = i + seed;
  const std::uint32_t state = (std::uint32_t(key) ^ std::uint32_t(key >> 32)) * 747796405u + 2891336453u;
  const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return float(((word >> 22u) ^ word) >> 8) * 0x1.0p-24f;
}

__device__ __forceinline__ std::uint32_t pack_s8x4_fast(float a, float b, float c, float d) {
  const std::uint32_t lo = __byte_perm(static_cast<std::uint32_t>(__float2int_rn(a)),
                                       static_cast<std::uint32_t>(__float2int_rn(b)), 0x0040);
  const std::uint32_t hi = __byte_perm(static_cast<std::uint32_t>(__float2int_rn(c)),
                                       static_cast<std::uint32_t>(__float2int_rn(d)), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ void store_q16_cs(const float (&v)[16], float inv_scale, std::int8_t* dst) {
  const uint4 packed = make_uint4(
      pack_s8x4_fast(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale),
      pack_s8x4_fast(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale),
      pack_s8x4_fast(v[8] * inv_scale, v[9] * inv_scale, v[10] * inv_scale, v[11] * inv_scale),
      pack_s8x4_fast(v[12] * inv_scale, v[13] * inv_scale, v[14] * inv_scale, v[15] * inv_scale));
  l2::store_f32x4_cs(reinterpret_cast<float*>(dst), *reinterpret_cast<const float4*>(&packed));
}

template <int Passes, int Warps = warps, bool Stochastic = false, class Load>
__global__ void __launch_bounds__(Warps * 32, Passes <= 2 ? 4 : (Passes <= 6 ? 2 : 1))
    quantize_rows(Load load, std::int8_t* codes, float* scale, int cols, std::uint64_t seed) {
  constexpr int k_hw = Warps * 2;
  __shared__ float warp_peak[Warps];
  __shared__ float scratch[k_hw * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    if constexpr (k_is_activations<Load> && Passes > 4) load.template load_impl<false>(row, g * group + 16 * t, cols, v[p]);
    else load(row, g * group + 16 * t, cols, v[p]);
    rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    // Prevents ptxas hoisting pass p+1 loads across rotate_group16 (0 spills on sm_120).
    if constexpr (Passes > 1) asm volatile("" : "+f"(peak));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < Warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inverse = 127.f / top;
  if (threadIdx.x == 0) scale[row] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    if constexpr (!Stochastic) {
      store_q16_cs(v[p], inverse, codes + at);
    } else {
      auto q1 = [&](int j) -> std::uint32_t {
        const float r = floorf(v[p][j] * inverse + noise(at + j, seed));
        return static_cast<std::uint32_t>(static_cast<int>(fminf(127.f, fmaxf(-127.f, r))));
      };
      auto pack4 = [&](int o) -> std::uint32_t {
        const std::uint32_t lo = __byte_perm(q1(o), q1(o + 1), 0x0040);
        const std::uint32_t hi = __byte_perm(q1(o + 2), q1(o + 3), 0x0040);
        return __byte_perm(lo, hi, 0x5410);
      };
      const uint4 packed = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
      l2::store_f32x4_cs(reinterpret_cast<float*>(codes + at), *reinterpret_cast<const float4*>(&packed));
    }
  }
}

__global__ void __launch_bounds__(warps * 32, 4)
    quantize_rows_pair_g21(const __nv_bfloat16* __restrict__ x, int rows, std::int8_t* __restrict__ codes,
                           float* __restrict__ scale, int cols) {
  __shared__ float scratch[half_warps * smem_group_stride];
  __shared__ float warp_peak[2][warps];
  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  auto load_vec16 = [&](int r, int g, float (&dst)[16]) {
    const __nv_bfloat16* p = x + std::size_t(r) * cols + g * group + 16 * t;
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(p, pol), dst);
    unpack_bf16_ptr(l2::ld_stream<l2::Evict::first>(p + 8, pol), dst + 8);
  };

  float va[16], vb[16];
  load_vec16(idx0, hw, va);
  const bool b_is_row0 = (hw < 7);
  const bool b_valid = b_is_row0 || has1;
  if (b_valid) load_vec16(b_is_row0 ? idx0 : idx1, b_is_row0 ? (14 + hw) : (hw - 7), vb);
  rotate_group16(va, sm, t, half_mask);
  if (b_valid) rotate_group16(vb, sm, t, half_mask);

  float peak0 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(va[j]));
  if (b_is_row0) {
#pragma unroll
    for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(vb[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak0 = fmaxf(peak0, __shfl_xor_sync(all_lanes, peak0, offset));
  if (lane == 0) warp_peak[0][warp] = peak0;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < warps; ++w) peak0 = fmaxf(peak0, warp_peak[0][w]);
  const float top0 = fmaxf(peak0, 1e-30f), inv0 = 127.f / top0;
  if (tid == 0) scale[idx0] = top0 / 127.f;
  store_q16_cs(va, inv0, codes + std::size_t(idx0) * cols + hw * group + 16 * t);
  if (b_is_row0) store_q16_cs(vb, inv0, codes + std::size_t(idx0) * cols + (14 + hw) * group + 16 * t);

  if (has1) {
    load_vec16(idx1, 7 + hw, va);
    rotate_group16(va, sm, t, half_mask);
    float peak1 = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(va[j]));
    if (!b_is_row0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(vb[j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak1 = fmaxf(peak1, __shfl_xor_sync(all_lanes, peak1, offset));
    if (lane == 0) warp_peak[1][warp] = peak1;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < warps; ++w) peak1 = fmaxf(peak1, warp_peak[1][w]);
    const float top1 = fmaxf(peak1, 1e-30f), inv1 = 127.f / top1;
    if (tid == 0) scale[idx1] = top1 / 127.f;
    store_q16_cs(va, inv1, codes + std::size_t(idx1) * cols + (7 + hw) * group + 16 * t);
    if (!b_is_row0) store_q16_cs(vb, inv1, codes + std::size_t(idx1) * cols + (hw - 7) * group + 16 * t);
  }
}

template <int Passes = 1, bool AllowStochastic = true, class Load>
void launch_quantize_rows(int passes, Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic,
                          std::uint64_t seed, cudaStream_t stream) {
  if (passes <= Passes) {
    if constexpr (AllowStochastic) {
      if (is_stochastic) {
        quantize_rows<Passes, warps, true><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, seed);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    quantize_rows<Passes, warps, false><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, seed);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Passes < max_passes) {
    launch_quantize_rows<Passes + 1, AllowStochastic>(passes, load, codes, scale, rows, cols, is_stochastic, seed, stream);
  } else {
    throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns exceed the quantizer's " + std::to_string(group * half_warps * max_passes));
  }
}

template <bool AllowStochastic = true, class Load>
void quantize_to(Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic, std::uint64_t seed, cudaStream_t stream) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  if (rows == 0) return;
  const int n_groups = cols / group;
  if constexpr (std::is_same_v<Load, Activations<Input::plain>>) {
    if (n_groups == 21 && !is_stochastic) {
      quantize_rows_pair_g21<<<div_up(rows, 2), warps * 32, 0, stream>>>(load.x, rows, codes, scale, cols);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  auto run_fixed = [&]<int P, int W>() {
    if constexpr (AllowStochastic) {
      if (is_stochastic) {
        quantize_rows<P, W, true><<<rows, W * 32, 0, stream>>>(load, codes, scale, cols, seed);
        CUDA_CHECK(cudaGetLastError());
        return;
      }
    }
    quantize_rows<P, W, false><<<rows, W * 32, 0, stream>>>(load, codes, scale, cols, seed);
    CUDA_CHECK(cudaGetLastError());
  };
  if (n_groups == 6) { run_fixed.template operator()<1, 3>(); return; }
  if (n_groups == 8) { run_fixed.template operator()<1, 4>(); return; }
  if (n_groups == 10) { run_fixed.template operator()<1, 5>(); return; }
  if (n_groups == 12) { run_fixed.template operator()<1, 6>(); return; }
  if (n_groups == 16) { run_fixed.template operator()<1, 8>(); return; }
  if (n_groups == 30 || n_groups == 32) { run_fixed.template operator()<2, 8>(); return; }
  if (n_groups == 48) { run_fixed.template operator()<3, 8>(); return; }
  launch_quantize_rows<1, AllowStochastic>(div_up(n_groups, half_warps), load, codes, scale, rows, cols, is_stochastic, seed, stream);
}

__global__ void __launch_bounds__(warps * 32) dequantize_rows(const std::int8_t* codes, const float* scale, float* out, int cols) {
  __shared__ float scratch[half_warps * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  const float row_scale = scale[row];
  for (int g = hw; g < n_groups; g += half_warps) {
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    const uint4 raw = *reinterpret_cast<const uint4*>(codes + at);
    const std::int8_t* c = reinterpret_cast<const std::int8_t*>(&raw);
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = float(c[j]) * row_scale;
    rotate_group16(v, sm, t, half_mask);
    float4* o = reinterpret_cast<float4*>(out + at);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = {v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]};
  }
}

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
  const std::int32_t* row_mod;
};

__device__ __forceinline__ void norm_pair4(const __nv_bfloat162* hp, const __nv_bfloat162* wp, float4 sh,
                                           float4 sc, float inverse, float* dst) {
  const float2 h0 = __bfloat1622float2(hp[0]), w0 = __bfloat1622float2(wp[0]);
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, 1.f + sc.x, sh.x),
                                                  fmaf(h0.y * inverse * w0.y, 1.f + sc.y, sh.y));
  const float2 f0 = __bfloat1622float2(r0);
  dst[0] = f0.x; dst[1] = f0.y;
  const float2 h1 = __bfloat1622float2(hp[1]), w1 = __bfloat1622float2(wp[1]);
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, 1.f + sc.z, sh.z),
                                                  fmaf(h1.y * inverse * w1.y, 1.f + sc.w, sh.w));
  const float2 f1 = __bfloat1622float2(r1);
  dst[2] = f1.x; dst[3] = f1.y;
}

__device__ __forceinline__ float4 ld_f4_last(const float* p, std::uint64_t pol) {
  const uint4 raw = l2::ld_cached<l2::Evict::last>(p, pol);
  return *reinterpret_cast<const float4*>(&raw);
}

// XOR bit 3 into bit 0 so both lane-indexed STS.128 and 2*t-indexed LDS.128 hit all 8 bank groups (0 bank conflicts).
__device__ __forceinline__ int swz_staged_u4(int slot) { return slot ^ ((slot >> 3) & 1); }

__device__ __forceinline__ uint4 mod_bf16x8_loaded(uint4 hraw, uint4 wraw, float4 sh0, float4 sc0p1, float4 sh1,
                                                   float4 sc1p1, float inverse) {
  const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&hraw);
  const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
  uint4 out;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&out);
  {
    const float2 h0 = __bfloat1622float2(hp[0]), w0 = __bfloat1622float2(wp[0]);
    op[0] = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, sc0p1.x, sh0.x),
                                  fmaf(h0.y * inverse * w0.y, sc0p1.y, sh0.y));
    const float2 h1 = __bfloat1622float2(hp[1]), w1 = __bfloat1622float2(wp[1]);
    op[1] = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, sc0p1.z, sh0.z),
                                  fmaf(h1.y * inverse * w1.y, sc0p1.w, sh0.w));
  }
  {
    const float2 h0 = __bfloat1622float2(hp[2]), w0 = __bfloat1622float2(wp[2]);
    op[2] = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, sc1p1.x, sh1.x),
                                  fmaf(h0.y * inverse * w0.y, sc1p1.y, sh1.y));
    const float2 h1 = __bfloat1622float2(hp[3]), w1 = __bfloat1622float2(wp[3]);
    op[3] = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, sc1p1.z, sh1.z),
                                  fmaf(h1.y * inverse * w1.y, sc1p1.w, sh1.w));
  }
  return out;
}

__device__ __forceinline__ float4 add1_f4(float4 v) {
  return make_float4(1.f + v.x, 1.f + v.y, 1.f + v.z, 1.f + v.w);
}

__device__ __forceinline__ void unpack_u4_to_f16(uint4 r0, uint4 r1, float (&dst)[16]) {
  const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f0 = __bfloat1622float2(p0[k]);
    const float2 f1 = __bfloat1622float2(p1[k]);
    dst[2 * k] = f0.x; dst[2 * k + 1] = f0.y;
    dst[8 + 2 * k] = f1.x; dst[8 + 2 * k + 1] = f1.y;
  }
}

__global__ void __launch_bounds__(norm_warps * 32, 4)
    quantize_norm_rows_pair_g21(NormArgs a, const __nv_bfloat16* x, int begin, int rows, std::int8_t* codes,
                                float* scale, int cols) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[28 * 32];
  } smem;
  __shared__ float warp_sum[2][norm_warps], warp_peak[norm_warps];
  __shared__ int s_mod[2];

  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int row0 = begin + idx0;
  const int row1 = begin + (has1 ? idx1 : idx0);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  const std::size_t base0 = std::size_t(row0) * cols;
  const std::size_t base1 = std::size_t(row1) * cols;

  const std::uint64_t pf = l2::policy<l2::Evict::first>();
  const std::uint64_t pl = l2::policy<l2::Evict::last>();
  uint4 held0[3], held1[3];
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < 3; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    held0[g0] = l2::ld_stream<l2::Evict::first>(x + base0 + c, pf);
    const auto* hp0 = reinterpret_cast<const __nv_bfloat162*>(&held0[g0]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 hv = __bfloat1622float2(hp0[k]);
      sum0 = fmaf(hv.x, hv.x, sum0);
      sum0 = fmaf(hv.y, hv.y, sum0);
    }
    if (has1) {
      held1[g0] = l2::ld_stream<l2::Evict::first>(x + base1 + c, pf);
      const auto* hp1 = reinterpret_cast<const __nv_bfloat162*>(&held1[g0]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 hv = __bfloat1622float2(hp1[k]);
        sum1 = fmaf(hv.x, hv.x, sum1);
        sum1 = fmaf(hv.y, hv.y, sum1);
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_xor_sync(all_lanes, sum0, offset);
    sum1 += __shfl_xor_sync(all_lanes, sum1, offset);
  }
  if (lane == 0) {
    warp_sum[0][warp] = sum0;
    warp_sum[1][warp] = sum1;
  }
  if (tid == 0) {
    s_mod[0] = norm::find_mod(a.ranges, a.count, a.row_mod, row0);
    s_mod[1] = has1 ? norm::find_mod(a.ranges, a.count, a.row_mod, row1) : s_mod[0];
  }
  __syncthreads();
  const int mod0 = s_mod[0], mod1 = s_mod[1];
  float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) {
    ts0 += warp_sum[0][w];
    ts1 += warp_sum[1][w];
  }
  const float inv0 = rsqrtf(ts0 / float(cols) + a.eps);
  const float inv1 = rsqrtf(ts1 / float(cols) + a.eps);

  const float* sh_ptr0 = a.shift + std::size_t(mod0) * a.stride;
  const float* sc_ptr0 = a.scale + std::size_t(mod0) * a.stride;
  const float* sh_ptr1 = a.shift + std::size_t(mod1) * a.stride;
  const float* sc_ptr1 = a.scale + std::size_t(mod1) * a.stride;
  const bool same_mod = (mod0 == mod1);
  const int st_lane = swz_staged_u4(lane);
  const int st_t0 = swz_staged_u4(2 * t);
  const int st_t1 = swz_staged_u4(2 * t + 1);
  uint4 rem1[2];
#pragma unroll
  for (int g0 = 0; g0 < 3; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    const uint4 wraw = l2::ld_cached<l2::Evict::last>(a.weight + c, pl);
    const float4 sh0 = ld_f4_last(sh_ptr0 + c, pl);
    const float4 sh1 = ld_f4_last(sh_ptr0 + c + 4, pl);
    const float4 sc0 = add1_f4(ld_f4_last(sc_ptr0 + c, pl));
    const float4 sc1 = add1_f4(ld_f4_last(sc_ptr0 + c + 4, pl));
    smem.staged[g * 32 + st_lane] = mod_bf16x8_loaded(held0[g0], wraw, sh0, sc0, sh1, sc1, inv0);
    if (has1) {
      const uint4 m1 = same_mod
                           ? mod_bf16x8_loaded(held1[g0], wraw, sh0, sc0, sh1, sc1, inv1)
                           : mod_bf16x8_loaded(held1[g0], wraw, ld_f4_last(sh_ptr1 + c, pl),
                                               add1_f4(ld_f4_last(sc_ptr1 + c, pl)),
                                               ld_f4_last(sh_ptr1 + c + 4, pl),
                                               add1_f4(ld_f4_last(sc_ptr1 + c + 4, pl)), inv1);
      if (g0 == 0) smem.staged[(21 + warp) * 32 + st_lane] = m1;
      else rem1[g0 - 1] = m1;
    }
  }
  __syncthreads();

  float va[16], vb[16];
  unpack_u4_to_f16(smem.staged[hw * 32 + st_t0], smem.staged[hw * 32 + st_t1], va);
  const bool b_is_row0 = (hw < 7);
  const bool b_valid = b_is_row0 ? (14 + hw < n_groups) : has1;
  if (b_valid) {
    const int sslot = 14 + hw;
    unpack_u4_to_f16(smem.staged[sslot * 32 + st_t0], smem.staged[sslot * 32 + st_t1], vb);
  }
  __syncthreads();

  rotate_group16(va, sm, t, half_mask);
  if (b_valid) rotate_group16(vb, sm, t, half_mask);

  float peak0 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(va[j]));
  if (b_is_row0 && b_valid) {
#pragma unroll
    for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(vb[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak0 = fmaxf(peak0, __shfl_xor_sync(all_lanes, peak0, offset));
  if (lane == 0) warp_peak[warp] = peak0;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) peak0 = fmaxf(peak0, warp_peak[w]);
  const float top0 = fmaxf(peak0, 1e-30f), inv_s0 = 127.f / top0;
  if (tid == 0) scale[idx0] = top0 / 127.f;
  if (has1) {
    smem.staged[warp * 32 + st_lane] = rem1[0];
    if (14 + warp < n_groups) smem.staged[(7 + warp) * 32 + st_lane] = rem1[1];
  }
  store_q16_cs(va, inv_s0, codes + std::size_t(idx0) * cols + hw * group + 16 * t);
  if (b_is_row0 && b_valid) {
    store_q16_cs(vb, inv_s0, codes + std::size_t(idx0) * cols + (14 + hw) * group + 16 * t);
  }

  if (has1) {
    __syncthreads();
    const int g1 = 7 + hw;
    const bool c_valid = (g1 < n_groups);
    if (c_valid) unpack_u4_to_f16(smem.staged[hw * 32 + st_t0], smem.staged[hw * 32 + st_t1], va);
    __syncthreads();
    if (c_valid) rotate_group16(va, sm, t, half_mask);

    float peak1 = 0.f;
    if (c_valid) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(va[j]));
    }
    if (!b_is_row0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(vb[j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak1 = fmaxf(peak1, __shfl_xor_sync(all_lanes, peak1, offset));
    if (lane == 0) warp_peak[warp] = peak1;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < norm_warps; ++w) peak1 = fmaxf(peak1, warp_peak[w]);
    const float top1 = fmaxf(peak1, 1e-30f), inv_s1 = 127.f / top1;
    if (tid == 0) scale[idx1] = top1 / 127.f;
    if (c_valid) store_q16_cs(va, inv_s1, codes + std::size_t(idx1) * cols + g1 * group + 16 * t);
    if (!b_is_row0) store_q16_cs(vb, inv_s1, codes + std::size_t(idx1) * cols + (hw - 7) * group + 16 * t);
  }
}

template <int Passes, int StridedPasses>
__global__ void __launch_bounds__(norm_warps * 32, StridedPasses <= 3 ? 4 : 3)
    quantize_norm_rows_pair(NormArgs a, const __nv_bfloat16* x, int begin, int rows, std::int8_t* codes, float* scale,
                            int cols) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[norm_warps * StridedPasses * 32];
  } smem;
  __shared__ float warp_sum[2][norm_warps], warp_peak[norm_warps];

  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int row0 = begin + idx0;
  const int row1 = begin + (has1 ? idx1 : idx0);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  const int mod0 = norm::find_mod(a.ranges, a.count, a.row_mod, row0);
  const int mod1 = norm::find_mod(a.ranges, a.count, a.row_mod, row1);
  const std::size_t base0 = std::size_t(row0) * cols;
  const std::size_t base1 = std::size_t(row1) * cols;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  uint4 held0[StridedPasses], held1[StridedPasses];
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < StridedPasses; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    held0[g0] = l2::ld_stream<l2::Evict::first>(x + base0 + c, pol);
    const auto* hp0 = reinterpret_cast<const __nv_bfloat162*>(&held0[g0]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 hv = __bfloat1622float2(hp0[k]);
      sum0 = fmaf(hv.x, hv.x, sum0);
      sum0 = fmaf(hv.y, hv.y, sum0);
    }
    if (has1) {
      held1[g0] = l2::ld_stream<l2::Evict::first>(x + base1 + c, pol);
      const auto* hp1 = reinterpret_cast<const __nv_bfloat162*>(&held1[g0]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 hv = __bfloat1622float2(hp1[k]);
        sum1 = fmaf(hv.x, hv.x, sum1);
        sum1 = fmaf(hv.y, hv.y, sum1);
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_xor_sync(all_lanes, sum0, offset);
    sum1 += __shfl_xor_sync(all_lanes, sum1, offset);
  }
  if (lane == 0) {
    warp_sum[0][warp] = sum0;
    warp_sum[1][warp] = sum1;
  }
  __syncthreads();
  float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) {
    ts0 += warp_sum[0][w];
    ts1 += warp_sum[1][w];
  }
  const float inv0 = rsqrtf(ts0 / float(cols) + a.eps);
  const float inv1 = rsqrtf(ts1 / float(cols) + a.eps);

  const float* sh_ptr0 = a.shift + std::size_t(mod0) * a.stride;
  const float* sc_ptr0 = a.scale + std::size_t(mod0) * a.stride;
  const float* sh_ptr1 = a.shift + std::size_t(mod1) * a.stride;
  const float* sc_ptr1 = a.scale + std::size_t(mod1) * a.stride;
  const bool same_mod = (mod0 == mod1);
  const std::uint64_t pol_last = l2::policy<l2::Evict::last>();

  const int st_lane = swz_staged_u4(lane);
  const int st_t0 = swz_staged_u4(2 * t);
  const int st_t1 = swz_staged_u4(2 * t + 1);
#pragma unroll
  for (int g0 = 0; g0 < StridedPasses; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    const uint4 wraw = l2::ld_cached<l2::Evict::last>(a.weight + c, pol_last);
    const float4 sh0 = ld_f4_last(sh_ptr0 + c, pol_last);
    const float4 sh1 = ld_f4_last(sh_ptr0 + c + 4, pol_last);
    const float4 sc0 = add1_f4(ld_f4_last(sc_ptr0 + c, pol_last));
    const float4 sc1 = add1_f4(ld_f4_last(sc_ptr0 + c + 4, pol_last));
    smem.staged[g * 32 + st_lane] = mod_bf16x8_loaded(held0[g0], wraw, sh0, sc0, sh1, sc1, inv0);
    if (has1) {
      if (same_mod) {
        held1[g0] = mod_bf16x8_loaded(held1[g0], wraw, sh0, sc0, sh1, sc1, inv1);
      } else {
        held1[g0] = mod_bf16x8_loaded(held1[g0], wraw, ld_f4_last(sh_ptr1 + c, pol_last),
                                      add1_f4(ld_f4_last(sc_ptr1 + c, pol_last)), ld_f4_last(sh_ptr1 + c + 4, pol_last),
                                      add1_f4(ld_f4_last(sc_ptr1 + c + 4, pol_last)), inv1);
      }
    }
  }
  __syncthreads();

  auto finish_staged_row = [&](int out_idx) {
    float v[Passes][16];
    float peak = 0.f;
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g < n_groups) unpack_u4_to_f16(smem.staged[g * 32 + st_t0], smem.staged[g * 32 + st_t1], v[p]);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
    if (lane == 0) warp_peak[warp] = peak;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < norm_warps; ++w) peak = fmaxf(peak, warp_peak[w]);
    const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
    if (tid == 0) scale[out_idx] = top / 127.f;
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      store_q16_cs(v[p], inv_scale, codes + std::size_t(out_idx) * cols + g * group + 16 * t);
    }
  };

  finish_staged_row(idx0);
  if (has1) {
    __syncthreads();
#pragma unroll
    for (int g0 = 0; g0 < StridedPasses; ++g0) {
      const int g = warp + g0 * norm_warps;
      if (g < n_groups) smem.staged[g * 32 + st_lane] = held1[g0];
    }
    __syncthreads();
    finish_staged_row(idx1);
  }
}

template <int Passes, int StridedPasses, bool HasResidual>
__global__ void __launch_bounds__(norm_warps * 32, (Passes <= 2 && !HasResidual) ? 4 : (Passes <= 2 ? 3 : 2))
    quantize_norm_rows(NormArgs a, __nv_bfloat16* x, int begin, int rows, std::int8_t* codes, float* scale, int cols) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[Passes <= 2 ? (norm_warps * StridedPasses * 32) : 1];
  } smem;
  __shared__ float warp_sum[norm_warps], warp_peak[norm_warps];
  const int index = int(blockIdx.x), row = begin + index;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  int mod = 0;
  if (lane == 0) mod = norm::find_mod(a.ranges, a.count, a.row_mod, row);
  mod = __shfl_sync(all_lanes, mod, 0);
  const std::size_t base = std::size_t(row) * cols;
  const float *row_shift = a.shift + std::size_t(mod) * a.stride, *row_scale = a.scale + std::size_t(mod) * a.stride;

  uint4 held[Passes][2];
  float sum = 0.f;
  if constexpr (Passes <= 2) {
    const int st_lane = swz_staged_u4(lane);
    const int st_t0 = swz_staged_u4(2 * t);
    const int st_t1 = swz_staged_u4(2 * t + 1);
#pragma unroll
    for (int g0 = 0; g0 < StridedPasses; ++g0) {
      const int g = warp + g0 * norm_warps;
      if (g >= n_groups) continue;
      const int c = g * group + 8 * lane;
      uint4 raw = *reinterpret_cast<const uint4*>(x + base + c);
      if constexpr (HasResidual) {
        const uint4 yraw = *reinterpret_cast<const uint4*>(a.y + base + c);
        const float4* gp = reinterpret_cast<const float4*>(a.gate + std::size_t(mod) * a.stride + c);
        auto* hp = reinterpret_cast<__nv_bfloat162*>(&raw);
        const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yraw);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float4 gv = __ldg(gp + q);
          const float2 h0 = __bfloat1622float2(hp[2 * q]), y0 = __bfloat1622float2(yp[2 * q]);
          const __nv_bfloat162 n0 = __floats2bfloat162_rn(fmaf(y0.x, gv.x, h0.x), fmaf(y0.y, gv.y, h0.y));
          hp[2 * q] = n0;
          const float2 f0 = __bfloat1622float2(n0);
          sum = fmaf(f0.x, f0.x, sum);
          sum = fmaf(f0.y, f0.y, sum);
          const float2 h1 = __bfloat1622float2(hp[2 * q + 1]), y1 = __bfloat1622float2(yp[2 * q + 1]);
          const __nv_bfloat162 n1 = __floats2bfloat162_rn(fmaf(y1.x, gv.z, h1.x), fmaf(y1.y, gv.w, h1.y));
          hp[2 * q + 1] = n1;
          const float2 f1 = __bfloat1622float2(n1);
          sum = fmaf(f1.x, f1.x, sum);
          sum = fmaf(f1.y, f1.y, sum);
        }
        *reinterpret_cast<uint4*>(x + base + c) = raw;
      } else {
        const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 hv = __bfloat1622float2(hp[k]);
          sum = fmaf(hv.x, hv.x, sum);
          sum = fmaf(hv.y, hv.y, sum);
        }
      }
      smem.staged[g * 32 + st_lane] = raw;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(all_lanes, sum, offset);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g < n_groups) {
        held[p][0] = smem.staged[g * 32 + st_t0];
        held[p][1] = smem.staged[g * 32 + st_t1];
      }
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      const int col = g * group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        uint4 raw = *reinterpret_cast<const uint4*>(x + base + c);
        if constexpr (HasResidual) {
          const uint4 yraw = *reinterpret_cast<const uint4*>(a.y + base + c);
          const float4* gp = reinterpret_cast<const float4*>(a.gate + std::size_t(mod) * a.stride + c);
          auto* hp = reinterpret_cast<__nv_bfloat162*>(&raw);
          const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yraw);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const float4 gv = __ldg(gp + q);
            const float2 h0 = __bfloat1622float2(hp[2 * q]), y0 = __bfloat1622float2(yp[2 * q]);
            const __nv_bfloat162 n0 = __floats2bfloat162_rn(fmaf(y0.x, gv.x, h0.x), fmaf(y0.y, gv.y, h0.y));
            hp[2 * q] = n0;
            const float2 f0 = __bfloat1622float2(n0);
            sum = fmaf(f0.x, f0.x, sum);
            sum = fmaf(f0.y, f0.y, sum);
            const float2 h1 = __bfloat1622float2(hp[2 * q + 1]), y1 = __bfloat1622float2(yp[2 * q + 1]);
            const __nv_bfloat162 n1 = __floats2bfloat162_rn(fmaf(y1.x, gv.z, h1.x), fmaf(y1.y, gv.w, h1.y));
            hp[2 * q + 1] = n1;
            const float2 f1 = __bfloat1622float2(n1);
            sum = fmaf(f1.x, f1.x, sum);
            sum = fmaf(f1.y, f1.y, sum);
          }
          *reinterpret_cast<uint4*>(x + base + c) = raw;
        } else {
          const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 hv = __bfloat1622float2(hp[k]);
            sum = fmaf(hv.x, hv.x, sum);
            sum = fmaf(hv.y, hv.y, sum);
          }
        }
        held[p][s] = raw;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(all_lanes, sum, offset);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
  }
  float total_ss = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) total_ss += warp_sum[w];
  const float inverse = rsqrtf(total_ss / float(cols) + a.eps);

  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * norm_half_warps;
    if (g < n_groups) {
      const int col = g * group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(a.weight + c));
        const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&held[p][s]);
        const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float4* shp = reinterpret_cast<const float4*>(row_shift + c);
        const float4* scp = reinterpret_cast<const float4*>(row_scale + c);
        norm_pair4(hp, wp, __ldg(shp), __ldg(scp), inverse, &v[p][8 * s]);
        norm_pair4(hp + 2, wp + 2, __ldg(shp + 1), __ldg(scp + 1), inverse, &v[p][8 * s + 4]);
      }
      rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    }
    // Stops ptxas hoisting pass p+1 parameter loads ahead of pass p rotate_group16 (0 spills).
    asm volatile("" : "+f"(peak));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
  if (tid == 0) scale[index] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * norm_half_warps;
    if (g >= n_groups) continue;
    *reinterpret_cast<uint4*>(codes + std::size_t(index) * cols + g * group + 16 * t) = make_uint4(
        pack_s8x4_fast(v[p][0] * inv_scale, v[p][1] * inv_scale, v[p][2] * inv_scale, v[p][3] * inv_scale),
        pack_s8x4_fast(v[p][4] * inv_scale, v[p][5] * inv_scale, v[p][6] * inv_scale, v[p][7] * inv_scale),
        pack_s8x4_fast(v[p][8] * inv_scale, v[p][9] * inv_scale, v[p][10] * inv_scale, v[p][11] * inv_scale),
        pack_s8x4_fast(v[p][12] * inv_scale, v[p][13] * inv_scale, v[p][14] * inv_scale, v[p][15] * inv_scale));
  }
}

template <int Passes, int StridedPasses>
void launch_quantize_norm_exact(const NormArgs& a, bool has_residual, __nv_bfloat16* x, int begin, int rows,
                                std::int8_t* codes, float* scale, int cols, cudaStream_t stream) {
  if (has_residual) {
    quantize_norm_rows<Passes, StridedPasses, true><<<rows, norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
  } else if constexpr (Passes <= 2) {
    quantize_norm_rows_pair<Passes, StridedPasses><<<div_up(rows, 2), norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
  } else {
    quantize_norm_rows<Passes, StridedPasses, false><<<rows, norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_quantize_norm(int n_groups, const NormArgs& a, bool has_residual, __nv_bfloat16* x, int begin, int rows,
                          std::int8_t* codes, float* scale, int cols, cudaStream_t stream) {
  if (n_groups <= norm_warps) {
    launch_quantize_norm_exact<1, 1>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_half_warps) {
    launch_quantize_norm_exact<1, 2>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_warps * 3) {
    if (!has_residual) {
      quantize_norm_rows_pair_g21<<<div_up(rows, 2), norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
      CUDA_CHECK(cudaGetLastError());
    } else {
      launch_quantize_norm_exact<2, 3>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
    }
  } else if (n_groups <= norm_half_warps * 2) {
    launch_quantize_norm_exact<2, 4>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_half_warps * 3) {
    launch_quantize_norm_exact<3, 1>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_half_warps * 4) {
    launch_quantize_norm_exact<4, 1>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else {
    throw std::runtime_error("int8 quantize_norm: " + std::to_string(cols) + " columns exceed its " + std::to_string(group * norm_half_warps * max_norm_passes));
  }
}

template <class ThreadMap>
struct VisitorGateGather {
  struct Arguments {
    const float* table = nullptr;
    int stride = 0;
    const norm::Range* ranges = nullptr;
    int count = 0, begin = 0;
    const std::int32_t* row_mod = nullptr;
  };
  using Params = Arguments;
  struct SharedStorage {};

  static constexpr int Stages = ThreadMap::Stages;
  static constexpr int vec_bits = ThreadMap::kElementsPerAccess * cutlass::sizeof_bits<float>::value;
  using VecType = cutlass::uint_bit_t<cute::min(128, vec_bits)>;
  static constexpr int VecLength = sizeof(VecType) / sizeof(float);

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  CUTLASS_HOST_DEVICE VisitorGateGather() {}
  CUTLASS_HOST_DEVICE VisitorGateGather(Params const& params, SharedStorage const&) : params_ptr(&params) {}

  Params const* params_ptr = nullptr;

  template <class RTensor, class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CUTLASS_DEVICE Callbacks(RTensor&& r_gate, CTensor&& c_gate, ProblemShape problem_shape, Params const* params_ptr)
        : r_gate(cute::forward<RTensor>(r_gate)), c_gate(cute::forward<CTensor>(c_gate)),
          problem_shape(problem_shape), params_ptr(params_ptr) {}

    RTensor r_gate;
    CTensor c_gate;
    ProblemShape problem_shape;
    Params const* params_ptr;

    CUTLASS_DEVICE void begin_step(int step_idx) {
      using namespace cute;
      clear(r_gate(_, _, _, step_idx % Stages));
      auto coord_v = filter(c_gate(_, _, _, step_idx));
      auto dst_v = filter(r_gate(_, _, _, step_idx % Stages));
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(dst_v); ++i) {
        const auto c = coord_v(i);
        const bool guard = elem_less(c, problem_shape);
        int mod = 0;
        if (guard) {
          const int row = params_ptr->begin + int(get<0>(c));
          mod = norm::find_mod(params_ptr->ranges, params_ptr->count, params_ptr->row_mod, row);
        }
        const void* src = params_ptr->table + std::size_t(mod) * params_ptr->stride + int(get<1>(c));
        cutlass::arch::global_load<VecType, sizeof(VecType)>(dst_v(i), src, guard);
      }
    }

    template <class ElementAccumulator, int FragmentSize>
    CUTLASS_DEVICE auto visit(int iter_idx, int, int, int frg_idx, cutlass::Array<ElementAccumulator, FragmentSize> const&) {
      using namespace cute;
      auto r_frg = recast<cutlass::Array<float, FragmentSize>>(coalesce(r_gate(_, _, _, iter_idx % Stages)));
      return r_frg(frg_idx);
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord threadblock_tile_offset, int thread_idx, ProblemShape problem_shape) {
    using namespace cute;
    auto m_dummy = make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), problem_shape,
                               make_stride(int64_t(get<1>(problem_shape)), _1{}, int64_t(0)));
    auto t_g_dummy = recast<VecType>(group_modes<3, 6>(ThreadMap::partition(m_dummy, thread_idx, threadblock_tile_offset)));
    auto r_gate = make_tensor<VecType>(make_layout(flatten(make_shape(take<0, 3>(t_g_dummy.shape()), Int<Stages>{}))));
    auto c_id = make_identity_tensor(problem_shape);
    auto c_gate = outer_partition(group_modes<3, 6>(ThreadMap::partition(c_id, thread_idx, threadblock_tile_offset)),
                                  Shape<Int<VecLength>>{}, (_0{}));
    return Callbacks<decltype(r_gate), decltype(c_gate), ProblemShape>(cute::move(r_gate), cute::move(c_gate), problem_shape, params_ptr);
  }
};

struct GemmBase {
  using Output = cutlass::bfloat16_t;
  using Layout = cutlass::layout::RowMajor;
  static constexpr int align = 16;
  static constexpr int align_out = 128 / cutlass::sizeof_bits<Output>::value;
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, WarpTile, Output, align_out, 1>;
  using Accumulator = cutlass::epilogue::threadblock::VisitorAccFetch;
  using RowScale = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, float, cute::Stride<cute::_1, cute::_0, int32_t>>;
  using ColumnScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, float, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, Output, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Times = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Plus = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
                                                                cute::Stride<int64_t, cute::_1, int64_t>>;
  using ByRow = cutlass::epilogue::threadblock::Sm80EVT<Times, Accumulator, RowScale>;
  using ByColumn = cutlass::epilogue::threadblock::Sm80EVT<Times, ByRow, ColumnScale>;
  using WithBias = cutlass::epilogue::threadblock::Sm80EVT<Plus, ByColumn, Bias>;

  template <class Epilogue, int SwizzleN = 8>
  using AdapterFor = cutlass::gemm::device::GemmUniversalAdapter<typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      std::int8_t, Layout, cutlass::ComplexTransform::kNone, align,
      std::int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, align,
      Output, Layout, align_out, std::int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, WarpTile,
      Instruction, Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>, 3,
      cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel>;
};

template <int SwizzleN>
struct Gemm : GemmBase {
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, WithBias>;
  using Adapter = AdapterFor<Epilogue, SwizzleN>;
};

struct GemmGate : GemmBase {
  using AuxLoadH = cutlass::epilogue::threadblock::VisitorAuxLoad<ThreadMap, Output, cute::Stride<int64_t, cute::_1, int64_t>>;
  using GateGather = VisitorGateGather<ThreadMap>;
  using MulAdd = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiply_add, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Fused = cutlass::epilogue::threadblock::Sm80EVT<MulAdd, WithBias, GateGather, AuxLoadH>;
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, Fused>;
  using Adapter = AdapterFor<Epilogue, 8>;
};

struct DualSwiGLU {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;

  static_assert(IteratorB::ThreadMap::Iterations::kContiguous == 1, "expected contiguous-1 B thread map");
  static_assert(IteratorB::ThreadMap::Delta::kStrided * IteratorB::ThreadMap::Iterations::kStrided == 32,
                "expected 32-col warp-raked B map so no thread straddles the 128-col gate/up split");

  static constexpr int epi_stride = 132;  // 128 + 4 float padding eliminates shared-memory bank conflicts
  struct EpiStorage {
    float gate[32][epi_stride];
    float up[32][epi_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiStorage epi;
  };
  static_assert(sizeof(EpiStorage) <= sizeof(typename Mma::SharedStorage), "epilogue must reuse mainloop smem");
};

__global__ void __launch_bounds__(256, 1)
dual_swiglu_kernel(int m, int h, int k,
                   const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                   const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                   const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
                   int swizzle_log_tile) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DualSwiGLU::SharedStorage*>(smem_raw);

  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  const int bm = tile.m(), bn = tile.n();
  if (bm * 128 >= m || bn * 128 >= h) return;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;

  DualSwiGLU::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DualSwiGLU::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  DualSwiGLU::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                               cutlass::MatrixCoord(bm * 128, 0));
  const int c0_b = DualSwiGLU::IteratorB::ThreadMap::initial_offset(tid).strided();
  const std::int8_t* ptr_b = c0_b >= 128 ? (w + std::int64_t(h - 128) * k) : w;
  DualSwiGLU::IteratorB iter_b(params_b, const_cast<std::int8_t*>(ptr_b), cutlass::MatrixCoord(k, 2 * h), tid,
                               cutlass::MatrixCoord(0, bn * 128));

  DualSwiGLU::Mma mma(smem.main_loop, tid, warp, lane);
  DualSwiGLU::Mma::FragmentC accum;
  accum.clear();
  mma((k + 63) / 64, accum, iter_a, iter_b, accum);
  __syncthreads();

  const int wm = warp & 1, wn = warp >> 1, is_up = wn >> 1;
  const int g = lane >> 2, t = lane & 3;
  const int m_base = bm * 128 + wm * 64;
  const int n_base = is_up * h + bn * 128 + (wn & 1) * 64;
  float (*dst_tile)[DualSwiGLU::epi_stride] = is_up ? smem.epi.up : smem.epi.gate;

  float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int col = n_base + ni * 8 + 2 * t;
    const float2 ws = *reinterpret_cast<const float2*>(w_scale + col);
    ws0[ni] = ws.x, ws1[ni] = ws.y;
    if (bias) {
      const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
      b0[ni] = bp.x, b1[ni] = bp.y;
    } else {
      b0[ni] = 0.f, b1[ni] = 0.f;
    }
  }

  const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
  const int row_in_step = tid >> 4, col_vec = (tid & 15) * 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m_base + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = r0 < m ? x_scale[r0] : 0.f;
    const float xs1 = r1 < m ? x_scale[r1] : 0.f;
    const int r0_loc = wm * 16 + g, r1_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = (wn & 1) * 64 + ni * 8 + 2 * t;
      const std::int32_t* d = acc + (mi + ni * 4) * 4;
      *reinterpret_cast<float2*>(&dst_tile[r0_loc][c_loc]) = {float(d[0]) * xs0 * ws0[ni] + b0[ni],
                                                              float(d[1]) * xs0 * ws1[ni] + b1[ni]};
      *reinterpret_cast<float2*>(&dst_tile[r1_loc][c_loc]) = {float(d[2]) * xs1 * ws0[ni] + b0[ni],
                                                              float(d[3]) * xs1 * ws1[ni] + b1[ni]};
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const int r_loc = w * 16 + row_in_step;
      const int r_glob = bm * 128 + w * 64 + mi * 16 + row_in_step;
      if (r_glob < m) {
        const float4 g0 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec]);
        const float4 g1 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec + 4]);
        const float4 u0 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec]);
        const float4 u1 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec + 4]);
        uint4 vo;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        po[0] = __floats2bfloat162_rn(__fdividef(g0.x, 1.f + __expf(-g0.x)) * u0.x,
                                      __fdividef(g0.y, 1.f + __expf(-g0.y)) * u0.y);
        po[1] = __floats2bfloat162_rn(__fdividef(g0.z, 1.f + __expf(-g0.z)) * u0.z,
                                      __fdividef(g0.w, 1.f + __expf(-g0.w)) * u0.w);
        po[2] = __floats2bfloat162_rn(__fdividef(g1.x, 1.f + __expf(-g1.x)) * u1.x,
                                      __fdividef(g1.y, 1.f + __expf(-g1.y)) * u1.y);
        po[3] = __floats2bfloat162_rn(__fdividef(g1.z, 1.f + __expf(-g1.z)) * u1.z,
                                      __fdividef(g1.w, 1.f + __expf(-g1.w)) * u1.w);
        l2::st16<l2::Evict::first>(y + std::size_t(r_glob) * h + bn * 128 + col_vec, vo, l2::policy<l2::Evict::first>());
      }
    }
    if (mi < 3) __syncthreads();
  }
}

struct DirectGemm {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;

  static constexpr int epi_stride = 264;
  struct EpiStorage {
    __nv_bfloat16 bf16[32][epi_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiStorage epi;
  };
  static_assert(sizeof(EpiStorage) <= sizeof(typename Mma::SharedStorage));
};

template <bool IsGate, int SwizzleN>
__global__ void __launch_bounds__(256, 1)
direct_gemm_kernel(int m, int n, int k,
                   const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                   const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                   const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
                   Gate gate, int swizzle_log_tile) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DirectGemm::SharedStorage*>(smem_raw);

  cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN> swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  const int bm = tile.m(), bn = tile.n();
  if (bm * 128 >= m || bn * 256 >= n) return;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;

  DirectGemm::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DirectGemm::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  DirectGemm::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                               cutlass::MatrixCoord(bm * 128, 0));
  DirectGemm::IteratorB iter_b(params_b, const_cast<std::int8_t*>(w), cutlass::MatrixCoord(k, n), tid,
                               cutlass::MatrixCoord(0, bn * 256));

  DirectGemm::Mma mma(smem.main_loop, tid, warp, lane);
  DirectGemm::Mma::FragmentC accum;
  accum.clear();
  mma((k + 63) / 64, accum, iter_a, iter_b, accum);
  __syncthreads();

  const int wm = warp & 1, wn = warp >> 1;
  const int g = lane >> 2, t = lane & 3;
  const int m_base = bm * 128 + wm * 64;
  const int n_base = bn * 256 + wn * 64;

  float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int col = n_base + ni * 8 + 2 * t;
    if (col < n) {
      const float2 ws = *reinterpret_cast<const float2*>(w_scale + col);
      ws0[ni] = ws.x, ws1[ni] = ws.y;
      if (bias) {
        const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
        b0[ni] = bp.x, b1[ni] = bp.y;
      } else {
        b0[ni] = 0.f, b1[ni] = 0.f;
      }
    } else {
      ws0[ni] = ws1[ni] = b0[ni] = b1[ni] = 0.f;
    }
  }

  const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const int c_glob = bn * 256 + lane * 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m_base + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = r0 < m ? x_scale[r0] : 0.f;
    const float xs1 = r1 < m ? x_scale[r1] : 0.f;
    const int r0_loc = wm * 16 + g, r1_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = wn * 64 + ni * 8 + 2 * t;
      const std::int32_t* d = acc + (mi + ni * 4) * 4;
      *reinterpret_cast<__nv_bfloat162*>(&smem.epi.bf16[r0_loc][c_loc]) = __floats2bfloat162_rn(
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[0]), xs0), ws0[ni]), b0[ni]),
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[1]), xs0), ws1[ni]), b1[ni]));
      *reinterpret_cast<__nv_bfloat162*>(&smem.epi.bf16[r1_loc][c_loc]) = __floats2bfloat162_rn(
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[2]), xs1), ws0[ni]), b0[ni]),
          __fadd_rn(__fmul_rn(__fmul_rn(float(d[3]), xs1), ws1[ni]), b1[ni]));
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int r_loc = warp + step * 8;
      const int w_m = r_loc >> 4, r_in_16 = r_loc & 15;
      const int r_glob = bm * 128 + w_m * 64 + mi * 16 + r_in_16;
      if (r_glob < m && c_glob < n) {
        const uint4 vo = *reinterpret_cast<const uint4*>(&smem.epi.bf16[r_loc][lane * 8]);
        if constexpr (!IsGate) {
          l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(r_glob) * n + c_glob),
                             *reinterpret_cast<const float4*>(&vo));
        } else {
          const int h_row = gate.begin + r_glob;
          int mod = 0;
          if (lane == 0) mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, h_row);
          mod = __shfl_sync(all_lanes, mod, 0);
          __nv_bfloat16* h_ptr = gate.h + std::size_t(h_row) * n + c_glob;
          const uint4 h_raw = l2::ld_kv<l2::Evict::first>(h_ptr, pol);
          const float* g_ptr = gate.table + std::size_t(mod) * gate.stride + c_glob;
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
          const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&vo);
          const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&h_raw);
          uint4 out_u;
          auto* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
          {
            const float2 y0 = __bfloat1622float2(yp[0]), h0 = __bfloat1622float2(hp[0]);
            op[0] = __floats2bfloat162_rn(fmaf(y0.x, g0.x, h0.x), fmaf(y0.y, g0.y, h0.y));
            const float2 y1 = __bfloat1622float2(yp[1]), h1 = __bfloat1622float2(hp[1]);
            op[1] = __floats2bfloat162_rn(fmaf(y1.x, g0.z, h1.x), fmaf(y1.y, g0.w, h1.y));
          }
          {
            const float2 y2 = __bfloat1622float2(yp[2]), h2 = __bfloat1622float2(hp[2]);
            op[2] = __floats2bfloat162_rn(fmaf(y2.x, g1.x, h2.x), fmaf(y2.y, g1.y, h2.y));
            const float2 y3 = __bfloat1622float2(yp[3]), h3 = __bfloat1622float2(hp[3]);
            op[3] = __floats2bfloat162_rn(fmaf(y3.x, g1.z, h3.x), fmaf(y3.y, g1.w, h3.y));
          }
          l2::store_f32x4_cs(reinterpret_cast<float*>(h_ptr), *reinterpret_cast<const float4*>(&out_u));
        }
      }
    }
    if (mi < 3) __syncthreads();
  }
}

struct DualSwiGLUQuant {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;

  static constexpr int epi_stride = 132;
  static constexpr int max_persistent_ctas = 256;
  struct EpiPair {
    __nv_bfloat16 sX1[128 * 128];
    float gate[16][epi_stride];
    float up[16][epi_stride];
  };
  struct RotStage {
    __nv_bfloat16 sX1[128 * 128];
    float rot[16 * smem_group_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiPair epi;
    RotStage rot;
  };
  static_assert(sizeof(SharedStorage) <= 73728);
};

template <bool EmitAct, bool StreamStore>
__global__ void __launch_bounds__(256, 1)
dual_swiglu_quant_kernel(int m, int h, int k,
                         const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                         const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                         const __nv_bfloat16* __restrict__ bias,
                         std::int8_t* __restrict__ fc2_codes, unsigned* __restrict__ row_peak_u32,
                         float* __restrict__ group_peak, __nv_bfloat16* __restrict__ sx0_slots,
                         __nv_bfloat16* __restrict__ act_out, bool small_l2) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DualSwiGLUQuant::SharedStorage*>(smem_raw);

  const int m_tiles = (m + 127) >> 7;
  const int n_groups = h >> 8;
  const int total_tiles = m_tiles * n_groups;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1, is_up = wn >> 1;
  const int g = lane >> 2, t4 = lane & 3;
  const int row_in_step = tid >> 4, col_vec = (tid & 15) * 8;
  const int sub_hw = lane >> 4, t16 = lane & 15, hw = warp * 2 + sub_hw;
  const unsigned half_mask = sub_hw == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm_rot = smem.rot.rot + hw * smem_group_stride;
  const int c_off = (t16 & 7) * 16;

  DualSwiGLUQuant::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DualSwiGLUQuant::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  const int c0_b = DualSwiGLUQuant::IteratorB::ThreadMap::initial_offset(tid).strided();
  const std::int8_t* ptr_b = c0_b >= 128 ? (w + std::int64_t(h - 128) * k) : w;
  float (*dst_tile)[DualSwiGLUQuant::epi_stride] = is_up ? smem.epi.up : smem.epi.gate;
  __nv_bfloat16* sx0_cta = sx0_slots + std::size_t(blockIdx.x) * (128 * 128);
  const std::uint64_t pl = l2::policy<l2::Evict::last>();
  const std::uint64_t pf = l2::policy<l2::Evict::first>();

#pragma unroll 1
  for (int tile_id = int(blockIdx.x); tile_id < total_tiles; tile_id += int(gridDim.x)) {
    const int grp_n = small_l2 ? 4 : 8;
    const int grp_tiles = grp_n * m_tiles;
    const int gid = tile_id / grp_tiles;
    const int first_n = gid * grp_n;
    const int gn = min(grp_n, n_groups - first_n);
    const int rem = tile_id - gid * grp_tiles;
    const int tg = first_n + (rem % gn);
    const int bm = (gid & 1) ? (m_tiles - 1 - (rem / gn)) : (rem / gn);

#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const int bn = tg * 2 + sub;
      DualSwiGLUQuant::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                                        cutlass::MatrixCoord(bm * 128, 0));
      DualSwiGLUQuant::IteratorB iter_b(params_b, const_cast<std::int8_t*>(ptr_b), cutlass::MatrixCoord(k, 2 * h), tid,
                                        cutlass::MatrixCoord(0, bn * 128));
      DualSwiGLUQuant::Mma mma(smem.main_loop, tid, warp, lane);
      DualSwiGLUQuant::Mma::FragmentC accum;
      accum.clear();
      mma((k + 63) / 64, accum, iter_a, iter_b, accum);
      __syncthreads();

      const int n_base = is_up * h + bn * 128 + (wn & 1) * 64;
      float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int col = n_base + ni * 8 + 2 * t4;
        const float2 ws = __ldg(reinterpret_cast<const float2*>(w_scale + col));
        ws0[ni] = ws.x, ws1[ni] = ws.y;
        if (bias) {
          const float2 bp = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(bias + col)));
          b0[ni] = bp.x, b1[ni] = bp.y;
        } else {
          b0[ni] = 0.f, b1[ni] = 0.f;
        }
      }

      const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int w_m = 0; w_m < 2; ++w_m) {
          if (wm == w_m) {
            const int r0 = bm * 128 + w_m * 64 + mi * 16 + g, r1 = r0 + 8;
            const float xs0 = r0 < m ? x_scale[r0] : 0.f;
            const float xs1 = r1 < m ? x_scale[r1] : 0.f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
              const int c_loc = (wn & 1) * 64 + ni * 8 + 2 * t4;
              const std::int32_t* d = acc + (mi + ni * 4) * 4;
              *reinterpret_cast<float2*>(&dst_tile[g][c_loc]) = {float(d[0]) * xs0 * ws0[ni] + b0[ni],
                                                                 float(d[1]) * xs0 * ws1[ni] + b1[ni]};
              *reinterpret_cast<float2*>(&dst_tile[g + 8][c_loc]) = {float(d[2]) * xs1 * ws0[ni] + b0[ni],
                                                                     float(d[3]) * xs1 * ws1[ni] + b1[ni]};
            }
          }
          __syncthreads();
          const int r_tile = w_m * 64 + mi * 16 + row_in_step;
          const int r_glob = bm * 128 + r_tile;
          if (r_glob < m) {
            const float4 g0 = *reinterpret_cast<const float4*>(&smem.epi.gate[row_in_step][col_vec]);
            const float4 g1 = *reinterpret_cast<const float4*>(&smem.epi.gate[row_in_step][col_vec + 4]);
            const float4 u0 = *reinterpret_cast<const float4*>(&smem.epi.up[row_in_step][col_vec]);
            const float4 u1 = *reinterpret_cast<const float4*>(&smem.epi.up[row_in_step][col_vec + 4]);
            uint4 vo;
            auto* po = reinterpret_cast<__nv_bfloat162*>(&vo);
            po[0] = __floats2bfloat162_rn(__fdividef(g0.x, 1.f + __expf(-g0.x)) * u0.x,
                                          __fdividef(g0.y, 1.f + __expf(-g0.y)) * u0.y);
            po[1] = __floats2bfloat162_rn(__fdividef(g0.z, 1.f + __expf(-g0.z)) * u0.z,
                                          __fdividef(g0.w, 1.f + __expf(-g0.w)) * u0.w);
            po[2] = __floats2bfloat162_rn(__fdividef(g1.x, 1.f + __expf(-g1.x)) * u1.x,
                                          __fdividef(g1.y, 1.f + __expf(-g1.y)) * u1.y);
            po[3] = __floats2bfloat162_rn(__fdividef(g1.z, 1.f + __expf(-g1.z)) * u1.z,
                                          __fdividef(g1.w, 1.f + __expf(-g1.w)) * u1.w);
            if (sub == 0) {
              l2::st16<l2::Evict::last>(sx0_cta + r_tile * 128 + col_vec, vo, pl);
            } else {
              *reinterpret_cast<uint4*>(&smem.epi.sX1[r_tile * 128 + col_vec]) = vo;
            }
            if constexpr (EmitAct) {
              l2::store_f32x4_cs(
                  reinterpret_cast<float*>(act_out + std::size_t(r_glob) * h + tg * 256 + sub * 128 + col_vec),
                  *reinterpret_cast<const float4*>(&vo));
            }
          }
          __syncthreads();
        }
      }
    }

#pragma unroll 1
    for (int ri = 0; ri < 8; ++ri) {
      const int r_tile = ri * 16 + hw;
      const int r_glob = bm * 128 + r_tile;
      if (r_glob < m) {
        float v[16];
        if (t16 < 8) {
          const __nv_bfloat16* sp = sx0_cta + r_tile * 128 + c_off;
          unpack_u4_to_f16(l2::ld_kv<l2::Evict::first>(sp, pf), l2::ld_kv<l2::Evict::first>(sp + 8, pf), v);
        } else {
          const __nv_bfloat16* sp = &smem.rot.sX1[r_tile * 128 + c_off];
          unpack_u4_to_f16(*reinterpret_cast<const uint4*>(sp), *reinterpret_cast<const uint4*>(sp + 8), v);
        }
        rotate_group16(v, sm_rot, t16, half_mask);
        float g_peak = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) g_peak = fmaxf(g_peak, fabsf(v[j]));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) g_peak = fmaxf(g_peak, __shfl_xor_sync(half_mask, g_peak, off));
        if (t16 == 0) {
          atomicMax(row_peak_u32 + r_glob, __float_as_uint(g_peak));
          group_peak[std::size_t(r_glob) * n_groups + tg] = g_peak;
        }
        const float inv_g = 127.f / fmaxf(g_peak, 1e-30f);
        std::int8_t* dst = fc2_codes + std::size_t(r_glob) * h + tg * 256 + t16 * 16;
        const uint4 packed = make_uint4(
            pack_s8x4_fast(v[0] * inv_g, v[1] * inv_g, v[2] * inv_g, v[3] * inv_g),
            pack_s8x4_fast(v[4] * inv_g, v[5] * inv_g, v[6] * inv_g, v[7] * inv_g),
            pack_s8x4_fast(v[8] * inv_g, v[9] * inv_g, v[10] * inv_g, v[11] * inv_g),
            pack_s8x4_fast(v[12] * inv_g, v[13] * inv_g, v[14] * inv_g, v[15] * inv_g));
        if constexpr (StreamStore) {
          l2::store_f32x4_cs(reinterpret_cast<float*>(dst), *reinterpret_cast<const float4*>(&packed));
        } else {
          *reinterpret_cast<uint4*>(dst) = packed;
        }
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256, 4)
finalize_swiglu_quant_kernel(int rows, int h, std::int8_t* __restrict__ codes, float* __restrict__ scale,
                             const unsigned* __restrict__ row_peak_u32, const float* __restrict__ group_peak) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const int tid = int(threadIdx.x);
  const float r_peak = __uint_as_float(row_peak_u32[row]);
  const float top = fmaxf(r_peak, 1e-30f);
  if (tid == 0) scale[row] = top / 127.f;
  if (!(r_peak > 0.f)) return;
  const float inv_r = 1.f / r_peak;
  const int n_groups = h >> 8;
  const int chunks = h >> 4;
  auto* row_u4 = reinterpret_cast<uint4*>(codes + std::size_t(row) * h);
  const float* gp = group_peak + std::size_t(row) * n_groups;
  for (int ch = tid; ch < chunks; ch += 256) {
    const float g_peak = gp[ch >> 4];
    if (g_peak <= 0.f || g_peak == r_peak) continue;
    const float ratio = g_peak * inv_r;
    const uint4 raw = row_u4[ch];
    const auto* b = reinterpret_cast<const std::int8_t*>(&raw);
    const uint4 out = make_uint4(
        pack_s8x4_fast(float(b[0]) * ratio, float(b[1]) * ratio, float(b[2]) * ratio, float(b[3]) * ratio),
        pack_s8x4_fast(float(b[4]) * ratio, float(b[5]) * ratio, float(b[6]) * ratio, float(b[7]) * ratio),
        pack_s8x4_fast(float(b[8]) * ratio, float(b[9]) * ratio, float(b[10]) * ratio, float(b[11]) * ratio),
        pack_s8x4_fast(float(b[12]) * ratio, float(b[13]) * ratio, float(b[14]) * ratio, float(b[15]) * ratio));
    row_u4[ch] = out;
  }
}

template <class Adapter>
void run_gemm(const typename Adapter::Arguments& args, cudaStream_t stream, const char* what) {
  Adapter gemm;
  if (const cutlass::Status status = gemm.can_implement(args); status != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(status));
  if (const cutlass::Status run = gemm(args, nullptr, stream); run != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(run));
  CUDA_CHECK(cudaGetLastError());
}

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

}

namespace int8 {

std::size_t coded_bytes(Input, int rows, int cols) {
  return round_up(std::size_t(rows) * cols, 256) + round_up(std::size_t(rows) * sizeof(float), 256);
}

CodedBuf coded_at(void* memory, int rows, int cols) {
  auto* codes = static_cast<std::int8_t*>(memory);
  auto* scale = reinterpret_cast<float*>(codes + round_up(std::size_t(rows) * cols, 256));
  return {.codes = codes, .scale = scale, .rows = rows, .cols = cols};
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream) {
  const CodedBuf out = coded_at(memory, rows, cols);
  if (input == Input::plain) {
    quantize_to<false>(Activations<Input::plain>{x}, out.codes, out.scale, rows, cols, false, 0, stream);
  } else if (input == Input::gelu_tanh) {
    quantize_to<false>(Activations<Input::gelu_tanh>{x}, out.codes, out.scale, rows, cols, false, 0, stream);
  } else {
    quantize_to<false>(Activations<Input::swiglu>{x}, out.codes, out.scale, rows, cols, false, 0, stream);
  }
  return out.view();
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory, cudaStream_t stream) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(norm.weight), static_cast<const void*>(norm.shift),
                        static_cast<const void*>(norm.scale)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: rows and tables must be 16-byte aligned");
  if (norm.residual) {
    for (const void* p : {static_cast<const void*>(norm.residual->y), static_cast<const void*>(norm.residual->gate)})
      if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: residual rows and gate must be 16-byte aligned");
  }
  if (norm.stride % 8 != 0) throw std::invalid_argument("int8 quantize_norm: the table stride must be a multiple of 8");
  const CodedBuf out = coded_at(memory, rows, cols);
  if (rows > 0) {
    const NormArgs args{.weight = norm.weight, .eps = norm.eps, .shift = norm.shift, .scale = norm.scale,
                        .gate = norm.residual ? norm.residual->gate : nullptr, .y = norm.residual ? norm.residual->y : nullptr,
                        .stride = norm.stride, .count = norm.count, .ranges = norm.ranges, .row_mod = norm.row_mod};
    const int n_groups = cols / group;
    launch_quantize_norm(n_groups, args, norm.residual.has_value(), x, begin, rows, out.codes, out.scale, cols, stream);
  }
  return out.view();
}

template <int SwizzleN>
void launch_multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  using G = Gemm<SwizzleN>;
  using Epilogue = typename G::Epilogue;
  const int m = x.rows, n = w.rows, k = w.cols;
  typename Epilogue::Arguments epilogue{
      {{{{}, {const_cast<float*>(x.scale), 0.f, {cute::_1{}, cute::_0{}, m}}, {}}, {w.scale, 0.f, {cute::_0{}, cute::_1{}, n}}, {}},
       {const_cast<typename G::Output*>(reinterpret_cast<const typename G::Output*>(w.bias)), typename G::Output(0), {cute::_0{}, cute::_1{}, n}},
       {}},
      {reinterpret_cast<typename G::Output*>(y), {int64_t(n), cute::_1{}, int64_t(m) * n}}};
  const typename G::Adapter::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x.codes, w.codes,
                                            nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
  run_gemm<typename G::Adapter>(args, stream, "int8 multiply");
}

template <bool IsGate>
void launch_direct_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, const Gate& gate, bool small_l2,
                        cudaStream_t stream) {
  const int m = x.rows, n = w.rows, k = w.cols;
  constexpr std::size_t smem_bytes = sizeof(DirectGemm::SharedStorage);
  auto run = [&]<int Swz>() {
    kernels::configure_smem<direct_gemm_kernel<IsGate, Swz>>(int(smem_bytes));
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swz> swizzle;
    const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({m, n, k}, {128, 256, 64}, 1);
    direct_gemm_kernel<IsGate, Swz><<<swizzle.get_grid_shape(grid_shape), 256, smem_bytes, stream>>>(
        m, n, k, static_cast<const std::int8_t*>(x.codes), x.scale, static_cast<const std::int8_t*>(w.codes), w.scale,
        w.bias, y, gate, swizzle.get_log_tile(grid_shape));
    CUDA_CHECK(cudaGetLastError());
  };
  if (small_l2 && m >= 8192) run.template operator()<4>();
  else run.template operator()<8>();
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (x.rows == 0) return;
  if (kernels::device_cc() < 80) {
    launch_sm75_int8_gemm<Sm75Int8Mode::plain>(x, w, y, Gate{}, stream);
    return;
  }
  const bool small_l2 = device_l2_bytes() < (32ull << 20);
  if (w.rows >= 16384 && (w.rows % 8 == 0) && (w.cols % 16 == 0) &&
      (reinterpret_cast<std::uintptr_t>(y) % 16 == 0)) {
    launch_direct_gemm<false>(x, w, y, Gate{}, small_l2, stream);
    return;
  }
  // GPUs with < 32 MiB L2 use Swizzle<4> for tall M >= 8192 to avoid L2 thrash; bit-identical to Swizzle<8>.
  if (small_l2 && x.rows >= 8192) launch_multiply<4>(x, w, y, stream);
  else launch_multiply<8>(x, w, y, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_gate: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 8 != 0 || gate.stride % 8 != 0) throw std::invalid_argument("int8 multiply_gate: width and table stride must be multiples of 8");
  for (const void* p : {static_cast<const void*>(gate.h), static_cast<const void*>(gate.table)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 multiply_gate: h and table must be 16-byte aligned");
  if (x.rows == 0) return;
  if (kernels::device_cc() < 80) {
    launch_sm75_int8_gemm<Sm75Int8Mode::gate>(x, w, nullptr, gate, stream);
    return;
  }
  const int m = x.rows, n = w.rows, k = w.cols;
  if (k % 16 == 0) {
    launch_direct_gemm<true>(x, w, nullptr, gate, device_l2_bytes() < (32ull << 20), stream);
    return;
  }
  using Epilogue = GemmGate::Epilogue;
  auto* h_at = reinterpret_cast<GemmGate::Output*>(gate.h + std::size_t(gate.begin) * n);
  const cute::Stride<int64_t, cute::_1, int64_t> h_stride{int64_t(n), cute::_1{}, int64_t(m) * n};
  Epilogue::Arguments epilogue{
      {{{{{}, {const_cast<float*>(x.scale), 0.f, {cute::_1{}, cute::_0{}, m}}, {}}, {w.scale, 0.f, {cute::_0{}, cute::_1{}, n}}, {}},
        {const_cast<GemmGate::Output*>(reinterpret_cast<const GemmGate::Output*>(w.bias)), GemmGate::Output(0), {cute::_0{}, cute::_1{}, n}},
        {}},
       {gate.table, gate.stride, gate.ranges, gate.count, gate.begin, gate.row_mod},
       {h_at, GemmGate::Output(0), h_stride},
       {}},
      {h_at, h_stride}};
  const GemmGate::Adapter::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x.codes, w.codes,
                                          nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
  run_gemm<GemmGate::Adapter>(args, stream, "int8 multiply_gate");
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 256 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight rows must be a multiple of 256");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight cols must be a multiple of 16");
  if (reinterpret_cast<std::uintptr_t>(y) % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: output must be 16-byte aligned");
  if (x.rows == 0) return;
  if (kernels::device_cc() < 80) {
    launch_sm75_int8_gemm<Sm75Int8Mode::dual_swiglu>(x, w, y, Gate{}, stream);
    return;
  }
  const int m = x.rows, h = w.rows / 2, k = w.cols;
  constexpr std::size_t smem_bytes = sizeof(DualSwiGLU::SharedStorage);
  kernels::configure_smem<dual_swiglu_kernel>(int(smem_bytes));
  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({m, h, k}, {128, 128, 64}, 1);
  const dim3 grid = swizzle.get_grid_shape(grid_shape);
  const int log_tile = swizzle.get_log_tile(grid_shape);
  dual_swiglu_kernel<<<grid, 256, smem_bytes, stream>>>(m, h, k, static_cast<const std::int8_t*>(x.codes), x.scale,
                                                        static_cast<const std::int8_t*>(w.codes), w.scale, w.bias, y, log_tile);
  CUDA_CHECK(cudaGetLastError());
}

std::size_t swiglu_quant_scratch_bytes(int rows, int h) {
  if (rows <= 0 || h <= 0) return 0;
  return round_up(std::size_t(rows) * sizeof(unsigned), std::size_t(256)) +
         round_up(std::size_t(rows) * std::size_t(h / 256) * sizeof(float), std::size_t(256)) +
         std::size_t(DualSwiGLUQuant::max_persistent_ctas) * 128 * 128 * sizeof(__nv_bfloat16);
}

Coded multiply_swiglu_quantize(const Coded& x, const Weight& w, void* fc2_codes_mem, void* scratch_f32,
                               cudaStream_t stream, __nv_bfloat16* act_out) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu_quantize: x.cols != w.cols");
  if (w.rows % 512 != 0) throw std::invalid_argument("int8 multiply_swiglu_quantize: weight rows must be a multiple of 512");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu_quantize: weight cols must be a multiple of 16");
  const int m = x.rows, h = w.rows / 2, k = w.cols;
  const CodedBuf out = coded_at(fc2_codes_mem, m, h);
  if (m == 0) return out.view();
  auto* scratch_bytes = static_cast<std::uint8_t*>(scratch_f32);
  const std::size_t peak_bytes = round_up(std::size_t(m) * sizeof(unsigned), std::size_t(256));
  const std::size_t gpeak_bytes = round_up(std::size_t(m) * std::size_t(h / 256) * sizeof(float), std::size_t(256));
  auto* row_peak_u32 = reinterpret_cast<unsigned*>(scratch_bytes);
  auto* group_peak = reinterpret_cast<float*>(scratch_bytes + peak_bytes);
  auto* sx0_slots = reinterpret_cast<__nv_bfloat16*>(scratch_bytes + peak_bytes + gpeak_bytes);
  CUDA_CHECK(cudaMemsetAsync(row_peak_u32, 0, std::size_t(m) * sizeof(unsigned), stream));

  constexpr std::size_t smem_bytes = sizeof(DualSwiGLUQuant::SharedStorage);
  const int total_tiles = ((m + 127) >> 7) * (h >> 8);
  const int grid = std::min(total_tiles, std::min(kernels::device_sm_count(), DualSwiGLUQuant::max_persistent_ctas));
  const bool small_l2 = device_l2_bytes() < (32ull << 20);
  const bool stream_store = (std::size_t(m) * h * 2ull) > device_l2_bytes();
  auto launch = [&]<bool EmitA, bool StreamS>() {
    kernels::configure_smem<dual_swiglu_quant_kernel<EmitA, StreamS>>(int(smem_bytes));
    dual_swiglu_quant_kernel<EmitA, StreamS><<<grid, 256, smem_bytes, stream>>>(
        m, h, k, static_cast<const std::int8_t*>(x.codes), x.scale, static_cast<const std::int8_t*>(w.codes),
        w.scale, w.bias, out.codes, row_peak_u32, group_peak, sx0_slots, act_out, small_l2);
  };
  auto run_s = [&]<bool EmitA>() {
    if (stream_store) launch.template operator()<EmitA, true>();
    else launch.template operator()<EmitA, false>();
  };
  if (act_out) run_s.template operator()<true>();
  else run_s.template operator()<false>();
  CUDA_CHECK(cudaGetLastError());
  finalize_swiglu_quant_kernel<<<m, 256, 0, stream>>>(m, h, out.codes, out.scale, row_peak_u32, group_peak);
  CUDA_CHECK(cudaGetLastError());
  return out.view();
}

void quantize_weight(const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to<true>(Weights{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void quantize_weight_f16(const __half* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to<true>(WeightsF16{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void quantize_weight_bf16(const __nv_bfloat16* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to<true>(WeightsBf16{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  if (w.cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(w.cols) + " columns are not a multiple of " + std::to_string(group));
  if (w.rows == 0) return;
  dequantize_rows<<<w.rows, warps * 32, 0, stream>>>(static_cast<const std::int8_t*>(w.codes), w.scale, out, w.cols);
  CUDA_CHECK(cudaGetLastError());
}

}

}
