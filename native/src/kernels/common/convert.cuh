#pragma once

#include "core/cast.cuh"
#include "kernels/common/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace h3::kernels {

using h3::to_f32;

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
  return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float round_bf16(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void store_bf16x4(uint16_t* p, float a, float b, float c, float d) {
  *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(a, b), pack_bf16x2(c, d));
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[8]) {
  return make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                    pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
  out[0] = bf16_lo_to_f32(v.x);
  out[1] = bf16_hi_to_f32(v.x);
  out[2] = bf16_lo_to_f32(v.y);
  out[3] = bf16_hi_to_f32(v.y);
  out[4] = bf16_lo_to_f32(v.z);
  out[5] = bf16_hi_to_f32(v.z);
  out[6] = bf16_lo_to_f32(v.w);
  out[7] = bf16_hi_to_f32(v.w);
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Cody-Waite 2*pi reduction before hardware __sincosf avoids libm local-memory stack spills.
__device__ __forceinline__ void sincos_cody_waite(float angle, float& s, float& c) {
  constexpr float k_inv_two_pi = 0.15915494309189533577f;
  constexpr float k_two_pi_hi = 6.28318500518798828125f;
  constexpr float k_two_pi_lo = 3.019915982909033e-7f;
  const float turns = rintf(angle * k_inv_two_pi);
  const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
  __sincosf(rem, &s, &c);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float swiglu7_f32(float gate, float up) {
  const float xg = fminf(gate, 7.0f);
  const float xu = fminf(fmaxf(up, -7.0f), 7.0f);
  const float swish = (xg < -50.0f) ? 0.0f : (xg / (1.0f + expf(-1.702f * xg)));
  return swish * (xu + 1.0f);
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* sm8) {
  return block_reduce_sum<256>(v, sm8);
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
  return warp_reduce_sum(v);
}

__device__ __forceinline__ double block_reduce_sum_256_f64(double v, double* sm8) {
  return block_reduce_sum<256>(v, sm8);
}

__device__ __forceinline__ uint32_t float_order_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint64_t pack_argmax(float score, uint32_t index) {
  return (static_cast<uint64_t>(float_order_key(score)) << 32) | (0xFFFFFFFFu - index);
}

__device__ __forceinline__ uint32_t unpack_argmax_index(uint64_t packed) {
  return 0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFu);
}

}  // namespace h3::kernels
