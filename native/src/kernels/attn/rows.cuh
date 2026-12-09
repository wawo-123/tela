#pragma once

#include "kernels/attn/phases.h"
#include "kernels/common/l2.cuh"

#include <cuda_bf16.h>

namespace h3::attn {

__host__ __device__ constexpr int key_of(int slot) {
  return 16 * (slot >> 4) + 4 * ((slot & 7) >> 1) + 2 * ((slot >> 3) & 1) + (slot & 1);
}
__host__ __device__ constexpr int slot_of(int key) {
  return 16 * (key >> 4) + 8 * ((key >> 1) & 1) + 4 * ((key >> 3) & 1) + 2 * ((key >> 2) & 1) + (key & 1);
}

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&x)[4]) {
  x[0] = __uint_as_float(u.x << 16);
  x[1] = __uint_as_float(u.x & 0xffff0000u);
  x[2] = __uint_as_float(u.y << 16);
  x[3] = __uint_as_float(u.y & 0xffff0000u);
}

__device__ __forceinline__ uint2 pack_bf16x4(const float (&x)[4]) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(x[0], x[1]), hi = __floats2bfloat162_rn(x[2], x[3]);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

__device__ __forceinline__ uint32_t pack_s8x4(float a, float b, float c, float d) {
  const uint32_t lo = __byte_perm(__float2int_rn(a), __float2int_rn(b), 0x0040);
  const uint32_t hi = __byte_perm(__float2int_rn(c), __float2int_rn(d), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ float warp_absmax4(const float (&x)[4]) {
  float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
  return a;
}

__device__ __forceinline__ void unpack_s8x4(uint32_t w, float sc, float (&x)[4]) {
  x[0] = float(static_cast<std::int8_t>(w & 0xffu)) * sc;
  x[1] = float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * sc;
  x[2] = float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * sc;
  x[3] = float(static_cast<std::int8_t>(w >> 24)) * sc;
}

__device__ __forceinline__ void store_reuse_kv_part(std::int8_t* base, std::size_t rh, std::size_t row_idx, int part,
                                                    int lane, const float (&x)[4]) {
  const std::size_t slot = std::size_t(part) * rh + row_idx;
  const float a = warp_absmax4(x), inv = a > 0.f ? 127.f / a : 0.f;
  *reinterpret_cast<uint32_t*>(base + slot * head_dim + 4 * lane) =
      pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
  if (lane == 0) reinterpret_cast<float*>(base + 2 * rh * head_dim)[slot] = a / 127.f;
}

__device__ __forceinline__ void store_reuse_kv_row(std::int8_t* base, std::size_t rh, std::size_t row_idx, int lane,
                                                   const float (&kx)[4], const float (&vx)[4]) {
  store_reuse_kv_part(base, rh, row_idx, 0, lane, kx);
  store_reuse_kv_part(base, rh, row_idx, 1, lane, vx);
}

__device__ __forceinline__ void load_reuse_kv_part(const std::int8_t* base, std::size_t rh, std::size_t row_idx,
                                                   int part, int lane, float (&out)[4]) {
  const std::size_t slot = std::size_t(part) * rh + row_idx;
  const float sc = reinterpret_cast<const float*>(base + 2 * rh * head_dim)[slot];
  unpack_s8x4(*reinterpret_cast<const uint32_t*>(base + slot * head_dim + 4 * lane), sc, out);
}

__device__ __forceinline__ void apply_norm_rope(float (&x)[4], const __nv_bfloat16* norm, const __nv_bfloat16* rope,
                                                float eps, int e, int lane) {
  float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / head_dim) + eps);
  float w[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(norm + 4 * lane), w);
  float n[4], m[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) n[i] = x[i] * r * w[i];
  const int partner = lane < 12 ? lane + 12 : lane < 24 ? lane - 12 : lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) m[i] = __shfl_sync(0xffffffffu, n[i], partner);
  if (lane >= 24) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = n[i];
    return;
  }

  const uint4* t = reinterpret_cast<const uint4*>(rope + e * 192LL + 16 * (lane % 12));
  const bool is_low = lane < 12;
  auto apply_pair = [&](uint32_t row, int i) {
    const float a = __uint_as_float(row << 16), b = __uint_as_float(row & 0xffff0000u);
    x[i] = is_low ? a * n[i] + b * m[i] : a * m[i] + b * n[i];
  };
  const uint4 t0 = t[0];
  apply_pair(is_low ? t0.x : t0.y, 0);
  apply_pair(is_low ? t0.z : t0.w, 1);
  const uint4 t1 = t[1];
  apply_pair(is_low ? t1.x : t1.y, 2);
  apply_pair(is_low ? t1.z : t1.w, 3);
}

__device__ __forceinline__ std::uint64_t tile_mask_of(const std::uint64_t* tile_valid_mask, int t, int rows) {
  const int rem = rows - t * tile;
  const std::uint64_t tail = rem >= tile ? ~0ull : (rem <= 0 ? 0ull : ((1ull << rem) - 1ull));
  return tile_valid_mask ? (__ldg(tile_valid_mask + t) & tail) : tail;
}

__device__ __forceinline__ long long kv_stride_of(const Source& src) noexcept {
  return src.kv_row_stride ? src.kv_row_stride : src.row_stride;
}

__device__ __forceinline__ void load_head_row(const __nv_bfloat16* base, const __nv_bfloat16* norm, const Source& src,
                                              int e, int h, int lane, float (&x)[4]) {
  const long long stride = (base == src.q) ? src.row_stride : kv_stride_of(src);
  unpack_bf16x4(l2::load_u32x2_cs(base + e * stride + h * src.head_stride + 4 * lane), x);
  if (src.input != Input::qkv || (src.reuse_tail && e >= src.queries)) return;
  apply_norm_rope(x, norm, src.rope, src.eps, e, lane);
}

__device__ __forceinline__ void rotate(float (&x)[4], int lane) {
  constexpr std::uint64_t lo = 0x9E3779B97F4A7C15ull, hi = 0xBF58476D1CE4E5B9ull;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 4 * lane + i;
    if ((c < 64 ? lo >> c : hi >> (c - 64)) & 1) x[i] = -x[i];
  }
  float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c, x[1] = b + d, x[2] = a - c, x[3] = b - d;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = __shfl_xor_sync(0xffffffffu, x[i], o);
      x[i] = lane & o ? y - x[i] : x[i] + y;
    }
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] *= 0.08838834764831845f;
}

}
