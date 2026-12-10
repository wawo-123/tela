#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"
#include "kernels/norm/find_mod.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace h3::linear::int4::detail {

using kernels::device_supports_pdl;

inline constexpr unsigned kAllLanes = 0xffffffffu;
inline constexpr int kBM = 128;
inline constexpr int kBN = 128;
inline constexpr int kBK = 128;
inline constexpr int kStages = 2;
inline constexpr int kThreads = 128;
inline constexpr int kRankTile = 64;
inline constexpr int kSwizzleGroup = 8;

enum class EpilogueKind : std::uint8_t { Plain, Gate, DualSwiGLU };

inline int align_stride(int rows) { return round_up(rows, 8); }

struct Bump {
  std::uint8_t* base;
  std::size_t off = 0;

  template <class T>
  T* take(std::size_t count) {
    T* ptr = base ? reinterpret_cast<T*>(base + off) : nullptr;
    off = round_up(off + count * sizeof(T), std::size_t(128));
    return ptr;
  }
};

inline constexpr int kMaxSwiGLUBranches = 4;

template <class QElem>
struct SwiGLUQuantArgs {
  const QElem* q_x;
  const __half* s_x;
  const __nv_bfloat16* lora_t;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* fc2_smooth;
  const __nv_bfloat16* fc2_lora_down;
  QElem* fc2_codes;
  __half* fc2_s_x;
  float* fc2_lora_t_f32;
  __nv_bfloat16* act_out;
  SwiGLUBranch branches[kMaxSwiGLUBranches];
  int branch_count;
  int M, N_half, K, s_x_stride, fc2_s_stride, fc1_rank;
  bool n_serpentine;
};

template <class QElem>
struct SwiGLUQuantPlan {
  SwiGLUQuantArgs<QElem> args{};
  Coded coded{};
  __nv_bfloat16* lora_t = nullptr;
  int g_tiles = 0;
  bool is_g128 = false;
};

template <class QElem, bool AllowG128>
inline SwiGLUQuantPlan<QElem> plan_swiglu_quant(const Coded& x, const Weight& fc1, const Weight& fc2,
                                                void* fc2_codes_mem, void* scratch_f32, const SwiGLUBranch* branches,
                                                int branch_count, __nv_bfloat16* act_out, const char* tag) {
  H3_CHECK(x.cols == fc1.cols, std::string(tag) + ": x.cols != fc1.cols");
  const int grp = fc2.group_size;
  const bool ok_128 = AllowG128 && grp == 128 && fc1.group_size == 128 && fc2.rank == 64 &&
                      (fc1.rank == 0 || fc1.rank == 64);
  const bool ok_256 = grp == 256 && fc1.group_size == 256 && fc2.rank == 32 && (fc1.rank == 0 || fc1.rank == 32);
  H3_CHECK(ok_128 || ok_256,
           std::string(tag) + (AllowG128 ? ": requires (g=128, r=64) or (g=256, r=32)" : ": requires g=256 and r=32"));
  H3_CHECK(fc1.rows == 2 * fc2.cols && fc2.cols % grp == 0 && fc1.cols % grp == 0 && fc2.lora_down != nullptr &&
               fc1.bias == nullptr,
           std::string(tag) + ": invalid dimensions, lora_down, or bias");
  H3_CHECK(branch_count >= 0 && branch_count <= kMaxSwiGLUBranches,
           std::string(tag) + ": branch_count out of range");
  H3_CHECK(!ok_128 || (branch_count == 0 && act_out == nullptr),
           std::string(tag) + ": branch/act_out requires g=256");

  const int rows = x.rows, cols = fc2.cols, stride = align_stride(rows);
  constexpr bool kIsS8 = std::is_same_v<QElem, std::int8_t>;
  Bump bump{static_cast<std::uint8_t*>(fc2_codes_mem)};
  auto* codes = bump.take<QElem>(kIsS8 ? (std::size_t(rows) * cols) : (std::size_t(rows) * (cols / 2)));
  auto* s_x = bump.take<__half>(std::size_t(cols / grp) * stride);
  auto* lora_t = bump.take<__nv_bfloat16>(std::size_t(rows) * fc2.rank);

  SwiGLUQuantArgs<QElem> args{
      .q_x = static_cast<const QElem*>(x.codes),
      .s_x = x.group_scale,
      .lora_t = x.lora_t,
      .q_w = static_cast<const std::uint8_t*>(fc1.codes),
      .w_scale = fc1.w_scale,
      .lora_up = fc1.lora_up,
      .fc2_smooth = fc2.smooth_scale,
      .fc2_lora_down = fc2.lora_down,
      .fc2_codes = codes,
      .fc2_s_x = s_x,
      .fc2_lora_t_f32 = static_cast<float*>(scratch_f32),
      .act_out = act_out,
      .branches = {},
      .branch_count = branch_count,
      .M = rows,
      .N_half = cols,
      .K = fc1.cols,
      .s_x_stride = x.scale_stride,
      .fc2_s_stride = stride,
      .fc1_rank = fc1.rank,
      .n_serpentine = false,
  };
  for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];
  return {args, Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, fc2.rank, grp}, lora_t, cols / grp, ok_128};
}

using h3::kernels::configure_smem;

struct WarpCoord {
  int tid, warp, lane, wm, wn, gid, t4;
};

template <int WnShift>
__device__ __forceinline__ WarpCoord warp_coord() {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  return {tid, warp, lane, warp >> WnShift, warp & ((1 << WnShift) - 1), lane >> 2, lane & 3};
}

template <EpilogueKind Epilogue>
inline int validate_gemm_args(const Coded& x, const Weight& w, const char* tag) {
  H3_CHECK(x.cols == w.cols, std::string(tag) + ": activations have " + std::to_string(x.cols) +
                                 " cols, weight has " + std::to_string(w.cols));
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  H3_CHECK(w.cols % grp == 0,
           std::string(tag) + ": cols (" + std::to_string(w.cols) + ") must be divisible by " + std::to_string(grp));
  const int n_align = (Epilogue == EpilogueKind::DualSwiGLU) ? 16 : 8;
  H3_CHECK(w.rows % n_align == 0, std::string(tag) + ": rows (" + std::to_string(w.rows) + ") must be divisible by " +
                                      std::to_string(n_align));
  H3_CHECK(w.rank % 8 == 0, std::string(tag) + ": rank (" + std::to_string(w.rank) + ") must be divisible by 8");
  return grp;
}

__device__ __forceinline__ void hadamard_local8(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
  const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
  v[0] = b0 + b4; v[4] = b0 - b4;
  v[1] = b1 + b5; v[5] = b1 - b5;
  v[2] = b2 + b6; v[6] = b2 - b6;
  v[3] = b3 + b7; v[7] = b3 - b7;
}

template <int GroupSize>
__device__ __forceinline__ unsigned subgroup_mask() {
  const unsigned lane_id = threadIdx.x & 31u;
  if constexpr (GroupSize == 256) return kAllLanes;
  else if constexpr (GroupSize == 128) return 0xffffu << (lane_id & 16u);
  else return 0xffu << (lane_id & 24u);
}

template <int GroupSize>
__device__ __forceinline__ constexpr float hadamard_norm() {
  return (GroupSize == 256) ? 0.0625f : ((GroupSize == 128) ? 0.08838834764831845f : 0.125f);
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard_unscaled(float (&v)[8], int lane_in_grp) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);

  hadamard_local8(v);
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    const bool neg = (lane_in_grp & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(grp_mask, v[j], mask);
      v[j] = neg ? (p - v[j]) : (v[j] + p);
    }
  }
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard(float (&v)[8], int lane_in_grp) {
  walsh_hadamard_unscaled<GroupSize>(v, lane_in_grp);
  constexpr float kNorm = hadamard_norm<GroupSize>();
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= kNorm;
}

template <int GroupSize>
__device__ __forceinline__ std::uint32_t quantize_group_pack(const float (&v)[8], float clip_ratio,
                                                                    __half& scale_out) {
  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(grp_mask, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(grp_mask, nmax, mask));
  }
  float s_raw = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f)) * clip_ratio;
  s_raw = fminf(fmaxf(s_raw, 1e-7f), 65504.f);
  const __half s_h = __float2half_rn(s_raw);
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);

  std::uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float clamped = fminf(fmaxf(v[j] * inv_s, -8.f), 7.f);
    const std::uint32_t q = __float_as_uint(__fadd_rn(clamped, 12582912.0f)) & 0xFu;
    packed |= (q << (4 * j));
  }
  return packed;
}

__device__ __forceinline__ std::uint32_t pack_s8x4_sat127(float a, float b, float c, float d) {
  const std::uint32_t qa = static_cast<std::uint32_t>(__float2int_rn(fminf(fmaxf(a, -127.f), 127.f)));
  const std::uint32_t qb = static_cast<std::uint32_t>(__float2int_rn(fminf(fmaxf(b, -127.f), 127.f)));
  const std::uint32_t qc = static_cast<std::uint32_t>(__float2int_rn(fminf(fmaxf(c, -127.f), 127.f)));
  const std::uint32_t qd = static_cast<std::uint32_t>(__float2int_rn(fminf(fmaxf(d, -127.f), 127.f)));
  const std::uint32_t lo = __byte_perm(qa, qb, 0x0040);
  const std::uint32_t hi = __byte_perm(qc, qd, 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float rcp_fast(float x) {
  const float r = rcp_approx(x);
  return fmaf(r, fmaf(-x, r, 1.f), r);
}

template <int GroupSize, bool ApplyNorm = false>
__device__ __forceinline__ uint2 quantize_group_s8_pack(const float (&v)[8], __half& scale_out) {
  constexpr float kScale = ApplyNorm ? hadamard_norm<GroupSize>() : 1.f;
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, mask));
  const __half s_h = __float2half_rn(fminf(fmaxf(amax * (kScale / 127.f), 1e-7f), 65504.f));
  scale_out = s_h;
  const float inv_s = kScale * rcp_fast(__half2float(s_h));
  return make_uint2(pack_s8x4_sat127(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s),
                    pack_s8x4_sat127(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s));
}

__device__ __forceinline__ __half2 i32x2_to_h2(std::int32_t a, std::int32_t b) {
  return __halves2half2(__int2half_rn(a), __int2half_rn(b));
}

// 64-bit row*stride+col without hoisting 64-bit strides across the 255-reg IMMA K-loop (0 spills on sm_86/sm_89).
__device__ __forceinline__ std::size_t wide_off(int row, int stride, std::size_t col) {
  std::size_t out;
  asm("mad.wide.u32 %0, %1, %2, %3;"
      : "=l"(out)
      : "r"(static_cast<std::uint32_t>(row)), "r"(static_cast<std::uint32_t>(stride)), "l"(col));
  return out;
}

__device__ __forceinline__ void load_inv_smooth(const __nv_bfloat16* __restrict__ smooth, int offset, float (&inv_sm)[8]) {
  if (smooth) {
    float sm[8];
    unpack_bf16(__ldg(reinterpret_cast<const uint4*>(smooth + offset)), sm);
#pragma unroll
    for (int j = 0; j < 8; ++j) inv_sm[j] = rcp_fast(sm[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) inv_sm[j] = 1.f;
  }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
  h3::kernels::cp_async16(smem_ptr, gmem_ptr, pred ? 16 : 0);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void ldmatrix_x2(std::uint32_t& r0, std::uint32_t& r1, const void* smem_ptr) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2,
                                                   std::uint32_t& r3, const void* smem_ptr) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_s4_m16n8k64_zero(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                     std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                     std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                     std::uint32_t b1) {
  const std::int32_t z = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
#else
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
               : "=r"(d0), "=r"(d1)
               : "r"(a0), "r"(b0), "r"(z), "r"(z));
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d0), "+r"(d1)
               : "r"(a2), "r"(b1));
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
               : "=r"(d2), "=r"(d3)
               : "r"(a1), "r"(b0), "r"(z), "r"(z));
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d2), "+r"(d3)
               : "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s4_m16n8k64_acc(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                    std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                    std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d0), "+r"(d1)
               : "r"(a0), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d0), "+r"(d1)
               : "r"(a2), "r"(b1));
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d2), "+r"(d3)
               : "r"(a1), "r"(b0));
  asm volatile("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d2), "+r"(d3)
               : "r"(a3), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                         std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                                         std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  float d[4] = {d0, d1, d2, d3};
  const std::uint32_t a[4] = {a0, a1, a2, a3};
  h3::kernels::mma_m16n8k16_bf16(d, a, b0, b1);
  d0 = d[0];
  d1 = d[1];
  d2 = d[2];
  d3 = d[3];
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
// Saturating BF16->FP16 staging: DiT residuals reach +-2e5 while FP16 tops out at 65504 (both the max
// finite value and its BF16 rounding neighbour 65536), so an unclamped conversion feeds Inf into every
// staged int4/w4a8/LoRA tile. Clamping keeps the tile finite; blas_sm75.cu folds an exact per-stage scale.
__device__ __forceinline__ uint4 bf16x8_to_f16x8_raw(uint4 raw) {
  const auto* src = reinterpret_cast<const __nv_bfloat162*>(&raw);
  uint4 out;
  auto* dst = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(src[i]);
    dst[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.f), 65504.f), fminf(fmaxf(f.y, -65504.f), 65504.f));
  }
  return out;
}
#endif

template <l2::Evict Ev>
__device__ __forceinline__ void stage_bf16_for_mma(void* smem_dst, const void* gmem_src, std::uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  l2::cp_async16<Ev>(smem_dst, gmem_src, pol);
#else
  (void)pol;
  *static_cast<uint4*>(smem_dst) = bf16x8_to_f16x8_raw(__ldg(static_cast<const uint4*>(gmem_src)));
#endif
}

__device__ __forceinline__ void store_bf16_for_mma(void* smem_dst, uint4 raw_bf16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  *static_cast<uint4*>(smem_dst) = raw_bf16;
#else
  *static_cast<uint4*>(smem_dst) = bf16x8_to_f16x8_raw(raw_bf16);
#endif
}

__device__ __forceinline__ void mma_bf16_staged_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                         std::uint32_t a0, std::uint32_t a1,
                                                         std::uint32_t a2, std::uint32_t a3,
                                                         std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  mma_bf16_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
  float d[4] = {d0, d1, d2, d3};
  const std::uint32_t a[4] = {a0, a1, a2, a3};
  h3::kernels::mma_m16n8k16_f16(d, a, b0, b1);
  d0 = d[0];
  d1 = d[1];
  d2 = d[2];
  d3 = d[3];
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32_zero(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                            std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                            std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                            std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const std::int32_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
#else
  std::int32_t d[4] = {0, 0, 0, 0};
  const std::uint32_t a[4] = {a0, a1, a2, a3};
  h3::kernels::mma_m16n8k32_s8(d, a, b0, b1);
  d0 = d[0];
  d1 = d[1];
  d2 = d[2];
  d3 = d[3];
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32_acc(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                           std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                           std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                           std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  std::int32_t d[4] = {d0, d1, d2, d3};
  const std::uint32_t a[4] = {a0, a1, a2, a3};
  h3::kernels::mma_m16n8k32_s8(d, a, b0, b1);
  d0 = d[0];
  d1 = d[1];
  d2 = d[2];
  d3 = d[3];
#endif
}

__device__ __forceinline__ void unpack_s4x8_to_s8x8_x16(std::uint32_t w, std::uint32_t& out_lo,
                                                        std::uint32_t& out_hi) {
  const std::uint32_t odd = w & 0xF0F0F0F0u;
  const std::uint32_t even = (w << 4) & 0xF0F0F0F0u;
  out_lo = __byte_perm(even, odd, 0x5140u);
  out_hi = __byte_perm(even, odd, 0x7362u);
}

__device__ __forceinline__ int swizzle64_offset(int row, int chunk) {
  return (row * 4 + (chunk ^ ((row >> 1) & 3))) * 16;
}

__device__ __forceinline__ int swizzle128_offset(int row, int chunk) {
  return (row * 8 + (chunk ^ (row & 7))) * 16;
}

__device__ __forceinline__ int swz_bf16_64(int row, int col_bf16) {
  const int c = col_bf16 >> 3;
  return row * 64 + ((c ^ (row & 7)) << 3);
}

__device__ __forceinline__ int swz_bf16_128(int row, int col_bf16) {
  const int c = col_bf16 >> 3;
  return row * 128 + ((c ^ (row & 7)) << 3);
}

__device__ __forceinline__ void map_cta_swizzle(int cta_tile_id, int m_tiles, int n_tiles, bool n_serpentine,
                                                       int& tile_m, int& tile_n) {
  if (n_serpentine) {
    const int group_ctas = kSwizzleGroup * m_tiles;
    const int group_id = cta_tile_id / group_ctas;
    const int first_n = group_id * kSwizzleGroup;
    const int gn = min(kSwizzleGroup, n_tiles - first_n);
    const int in_group = cta_tile_id - group_id * group_ctas;
    tile_n = first_n + (in_group % gn);
    tile_m = in_group / gn;
    if (group_id & 1) tile_m = m_tiles - 1 - tile_m;
  } else {
    const int group_ctas = kSwizzleGroup * n_tiles;
    const int group_id = cta_tile_id / group_ctas;
    const int first_m = group_id * kSwizzleGroup;
    const int gm = min(kSwizzleGroup, m_tiles - first_m);
    const int in_group = cta_tile_id - group_id * group_ctas;
    tile_m = first_m + (in_group % gm);
    tile_n = in_group / gm;
  }
}

__device__ __forceinline__ void epilogue_lora_down_r32(const __nv_bfloat16* sX0, const __nv_bfloat16* sX1,
                                                       const __nv_bfloat16* sL0, const __nv_bfloat16* sL1,
                                                       float* fc2_lora_t_f32, int M, int bm, int tg, int warp,
                                                       int lane) {
  constexpr int kR32 = 32;
  const int lwm = warp >> 1, lwn = warp & 1, gid = lane >> 2, t4 = lane & 3;
  const int b_r = lwn * 16 + (lane & 7) + ((lane & 16) >> 1);
  const int b_c = ((lane >> 3) & 1) << 3;
  float lacc[2][2][4] = {{{0.f}}};
#pragma unroll
  for (int half_k = 0; half_k < 2; ++half_k) {
    const __nv_bfloat16* sXh = (half_k == 0) ? sX0 : sX1;
    const __nv_bfloat16* sLh = (half_k == 0) ? sL0 : sL1;
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ar = lwm * 32 + mi * 16 + (lane & 15);
        const int ac = ks * 16 + ((lane >> 4) << 3);
        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sXh[swz_bf16_128(ar, ac)]);
      }
      std::uint32_t b00, b10, b01, b11;
      ldmatrix_x4(b00, b10, b01, b11, &sLh[swz_bf16_128(b_r, ks * 16 + b_c)]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_bf16_m16n8k16(lacc[mi][0][0], lacc[mi][0][1], lacc[mi][0][2], lacc[mi][0][3], a0[mi], a1[mi], a2[mi], a3[mi], b00, b10);
        mma_bf16_m16n8k16(lacc[mi][1][0], lacc[mi][1][1], lacc[mi][1][2], lacc[mi][1][3], a0[mi], a1[mi], a2[mi], a3[mi], b01, b11);
      }
    }
  }
  float* part_base = fc2_lora_t_f32 + std::size_t(tg) * std::size_t(M) * kR32;
  const std::uint64_t st_pol = l2::policy<l2::Evict::first>();
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = bm + lwm * 32 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = lwn * 16 + ni * 8 + t4 * 2;
      if (r0 < M) {
        l2::st8<l2::Evict::first>(part_base + std::size_t(r0) * kR32 + c0,
                                  make_uint2(__float_as_uint(lacc[mi][ni][0]), __float_as_uint(lacc[mi][ni][1])),
                                  st_pol);
      }
      if (r1 < M) {
        l2::st8<l2::Evict::first>(part_base + std::size_t(r1) * kR32 + c0,
                                  make_uint2(__float_as_uint(lacc[mi][ni][2]), __float_as_uint(lacc[mi][ni][3])),
                                  st_pol);
      }
    }
  }
}

__device__ __forceinline__ void accumulate_s4_pair(std::int32_t d0, std::int32_t d1, std::int32_t d2, std::int32_t d3,
                                                   std::int32_t e0, std::int32_t e1, std::int32_t e2, std::int32_t e3,
                                                   float s0, float s1, float2 sw0, float2 sw1, float (&a0)[4],
                                                   float (&a1)[4]) {
  a0[0] = fmaf(float(d0), s0 * sw0.x, a0[0]);
  a0[1] = fmaf(float(d1), s0 * sw0.y, a0[1]);
  a0[2] = fmaf(float(d2), s1 * sw0.x, a0[2]);
  a0[3] = fmaf(float(d3), s1 * sw0.y, a0[3]);
  a1[0] = fmaf(float(e0), s0 * sw1.x, a1[0]);
  a1[1] = fmaf(float(e1), s0 * sw1.y, a1[1]);
  a1[2] = fmaf(float(e2), s1 * sw1.x, a1[2]);
  a1[3] = fmaf(float(e3), s1 * sw1.y, a1[3]);
}

__device__ __forceinline__ float fast_swiglu(float gate, float up) {
  return gate * rcp_approx(1.f + __expf(-gate)) * up;
}

template <int Stride, bool Swizzled>
__device__ __forceinline__ void store_swiglu_smem(const float (&acc)[4][8][4], __nv_bfloat16* dst, int wm, int wn,
                                                  int gid, int t4) {
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = wm * 64 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const float o0 = fast_swiglu(acc[mi][ni][0], acc[mi][ni + 4][0]);
      const float o1 = fast_swiglu(acc[mi][ni][1], acc[mi][ni + 4][1]);
      const float o2 = fast_swiglu(acc[mi][ni][2], acc[mi][ni + 4][2]);
      const float o3 = fast_swiglu(acc[mi][ni][3], acc[mi][ni + 4][3]);
      const int col = wn * 32 + ni * 8 + t4 * 2;
      if constexpr (Swizzled) {
        const int c_blk = col >> 3, c_in = col & 7;
        *reinterpret_cast<__nv_bfloat162*>(dst + r0 * Stride + ((c_blk ^ (r0 & 7)) << 3) + c_in) =
            __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(dst + r1 * Stride + ((c_blk ^ (r1 & 7)) << 3) + c_in) =
            __floats2bfloat162_rn(o2, o3);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(dst + r0 * Stride + col) = __floats2bfloat162_rn(o0, o1);
        *reinterpret_cast<__nv_bfloat162*>(dst + r1 * Stride + col) = __floats2bfloat162_rn(o2, o3);
      }
    }
  }
}

template <int Stride, bool HasBias>
__device__ __forceinline__ void store_plain_smem(const float (&acc)[4][8][4], const __nv_bfloat16* bias,
                                                 __nv_bfloat16* sC, int row_base, int warp_n, int wn, int gid, int t4,
                                                 int N) {
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = row_base + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      float v0 = acc[mi][ni][0], v1 = acc[mi][ni][1], v2 = acc[mi][ni][2], v3 = acc[mi][ni][3];
      if constexpr (HasBias) {
        const int c0 = warp_n + ni * 8 + t4 * 2;
        if (c0 + 1 < N) {
          const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c0));
          v0 += b01.x; v1 += b01.y; v2 += b01.x; v3 += b01.y;
        }
      }
      const int c = wn * 64 + ni * 8 + t4 * 2;
      *reinterpret_cast<__nv_bfloat162*>(sC + r0 * Stride + c) = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(sC + r1 * Stride + c) = __floats2bfloat162_rn(v2, v3);
    }
  }
}

__device__ __forceinline__ void apply_gate_epilogue8(const __nv_bfloat16* s_ptr, const Gate& gate, int g_row,
                                                     int g_col, int n, int mod = -1) {
  const int h_row = gate.begin + g_row;
  const int m = (mod >= 0) ? mod : norm::find_mod(gate.ranges, gate.count, gate.row_mod, h_row);
  const float* g_ptr = gate.table + std::size_t(m) * gate.stride + g_col;
  __nv_bfloat16* h_ptr = gate.h + std::size_t(h_row) * n + g_col;
  float yv[8], hv[8], gv[8];
  unpack_bf16(*reinterpret_cast<const uint4*>(s_ptr), yv);
  unpack_bf16(l2::ld_kv<l2::Evict::first>(h_ptr, l2::policy<l2::Evict::first>()), hv);
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(g_ptr));
  const float4 g1 = __ldg(reinterpret_cast<const float4*>(g_ptr + 4));
  gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w;
  gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
#pragma unroll
  for (int k = 0; k < 8; ++k) hv[k] += yv[k] * gv[k];
  uint4 out_u;
  pack_bf16_8(hv, out_u);
  l2::store_f32x4_cs(reinterpret_cast<float*>(h_ptr), *reinterpret_cast<const float4*>(&out_u));
}

template <bool IsInt4, bool EmitAct>
__device__ __noinline__ void quantize_and_lora_down_256(std::uint8_t* smem_raw, std::size_t main_smem_bytes,
                                                        const __nv_bfloat16* fc2_smooth,
                                                        const __nv_bfloat16* fc2_lora_down, void* fc2_codes,
                                                        __half* fc2_s_x, float* fc2_lora_t_f32, __nv_bfloat16* act_out,
                                                        int M, int N_half, int fc2_s_stride, int bm, int bn_grp,
                                                        int tg) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  auto* sX0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + main_smem_bytes);
  auto* sX1 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  auto* sL0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
  auto* sL1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 40960);
  auto* sSc = reinterpret_cast<__half*>(smem_raw + main_smem_bytes + 32768);

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = tid + i * 256, r = idx >> 4, c = (idx & 15) << 3;
    auto* d0 = &sL0[swz_bf16_128(r, c)];
    auto* d1 = &sL1[swz_bf16_128(r, c)];
    const void* g0 = fc2_lora_down + std::size_t(r) * N_half + bn_grp + c;
    const void* g1 = fc2_lora_down + std::size_t(r) * N_half + bn_grp + 128 + c;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(h3::kernels::smem_addr(d0)), "l"(g0));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(h3::kernels::smem_addr(d1)), "l"(g1));
#else
    *reinterpret_cast<uint4*>(d0) = *static_cast<const uint4*>(g0);
    *reinterpret_cast<uint4*>(d1) = *static_cast<const uint4*>(g1);
#endif
  }
  cp_async_commit();

  float inv_sm[8];
  load_inv_smooth(fc2_smooth, bn_grp + lane * 8, inv_sm);
  const __nv_bfloat16* sX_src = (lane < 16) ? sX0 : sX1;
  const int c_x = (lane & 15) << 3;
  const std::uint64_t st_pol = l2::policy<l2::Evict::first>();

#pragma unroll 1
  for (int ri = 0; ri < 16; ++ri) {
    const int lr = warp + ri * 8;
    const int g_row = bm + lr;
    float v[8];
    const uint4 raw = *reinterpret_cast<const uint4*>(sX_src + swz_bf16_128(lr, c_x));
    if constexpr (EmitAct) {
      if (g_row < M) l2::st16<l2::Evict::first>(act_out + std::size_t(g_row) * N_half + bn_grp + lane * 8, raw, st_pol);
    }
    unpack_bf16(raw, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
    __half s_h;
    if constexpr (IsInt4) {
      walsh_hadamard<256>(v, lane);
      const std::uint32_t pk = quantize_group_pack<256>(v, 1.f, s_h);
      if (g_row < M) {
        *reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(fc2_codes) +
                                          std::size_t(g_row) * (N_half >> 1) + (bn_grp >> 1) + lane * 4) = pk;
        if (lane == 0) sSc[lr] = s_h;
      }
    } else {
      walsh_hadamard_unscaled<256>(v, lane);
      const uint2 pk = quantize_group_s8_pack<256, true>(v, s_h);
      if (g_row < M) {
        l2::store_u32x2_cs(static_cast<std::int8_t*>(fc2_codes) + std::size_t(g_row) * N_half + bn_grp + lane * 8, pk);
        if (lane == 0) sSc[lr] = s_h;
      }
    }
  }

  cp_async_wait<0>();
  __syncthreads();

  if (tid < kBM && bm + tid < fc2_s_stride)
    fc2_s_x[std::size_t(bn_grp >> 8) * fc2_s_stride + bm + tid] = (bm + tid < M) ? sSc[tid] : __float2half(0.f);

  epilogue_lora_down_r32(sX0, sX1, sL0, sL1, fc2_lora_t_f32, M, bm, tg, warp, lane);
}

bool use_n_serpentine_swizzle(int dev);
void run_lora_down(const __nv_bfloat16* x_bf16, const Weight& w, int rows, __nv_bfloat16* lora_t, cudaStream_t stream);
void launch_reduce_lora_t_r32(const float* partials, __nv_bfloat16* dst, int rows, int g_tiles, cudaStream_t stream);
void launch_quantize_act(const __nv_bfloat16* x, const __nv_bfloat16* smooth_scale, std::uint8_t* codes, __half* s_x,
                         int rows, int cols, int scale_stride, int group_size, cudaStream_t stream);

template <EpilogueKind Epilogue>
void launch_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream);

}

namespace h3::linear::w4a8::detail {

using namespace int4::detail;

inline constexpr int kBM = 128;
inline constexpr int kBN = 256;
inline constexpr int kBK = 64;
inline constexpr int kThreads = 256;

template <int StagesA>
struct SmemMainT {
  static_assert(StagesA == 2 || StagesA == 3);
  alignas(128) std::int8_t A[StagesA][kBM * kBK];
  alignas(128) std::int8_t B_s8[2][kBN * kBK];
  alignas(128) uint4 B_raw[2][kThreads];
  alignas(128) __half sA[StagesA][kBM];
  alignas(128) __half sB[StagesA][kBN];
};

using SmemMain = SmemMainT<3>;

__device__ __forceinline__ void cp_async_l2(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const std::uint32_t addr = h3::kernels::smem_addr(smem_ptr);
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(addr), "l"(gmem_ptr), "r"(src_size));
#else
  *static_cast<uint4*>(smem_ptr) = pred ? *static_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ float i32_div1024(std::int32_t d) {
  return __uint_as_float(0x46400000u + static_cast<std::uint32_t>(d)) - 12288.0f;
}

__device__ __forceinline__ void unpack_store_16(std::uint32_t w0, std::uint32_t w1, std::int8_t* dst) {
  uint4 u;
  unpack_s4x8_to_s8x8_x16(w0, u.x, u.y);
  unpack_s4x8_to_s8x8_x16(w1, u.z, u.w);
  *reinterpret_cast<uint4*>(dst) = u;
}

__device__ __forceinline__ void map_cta(int cta_tile_id, int m_tiles, int n_tiles, bool small_l2, int& tm, int& tn) {
  const int grp_n = small_l2 ? 4 : 8;
  const int group_ctas = grp_n * m_tiles;
  const int gid = cta_tile_id / group_ctas;
  const int first_n = gid * grp_n;
  const int gn = min(grp_n, n_tiles - first_n);
  const int in = cta_tile_id - gid * group_ctas;
  tn = first_n + (in % gn);
  tm = in / gn;
  if (gid & 1) tm = m_tiles - 1 - tm;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ int map_n_row(int bn, int n_half, int r) {
  if constexpr (IsDualSwiGLU) return (r < 128) ? (bn + r) : (n_half + bn + (r - 128));
  else return bn + r;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ bool valid_n_row(int bn, int N, int n_half, int r) {
  if constexpr (IsDualSwiGLU) return (r < 128) ? (bn + r < n_half) : (bn + (r - 128) < n_half);
  else return (bn + r) < N;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ int warp_n_base(int wn, int ni) {
  if constexpr (IsDualSwiGLU) return (ni < 4) ? (wn * 32 + ni * 8) : (128 + wn * 32 + (ni - 4) * 8);
  else return wn * 64 + ni * 8;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ constexpr int b_ni2_delta(int ni2) {
  if constexpr (IsDualSwiGLU) return (ni2 < 2) ? (ni2 * 1024) : (8192 + (ni2 - 2) * 1024);
  else return ni2 * 1024;
}

template <bool IsDualSwiGLU, int GroupSize, int StagesA = 3>
__device__ __forceinline__ void run_mainloop(SmemMainT<StagesA>& sm, const std::int8_t* q_x, const __half* s_x,
                                             const std::uint8_t* q_w, const __half* w_scale, int M, int N, int K,
                                             int s_x_stride, int w_scale_stride, int bm, int bn, float (&acc)[4][8][4]) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  constexpr int kTilesPerGroup = GroupSize / kBK;

  const std::uint32_t vmask = ((bm + (tid >> 2) < M) ? 1u : 0u) | ((bm + (tid >> 2) + 64 < M) ? 2u : 0u) |
                              (valid_n_row<IsDualSwiGLU>(bn, N, N >> 1, tid >> 1) ? 4u : 0u) |
                              (valid_n_row<IsDualSwiGLU>(bn, N, N >> 1, (tid >> 1) + 128) ? 8u : 0u);

  const int a_off0 = swizzle64_offset(((tid >> 7) & 1) * 64 + (lane & 15), lane >> 4);
  const int b_off0 = swizzle64_offset(warp_n_base<IsDualSwiGLU>((tid >> 5) & 3, 0) + (lane & 7) + ((lane & 16) >> 1),
                                      (lane >> 3) & 1);

  auto issue_a = [&](int kt, int st) {
    const int a_r0 = tid >> 2, a_c = tid & 3;
    const int a_sm0 = swizzle64_offset(a_r0, a_c);
    const int k_col = kt * kBK + a_c * 16;
    const int ar0 = min(bm + a_r0, M - 1), ar1 = min(bm + a_r0 + 64, M - 1);
    cp_async_l2(sm.A[st] + a_sm0, q_x + wide_off(ar0, K, k_col), (vmask & 1u) != 0);
    cp_async_l2(sm.A[st] + a_sm0 + 4096, q_x + wide_off(ar1, K, k_col), (vmask & 2u) != 0);
  };
  auto issue_b = [&](int kt) {
    const int b_r0 = tid >> 1, b_h = tid & 1;
    const int k_col = kt * 32 + b_h * 16;
    const int nh = N >> 1;
    const int br0 = min(map_n_row<IsDualSwiGLU>(bn, nh, b_r0), N - 1);
    const int br1 = min(map_n_row<IsDualSwiGLU>(bn, nh, b_r0 + 128), N - 1);
    cp_async_l2(&sm.B_raw[0][tid], q_w + wide_off(br0, K >> 1, k_col), (vmask & 4u) != 0);
    cp_async_l2(&sm.B_raw[1][tid], q_w + wide_off(br1, K >> 1, k_col), (vmask & 8u) != 0);
  };
  auto issue_scales = [&](int g, int sst) {
    if (tid < 16) {
      const int r = tid * 8;
      const bool pred = (bm + r) < M;
      cp_async_l2(&sm.sA[sst][r], s_x + wide_off(g, s_x_stride, pred ? (bm + r) : 0), pred);
    } else if (tid < 48) {
      const int r = (tid - 16) * 8;
      const bool pred = valid_n_row<IsDualSwiGLU>(bn, N, N >> 1, r);
      const int gr = map_n_row<IsDualSwiGLU>(bn, N >> 1, r);
      cp_async_l2(&sm.sB[sst][r], w_scale + wide_off(g, w_scale_stride, pred ? gr : 0), pred);
    }
  };
  auto unpack_b_half = [&](int half, std::int8_t* dstB) {
    const int bs8_0a = swizzle64_offset(tid >> 1, (tid & 1) * 2) + (half ? 8192 : 0);
    const uint4 u = sm.B_raw[half][tid];
    unpack_store_16(u.x, u.y, dstB + bs8_0a);
    unpack_store_16(u.z, u.w, dstB + (bs8_0a ^ 16));
  };

  __half2 acc_h2[4][8][2];
  const __half2 h2_zero = __floats2half2_rn(0.f, 0.f);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc_h2[mi][ni][0] = acc_h2[mi][ni][1] = h2_zero;

  issue_scales(0, 0);
  issue_a(0, 0);
  issue_b(0);
  cp_async_commit();
  cp_async_wait<0>();
  unpack_b_half(0, sm.B_s8[0]);
  unpack_b_half(1, sm.B_s8[0]);
  if ((K >> 6) > 1) issue_b(1);
  cp_async_commit();
  if ((K >> 6) > 1) issue_a(1, 1);
  cp_async_commit();
  __syncthreads();

  std::uint32_t fa[2][4], fb[4][4];
#pragma unroll
  for (int fi = 0; fi < 2; ++fi)
    ldmatrix_x4(fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], sm.A[0] + a_off0 + fi * 1024);
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2)
    ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                sm.B_s8[0] + b_off0 + b_ni2_delta<IsDualSwiGLU>(ni2));

  std::int32_t d[4][8][4];
  int st_a = 0, sst = 0;

#pragma unroll 1
  for (int g = 0; g < (K / GroupSize); ++g) {
    const int sst_nxt = (StagesA == 2) ? (sst ^ 1) : ((sst == 2) ? 0 : (sst + 1));

    auto rescale_ni2 = [&](int p_ni2) {
      const int wm = (tid >> 7) & 1, wn = (tid >> 5) & 3;
      const int gid = (tid & 31) >> 2, t4 = tid & 3;
      const int p0 = p_ni2 * 2, p1 = p0 + 1;
      const __half2 sw0 = *reinterpret_cast<const __half2*>(&sm.sB[sst][warp_n_base<IsDualSwiGLU>(wn, p0) + t4 * 2]);
      const __half2 sw1 = *reinterpret_cast<const __half2*>(&sm.sB[sst][warp_n_base<IsDualSwiGLU>(wn, p1) + t4 * 2]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + gid;
        const __half2 s0 = __half2half2(sm.sA[sst][r0]);
        const __half2 s1 = __half2half2(sm.sA[sst][r0 + 8]);
        acc_h2[mi][p0][0] = __hfma2(__hmul2(__floats2half2_rn(i32_div1024(d[mi][p0][0]), i32_div1024(d[mi][p0][1])), sw0), s0, acc_h2[mi][p0][0]);
        acc_h2[mi][p0][1] = __hfma2(__hmul2(__floats2half2_rn(i32_div1024(d[mi][p0][2]), i32_div1024(d[mi][p0][3])), sw0), s1, acc_h2[mi][p0][1]);
        acc_h2[mi][p1][0] = __hfma2(__hmul2(__floats2half2_rn(i32_div1024(d[mi][p1][0]), i32_div1024(d[mi][p1][1])), sw1), s0, acc_h2[mi][p1][0]);
        acc_h2[mi][p1][1] = __hfma2(__hmul2(__floats2half2_rn(i32_div1024(d[mi][p1][2]), i32_div1024(d[mi][p1][3])), sw1), s1, acc_h2[mi][p1][1]);
      }
    };

#pragma unroll
    for (int sub = 0; sub < kTilesPerGroup; ++sub) {
      const int kt = g * kTilesPerGroup + sub;
      const int st_b = kt & 1;
      const int st_a_nxt = (StagesA == 2) ? (st_a ^ 1) : ((st_a == 2) ? 0 : (st_a + 1));
      const int st_a_iss = (StagesA == 2) ? st_a : ((st_a_nxt == 2) ? 0 : (st_a_nxt + 1));

      // Invariant: issue_a(kt+2) after __syncthreads prevents SMEM race on sm.A[st_a]; fa[2][4] prevents register spill.
#pragma unroll
      for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1) cp_async_wait<1>();
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int fi = ((ni2 ^ mh) & 1) ? (1 - mi) : mi;
            const int m = mh * 2 + fi;
            if (sub == 0) {
              mma_s8_m16n8k32_zero(d[m][n0][0], d[m][n0][1], d[m][n0][2], d[m][n0][3],
                                   fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], fb[ni2][0], fb[ni2][1]);
              mma_s8_m16n8k32_zero(d[m][n1][0], d[m][n1][1], d[m][n1][2], d[m][n1][3],
                                   fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], fb[ni2][2], fb[ni2][3]);
            } else {
              mma_s8_m16n8k32_acc(d[m][n0][0], d[m][n0][1], d[m][n0][2], d[m][n0][3],
                                  fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], fb[ni2][0], fb[ni2][1]);
              mma_s8_m16n8k32_acc(d[m][n1][0], d[m][n1][1], d[m][n1][2], d[m][n1][3],
                                  fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], fb[ni2][2], fb[ni2][3]);
            }
            if (ni2 == 3) {
              if (mh == 0)
                ldmatrix_x4(fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], sm.A[st_a] + a_off0 + (2 + fi) * 1024);
              else
                ldmatrix_x4(fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], sm.A[st_a] + (a_off0 ^ 32) + fi * 1024);
            }
          }
          if (mh == 1) {
            ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                        sm.B_s8[st_b] + (b_off0 ^ 32) + b_ni2_delta<IsDualSwiGLU>(ni2));
            if (kt + 1 < (K >> 6) && (ni2 & 1) == 0) unpack_b_half(ni2 >> 1, sm.B_s8[st_b ^ 1]);
          }
        }
      }

      if (kt + 2 < (K >> 6)) issue_b(kt + 2);
      cp_async_commit();
      cp_async_wait<1>();
      __syncthreads();
      if (sub == 0 && g + 1 < (K / GroupSize)) issue_scales(g + 1, sst_nxt);
      if constexpr (StagesA == 3) {
        if (kt + 2 < (K >> 6)) issue_a(kt + 2, st_a_iss);
        cp_async_commit();
      }

#pragma unroll
      for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            const int fi = ((ni2 ^ mh) & 1) ? (1 - mi) : mi;
            const int m = mh * 2 + fi;
            mma_s8_m16n8k32_acc(d[m][n0][0], d[m][n0][1], d[m][n0][2], d[m][n0][3],
                                fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], fb[ni2][0], fb[ni2][1]);
            mma_s8_m16n8k32_acc(d[m][n1][0], d[m][n1][1], d[m][n1][2], d[m][n1][3],
                                fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], fb[ni2][2], fb[ni2][3]);
            if (ni2 == 3) {
              if (mh == 0)
                ldmatrix_x4(fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], sm.A[st_a] + (a_off0 ^ 32) + (2 + fi) * 1024);
              else if (kt + 1 < (K >> 6))
                ldmatrix_x4(fa[fi][0], fa[fi][1], fa[fi][2], fa[fi][3], sm.A[st_a_nxt] + a_off0 + fi * 1024);
            }
          }
          if (mh == 1) {
            if (kt + 1 < (K >> 6)) {
              ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3],
                          sm.B_s8[st_b ^ 1] + b_off0 + b_ni2_delta<IsDualSwiGLU>(ni2));
            }
            if (sub == kTilesPerGroup - 1 && ni2 > 0) rescale_ni2(ni2 - 1);
          }
        }
      }
      if (sub == kTilesPerGroup - 1) rescale_ni2(3);
      if constexpr (StagesA == 2) {
        __syncthreads();
        if (kt + 2 < (K >> 6)) issue_a(kt + 2, st_a_iss);
        cp_async_commit();
      }
      st_a = st_a_nxt;
    }
    sst = sst_nxt;
  }
  cp_async_wait<0>();
  __syncthreads();

#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float2 f01 = __half22float2(acc_h2[mi][ni][0]);
      const float2 f23 = __half22float2(acc_h2[mi][ni][1]);
      acc[mi][ni][0] = f01.x * 64.f; acc[mi][ni][1] = f01.y * 64.f;
      acc[mi][ni][2] = f23.x * 64.f; acc[mi][ni][3] = f23.y * 64.f;
    }
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ void mma_bf16_stage_r32(const std::uint8_t* stage_base, int wm, int wn, int lane,
                                                   float (&acc)[4][8][4]) {
  const int a_row0 = wm * 64 + (lane & 15);
  const int a_c0 = lane >> 4;
  const int b_c0 = (lane >> 3) & 1;
#pragma unroll 1
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int br = warp_n_base<IsDualSwiGLU>(wn, ni2 * 2) + (lane & 7) + ((lane & 16) >> 1);
      std::uint32_t lb00, lb10, lb01, lb11;
      ldmatrix_x4(lb00, lb10, lb01, lb11, stage_base + 8192 + swizzle64_offset(br, ks * 2 + b_c0));
      const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
      std::uint32_t a[2][4];
      ldmatrix_x4(a[0][0], a[0][1], a[0][2], a[0][3], stage_base + swizzle64_offset(a_row0, ks * 2 + a_c0));
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int cur = mi & 1;
        if (mi + 1 < 4) {
          const int nxt = cur ^ 1;
          ldmatrix_x4(a[nxt][0], a[nxt][1], a[nxt][2], a[nxt][3],
                      stage_base + swizzle64_offset(a_row0 + (mi + 1) * 16, ks * 2 + a_c0));
        }
        mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                          a[cur][0], a[cur][1], a[cur][2], a[cur][3], lb00, lb10);
        mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                          a[cur][0], a[cur][1], a[cur][2], a[cur][3], lb01, lb11);
      }
    }
  }
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ void issue_bf16_stage_r32(std::uint8_t* stage_base, const __nv_bfloat16* mid,
                                                     const __nv_bfloat16* up, int M, int N, int R, int rk, int bm,
                                                     int bn, int tid) {
  const int n_half = N >> 1;
  std::uint8_t* sT = stage_base;
  std::uint8_t* sL = stage_base + 8192;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * kThreads, row = idx >> 2, chunk = idx & 3;
    const int g_row = bm + row, col = rk + chunk * 8;
    const bool pred = (g_row < M) && (col < R);
    cp_async_l2(sT + swizzle64_offset(row, chunk),
                mid + std::size_t(min(g_row, M - 1)) * R + (pred ? col : 0), pred);
  }
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * kThreads, row = idx >> 2, chunk = idx & 3;
    const int g_row = map_n_row<IsDualSwiGLU>(bn, n_half, row);
    const int col = rk + chunk * 8;
    const bool pred = valid_n_row<IsDualSwiGLU>(bn, N, n_half, row) && (col < R);
    cp_async_l2(sL + swizzle64_offset(row, chunk),
                up + std::size_t(min(g_row, N - 1)) * R + (pred ? col : 0), pred);
  }
  cp_async_commit();
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ void add_svd_r32(std::uint8_t* smem_raw, const __nv_bfloat16* lora_t,
                                            const __nv_bfloat16* lora_up, int M, int N, int bm, int bn,
                                            float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  issue_bf16_stage_r32<IsDualSwiGLU>(smem_raw, lora_t, lora_up, M, N, 32, 0, bm, bn, tid);
  cp_async_wait<0>();
  __syncthreads();
  mma_bf16_stage_r32<IsDualSwiGLU>(smem_raw, wm, wn, lane, acc);
  __syncthreads();
}

template <bool IsDualSwiGLU, bool DoubleBuf = true>
__device__ __forceinline__ void add_lowrank_bf16_inline(std::uint8_t* smem_raw, const __nv_bfloat16* mid,
                                                        const __nv_bfloat16* up, int M, int N, int R, int bm, int bn,
                                                        float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  constexpr int kStageBytes = 24576;

  if constexpr (DoubleBuf) {
    if (R <= 0) return;
    issue_bf16_stage_r32<IsDualSwiGLU>(smem_raw, mid, up, M, N, R, 0, bm, bn, tid);
    int st = 0;
#pragma unroll 1
    for (int rk = 0; rk < R; rk += 32) {
      const bool has_next = (rk + 32 < R);
      if (has_next) {
        issue_bf16_stage_r32<IsDualSwiGLU>(smem_raw + (st ^ 1) * kStageBytes, mid, up, M, N, R, rk + 32, bm, bn, tid);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      mma_bf16_stage_r32<IsDualSwiGLU>(smem_raw + st * kStageBytes, wm, wn, lane, acc);
      __syncthreads();
      st ^= 1;
    }
  } else {
#pragma unroll 1
    for (int rk = 0; rk < R; rk += 32) {
      issue_bf16_stage_r32<IsDualSwiGLU>(smem_raw, mid, up, M, N, R, rk, bm, bn, tid);
      cp_async_wait<0>();
      __syncthreads();
      mma_bf16_stage_r32<IsDualSwiGLU>(smem_raw, wm, wn, lane, acc);
      __syncthreads();
    }
  }
}

// Double-buffered across SVD + SMEM branch descriptors (49,152 B <= sizeof(SmemMain)) with 0 spills.
template <bool IsDualSwiGLU>
__device__ __forceinline__ void add_svd_and_branches_smem(std::uint8_t* smem_raw, const __nv_bfloat16* lora_t,
                                                          const __nv_bfloat16* lora_up, bool has_svd,
                                                          const SwiGLUBranch* sm_branches, int branch_count, int M,
                                                          int N, int bm, int bn, float (&acc)[4][8][4],
                                                          bool final_sync = true) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  constexpr int kStageBytes = 24576;

  int st = -1;
#pragma unroll 1
  for (int bi = has_svd ? -1 : 0; bi < branch_count; ++bi) {
    const __nv_bfloat16* mid = (bi < 0) ? lora_t : sm_branches[bi].mid;
    const __nv_bfloat16* up = (bi < 0) ? lora_up : sm_branches[bi].up;
    const int R = (bi < 0) ? 32 : sm_branches[bi].rank;
#pragma unroll 1
    for (int rk = 0; rk < R; rk += 32) {
      if (st < 0) {
        issue_bf16_stage_r32<IsDualSwiGLU>(smem_raw, mid, up, M, N, R, rk, bm, bn, tid);
        st = 0;
      } else {
        issue_bf16_stage_r32<IsDualSwiGLU>(smem_raw + (st ^ 1) * kStageBytes, mid, up, M, N, R, rk, bm, bn, tid);
        cp_async_wait<1>();
        __syncthreads();
        mma_bf16_stage_r32<IsDualSwiGLU>(smem_raw + st * kStageBytes, wm, wn, lane, acc);
        __syncthreads();
        st ^= 1;
      }
    }
  }
  if (st >= 0) {
    cp_async_wait<0>();
    __syncthreads();
    mma_bf16_stage_r32<IsDualSwiGLU>(smem_raw + st * kStageBytes, wm, wn, lane, acc);
    if (final_sync) __syncthreads();
  }
}

// Inline with register-selected branch pointers; __noinline__ would spill 512 B acc[4][8][4] to local stack.
template <bool IsDualSwiGLU, bool DoubleBuf = true>
__device__ __forceinline__ void add_branches_bf16(std::uint8_t* smem_raw,
                                                  const SwiGLUBranch (&branches)[kMaxSwiGLUBranches],
                                                  int branch_count, int M, int N, int bm, int bn,
                                                  float (&acc)[4][8][4]) {
#pragma unroll 1
  for (int bi = 0; bi < branch_count; ++bi) {
    const __nv_bfloat16* mid = (bi == 0) ? branches[0].mid
                             : (bi == 1) ? branches[1].mid
                             : (bi == 2) ? branches[2].mid
                                         : branches[3].mid;
    const __nv_bfloat16* up = (bi == 0) ? branches[0].up
                            : (bi == 1) ? branches[1].up
                            : (bi == 2) ? branches[2].up
                                        : branches[3].up;
    const int rank = (bi == 0) ? branches[0].rank
                   : (bi == 1) ? branches[1].rank
                   : (bi == 2) ? branches[2].rank
                               : branches[3].rank;
    add_lowrank_bf16_inline<IsDualSwiGLU, DoubleBuf>(smem_raw, mid, up, M, N, rank, bm, bn, acc);
  }
}

template <bool IsDual, bool IsGate, bool HasBias, bool HalfEpi = false>
__device__ __forceinline__ void store_epilogue_256(__nv_bfloat16* sC, const float (&acc)[4][8][4],
                                                   const __nv_bfloat16* bias, __nv_bfloat16* y, const Gate& gate,
                                                   int M, int N, int bm, int bn, int tid, int wm, int wn, int gid,
                                                   int t4) {
  const int n_half = N >> 1;
  if constexpr (IsDual) {
    constexpr int kLD = 136;
    store_swiglu_smem<kLD, false>(acc, sC, wm, wn, gid, t4);
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * kThreads, r = idx >> 4, c = (idx & 15) * 8;
      const int g_row = bm + r, g_col = bn + c;
      if (g_row < M && g_col < n_half)
        *reinterpret_cast<uint4*>(y + std::size_t(g_row) * n_half + g_col) =
            *reinterpret_cast<const uint4*>(sC + r * kLD + c);
    }
  } else {
    constexpr int kLD = kBN + 8;
    const int warp_n = bn + wn * 64;
    const int lane = tid & 31;
    auto write_rows = [&](int row_off, int iters) {
#pragma unroll
      for (int it = 0; it < iters; ++it) {
        const int idx = tid + it * kThreads, r = idx >> 5, c = (idx & 31) * 8;
        const int g_row = bm + row_off + r, g_col = bn + c;
        if constexpr (!IsGate) {
          if (g_row < M && g_col < N) {
            const float4 vo = *reinterpret_cast<const float4*>(sC + r * kLD + c);
            l2::store_f32x4_cs(reinterpret_cast<float*>(y + std::size_t(g_row) * N + g_col), vo);
          }
        } else {
          int mod = 0;
          if (lane == 0 && g_row < M)
            mod = norm::find_mod(gate.ranges, gate.count, gate.row_mod, gate.begin + g_row);
          mod = __shfl_sync(kAllLanes, mod, 0);
          if (g_row < M && g_col < N) apply_gate_epilogue8(sC + r * kLD + c, gate, g_row, g_col, N, mod);
        }
      }
    };
    if constexpr (HalfEpi) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (wm == half) store_plain_smem<kLD, HasBias>(acc, bias, sC, 0, warp_n, wn, gid, t4, N);
        __syncthreads();
        write_rows(half * 64, 8);
        if (half == 0) __syncthreads();
      }
    } else {
      store_plain_smem<kLD, HasBias>(acc, bias, sC, wm * 64, warp_n, wn, gid, t4, N);
      __syncthreads();
      write_rows(0, 16);
    }
  }
}

}
