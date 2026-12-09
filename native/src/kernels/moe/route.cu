#include "core/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace h3::kernels::moe {
namespace {

constexpr int k_topk8 = 8;
constexpr int k_max_smem_experts = 1024;
constexpr int k_max_generic_topk = 32;

template <int k_max_warps>
__device__ __forceinline__ void block_prefix_sum2(int tid, int experts, int c, int tc, int* offs,
                                                  int* tile0, int* warp_c, int* warp_t) {
  const int nwarps = (experts + 31) >> 5;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (warp < nwarps) {
    int sc = c;
    int st = tc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
      const int ot = __shfl_up_sync(0xFFFFFFFFu, st, off);
      if (lane >= off) {
        sc += oc;
        st += ot;
      }
    }
    if (lane == 31) {
      warp_c[warp] = sc;
      warp_t[warp] = st;
    }
    if (tid < experts) {
      offs[tid] = sc - c;
      tile0[tid] = st - tc;
    }
  }
  __syncthreads();
  if (warp == 0) {
    const int orig_c = lane < nwarps ? warp_c[lane] : 0;
    const int orig_t = lane < nwarps ? warp_t[lane] : 0;
    int sc = orig_c;
    int st = orig_t;
#pragma unroll
    for (int off = 1; off < k_max_warps; off <<= 1) {
      const int oc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
      const int ot = __shfl_up_sync(0xFFFFFFFFu, st, off);
      if (lane >= off) {
        sc += oc;
        st += ot;
      }
    }
    if (lane < nwarps) {
      warp_c[lane] = sc - orig_c;
      warp_t[lane] = st - orig_t;
    }
  }
  __syncthreads();
}

template <bool kTopK8>
__global__ void __launch_bounds__(1024, 1)
smem_scatter_kernel(const std::int32_t* __restrict__ idx, int tokens, int experts, int top_k, int tr, RouteWork w) {
  extern __shared__ int smem[];
  int* sh_counts = smem;
  int* offs = sh_counts + experts;
  int* tile0 = offs + experts;
  int* cursor = tile0 + experts;
  __shared__ int warp_c[32];
  __shared__ int warp_t[32];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid < experts) {
    sh_counts[tid] = 0;
    cursor[tid] = 0;
  }
  __syncthreads();

  const int total_pairs = tokens * (kTopK8 ? k_topk8 : top_k);
  if constexpr (kTopK8) {
    const int total_pairs4 = total_pairs >> 2;
    const auto* idx4 = reinterpret_cast<const int4*>(idx);
    for (int p4 = tid; p4 < total_pairs4; p4 += 1024) {
      const int4 v = __ldg(idx4 + p4);
      atomicAdd(&sh_counts[v.x], 1);
      atomicAdd(&sh_counts[v.y], 1);
      atomicAdd(&sh_counts[v.z], 1);
      atomicAdd(&sh_counts[v.w], 1);
    }
  } else {
    for (int p = tid; p < total_pairs; p += 1024) {
      atomicAdd(&sh_counts[__ldg(idx + p)], 1);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int c_exp = tid < experts ? sh_counts[tid] : 0;
  if (tid < experts && w.counts != nullptr) w.counts[tid] = c_exp;
  block_prefix_sum2<32>(tid, experts, c_exp, (c_exp + tr - 1) / tr, offs, tile0, warp_c, warp_t);

  if (tid < experts) {
    const int o = offs[tid] + warp_c[warp];
    const int t0 = tile0[tid] + warp_t[warp];
    offs[tid] = o;
    const int c = sh_counts[tid];
    if (tid == experts - 1) *w.tiles_n = t0 + (c + tr - 1) / tr;
    for (int i = 0; i * tr < c; ++i) {
      w.tiles[t0 + i] = TileDesc{tid, o + i * tr, min(tr, c - i * tr), 0};
    }
  }
  __syncthreads();

  if constexpr (kTopK8) {
    const int total_pairs4 = total_pairs >> 2;
    const auto* idx4 = reinterpret_cast<const int4*>(idx);
    for (int p4 = tid; p4 < total_pairs4; p4 += 1024) {
      const int4 v = __ldg(idx4 + p4);
      const int p0 = p4 << 2;
      const int tok = p0 >> 3;
      const int es[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = es[j];
        const int pos = offs[e] + atomicAdd(&cursor[e], 1);
        w.pair_token[pos] = tok;
        w.pair_dst[pos] = p0 + j;
      }
    }
  } else {
    for (int p = tid; p < total_pairs; p += 1024) {
      const int e = __ldg(idx + p);
      const int pos = offs[e] + atomicAdd(&cursor[e], 1);
      w.pair_token[pos] = p / top_k;
      w.pair_dst[pos] = p;
    }
  }
}

__global__ void __launch_bounds__(256)
generic_scatter_kernel(const std::int32_t* __restrict__ idx, int tokens, int experts, int top_k, int tr, RouteWork w) {
  const int tid = static_cast<int>(threadIdx.x);
  const int total_pairs = tokens * top_k;
  for (int e = tid; e < experts; e += 256) w.counts[e] = 0;
  __syncthreads();
  for (int p = tid; p < total_pairs; p += 256) atomicAdd(&w.counts[idx[p]], 1);
  __syncthreads();
  if (tid == 0) {
    int pair_off = 0;
    int tile_off = 0;
    for (int e = 0; e < experts; ++e) {
      const int c = w.counts[e];
      const int nt = c > 0 ? (c + tr - 1) / tr : 0;
      for (int i = 0; i < nt; ++i) {
        w.tiles[tile_off + i] = TileDesc{e, pair_off + i * tr, min(tr, c - i * tr), 0};
      }
      w.counts[e] = pair_off;
      pair_off += c;
      tile_off += nt;
    }
    *w.tiles_n = tile_off;
  }
  __syncthreads();
  for (int p = tid; p < total_pairs; p += 256) {
    const int e = idx[p];
    const int pos = atomicAdd(&w.counts[e], 1);
    w.pair_token[pos] = p / top_k;
    w.pair_dst[pos] = p;
  }
  __syncthreads();
  if (tid == 0) {
    for (int e = experts - 1; e > 0; --e) {
      w.counts[e] -= w.counts[e - 1];
    }
  }
}

__global__ void __launch_bounds__(256)
sigmoid_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int tokens, int experts,
                    int top_k, float weight_scale, std::int32_t* __restrict__ idx, float* __restrict__ wts,
                    std::int32_t* __restrict__ counts) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= tokens) return;
  const float* lrow = logits + static_cast<std::size_t>(t) * experts;
  std::int32_t* irow = idx + static_cast<std::size_t>(t) * top_k;
  float* wrow = wts + static_cast<std::size_t>(t) * top_k;
  const int tid = static_cast<int>(threadIdx.x);

  __shared__ std::uint64_t sh_key[256];
  __shared__ float sh_sig[256];
  __shared__ std::uint8_t sh_valid[256];
  __shared__ int picked[k_max_generic_topk];
  __shared__ float picked_s[k_max_generic_topk];

  for (int r = 0; r < top_k; ++r) {
    bool has_best = false;
    std::uint64_t best_key = 0ULL;
    float best_sig = 0.0f;
    for (int e = tid; e < experts; e += 256) {
      bool used = false;
      for (int p = 0; p < r; ++p) {
        if (picked[p] == e) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const float raw_s = sigmoid_f32(lrow[e]);
      const float s = isfinite(raw_s) ? raw_s : 0.0f;
      const float b = bias ? bias[e] : 0.0f;
      const float score = s + b + 0.0f;
      const std::uint64_t key = (isfinite(raw_s) && !isnan(score))
                                    ? pack_argmax(score, static_cast<std::uint32_t>(e))
                                    : static_cast<std::uint64_t>(0xFFFFFFFFu - static_cast<std::uint32_t>(e));
      if (!has_best || key > best_key) {
        has_best = true;
        best_key = key;
        best_sig = s;
      }
    }
    sh_valid[tid] = has_best ? 1u : 0u;
    sh_key[tid] = best_key;
    sh_sig[tid] = best_sig;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s && sh_valid[tid + s] && (!sh_valid[tid] || sh_key[tid + s] > sh_key[tid])) {
        sh_valid[tid] = 1u;
        sh_key[tid] = sh_key[tid + s];
        sh_sig[tid] = sh_sig[tid + s];
      }
      __syncthreads();
    }
    if (tid == 0) {
      picked[r] = static_cast<int>(unpack_argmax_index(sh_key[0]));
      picked_s[r] = sh_sig[0];
    }
    __syncthreads();
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (int r = 0; r < top_k; ++r) sum += picked_s[r];
    for (int r = 0; r < top_k; ++r) {
      irow[r] = picked[r];
      wrow[r] = (sum > 0.0f) ? ((picked_s[r] / sum) * weight_scale) : 0.0f;
      if (counts != nullptr) atomicAdd(&counts[picked[r]], 1);
    }
  }
}

template <int kFixedTopK>
__global__ void __launch_bounds__(kFixedTopK > 0 ? 512 : 256)
combine_vec_kernel(const uint4* __restrict__ down, const float* __restrict__ wts, int row_u4, int out_row_u4,
                   int top_k, uint4* __restrict__ out) {
  constexpr bool k_fixed = kFixedTopK > 0;
  const int k_n = k_fixed ? kFixedTopK : top_k;
  const int t = static_cast<int>(blockIdx.x);
  const std::uint64_t pol_first = l2::policy<l2::Evict::first>();
  const std::uint64_t pol_last = l2::policy<l2::Evict::last>();

  const float* tw = wts + static_cast<std::size_t>(t) * k_n;
  float ws[k_fixed ? kFixedTopK : 1];
  if constexpr (kFixedTopK == 8) {
    const auto* w4 = reinterpret_cast<const float4*>(tw);
    const float4 w0 = __ldg(w4);
    const float4 w1 = __ldg(w4 + 1);
    ws[0] = w0.x;
    ws[1] = w0.y;
    ws[2] = w0.z;
    ws[3] = w0.w;
    ws[4] = w1.x;
    ws[5] = w1.y;
    ws[6] = w1.z;
    ws[7] = w1.w;
  }

  const std::size_t stride = static_cast<std::size_t>(row_u4);
  const uint4* t_base = down + static_cast<std::size_t>(t) * k_n * stride;
  uint4* dst_row = out + static_cast<std::size_t>(t) * static_cast<std::size_t>(out_row_u4);

  for (int c = static_cast<int>(threadIdx.x); c < row_u4; c += static_cast<int>(blockDim.x)) {
    const uint4* base = t_base + c;
    uint4 d_cur = l2::ld_stream_256b<l2::Evict::first>(base, pol_first);
    float acc[8];
    auto step = [&](int k) {
      uint4 d_next{};
      if (k + 1 < k_n) {
        d_next = l2::ld_stream_256b<l2::Evict::first>(base + static_cast<std::size_t>(k + 1) * stride, pol_first);
      }
      float wk;
      if constexpr (k_fixed) wk = ws[k];
      else wk = __ldg(tw + k);
      // Explicit __fmul_rn/__fadd_rn preserves exact 0-ULP parity with reference FP32 reduction.
      const float p[8] = {
          __fmul_rn(bf16_lo_to_f32(d_cur.x), wk), __fmul_rn(bf16_hi_to_f32(d_cur.x), wk),
          __fmul_rn(bf16_lo_to_f32(d_cur.y), wk), __fmul_rn(bf16_hi_to_f32(d_cur.y), wk),
          __fmul_rn(bf16_lo_to_f32(d_cur.z), wk), __fmul_rn(bf16_hi_to_f32(d_cur.z), wk),
          __fmul_rn(bf16_lo_to_f32(d_cur.w), wk), __fmul_rn(bf16_hi_to_f32(d_cur.w), wk),
      };
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = k == 0 ? p[i] : __fadd_rn(acc[i], p[i]);
      d_cur = d_next;
    };
    if constexpr (k_fixed) {
#pragma unroll
      for (int k = 0; k < kFixedTopK; ++k) step(k);
    } else {
      for (int k = 0; k < top_k; ++k) step(k);
    }
    const uint4 packed = make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                                    pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
    l2::st16<l2::Evict::last>(dst_row + c, packed, pol_last);
  }
}

__global__ void __launch_bounds__(256)
combine_scalar_kernel(const __nv_bfloat16* __restrict__ down, const float* __restrict__ wts, int hidden,
                      int out_row_stride, int top_k, __nv_bfloat16* __restrict__ out) {
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float* tw = wts + static_cast<std::size_t>(t) * top_k;
  const __nv_bfloat16* base = down + static_cast<std::size_t>(t) * top_k * hidden;
  __nv_bfloat16* dst = out + static_cast<std::size_t>(t) * out_row_stride;
  for (int c = tid; c < hidden; c += 256) {
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(base[static_cast<std::size_t>(k) * hidden + c]), tw[k]));
    }
    dst[c] = __float2bfloat16_rn(acc);
  }
}

}

void topk(const float* logits_f32, const float* bias_f32, int tokens, std::int32_t* idx, float* wts,
          std::int32_t* counts, cudaStream_t stream, const Shape& shape, float weight_scale) {
  H3_CHECK(tokens >= 0, "moe::topk: negative tokens");
  if (tokens == 0) return;
  H3_CHECK(shape.experts > 0 && shape.top_k > 0 && shape.top_k <= k_max_generic_topk &&
               shape.top_k <= shape.experts,
           "moe::topk: invalid shape");
  H3_CHECK(logits_f32 != nullptr && idx != nullptr && wts != nullptr, "moe::topk: null pointer");
  const std::size_t logits_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.experts) * sizeof(float);
  const std::size_t out_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.top_k) * sizeof(float);
  H3_CHECK(!h3::overlaps(idx, out_bytes, logits_f32, logits_bytes) &&
                 !h3::overlaps(wts, out_bytes, logits_f32, logits_bytes) &&
                 !h3::overlaps(idx, out_bytes, wts, out_bytes),
             "moe::topk: output overlaps logits or other output");
  if (counts != nullptr) {
    CUDA_CHECK(cudaMemsetAsync(counts, 0, static_cast<std::size_t>(shape.experts) * sizeof(std::int32_t), stream));
  }
  sigmoid_topk_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
      logits_f32, bias_f32, tokens, shape.experts, shape.top_k, weight_scale, idx, wts, counts);
  CUDA_CHECK(cudaGetLastError());
}

void route(const std::int32_t* idx, int tokens, const RouteWork& work, cudaStream_t stream) {
  H3_CHECK(tokens >= 0, "moe::route: negative tokens");
  if (tokens == 0) return;
  H3_CHECK(idx != nullptr && work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr &&
               work.pair_dst != nullptr,
           "moe::route: null pointer");
  const Shape& s = work.shape;
  H3_CHECK(s.experts > 0 && s.top_k > 0, "moe::route: invalid shape");
  const int tr = work.tile_rows > 0 ? work.tile_rows : tile_rows(tokens);
  H3_CHECK(tr == 32 || tr == 128, "moe::route: tile_rows must be 32 or 128");
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(s.top_k);
  H3_CHECK(pairs <= std::numeric_limits<int>::max(), "moe::route: tokens * top_k exceeds INT_MAX");
  const std::int64_t need_tiles = (pairs + tr - 1) / tr + s.experts;
  H3_CHECK(work.max_tiles == 0 || static_cast<std::int64_t>(work.max_tiles) >= need_tiles,
           "moe::route: work.tiles capacity too small");
  if (s.experts <= k_max_smem_experts) {
    const bool aligned_u4 = (reinterpret_cast<std::uintptr_t>(idx) & 15u) == 0u;
    const std::size_t smem_bytes = static_cast<std::size_t>(s.experts) * 4u * sizeof(int);
    if (s.top_k == k_topk8 && aligned_u4) {
      smem_scatter_kernel<true><<<1, 1024, smem_bytes, stream>>>(idx, tokens, s.experts, s.top_k, tr, work);
    } else {
      smem_scatter_kernel<false><<<1, 1024, smem_bytes, stream>>>(idx, tokens, s.experts, s.top_k, tr, work);
    }
  } else {
    H3_CHECK(work.counts != nullptr, "moe::route: generic route requires counts");
    generic_scatter_kernel<<<1, 256, 0, stream>>>(idx, tokens, s.experts, s.top_k, tr, work);
  }
  CUDA_CHECK(cudaGetLastError());
}

void combine(const __nv_bfloat16* down, const float* wts, int tokens, __nv_bfloat16* out, cudaStream_t stream,
             const Shape& shape, int out_row_stride) {
  H3_CHECK(tokens >= 0, "moe::combine: negative tokens");
  if (tokens == 0) return;
  H3_CHECK(shape.hidden > 0 && shape.top_k > 0, "moe::combine: invalid shape");
  H3_CHECK(out_row_stride == 0 || out_row_stride >= shape.hidden, "moe::combine: out_row_stride < hidden");
  H3_CHECK(down != nullptr && wts != nullptr && out != nullptr, "moe::combine: null pointer");
  const int eff_out_stride = out_row_stride > 0 ? out_row_stride : shape.hidden;
  const std::size_t down_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.top_k) *
                                 static_cast<std::size_t>(shape.hidden) * sizeof(__nv_bfloat16);
  const std::size_t wts_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.top_k) * sizeof(float);
  const std::size_t out_bytes =
      (static_cast<std::size_t>(tokens - 1) * static_cast<std::size_t>(eff_out_stride) +
       static_cast<std::size_t>(shape.hidden)) *
      sizeof(__nv_bfloat16);
  H3_CHECK(!h3::overlaps(out, out_bytes, down, down_bytes) && !h3::overlaps(out, out_bytes, wts, wts_bytes),
             "moe::combine: out overlaps down or wts");
  const bool vec_ok = ((shape.hidden & 7) == 0) && ((eff_out_stride & 7) == 0) &&
                      ((reinterpret_cast<std::uintptr_t>(down) & 15u) == 0u) &&
                      ((reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u);
  if (vec_ok) {
    const int row_u4 = shape.hidden >> 3;
    const int out_row_u4 = eff_out_stride >> 3;
    if (shape.top_k == k_topk8 && ((reinterpret_cast<std::uintptr_t>(wts) & 15u) == 0u)) {
      const unsigned blk = (row_u4 <= 512 && (row_u4 & 31) == 0) ? static_cast<unsigned>(row_u4) : 256u;
      combine_vec_kernel<k_topk8><<<static_cast<unsigned>(tokens), blk, 0, stream>>>(
          reinterpret_cast<const uint4*>(down), wts, row_u4, out_row_u4, k_topk8, reinterpret_cast<uint4*>(out));
    } else {
      combine_vec_kernel<0><<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
          reinterpret_cast<const uint4*>(down), wts, row_u4, out_row_u4, shape.top_k, reinterpret_cast<uint4*>(out));
    }
  } else {
    combine_scalar_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(down, wts, shape.hidden, eff_out_stride,
                                                                             shape.top_k, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

}
