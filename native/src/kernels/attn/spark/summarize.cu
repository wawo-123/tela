#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"

namespace h3::attn::spark {
namespace {

constexpr int warps = 8, threads = warps * 32;
constexpr int vt_stride = tile / 4 + 1;  // 17 uint32 words/channel: bank-conflict-free transpose in smem

template <bool is_qkv, bool is_fp8_v, bool fuse_pool>
__global__ void __launch_bounds__(threads)
    quantize_summarize_kv_kernel(const Source src, Buffers b, const std::int32_t* key_permutation,
                                 const std::int32_t* order, int rows, int tiles, int padded, int video_tokens,
                                 int heads) {
  __shared__ __align__(16) union {
    __nv_bfloat16 bf16[tile * head_dim];
    uint32_t vt[head_dim * vt_stride];
  } smem;
  __shared__ SummaryScratch sc;
  h3::kernels::pdl_wait();

  const int h = int(blockIdx.y) * 8 + (int(blockIdx.x) & 7);
  const int kb = int(blockIdx.z) * tile + (int(blockIdx.x) >> 3);
  if (h >= heads || kb >= tiles) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = kb * tile, len = min(tile, rows - t0);

  const int ch = tid & (head_dim - 1), half = tid >> 7;
  float km_d = 0.f, a_d = 0.f;
  const float inv_vs_ch = 1.f / b.v_scale[h * head_dim + ch];
  if (!half) {
    km_d = b.k_mean[h * head_dim + ch];
    a_d = b.anchor[h * head_dim + ch];
    sc.k_mean[ch] = km_d;
    sc.anchor[ch] = a_d;
  }
  __syncthreads();

  const std::size_t k_first = std::size_t(h) * tiles * tile + std::size_t(kb) * tile;
  for (int p = warp; p < tile; p += warps) {
    const int s = key_of(p);
    if (s < len) {
      const int e = map_row(t0 + s, key_permutation, order, rows, video_tokens, h);
      if (lane == 0) sc.e_row[s] = e;
      uint2 packed;
      float x[4];
      if constexpr (is_qkv) {
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
        packed = pack_bf16x4(x);
        unpack_bf16x4(packed, x);
      } else {
        packed = l2::load_u32x2_cs(src.k + std::size_t(e) * kv_stride_of(src) + h * src.head_stride + 4 * lane);
        unpack_bf16x4(packed, x);
      }
      *reinterpret_cast<uint2*>(smem.bf16 + s * head_dim + 4 * lane) = packed;
      float diff[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) diff[c] = x[c] - sc.k_mean[4 * lane + c];
      float a = fmaxf(fmaxf(fabsf(diff[0]), fabsf(diff[1])), fmaxf(fabsf(diff[2]), fabsf(diff[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) b.k_scale[k_first + p] = make_float2(scale, 0.f);
      const float inv = 1.f / scale;
      l2::store_u32_cs(b.k + (k_first + p) * head_dim + permute_dim(4 * lane),
                       pack_clamped_s8x4(diff[0], diff[1], diff[2], diff[3], inv));
    } else {
      if (lane == 0) b.k_scale[k_first + p] = make_float2(0.f, k_neg);
      l2::store_u32_cs(b.k + (k_first + p) * head_dim + permute_dim(4 * lane), 0u);
    }
  }
  __syncthreads();

  float pm_acc = 0.f;
  __nv_bfloat16 sk_bf = __float2bfloat16(0.f);
  summarize_tile_keys<warps, fuse_pool>(smem.bf16, sc.anchor, sc.scores, sc.reduce, sc.smax, sc.sden, sc.slm, len, tid,
                                        warp, lane, a_d, sk_bf, pm_acc);

  if constexpr (fuse_pool) {
    const float pscale = quantize_row_s8_128(
        pm_acc / static_cast<float>(len) - km_d, sc.reduce, tid, 1e-12f,
        b.pool_k + (std::size_t(h) * padded + kb) * head_dim);
    if (tid == 0) b.pool_scale[std::size_t(h) * padded + kb] = pscale;
    __syncthreads();
  }

  const int physical = (kb / tile) * tile + slot_of(kb % tile);
  const float k_scale = quantize_row_s8_128(
      __bfloat162float(sk_bf) - km_d, sc.reduce, tid, 1e-8f,
      b.summary_k + (std::size_t(h) * padded + physical) * head_dim);
  if (tid == 0) b.summary_scale[std::size_t(h) * padded + physical] = make_float2(k_scale, sc.slm);
  __syncthreads();

  for (int i = warp; i < len; i += warps) {
    const int e = sc.e_row[i];
    *reinterpret_cast<uint2*>(smem.bf16 + i * head_dim + 4 * lane) =
        l2::load_u32x2_cs(src.v + std::size_t(e) * kv_stride_of(src) + h * src.head_stride + 4 * lane);
  }
  __syncthreads();

  constexpr int half_groups = tile / 8;
  uint32_t vq[half_groups];
  float sv = 0.f;
#pragma unroll
  for (int g = 0; g < half_groups; ++g) {
    uint32_t word = 0u;
    const int i_base = (half * half_groups + g) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = i_base + j;
      if (i < len) {
        const float vf = __bfloat162float(smem.bf16[i * head_dim + ch]);
        sv = fmaf(sc.scores[i], vf, sv);
        const uint32_t q = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(vf, inv_vs_ch)));
        word |= q << (j * 8);
      }
    }
    if constexpr (is_fp8_v) word = s8x4_to_e4m3x4(word);
    vq[g] = word;
  }
  if (half) sc.reduce[ch] = sv;
  __syncthreads();

  if (!half) {
    const float sv_tot = (sv + sc.reduce[ch]) / sc.sden;
    const __nv_bfloat16 sv_bf = __float2bfloat16(sv_tot);
    std::int8_t sv_q = to_int8(__bfloat162float(sv_bf), inv_vs_ch);
    if constexpr (is_fp8_v) sv_q = s8_to_e4m3(sv_q);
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
  for (int g = 0; g < half_groups; ++g) smem.vt[ch * vt_stride + half * half_groups + g] = vq[g];
  __syncthreads();

  std::int8_t* v_dst = b.v_t + (std::size_t(h) * tiles + kb) * (head_dim * tile);
  const int c_sub = tid >> 2, q4 = tid & 3;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int c_out = rep * 64 + c_sub;
    const uint32_t* p = smem.vt + c_out * vt_stride + q4 * 4;
    l2::st16<l2::Evict::first>(v_dst + c_out * tile + q4 * 16, make_uint4(p[0], p[1], p[2], p[3]), pol);
  }
  h3::kernels::pdl_launch_dependents();
}

template <bool is_qkv, bool is_fp8_v, bool fuse_pool>
void launch_summarize(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                      const std::int32_t* order, const Buffers& b, cudaStream_t stream) {
  const int h_groups = (dims.heads + 7) / 8;
  const int t_groups = (dims.tiles + tile - 1) / tile;
  quantize_summarize_kv_kernel<is_qkv, is_fp8_v, fuse_pool>
      <<<dim3(8 * tile, h_groups, t_groups), threads, 0, stream>>>(
          src, b, key_permutation, order, dims.rows, dims.tiles, dims.padded, dims.video_tokens, dims.heads);
  CUDA_CHECK(cudaGetLastError());
}

}

void quantize_and_summarize_kv(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                               const std::int32_t* order, const Buffers& b, cudaStream_t stream,
                               bool is_fp8_v, bool fuse_pool) {
  const bool qkv = (src.input == Input::qkv);
  auto run = [&]<bool Q, bool F, bool P>() {
    launch_summarize<Q, F, P>(src, dims, key_permutation, order, b, stream);
  };
  auto run_fp = [&]<bool Q, bool F>() { fuse_pool ? run.template operator()<Q, F, true>() : run.template operator()<Q, F, false>(); };
  auto run_q = [&]<bool Q>() { is_fp8_v ? run_fp.template operator()<Q, true>() : run_fp.template operator()<Q, false>(); };
  qkv ? run_q.template operator()<true>() : run_q.template operator()<false>();
}

}
