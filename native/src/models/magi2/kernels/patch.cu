#include "models/magi2/kernels/patch.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace h3::magi2::kernels {

namespace {

constexpr int k_block = 256;

__global__ void __launch_bounds__(k_block, 4)
patchify_3d_kernel(const float* __restrict__ src, float* __restrict__ dst, int c, int t, int h, int w, int pt, int ph,
                   int pw) {
  const std::size_t total = std::size_t(c) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int ht = h / ph;
  const int wt = w / pw;
  const int pdim = pt * ph * pw * c;

  std::size_t rem = idx;
  const int col = int(rem % std::size_t(pdim));
  rem /= std::size_t(pdim);
  const int wi = int(rem % std::size_t(wt));
  rem /= std::size_t(wt);
  const int hi = int(rem % std::size_t(ht));
  const int ti = int(rem / std::size_t(ht));

  int crem = col;
  const int ci = crem % c;
  crem /= c;
  const int lpw = crem % pw;
  crem /= pw;
  const int lph = crem % ph;
  const int lpt = crem / ph;

  const int gt = ti * pt + lpt;
  const int gh = hi * ph + lph;
  const int gw = wi * pw + lpw;
  const std::size_t src_idx =
      ((std::size_t(ci) * std::size_t(t) + std::size_t(gt)) * std::size_t(h) + std::size_t(gh)) * std::size_t(w) +
      std::size_t(gw);
  dst[idx] = src[src_idx];
}

__global__ void __launch_bounds__(k_block, 4)
unpatchify_3d_kernel(const float* __restrict__ src, float* __restrict__ dst, int c, int t, int h, int w, int pt, int ph,
                     int pw) {
  const std::size_t total = std::size_t(c) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  std::size_t rem = idx;
  const int gw = int(rem % std::size_t(w));
  rem /= std::size_t(w);
  const int gh = int(rem % std::size_t(h));
  rem /= std::size_t(h);
  const int gt = int(rem % std::size_t(t));
  const int ci = int(rem / std::size_t(t));

  const int ti = gt / pt;
  const int lpt = gt % pt;
  const int hi = gh / ph;
  const int lph = gh % ph;
  const int wi = gw / pw;
  const int lpw = gw % pw;

  const int ht = h / ph;
  const int wt = w / pw;
  const int pdim = pt * ph * pw * c;
  const std::size_t tok = (std::size_t(ti) * std::size_t(ht) + std::size_t(hi)) * std::size_t(wt) + std::size_t(wi);
  const int col = ((lpt * ph + lph) * pw + lpw) * c + ci;
  dst[idx] = src[tok * std::size_t(pdim) + std::size_t(col)];
}

__global__ void __launch_bounds__(k_block, 4)
patchify_1d_kernel(const float* __restrict__ src, float* __restrict__ dst, int c, int l, int pl) {
  const std::size_t total = std::size_t(c) * std::size_t(l);
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int pdim = pl * c;
  const std::size_t tok = idx / std::size_t(pdim);
  const int col = int(idx % std::size_t(pdim));
  const int lpl = col / c;
  const int ci = col % c;
  const std::size_t gl = tok * std::size_t(pl) + std::size_t(lpl);
  dst[idx] = src[std::size_t(ci) * std::size_t(l) + gl];
}

__global__ void __launch_bounds__(k_block, 4)
unpatchify_1d_kernel(const float* __restrict__ src, float* __restrict__ dst, int c, int l, int pl) {
  const std::size_t total = std::size_t(c) * std::size_t(l);
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int ci = int(idx / std::size_t(l));
  const int gl = int(idx % std::size_t(l));
  const int tok = gl / pl;
  const int lpl = gl % pl;
  const int pdim = pl * c;
  dst[idx] = src[std::size_t(tok) * std::size_t(pdim) + std::size_t(lpl * c + ci)];
}

template <class T>
__global__ void __launch_bounds__(k_block, 4)
block_reorder_pad_kernel(const T* __restrict__ src, T* __restrict__ dst, int t, int h, int w, int bt, int bh, int bw,
                         int nt, int nh, int nw, int cols) {
  const int block_tokens = bt * bh * bw;
  const int padded_tokens = nt * nh * nw * block_tokens;
  const std::size_t total = std::size_t(padded_tokens) * std::size_t(cols);
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int col = int(idx % std::size_t(cols));
  const int ptok = int(idx / std::size_t(cols));
  const int b = ptok / block_tokens;
  int rem = ptok % block_tokens;
  const int lw = rem % bw;
  rem /= bw;
  const int lh = rem % bh;
  const int lt = rem / bh;

  int brem = b;
  const int wb = brem % nw;
  brem /= nw;
  const int hb = brem % nh;
  const int tb = brem / nh;

  const int gt = tb * bt + lt;
  const int gh = hb * bh + lh;
  const int gw = wb * bw + lw;
  if (gt < t && gh < h && gw < w) {
    const std::size_t vtok = (std::size_t(gt) * std::size_t(h) + std::size_t(gh)) * std::size_t(w) + std::size_t(gw);
    dst[idx] = src[vtok * std::size_t(cols) + std::size_t(col)];
  } else {
    dst[idx] = T{};
  }
}

template <class T>
__global__ void __launch_bounds__(k_block, 4)
block_unreorder_unpad_kernel(const T* __restrict__ src, T* __restrict__ dst, int t, int h, int w, int bt, int bh,
                             int bw, int nh, int nw, int cols) {
  const int video_tokens = t * h * w;
  const std::size_t total = std::size_t(video_tokens) * std::size_t(cols);
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int col = int(idx % std::size_t(cols));
  std::size_t vtok = idx / std::size_t(cols);
  const int gw = int(vtok % std::size_t(w));
  vtok /= std::size_t(w);
  const int gh = int(vtok % std::size_t(h));
  const int gt = int(vtok / std::size_t(h));

  const int tb = gt / bt;
  const int lt = gt % bt;
  const int hb = gh / bh;
  const int lh = gh % bh;
  const int wb = gw / bw;
  const int lw = gw % bw;

  const int b = (tb * nh + hb) * nw + wb;
  const int local = (lt * bh + lh) * bw + lw;
  const std::size_t ptok = std::size_t(b) * std::size_t(bt * bh * bw) + std::size_t(local);
  dst[idx] = src[ptok * std::size_t(cols) + std::size_t(col)];
}

__global__ void __launch_bounds__(k_block, 4)
swiglu7_interleaved_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
                           std::size_t out_elems) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= out_elems) return;
  const float2 pair = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(in)[idx]);
  out[idx] = __float2bfloat16_rn(h3::kernels::swiglu7_f32(pair.x, pair.y));
}

__global__ void __launch_bounds__(k_block, 4)
swiglu7_interleaved_scalar_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                  std::size_t out_elems) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= out_elems) return;
  const float g = __bfloat162float(in[idx * 2u]);
  const float u = __bfloat162float(in[idx * 2u + 1u]);
  out[idx] = __float2bfloat16_rn(h3::kernels::swiglu7_f32(g, u));
}

__global__ void __launch_bounds__(k_block, 4)
swiglu7_split_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                     __nv_bfloat16* __restrict__ out, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= count) return;
  out[idx] = __float2bfloat16_rn(h3::kernels::swiglu7_f32(__bfloat162float(gate[idx]), __bfloat162float(up[idx])));
}

__global__ void __launch_bounds__(k_block, 4)
head_sigmoid_gate_kernel(const __nv_bfloat16* src, const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* dst,
                         int head_dim, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;
  const std::size_t head_slot = idx / std::size_t(head_dim);
  const float g = h3::kernels::sigmoid_f32(__bfloat162float(gate[head_slot]));
  dst[idx] = __float2bfloat16_rn(__bfloat162float(src[idx]) * g);
}

__global__ void __launch_bounds__(k_block, 4)
elem_sigmoid_gate_kernel(const __nv_bfloat16* src, const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* dst,
                         std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;
  const float g = h3::kernels::sigmoid_f32(__bfloat162float(gate[idx]));
  dst[idx] = __float2bfloat16_rn(__bfloat162float(src[idx]) * g);
}

__global__ void __launch_bounds__(k_block, 4)
sinusoidal_embedding_1d_kernel(const float* __restrict__ positions, float* __restrict__ out, int rows, int dim,
                               float pos_scale) {
  const int half = dim >> 1;
  const std::size_t work = std::size_t(rows) * std::size_t(half + (dim & 1));
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= work) return;

  const int stride = half + (dim & 1);
  const int r = int(idx / std::size_t(stride));
  const int j = int(idx % std::size_t(stride));
  float* row_out = out + std::size_t(r) * std::size_t(dim);

  if (j == half) {
    row_out[dim - 1] = 0.0f;
    return;
  }
  constexpr float k_neg_log_10000 = -9.210340371976184f;
  const float freq = expf(k_neg_log_10000 * (float(j) / float(half)));
  const float angle = (positions[r] * pos_scale) * freq;
  float s = 0.0f;
  float c = 0.0f;
  h3::kernels::sincos_cody_waite(angle, s, c);
  row_out[j] = c;
  row_out[half + j] = s;
}

bool is_aligned4(const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u; }

template <class T>
void launch_block_reorder_pad(const T* src, T* dst, int t, int h, int w, int block_t, int block_h, int block_w,
                              int cols, cudaStream_t stream) {
  H3_CHECK(src != nullptr && dst != nullptr, "block_reorder_pad: null pointer");
  H3_CHECK(src != dst, "block_reorder_pad: src and dst must not alias");
  H3_CHECK(t > 0 && h > 0 && w > 0 && cols > 0, "block_reorder_pad: dims must be positive");
  H3_CHECK(block_t > 0 && block_h > 0 && block_w > 0, "block_reorder_pad: block dims must be positive");
  const int nt = div_up(t, block_t);
  const int nh = div_up(h, block_h);
  const int nw = div_up(w, block_w);
  const std::size_t total = std::size_t(nt) * std::size_t(nh) * std::size_t(nw) *
                            std::size_t(block_t * block_h * block_w) * std::size_t(cols);
  block_reorder_pad_kernel<T><<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(
      src, dst, t, h, w, block_t, block_h, block_w, nt, nh, nw, cols);
  CUDA_CHECK(cudaGetLastError());
}

template <class T>
void launch_block_unreorder_unpad(const T* src, T* dst, int t, int h, int w, int block_t, int block_h, int block_w,
                                  int cols, cudaStream_t stream) {
  H3_CHECK(src != nullptr && dst != nullptr, "block_unreorder_unpad: null pointer");
  H3_CHECK(src != dst, "block_unreorder_unpad: src and dst must not alias");
  H3_CHECK(t > 0 && h > 0 && w > 0 && cols > 0, "block_unreorder_unpad: dims must be positive");
  H3_CHECK(block_t > 0 && block_h > 0 && block_w > 0, "block_unreorder_unpad: block dims must be positive");
  const int nh = div_up(h, block_h);
  const int nw = div_up(w, block_w);
  const std::size_t total = std::size_t(t) * std::size_t(h) * std::size_t(w) * std::size_t(cols);
  block_unreorder_unpad_kernel<T><<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(
      src, dst, t, h, w, block_t, block_h, block_w, nh, nw, cols);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void patchify_3d_f32(const float* src_cthw, float* dst_tokens, int c, int t, int h, int w, int pt, int ph, int pw,
                     cudaStream_t stream) {
  H3_CHECK(src_cthw != nullptr && dst_tokens != nullptr, "patchify_3d_f32: null pointer");
  H3_CHECK(src_cthw != dst_tokens, "patchify_3d_f32: src and dst must not alias");
  H3_CHECK(c > 0 && t > 0 && h > 0 && w > 0 && pt > 0 && ph > 0 && pw > 0, "patchify_3d_f32: dims must be positive");
  H3_CHECK(t % pt == 0 && h % ph == 0 && w % pw == 0, "patchify_3d_f32: dims must be divisible by patch size");
  const std::size_t total = std::size_t(c) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  patchify_3d_kernel<<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(src_cthw, dst_tokens, c, t, h, w,
                                                                                      pt, ph, pw);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_3d_f32(const float* src_tokens, float* dst_cthw, int c, int t, int h, int w, int pt, int ph, int pw,
                       cudaStream_t stream) {
  H3_CHECK(src_tokens != nullptr && dst_cthw != nullptr, "unpatchify_3d_f32: null pointer");
  H3_CHECK(src_tokens != dst_cthw, "unpatchify_3d_f32: src and dst must not alias");
  H3_CHECK(c > 0 && t > 0 && h > 0 && w > 0 && pt > 0 && ph > 0 && pw > 0, "unpatchify_3d_f32: dims must be positive");
  H3_CHECK(t % pt == 0 && h % ph == 0 && w % pw == 0, "unpatchify_3d_f32: dims must be divisible by patch size");
  const std::size_t total = std::size_t(c) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  unpatchify_3d_kernel<<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(src_tokens, dst_cthw, c, t, h,
                                                                                        w, pt, ph, pw);
  CUDA_CHECK(cudaGetLastError());
}

void patchify_1d_f32(const float* src_cl, float* dst_tokens, int c, int l, int pl, cudaStream_t stream) {
  H3_CHECK(src_cl != nullptr && dst_tokens != nullptr, "patchify_1d_f32: null pointer");
  H3_CHECK(src_cl != dst_tokens, "patchify_1d_f32: src and dst must not alias");
  H3_CHECK(c > 0 && l > 0 && pl > 0 && (l % pl) == 0, "patchify_1d_f32: invalid shape");
  const std::size_t total = std::size_t(c) * std::size_t(l);
  patchify_1d_kernel<<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(src_cl, dst_tokens, c, l, pl);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_1d_f32(const float* src_tokens, float* dst_cl, int c, int l, int pl, cudaStream_t stream) {
  H3_CHECK(src_tokens != nullptr && dst_cl != nullptr, "unpatchify_1d_f32: null pointer");
  H3_CHECK(src_tokens != dst_cl, "unpatchify_1d_f32: src and dst must not alias");
  H3_CHECK(c > 0 && l > 0 && pl > 0 && (l % pl) == 0, "unpatchify_1d_f32: invalid shape");
  const std::size_t total = std::size_t(c) * std::size_t(l);
  unpatchify_1d_kernel<<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(src_tokens, dst_cl, c, l, pl);
  CUDA_CHECK(cudaGetLastError());
}

void block_reorder_pad_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int t, int h, int w, int block_t, int block_h,
                            int block_w, int cols, cudaStream_t stream) {
  launch_block_reorder_pad(src, dst, t, h, w, block_t, block_h, block_w, cols, stream);
}

void block_unreorder_unpad_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int t, int h, int w, int block_t,
                                int block_h, int block_w, int cols, cudaStream_t stream) {
  launch_block_unreorder_unpad(src, dst, t, h, w, block_t, block_h, block_w, cols, stream);
}

void block_reorder_pad_f32(const float* src, float* dst, int t, int h, int w, int block_t, int block_h, int block_w,
                           int cols, cudaStream_t stream) {
  launch_block_reorder_pad(src, dst, t, h, w, block_t, block_h, block_w, cols, stream);
}

void block_unreorder_unpad_f32(const float* src, float* dst, int t, int h, int w, int block_t, int block_h, int block_w,
                               int cols, cudaStream_t stream) {
  launch_block_unreorder_unpad(src, dst, t, h, w, block_t, block_h, block_w, cols, stream);
}

void swiglu7_interleaved(const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int in_cols, cudaStream_t stream) {
  H3_CHECK(rows >= 0 && in_cols > 0 && (in_cols & 1) == 0,
           "swiglu7_interleaved: in_cols must be positive and even");
  if (rows == 0) return;
  H3_CHECK(in != nullptr && out != nullptr, "swiglu7_interleaved: null pointer");
  H3_CHECK(in != out, "swiglu7_interleaved: in and out must not alias");
  const std::size_t out_elems = std::size_t(rows) * std::size_t(in_cols >> 1);
  if (is_aligned4(in)) {
    swiglu7_interleaved_kernel<<<h3::blocks_for(out_elems, k_block), k_block, 0, stream>>>(in, out, out_elems);
  } else {
    swiglu7_interleaved_scalar_kernel<<<h3::blocks_for(out_elems, k_block), k_block, 0, stream>>>(in, out,
                                                                                                           out_elems);
  }
  CUDA_CHECK(cudaGetLastError());
}

void swiglu7_split(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int rows, int cols,
                   cudaStream_t stream) {
  H3_CHECK(rows >= 0 && cols > 0, "swiglu7_split: invalid shape");
  if (rows == 0) return;
  H3_CHECK(gate != nullptr && up != nullptr && out != nullptr, "swiglu7_split: null pointer");
  H3_CHECK(gate != out && up != out, "swiglu7_split: out must not alias gate or up");
  const std::size_t count = std::size_t(rows) * std::size_t(cols);
  swiglu7_split_kernel<<<h3::blocks_for(count, k_block), k_block, 0, stream>>>(gate, up, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void apply_head_sigmoid_gate(const __nv_bfloat16* src, const __nv_bfloat16* gate, __nv_bfloat16* dst, int rows,
                             int heads, int head_dim, cudaStream_t stream) {
  H3_CHECK(rows >= 0 && heads > 0 && head_dim > 0, "apply_head_sigmoid_gate: invalid shape");
  if (rows == 0) return;
  H3_CHECK(src != nullptr && gate != nullptr && dst != nullptr, "apply_head_sigmoid_gate: null pointer");
  const std::size_t total = std::size_t(rows) * std::size_t(heads) * std::size_t(head_dim);
  head_sigmoid_gate_kernel<<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(src, gate, dst, head_dim,
                                                                                            total);
  CUDA_CHECK(cudaGetLastError());
}

void apply_sigmoid_gate(const __nv_bfloat16* src, const __nv_bfloat16* gate, __nv_bfloat16* dst, int rows, int cols,
                        cudaStream_t stream) {
  H3_CHECK(rows >= 0 && cols > 0, "apply_sigmoid_gate: invalid shape");
  if (rows == 0) return;
  H3_CHECK(src != nullptr && gate != nullptr && dst != nullptr, "apply_sigmoid_gate: null pointer");
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  elem_sigmoid_gate_kernel<<<h3::blocks_for(total, k_block), k_block, 0, stream>>>(src, gate, dst, total);
  CUDA_CHECK(cudaGetLastError());
}

void sinusoidal_embedding_1d(const float* positions, float* out, int rows, int dim, cudaStream_t stream,
                             float pos_scale) {
  H3_CHECK(rows >= 0 && dim >= 2, "sinusoidal_embedding_1d: invalid shape");
  if (rows == 0) return;
  H3_CHECK(positions != nullptr && out != nullptr, "sinusoidal_embedding_1d: null pointer");
  const std::size_t work = std::size_t(rows) * std::size_t((dim >> 1) + (dim & 1));
  sinusoidal_embedding_1d_kernel<<<h3::blocks_for(work, k_block), k_block, 0, stream>>>(positions, out, rows,
                                                                                                 dim, pos_scale);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::magi2::kernels
