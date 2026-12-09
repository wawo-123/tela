#include "models/magi2/kernels/mhc.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace h3::magi2::kernels {

namespace {

constexpr int k_block = 256;

template <int kStreams>
__global__ void __launch_bounds__(k_block, 4)
sigmoid_affine_kernel(const float* __restrict__ h, const float* __restrict__ alpha, const float* __restrict__ bias,
                      float* __restrict__ out, int rows, int in_stride, float matmul_scale, float sigmoid_scale) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(kStreams);
  if (idx >= total) return;
  const std::size_t row = idx / std::size_t(kStreams);
  const int col = int(idx % std::size_t(kStreams));
  const float a = __ldg(alpha) * matmul_scale;
  const float x = h[row * std::size_t(in_stride) + std::size_t(col)];
  const float b = __ldg(bias + col);
  out[idx] = sigmoid_scale * h3::kernels::sigmoid_f32(fmaf(a, x, b));
}

__global__ void __launch_bounds__(k_block, 4)
sinkhorn_4_kernel(const float* __restrict__ h, const float* __restrict__ alpha, const float* __restrict__ bias,
                  float* __restrict__ out, int rows, int in_stride, float matmul_scale, int num_iters, float eps) {
  constexpr int k_toks_per_cta = k_block / 16;
  const int tok_in_cta = int(threadIdx.x) >> 4;
  const int cell = int(threadIdx.x) & 15;
  const int tok = int(blockIdx.x) * k_toks_per_cta + tok_in_cta;
  const bool valid = tok < rows;

  float h_val = 0.0f;
  if (valid) {
    const float a = __ldg(alpha) * matmul_scale;
    const float x = h[std::size_t(tok) * std::size_t(in_stride) + std::size_t(cell)];
    const float b = __ldg(bias + cell);
    h_val = fmaf(a, x, b);
  }

  float h_max = h_val;
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 1));
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 2));
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 4));
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 8));

  float m = expf(h_val - h_max);
  for (int it = 0; it < num_iters; ++it) {
    float col_sum = m;
    col_sum += __shfl_xor_sync(0xffffffffu, col_sum, 4);
    col_sum += __shfl_xor_sync(0xffffffffu, col_sum, 8);
    m /= (col_sum + eps);

    float row_sum = m;
    row_sum += __shfl_xor_sync(0xffffffffu, row_sum, 1);
    row_sum += __shfl_xor_sync(0xffffffffu, row_sum, 2);
    m /= (row_sum + eps);
  }

  if (valid) out[std::size_t(tok) * 16u + std::size_t(cell)] = m;
}

__global__ void __launch_bounds__(k_block, 4)
sinkhorn_8_kernel(const float* __restrict__ h, const float* __restrict__ alpha, const float* __restrict__ bias,
                  float* __restrict__ out, int rows, int in_stride, float matmul_scale, int num_iters, float eps) {
  constexpr int k_toks_per_cta = k_block / 64;
  const int tok_in_cta = int(threadIdx.x) >> 6;
  const int cell = int(threadIdx.x) & 63;
  const int row_i = cell >> 3;
  const int col_j = cell & 7;
  const int half = cell >> 5;
  const int tok = int(blockIdx.x) * k_toks_per_cta + tok_in_cta;
  const bool valid = tok < rows;

  __shared__ float sm[k_toks_per_cta][2][8];

  float h_val = 0.0f;
  if (valid) {
    const float a = __ldg(alpha) * matmul_scale;
    const float x = h[std::size_t(tok) * std::size_t(in_stride) + std::size_t(cell)];
    const float b = __ldg(bias + cell);
    h_val = fmaf(a, x, b);
  }

  float h_max = h_val;
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 1));
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 2));
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 4));
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 8));
  h_max = fmaxf(h_max, __shfl_xor_sync(0xffffffffu, h_max, 16));
  if ((cell & 31) == 0) sm[tok_in_cta][half][0] = h_max;
  __syncthreads();
  h_max = fmaxf(sm[tok_in_cta][0][0], sm[tok_in_cta][1][0]);
  __syncthreads();

  float m = expf(h_val - h_max);
  for (int it = 0; it < num_iters; ++it) {
    float col_half = m;
    col_half += __shfl_xor_sync(0xffffffffu, col_half, 8);
    col_half += __shfl_xor_sync(0xffffffffu, col_half, 16);
    if ((row_i & 3) == 0) sm[tok_in_cta][half][col_j] = col_half;
    __syncthreads();
    const float col_sum = sm[tok_in_cta][0][col_j] + sm[tok_in_cta][1][col_j];
    m /= (col_sum + eps);
    __syncthreads();

    float row_sum = m;
    row_sum += __shfl_xor_sync(0xffffffffu, row_sum, 1);
    row_sum += __shfl_xor_sync(0xffffffffu, row_sum, 2);
    row_sum += __shfl_xor_sync(0xffffffffu, row_sum, 4);
    m /= (row_sum + eps);
  }

  if (valid) out[std::size_t(tok) * 64u + std::size_t(cell)] = m;
}

template <int kStreams>
__global__ void __launch_bounds__(k_block, 4)
apply_hpre_vec2_kernel(const float* __restrict__ h_pre, const __nv_bfloat16* __restrict__ x,
                       __nv_bfloat16* __restrict__ out, int hidden) {
  const int tok = int(blockIdx.x);
  const int c2 = int(blockIdx.y) * k_block + int(threadIdx.x);
  const int half_h = hidden >> 1;

  __shared__ float sh_pre[kStreams];
  if (int(threadIdx.x) < kStreams) sh_pre[threadIdx.x] = h_pre[std::size_t(tok) * kStreams + threadIdx.x];
  __syncthreads();
  if (c2 >= half_h) return;

  const auto* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
  auto* o2 = reinterpret_cast<__nv_bfloat162*>(out);
  const std::size_t tok_base = std::size_t(tok) * std::size_t(kStreams) * std::size_t(half_h);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll
  for (int i = 0; i < kStreams; ++i) {
    const float w = sh_pre[i];
    const float2 v = __bfloat1622float2(x2[tok_base + std::size_t(i) * std::size_t(half_h) + std::size_t(c2)]);
    acc0 = fmaf(w, v.x, acc0);
    acc1 = fmaf(w, v.y, acc1);
  }
  o2[std::size_t(tok) * std::size_t(half_h) + std::size_t(c2)] = __floats2bfloat162_rn(acc0, acc1);
}

template <int kStreams>
__global__ void __launch_bounds__(k_block, 4)
apply_hpre_scalar_kernel(const float* __restrict__ h_pre, const __nv_bfloat16* __restrict__ x,
                         __nv_bfloat16* __restrict__ out, int hidden) {
  const int tok = int(blockIdx.x);
  const int c = int(blockIdx.y) * k_block + int(threadIdx.x);

  __shared__ float sh_pre[kStreams];
  if (int(threadIdx.x) < kStreams) sh_pre[threadIdx.x] = h_pre[std::size_t(tok) * kStreams + threadIdx.x];
  __syncthreads();
  if (c >= hidden) return;

  const std::size_t tok_base = std::size_t(tok) * std::size_t(kStreams) * std::size_t(hidden);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < kStreams; ++i) {
    acc = fmaf(sh_pre[i], __bfloat162float(x[tok_base + std::size_t(i) * std::size_t(hidden) + std::size_t(c)]), acc);
  }
  out[std::size_t(tok) * std::size_t(hidden) + std::size_t(c)] = __float2bfloat16_rn(acc);
}

template <int kStreams>
__global__ void __launch_bounds__(k_block, 4)
hyper_connect_vec2_kernel(const __nv_bfloat16* __restrict__ res, const __nv_bfloat16* __restrict__ out,
                          const float* __restrict__ h_post, const float* __restrict__ h_res,
                          __nv_bfloat16* __restrict__ dst, int hidden) {
  const int tok = int(blockIdx.x);
  const int c2 = int(blockIdx.y) * k_block + int(threadIdx.x);
  const int half_h = hidden >> 1;

  __shared__ float sh_post[kStreams];
  __shared__ float sh_res[kStreams * kStreams];
  if (int(threadIdx.x) < kStreams) sh_post[threadIdx.x] = h_post[std::size_t(tok) * kStreams + threadIdx.x];
  if (int(threadIdx.x) < kStreams * kStreams)
    sh_res[threadIdx.x] = h_res[std::size_t(tok) * (kStreams * kStreams) + threadIdx.x];
  __syncthreads();
  if (c2 >= half_h) return;

  const auto* res2 = reinterpret_cast<const __nv_bfloat162*>(res);
  const auto* out2 = reinterpret_cast<const __nv_bfloat162*>(out);
  auto* dst2 = reinterpret_cast<__nv_bfloat162*>(dst);
  const std::size_t tok_base = std::size_t(tok) * std::size_t(kStreams) * std::size_t(half_h);

  float r0[kStreams];
  float r1[kStreams];
#pragma unroll
  for (int j = 0; j < kStreams; ++j) {
    const float2 v = __bfloat1622float2(res2[tok_base + std::size_t(j) * std::size_t(half_h) + std::size_t(c2)]);
    r0[j] = v.x;
    r1[j] = v.y;
  }
  const float2 ov = __bfloat1622float2(out2[std::size_t(tok) * std::size_t(half_h) + std::size_t(c2)]);

#pragma unroll
  for (int i = 0; i < kStreams; ++i) {
    float acc0 = sh_post[i] * ov.x;
    float acc1 = sh_post[i] * ov.y;
#pragma unroll
    for (int j = 0; j < kStreams; ++j) {
      const float hij = sh_res[i * kStreams + j];
      acc0 = fmaf(hij, r0[j], acc0);
      acc1 = fmaf(hij, r1[j], acc1);
    }
    dst2[tok_base + std::size_t(i) * std::size_t(half_h) + std::size_t(c2)] = __floats2bfloat162_rn(acc0, acc1);
  }
}

template <int kStreams>
__global__ void __launch_bounds__(k_block, 4)
hyper_connect_scalar_kernel(const __nv_bfloat16* __restrict__ res, const __nv_bfloat16* __restrict__ out,
                            const float* __restrict__ h_post, const float* __restrict__ h_res,
                            __nv_bfloat16* __restrict__ dst, int hidden) {
  const int tok = int(blockIdx.x);
  const int c = int(blockIdx.y) * k_block + int(threadIdx.x);

  __shared__ float sh_post[kStreams];
  __shared__ float sh_res[kStreams * kStreams];
  if (int(threadIdx.x) < kStreams) sh_post[threadIdx.x] = h_post[std::size_t(tok) * kStreams + threadIdx.x];
  if (int(threadIdx.x) < kStreams * kStreams)
    sh_res[threadIdx.x] = h_res[std::size_t(tok) * (kStreams * kStreams) + threadIdx.x];
  __syncthreads();
  if (c >= hidden) return;

  const std::size_t tok_base = std::size_t(tok) * std::size_t(kStreams) * std::size_t(hidden);
  float r[kStreams];
#pragma unroll
  for (int j = 0; j < kStreams; ++j)
    r[j] = __bfloat162float(res[tok_base + std::size_t(j) * std::size_t(hidden) + std::size_t(c)]);
  const float ov = __bfloat162float(out[std::size_t(tok) * std::size_t(hidden) + std::size_t(c)]);

#pragma unroll
  for (int i = 0; i < kStreams; ++i) {
    float acc = sh_post[i] * ov;
#pragma unroll
    for (int j = 0; j < kStreams; ++j) acc = fmaf(sh_res[i * kStreams + j], r[j], acc);
    dst[tok_base + std::size_t(i) * std::size_t(hidden) + std::size_t(c)] = __float2bfloat16_rn(acc);
  }
}

bool is_aligned4(const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u; }

}  // namespace

void mhc_sigmoid_affine(const float* h, const float* alpha, const float* bias, float* out, int rows, int n_stream,
                        float matmul_scale, float sigmoid_scale, cudaStream_t stream, int in_stride) {
  H3_CHECK(rows >= 0, "mhc_sigmoid_affine: negative rows");
  H3_CHECK(n_stream == 4 || n_stream == 8, "mhc_sigmoid_affine: n_stream must be 4 or 8");
  const int eff_stride = in_stride == 0 ? n_stream : in_stride;
  H3_CHECK(eff_stride >= n_stream, "mhc_sigmoid_affine: in_stride < n_stream");
  if (rows == 0) return;
  H3_CHECK(h != nullptr && alpha != nullptr && bias != nullptr && out != nullptr, "mhc_sigmoid_affine: null pointer");
  const unsigned blocks = h3::blocks_for(std::size_t(rows) * std::size_t(n_stream), k_block);
  if (n_stream == 4) {
    sigmoid_affine_kernel<4><<<blocks, k_block, 0, stream>>>(h, alpha, bias, out, rows, eff_stride, matmul_scale,
                                                             sigmoid_scale);
  } else {
    sigmoid_affine_kernel<8><<<blocks, k_block, 0, stream>>>(h, alpha, bias, out, rows, eff_stride, matmul_scale,
                                                             sigmoid_scale);
  }
  CUDA_CHECK(cudaGetLastError());
}

void mhc_sinkhorn_knopp_affine(const float* h, const float* alpha, const float* bias, float* out, int rows,
                               int n_stream, float matmul_scale, int num_iters, float eps, cudaStream_t stream,
                               int in_stride) {
  H3_CHECK(rows >= 0, "mhc_sinkhorn_knopp_affine: negative rows");
  H3_CHECK(n_stream == 4 || n_stream == 8, "mhc_sinkhorn_knopp_affine: n_stream must be 4 or 8");
  H3_CHECK(num_iters >= 1 && eps > 0.0f, "mhc_sinkhorn_knopp_affine: invalid num_iters or eps");
  const int mat_elems = n_stream * n_stream;
  const int eff_stride = in_stride == 0 ? mat_elems : in_stride;
  H3_CHECK(eff_stride >= mat_elems, "mhc_sinkhorn_knopp_affine: in_stride < n_stream*n_stream");
  if (rows == 0) return;
  H3_CHECK(h != nullptr && alpha != nullptr && bias != nullptr && out != nullptr,
           "mhc_sinkhorn_knopp_affine: null pointer");
  if (n_stream == 4) {
    const unsigned blocks = h3::blocks_for(std::size_t(rows), k_block / 16);
    sinkhorn_4_kernel<<<blocks, k_block, 0, stream>>>(h, alpha, bias, out, rows, eff_stride, matmul_scale, num_iters,
                                                      eps);
  } else {
    const unsigned blocks = h3::blocks_for(std::size_t(rows), k_block / 64);
    sinkhorn_8_kernel<<<blocks, k_block, 0, stream>>>(h, alpha, bias, out, rows, eff_stride, matmul_scale, num_iters,
                                                      eps);
  }
  CUDA_CHECK(cudaGetLastError());
}

void mhc_apply_hpre(const float* h_pre, const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int n_stream, int hidden,
                    cudaStream_t stream) {
  H3_CHECK(rows >= 0 && hidden > 0, "mhc_apply_hpre: invalid shape");
  H3_CHECK(n_stream == 1 || n_stream == 4 || n_stream == 8, "mhc_apply_hpre: n_stream must be 1, 4, or 8");
  if (rows == 0) return;
  H3_CHECK(h_pre != nullptr && x != nullptr && out != nullptr, "mhc_apply_hpre: null pointer");
  H3_CHECK(x != out, "mhc_apply_hpre: x and out must not alias");

  const bool use_vec2 = ((hidden & 1) == 0) && is_aligned4(x) && is_aligned4(out);
  const dim3 grid(unsigned(rows), h3::blocks_for(std::size_t(use_vec2 ? (hidden >> 1) : hidden), k_block));
  auto launch = [&]<int kS>() {
    if (use_vec2) apply_hpre_vec2_kernel<kS><<<grid, k_block, 0, stream>>>(h_pre, x, out, hidden);
    else apply_hpre_scalar_kernel<kS><<<grid, k_block, 0, stream>>>(h_pre, x, out, hidden);
  };
  if (n_stream == 1) launch.template operator()<1>();
  else if (n_stream == 4) launch.template operator()<4>();
  else launch.template operator()<8>();
  CUDA_CHECK(cudaGetLastError());
}

void mhc_hyper_connect(const __nv_bfloat16* res, const __nv_bfloat16* out, const float* h_post, const float* h_res,
                       __nv_bfloat16* dst, int rows, int n_stream, int hidden, cudaStream_t stream) {
  H3_CHECK(rows >= 0 && hidden > 0, "mhc_hyper_connect: invalid shape");
  H3_CHECK(n_stream == 1 || n_stream == 4 || n_stream == 8, "mhc_hyper_connect: n_stream must be 1, 4, or 8");
  if (rows == 0) return;
  H3_CHECK(res != nullptr && out != nullptr && h_post != nullptr && h_res != nullptr && dst != nullptr,
           "mhc_hyper_connect: null pointer");
  H3_CHECK(res != dst && out != dst, "mhc_hyper_connect: dst must not alias res or out");

  const bool use_vec2 = ((hidden & 1) == 0) && is_aligned4(res) && is_aligned4(out) && is_aligned4(dst);
  const dim3 grid(unsigned(rows), h3::blocks_for(std::size_t(use_vec2 ? (hidden >> 1) : hidden), k_block));
  auto launch = [&]<int kS>() {
    if (use_vec2)
      hyper_connect_vec2_kernel<kS><<<grid, k_block, 0, stream>>>(res, out, h_post, h_res, dst, hidden);
    else hyper_connect_scalar_kernel<kS><<<grid, k_block, 0, stream>>>(res, out, h_post, h_res, dst, hidden);
  };
  if (n_stream == 1) launch.template operator()<1>();
  else if (n_stream == 4) launch.template operator()<4>();
  else launch.template operator()<8>();
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::magi2::kernels
