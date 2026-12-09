#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cmath>

namespace h3::magi2::kernels {

inline float mhc_matmul_scale(int n_stream, int hidden) noexcept {
  return 1.0f / std::sqrt(static_cast<float>(n_stream) * static_cast<float>(hidden));
}

void mhc_sigmoid_affine(const float* h, const float* alpha, const float* bias, float* out, int rows, int n_stream,
                        float matmul_scale, float sigmoid_scale, cudaStream_t stream, int in_stride = 0);

void mhc_sinkhorn_knopp_affine(const float* h, const float* alpha, const float* bias, float* out, int rows,
                               int n_stream, float matmul_scale, int num_iters, float eps, cudaStream_t stream,
                               int in_stride = 0);

void mhc_apply_hpre(const float* h_pre, const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int n_stream, int hidden,
                    cudaStream_t stream);

void mhc_hyper_connect(const __nv_bfloat16* res, const __nv_bfloat16* out, const float* h_post, const float* h_res,
                       __nv_bfloat16* dst, int rows, int n_stream, int hidden, cudaStream_t stream);

}  // namespace h3::magi2::kernels
