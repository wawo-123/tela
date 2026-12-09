#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace h3::qwen35::gdn {

enum class HeadMap : std::uint8_t {
  grouped = 0,
  tiled = 1,
};

struct Shape {
  int k_heads = 16;
  int v_heads = 48;
  int head_dim = 128;
  int conv_k = 4;
  float rms_eps = 1e-6f;
  HeadMap head_map = HeadMap::grouped;

  constexpr int key_dim() const noexcept { return k_heads * head_dim; }
  constexpr int value_dim() const noexcept { return v_heads * head_dim; }
  constexpr int qkv_dim() const noexcept { return 2 * key_dim() + value_dim(); }
  constexpr int v_per_k() const noexcept { return k_heads > 0 ? v_heads / k_heads : 0; }
  constexpr std::size_t conv_state_elems() const noexcept {
    return static_cast<std::size_t>(conv_k - 1) * static_cast<std::size_t>(qkv_dim());
  }
  constexpr std::size_t recurrent_state_elems() const noexcept {
    return static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(head_dim) *
           static_cast<std::size_t>(head_dim);
  }
};

void conv1d_silu(const __nv_bfloat16* x, const float* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, int x_row_stride = 0);

void conv1d_silu(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* state_in,
                 float* state_out, __nv_bfloat16* out, int tokens, int channels, int conv_k,
                 cudaStream_t stream, int x_row_stride = 0);

void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                   const float* dt_bias, int tokens, int v_heads, float* g_out, float* beta_out,
                   cudaStream_t stream, bool a_is_neg_exp = false);

std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept;

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             cudaStream_t stream, void* workspace = nullptr, std::size_t workspace_bytes = 0);

void prefill(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
             const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __nv_bfloat16* out,
             int tokens, cudaStream_t stream, void* workspace = nullptr,
             std::size_t workspace_bytes = 0);

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream,
                          int ba_stride = 0);

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                          int ba_stride = 0);

void rms_norm_gated_silu(const float* x, const __nv_bfloat16* z, const float* weight, int rows,
                         int head_dim, float eps, __nv_bfloat16* out, cudaStream_t stream);

void rms_norm_gated_silu(const __nv_bfloat16* x, const __nv_bfloat16* z, const float* weight,
                         int rows, int head_dim, float eps, __nv_bfloat16* out,
                         cudaStream_t stream);

void split_q_gate(const __nv_bfloat16* q_gate, __nv_bfloat16* q, __nv_bfloat16* gate, int tokens,
                  int q_heads, int head_dim, cudaStream_t stream);

void mul_sigmoid_inplace(__nv_bfloat16* x, const __nv_bfloat16* gate, std::size_t count,
                         cudaStream_t stream);

void silu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
              std::size_t count, cudaStream_t stream);

}  // namespace h3::qwen35::gdn
