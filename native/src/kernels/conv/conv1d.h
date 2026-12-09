#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace h3::kernels {

struct Seq1d {
  float* data = nullptr;
  int rows = 0;
  int cols = 0;
  int pad = 0;
  int streams = 1;

  float* at(int stream, int row = 0) const noexcept {
    return data + (std::ptrdiff_t(pad) + std::ptrdiff_t(stream) * std::ptrdiff_t(rows + pad) + std::ptrdiff_t(row)) *
                      std::ptrdiff_t(cols);
  }

  std::size_t stride() const noexcept { return std::size_t(rows + pad) * std::size_t(cols); }

  std::size_t floats() const noexcept {
    return (std::size_t(streams) * std::size_t(rows) + std::size_t(streams + 1) * std::size_t(pad)) *
           std::size_t(cols);
  }
};

struct Conv1dParams {
  int in_ch = 0;
  int out_ch = 0;
  int taps = 0;
  int stride = 1;
  int dilation = 1;
  int pad = 0;
  int groups = 1;
  bool accumulate = false;
  bool tf32 = false;

  constexpr int out_rows(int in_rows) const noexcept {
    if (stride <= 0 || taps <= 0 || dilation <= 0) return 0;
    const int eff_k = dilation * (taps - 1) + 1;
    const int num = in_rows + 2 * pad - eff_k;
    return num >= 0 ? (num / stride + 1) : 0;
  }

  constexpr int transpose_out_rows(int in_rows) const noexcept {
    return in_rows > 0 ? ((in_rows - 1) * stride - 2 * pad + dilation * (taps - 1) + 1) : 0;
  }
};

static_assert(std::is_trivially_copyable_v<Seq1d>);
static_assert(std::is_trivially_copyable_v<Conv1dParams>);

void conv1d(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
            void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

void conv_transpose1d(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
                      void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

void zero_seq1d_halos(const Seq1d& seq, cudaStream_t stream);
void snake1d(const Seq1d& x, const float* alpha, const Seq1d& y, cudaStream_t stream,
             const float* inv_beta = nullptr);
void tanh_f32(const float* x, float* y, std::size_t count, cudaStream_t stream);
void group_norm_1d_f32(const float* x, const float* weight, const float* bias, int rows, int cols, int groups,
                       float eps, float* y, cudaStream_t stream);
void grouped_conv1d_f32(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p,
                        const Seq1d& y, cudaStream_t stream);
void transpose1d_f32(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
                     cudaStream_t stream);

void weight_norm_fold(const float* g, const float* v, int dim0, int dim1, int dim2, int norm_dim, float* out);
void pack_conv1d_weight(const float* src, float* dst, int out_ch, int in_per_group, int taps, bool transposed);

}  // namespace h3::kernels
