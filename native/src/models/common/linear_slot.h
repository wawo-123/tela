#pragma once

#include "core/bump.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>

namespace h3::model {

enum class WeightKind : std::uint8_t {
  bf16,
  int8_per_row,
  int8_groupwise,
  w4a8_signmag,
};

inline constexpr std::pair<std::string_view, WeightKind> weight_kind_names[] = {
    {"bf16", WeightKind::bf16},
    {"int8_per_row", WeightKind::int8_per_row},
    {"int8_groupwise", WeightKind::int8_groupwise},
    {"w4a8_signmag", WeightKind::w4a8_signmag},
};

struct LinearLayout {
  WeightKind kind = WeightKind::bf16;
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
  bool has_bias = false;
  bool has_inv_smooth = false;
};

struct LinearSlot {
  WeightKind kind = WeightKind::bf16;
  int rows = 0;
  int cols = 0;
  void* codes = nullptr;
  float* scale = nullptr;
  std::uint8_t* group_scale = nullptr;
  float* channel_scale = nullptr;
  float* inv_smooth = nullptr;
  __nv_bfloat16* bias = nullptr;
  int group_size = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;

  LinearLayout layout() const noexcept {
    return {kind, rows, cols, group_size, padded_cols, num_ranks, row_sharded, bias != nullptr, inv_smooth != nullptr};
  }
};

LinearSlot place_linear(Bump& bump, const LinearLayout& layout);
std::size_t linear_workspace_bytes(int m, const LinearLayout& layout);
inline std::size_t linear_workspace_bytes(int m, const LinearSlot& slot) {
  return linear_workspace_bytes(m, slot.layout());
}

void linear_forward(const LinearSlot& slot, const __nv_bfloat16* x, int m, __nv_bfloat16* y, void* workspace,
                    cudaStream_t stream);
void linear_forward(nn::Ctx& c, const LinearSlot& slot, nn::Tensor<const __nv_bfloat16> x,
                    nn::Tensor<__nv_bfloat16> y);

}
