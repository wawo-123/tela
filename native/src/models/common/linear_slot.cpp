#include "models/common/linear_slot.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/int8_groupwise.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/w4a8_signmag.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <stdexcept>

namespace h3::model {

LinearSlot place_linear(Bump& bump, const LinearLayout& layout) {
  H3_CHECK(layout.rows > 0 && layout.cols > 0, "place_linear: rows and cols must be positive");
  LinearSlot slot{};
  slot.kind = layout.kind;
  slot.rows = layout.rows;
  slot.cols = layout.cols;

  switch (layout.kind) {
    case WeightKind::bf16:
      slot.codes = bump.alloc<__nv_bfloat16>(std::size_t(layout.rows) * std::size_t(layout.cols));
      break;
    case WeightKind::int8_per_row:
      slot.codes = bump.alloc<std::int8_t>(std::size_t(layout.rows) * std::size_t(layout.cols));
      slot.scale = bump.alloc<float>(static_cast<std::size_t>(layout.rows));
      break;
    case WeightKind::int8_groupwise: {
      const int g = layout.group_size > 0 ? layout.group_size : 64;
      H3_CHECK(g == 64 || g == 128, "place_linear: int8_groupwise requires group_size 64 or 128");
      H3_CHECK(layout.cols % g == 0, "place_linear: int8_groupwise requires cols divisible by group_size");
      slot.group_size = g;
      slot.codes = bump.alloc<std::int8_t>(std::size_t(layout.rows) * std::size_t(layout.cols));
      slot.scale = bump.alloc<float>(std::size_t(layout.rows) * std::size_t(layout.cols / g));
      break;
    }
    case WeightKind::w4a8_signmag: {
      const int pcols = layout.padded_cols > 0 ? layout.padded_cols : round_up(layout.cols, 128);
      H3_CHECK(pcols >= layout.cols && pcols % 128 == 0,
               "place_linear: w4a8_signmag padded_cols must be >= cols and multiple of 128");
      const int ranks = std::max(1, layout.num_ranks);
      slot.padded_cols = pcols;
      slot.num_ranks = ranks;
      slot.row_sharded = layout.row_sharded;
      slot.codes = bump.alloc<std::uint8_t>(std::size_t(layout.rows) * std::size_t(pcols / 2));
      slot.group_scale = bump.alloc<std::uint8_t>(std::size_t(layout.rows) * std::size_t(pcols / 16));
      slot.channel_scale = bump.alloc<float>(static_cast<std::size_t>(layout.rows));
      if (layout.has_inv_smooth) slot.inv_smooth = bump.alloc<float>(std::size_t(ranks) * std::size_t(layout.cols));
      break;
    }
  }
  if (layout.has_bias) slot.bias = bump.alloc<__nv_bfloat16>(static_cast<std::size_t>(layout.rows));
  return slot;
}

std::size_t linear_workspace_bytes(int m, const LinearLayout& layout) {
  if (m <= 0) return 0;
  H3_CHECK(layout.rows > 0 && layout.cols > 0, "linear_workspace_bytes: rows and cols must be positive");
  switch (layout.kind) {
    case WeightKind::bf16: return linear::bf16::coded_bytes(linear::Input::plain, m, layout.cols);
    case WeightKind::int8_per_row: return linear::int8::coded_bytes(linear::Input::plain, m, layout.cols);
    case WeightKind::int8_groupwise: {
      const int g = layout.group_size > 0 ? layout.group_size : 64;
      return linear::int8_groupwise::coded_bytes(m, layout.cols, g);
    }
    case WeightKind::w4a8_signmag: {
      const int pcols = layout.padded_cols > 0 ? layout.padded_cols : round_up(layout.cols, 128);
      return linear::w4a8_signmag::workspace_bytes(static_cast<std::size_t>(m), layout.cols, pcols,
                                                   std::max(1, layout.num_ranks), layout.row_sharded);
    }
  }
  throw std::runtime_error("linear_workspace_bytes: unknown WeightKind");
}

void linear_forward(const LinearSlot& slot, const __nv_bfloat16* x, int m, __nv_bfloat16* y, void* workspace,
                    cudaStream_t stream) {
  if (m == 0) return;
  H3_CHECK(m > 0 && slot.rows > 0 && slot.cols > 0, "linear_forward: non-positive dimensions");
  H3_CHECK(x != nullptr && y != nullptr && slot.codes != nullptr, "linear_forward: null tensor or weight");

  switch (slot.kind) {
    case WeightKind::bf16: {
      const linear::Coded cx = linear::bf16::quantize(linear::Input::plain, x, m, slot.cols, nullptr, stream);
      const linear::Weight w{.codes = slot.codes, .bias = slot.bias, .rows = slot.rows, .cols = slot.cols};
      linear::bf16::multiply(cx, w, y, stream);
      return;
    }
    case WeightKind::int8_per_row: {
      H3_CHECK(workspace != nullptr && slot.scale != nullptr, "linear_forward(int8_per_row): null workspace or scale");
      const linear::Coded cx = linear::int8::quantize(linear::Input::plain, x, m, slot.cols, workspace, stream);
      const linear::Weight w{
          .codes = slot.codes, .scale = slot.scale, .bias = slot.bias, .rows = slot.rows, .cols = slot.cols};
      linear::int8::multiply(cx, w, y, stream);
      return;
    }
    case WeightKind::int8_groupwise: {
      H3_CHECK(workspace != nullptr && slot.scale != nullptr,
               "linear_forward(int8_groupwise): null workspace or scale");
      const int g = slot.group_size > 0 ? slot.group_size : 64;
      const linear::int8_groupwise::Coded cx =
          linear::int8_groupwise::quantize(x, m, slot.cols, g, workspace, stream);
      const linear::int8_groupwise::Weight w{
          static_cast<const std::int8_t*>(slot.codes), slot.scale, slot.rows, slot.cols, g};
      linear::int8_groupwise::multiply(cx, w, y, stream);
      if (slot.bias != nullptr) norm::add_bias(y, slot.bias, m, slot.rows, stream);
      return;
    }
    case WeightKind::w4a8_signmag: {
      H3_CHECK(workspace != nullptr && slot.group_scale != nullptr && slot.channel_scale != nullptr,
               "linear_forward(w4a8_signmag): null workspace or scales");
      const int pcols = slot.padded_cols > 0 ? slot.padded_cols : round_up(slot.cols, 128);
      const linear::w4a8_signmag::Weight w{
          .packed = static_cast<const std::uint8_t*>(slot.codes),
          .group_scale = slot.group_scale,
          .channel_scale = slot.channel_scale,
          .inv_smooth = slot.inv_smooth,
          .rows = slot.rows,
          .cols = slot.cols,
          .padded_cols = pcols,
          .num_ranks = std::max(1, slot.num_ranks),
          .row_sharded = slot.row_sharded,
      };
      linear::w4a8_signmag::multiply(x, m, w, y, workspace, stream);
      if (slot.bias != nullptr) norm::add_bias(y, slot.bias, m, slot.rows, stream);
      return;
    }
  }
  throw std::runtime_error("linear_forward: unknown WeightKind");
}

void linear_forward(nn::Ctx& c, const LinearSlot& slot, nn::Tensor<const __nv_bfloat16> x,
                    nn::Tensor<__nv_bfloat16> y) {
  H3_CHECK(x.rows == y.rows && x.cols == slot.cols && y.cols == slot.rows, "linear_forward: tensor shape mismatch");
  const auto scope = c.scope();
  const nn::Workspace ws = c.alloc_ws(linear_workspace_bytes(x.rows, slot));
  if (c.is_measuring()) return;
  linear_forward(slot, x.data, x.rows, y.data, ws.data, c.stream);
}

}
