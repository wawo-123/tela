#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/w4a8_signmag.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace h3::kernels::moe {

inline constexpr std::size_t k_workspace_align_bytes = 256;

enum class Format : std::uint8_t { bf16, int8, w4a8_signmag };
enum class ActKind : std::uint8_t { gelu_exact, swiglu7 };

struct Shape {
  int hidden = 0;
  int inter = 0;
  int experts = 0;
  int top_k = 0;
  Format fmt = Format::w4a8_signmag;
  ActKind act = ActKind::gelu_exact;
};

struct ExpertWeight {
  const void* weights = nullptr;
  const std::uint8_t* group_scale = nullptr;
  const float* channel_scale = nullptr;
  const float* inv_smooth = nullptr;
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
  int group_size = 0;
};

struct alignas(16) TileDesc {
  std::int32_t expert = 0;
  std::int32_t pair_begin = 0;
  std::int32_t pairs = 0;
  std::int32_t pad = 0;
};
static_assert(sizeof(TileDesc) == 16 && alignof(TileDesc) == 16);
static_assert(std::is_trivially_copyable_v<Shape>);
static_assert(std::is_trivially_copyable_v<ExpertWeight>);
static_assert(std::is_trivially_copyable_v<TileDesc>);

struct RouteWork {
  std::int32_t* counts = nullptr;
  std::int32_t* tiles_n = nullptr;
  TileDesc* tiles = nullptr;
  std::int32_t* pair_token = nullptr;
  std::int32_t* pair_dst = nullptr;
  int max_tiles = 0;
  int tile_rows = 0;
  Shape shape{};
};

constexpr int tile_rows(int tokens) noexcept { return tokens <= 512 ? 32 : 128; }

constexpr int max_tiles(int tokens, const Shape& shape) noexcept {
  if (tokens <= 0 || shape.experts <= 0 || shape.top_k <= 0) return 0;
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(shape.top_k);
  return static_cast<int>(h3::div_up(pairs, static_cast<std::int64_t>(tile_rows(tokens)))) + shape.experts;
}

constexpr int tiles_capacity(int max_tokens, const Shape& shape) noexcept {
  if (max_tokens <= 0 || shape.experts <= 0 || shape.top_k <= 0) return 0;
  const int small = max_tiles(max_tokens < 512 ? max_tokens : 512, shape);
  const int full = max_tiles(max_tokens, shape);
  return small > full ? small : full;
}

constexpr std::size_t route_bytes(int max_tokens, const Shape& shape) noexcept {
  if (max_tokens <= 0 || shape.experts <= 0 || shape.top_k <= 0) return 0;
  const std::size_t pairs = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(shape.top_k);
  const std::size_t cap_tiles = static_cast<std::size_t>(tiles_capacity(max_tokens, shape));
  std::size_t bytes = 0;
  bytes += h3::round_up(static_cast<std::size_t>(shape.experts) * sizeof(std::int32_t), k_workspace_align_bytes);
  bytes += h3::round_up(sizeof(std::int32_t), k_workspace_align_bytes);
  bytes += h3::round_up(cap_tiles * sizeof(TileDesc), k_workspace_align_bytes);
  bytes += h3::round_up(pairs * sizeof(std::int32_t), k_workspace_align_bytes);
  bytes += h3::round_up(pairs * sizeof(std::int32_t), k_workspace_align_bytes);
  return bytes;
}

inline std::size_t wgemm_workspace_bytes(int tokens, const Shape& shape, const ExpertWeight& weight) noexcept {
  if (tokens <= 0 || shape.top_k <= 0 || weight.cols <= 0 || shape.fmt == Format::bf16) return 0;
  const std::size_t pairs = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.top_k);
  if (shape.fmt == Format::int8) {
    const int pcols = weight.padded_cols > 0 ? weight.padded_cols : h3::round_up(weight.cols, 64);
    const int q_ranks = weight.row_sharded ? (weight.num_ranks > 0 ? weight.num_ranks : 1) : 1;
    const int groups = weight.group_size > 0 ? (pcols / weight.group_size) : 1;
    const std::size_t q_bytes =
        h3::round_up(static_cast<std::size_t>(q_ranks) * pairs * static_cast<std::size_t>(pcols),
                     k_workspace_align_bytes);
    const std::size_t s_bytes =
        h3::round_up(static_cast<std::size_t>(q_ranks) * pairs * static_cast<std::size_t>(groups) * sizeof(float),
                     k_workspace_align_bytes);
    const std::size_t single = q_bytes + s_bytes;
    const bool may_split_smooth =
        shape.act == ActKind::swiglu7 && !weight.row_sharded && weight.cols == shape.hidden &&
        weight.inv_smooth != nullptr;
    return may_split_smooth ? (2u * single) : single;
  }
  const std::size_t single = linear::w4a8_signmag::workspace_bytes(pairs, weight.cols, weight.padded_cols,
                                                                   weight.num_ranks, weight.row_sharded);
  const bool may_split_smooth = shape.act == ActKind::swiglu7 && !weight.row_sharded && weight.cols == shape.hidden;
  return may_split_smooth ? (2u * single) : single;
}

inline RouteWork bind_route_work(void* scratch, std::size_t scratch_bytes, int max_tokens, const Shape& shape) {
  H3_CHECK(max_tokens > 0 && shape.experts > 0 && shape.top_k > 0, "moe::bind_route_work: invalid shape");
  const std::size_t need = route_bytes(max_tokens, shape);
  H3_CHECK(scratch != nullptr && scratch_bytes >= need, "moe::bind_route_work: insufficient scratch");
  auto* base = static_cast<std::uint8_t*>(scratch);
  std::size_t off = 0;
  auto take = [&](std::size_t n_bytes) -> void* {
    void* p = base + off;
    off += h3::round_up(n_bytes, k_workspace_align_bytes);
    return p;
  };
  const int cap_tiles = tiles_capacity(max_tokens, shape);
  const std::size_t pairs = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(shape.top_k);
  RouteWork w{};
  w.counts = static_cast<std::int32_t*>(take(static_cast<std::size_t>(shape.experts) * sizeof(std::int32_t)));
  w.tiles_n = static_cast<std::int32_t*>(take(sizeof(std::int32_t)));
  w.tiles = static_cast<TileDesc*>(take(static_cast<std::size_t>(cap_tiles) * sizeof(TileDesc)));
  w.pair_token = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
  w.pair_dst = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
  w.max_tiles = cap_tiles;
  w.tile_rows = 0;
  w.shape = shape;
  return w;
}

void topk(const float* logits_f32, const float* bias_f32, int tokens, std::int32_t* idx, float* wts,
          std::int32_t* counts, cudaStream_t stream, const Shape& shape, float weight_scale = 1.0f);

void route(const std::int32_t* idx, int tokens, const RouteWork& work, cudaStream_t stream);

void wgemm_up(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
              __nv_bfloat16* act, void* workspace, cudaStream_t stream, int in_row_stride = 0);

void wgemm_gate_up(const ExpertWeight& gate, const ExpertWeight& up, const __nv_bfloat16* x, int tokens,
                   const RouteWork& work, __nv_bfloat16* act, void* workspace, cudaStream_t stream,
                   int in_row_stride = 0);

void wgemm_down(const ExpertWeight& weight, const __nv_bfloat16* act, int tokens, const RouteWork& work,
                __nv_bfloat16* down, void* workspace, cudaStream_t stream);

void combine(const __nv_bfloat16* down, const float* wts, int tokens, __nv_bfloat16* out,
             cudaStream_t stream, const Shape& shape, int out_row_stride = 0);

}
