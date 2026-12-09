#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/reblock.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::attn {
namespace {

std::size_t strided_span_bytes(int rows, long long stride, int heads) {
  return (std::size_t(rows - 1) * std::size_t(stride) + std::size_t(heads) * head_dim) * sizeof(__nv_bfloat16);
}

void attend_routed(const Args& args, const Plan& plan, const Source& src, bool separate, int eff_kv, int eff_kv_heads,
                   cudaStream_t stream) {
  if (args.path != Path::mma_int8 && args.path != Path::mma_fp8 && args.path != Path::mma_fp4)
    throw std::runtime_error("attend: Spark plans run on mma_int8, mma_fp8, or mma_fp4 only");
  if (eff_kv != args.rows) throw std::runtime_error("attend: routed plans require kv_rows == rows");
  if (eff_kv_heads != args.heads) throw std::runtime_error("attend: routed plans require kv_heads == heads");
  if (args.tile_valid_mask != nullptr) throw std::runtime_error("attend: routed plans do not support tile_valid_mask");
  const std::size_t need = spark_bytes(args.rows, args.heads);
  if (args.workspace_bytes < need) throw std::runtime_error("attend: workspace smaller than workspace_bytes()");
  const std::size_t out_bytes = std::size_t(args.rows) * args.heads * head_dim * sizeof(__nv_bfloat16);
  if (overlaps(args.out, out_bytes, args.workspace, need))
    throw std::runtime_error("attend: routed out overlaps workspace");
  if (separate) {
    const std::size_t q_bytes = strided_span_bytes(args.rows, src.row_stride, args.heads);
    const std::size_t kv_bytes = strided_span_bytes(args.rows, src.kv_row_stride, args.heads);
    if (overlaps(args.workspace, need, src.q, q_bytes) || overlaps(args.workspace, need, src.k, kv_bytes) ||
        overlaps(args.workspace, need, src.v, kv_bytes) || overlaps(args.out, out_bytes, src.q, q_bytes) ||
        overlaps(args.out, out_bytes, src.k, kv_bytes) || overlaps(args.out, out_bytes, src.v, kv_bytes))
      throw std::runtime_error("attend: routed workspace, q/k/v and out must be disjoint");
  } else {
    const std::size_t qkv_bytes = std::size_t(args.rows) * 3 * args.heads * head_dim * sizeof(__nv_bfloat16);
    if (overlaps(args.workspace, need, args.qkv, qkv_bytes) || overlaps(args.out, out_bytes, args.qkv, qkv_bytes))
      throw std::runtime_error("attend: routed workspace, qkv and out must be disjoint");
  }
  const SparkArgs spark{.rows = args.rows,
                        .heads = args.heads,
                        .video_tokens = plan.sparse_rows,
                        .topk = plan.topk,
                        .query_permutation = plan.query_permutation,
                        .key_permutation = plan.key_permutation,
                        .attn_sinks = args.attn_sinks};
  spark::run_spark_ordered(src, spark, plan.order, args.workspace, args.out, args.path, stream);
}

}

Source source(const Args& args, int queries) {
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  const long long q_width = 1LL * args.heads * head_dim;
  const long long kv_width = 1LL * eff_kv_heads * head_dim;
  if (args.q != nullptr) {
    const long long q_stride = args.q_row_stride > 0 ? args.q_row_stride : q_width;
    const long long kv_stride = args.kv_row_stride > 0 ? args.kv_row_stride : kv_width;
    return {.q = args.q, .k = args.k, .v = args.v, .row_stride = q_stride, .head_stride = head_dim,
            .input = Input::normed, .q_norm = nullptr, .k_norm = nullptr, .rope = nullptr, .eps = 0.f,
            .queries = queries, .reuse_tail = false, .kv_row_stride = kv_stride};
  }
  return {.q = args.qkv, .k = args.qkv + q_width, .v = args.qkv + 2 * q_width, .row_stride = 3 * q_width,
          .head_stride = head_dim, .input = Input::qkv, .q_norm = args.q_norm, .k_norm = args.k_norm,
          .rope = args.rope, .eps = args.eps, .queries = queries, .reuse_tail = false, .kv_row_stride = 3 * q_width};
}

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows, int kv_heads, Keys keys) {
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  const int eff_kv_heads = kv_heads > 0 ? kv_heads : heads;
  const std::size_t dense = dense_bytes(path, eff_kv, eff_kv_heads);
  if (keys != Keys::routed) return dense;
  if (kv_rows > 0 && kv_rows != rows) return dense;
  if (path != Path::mma_int8 && path != Path::mma_fp8 && path != Path::mma_fp4) return dense;
  const std::size_t rb = (rows >= k_spark_min_sparse_rows && rows <= k_spark_max_rows) ? reblock_bytes(rows, heads) : 0;
  return std::max({dense, spark_bytes(rows, heads), rb});
}

void validate_listed_tiles(std::span<const std::int32_t> offsets, std::span<const std::int32_t> keys, int q_tiles,
                           int kv_tiles) {
  H3_CHECK(q_tiles > 0 && kv_tiles > 0, "validate_listed_tiles: q_tiles and kv_tiles must be positive");
  H3_CHECK(offsets.size() >= std::size_t(q_tiles + 1), "validate_listed_tiles: offsets smaller than q_tiles + 1");
  H3_CHECK(offsets[0] >= 0, "validate_listed_tiles: offsets[0] must be non-negative");
  for (int i = 0; i < q_tiles; ++i)
    H3_CHECK(offsets[i] <= offsets[i + 1], "validate_listed_tiles: offsets must be monotonic");
  H3_CHECK(std::size_t(offsets[q_tiles]) <= keys.size(), "validate_listed_tiles: offsets[q_tiles] exceeds keys size");
  for (std::int32_t k = offsets[0]; k < offsets[q_tiles]; ++k)
    H3_CHECK(keys[k] >= 0 && keys[k] < kv_tiles, "validate_listed_tiles: key tile index out of range");
}

void attend(const Args& args, const Plan& plan, cudaStream_t stream) {
  if (args.rows <= 0 || args.heads <= 0 || args.kv_rows < 0 || args.kv_heads < 0)
    throw std::runtime_error("attend: rows and heads must be positive and kv_rows/kv_heads non-negative");
  const int eff_kv = args.kv_rows > 0 ? args.kv_rows : args.rows;
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  H3_CHECK(args.heads % eff_kv_heads == 0, "attend: heads must be divisible by kv_heads");
  if (plan.rows.active_rows <= 0 || plan.rows.active_rows > args.rows)
    throw std::runtime_error("attend: active_rows " + std::to_string(plan.rows.active_rows) + " outside [1, " +
                             std::to_string(args.rows) + "]");
  if (args.workspace == nullptr || args.out == nullptr)
    throw std::runtime_error("attend: workspace and out must be non-null");
  const bool separate = (args.q != nullptr || args.k != nullptr || args.v != nullptr);
  if (separate) {
    if (args.q == nullptr || args.k == nullptr || args.v == nullptr)
      throw std::runtime_error("attend: separate q, k, v pointers must all be non-null");
  } else if (args.qkv == nullptr) {
    throw std::runtime_error("attend: qkv pointer must be non-null");
  }
  const long long q_width = 1LL * args.heads * head_dim;
  const long long kv_width = 1LL * eff_kv_heads * head_dim;
  if (args.q_row_stride < 0 || args.kv_row_stride < 0)
    throw std::runtime_error("attend: negative row stride");
  if ((args.q_row_stride > 0 && args.q_row_stride < q_width) ||
      (args.kv_row_stride > 0 && args.kv_row_stride < kv_width))
    throw std::runtime_error("attend: row stride smaller than heads * head_dim");
  if (eff_kv != args.rows && plan.order != nullptr)
    throw std::runtime_error("attend: non-square kv_rows requires plan.order == nullptr");
  if (eff_kv_heads != args.heads && plan.order != nullptr)
    throw std::runtime_error("attend: GQA kv_heads != heads requires plan.order == nullptr");
  if (!separate && eff_kv != args.rows)
    throw std::runtime_error("attend: packed qkv requires kv_rows == rows");
  if (!separate && eff_kv_heads != args.heads)
    throw std::runtime_error("attend: packed qkv requires kv_heads == heads");

  Source src = source(args, plan.rows.active_rows);
  if (plan.rows.reuse == Reuse::load) src.reuse_tail = true;
  if (plan.keys == Keys::routed) {
    attend_routed(args, plan, src, separate, eff_kv, eff_kv_heads, stream);
    return;
  }
  int listed_q_tile_rows = 0;
  if (plan.keys == Keys::listed) {
    if (plan.tile_offsets == nullptr || plan.tile_keys == nullptr)
      throw std::runtime_error("attend: Keys::listed requires non-null tile_offsets and tile_keys");
    if (plan.listed_q_tile_rows != 64 && plan.listed_q_tile_rows != 128)
      throw std::runtime_error("attend: listed_q_tile_rows must be 64 or 128");
    listed_q_tile_rows = plan.listed_q_tile_rows;
  }
  const std::size_t need = dense_bytes(args.path, eff_kv, eff_kv_heads);
  if (args.workspace_bytes < need)
    throw std::runtime_error("attend: workspace smaller than workspace_bytes()");
  const std::size_t out_bytes = std::size_t(args.rows) * args.heads * head_dim * sizeof(__nv_bfloat16);
  if (overlaps(args.workspace, need, args.out, out_bytes))
    throw std::runtime_error("attend: dense workspace and out must be disjoint");
  if (separate) {
    const std::size_t q_bytes = strided_span_bytes(args.rows, src.row_stride, args.heads);
    const std::size_t kv_bytes = strided_span_bytes(eff_kv, src.kv_row_stride, eff_kv_heads);
    if (overlaps(args.workspace, need, src.q, q_bytes) || overlaps(args.workspace, need, src.k, kv_bytes) ||
        overlaps(args.workspace, need, src.v, kv_bytes) || overlaps(args.out, out_bytes, src.q, q_bytes) ||
        overlaps(args.out, out_bytes, src.k, kv_bytes) || overlaps(args.out, out_bytes, src.v, kv_bytes))
      throw std::runtime_error("attend: dense workspace, q/k/v and out must be disjoint");
  } else {
    const std::size_t qkv_bytes = std::size_t(args.rows) * 3 * args.heads * head_dim * sizeof(__nv_bfloat16);
    if (overlaps(args.workspace, need, args.qkv, qkv_bytes) || overlaps(args.qkv, qkv_bytes, args.out, out_bytes))
      throw std::runtime_error("attend: dense workspace, qkv and out must be disjoint");
  }
  const DenseOperands ops = carve_dense(args.path, args.workspace, eff_kv, eff_kv_heads);
  prepare_dense(args.path, src, plan.order, eff_kv, eff_kv_heads, ops, stream, args.tile_valid_mask,
                args.attn_sinks == nullptr);
  const DenseExtra extra{
      .kv_heads = eff_kv_heads,
      .attn_sinks = args.attn_sinks,
      .tile_offsets = (plan.keys == Keys::listed) ? plan.tile_offsets : nullptr,
      .tile_keys = (plan.keys == Keys::listed) ? plan.tile_keys : nullptr,
      .listed_per_head = plan.listed_per_head,
      .tile_valid_mask = args.tile_valid_mask,
  };
  run_dense(args.path, src, plan.order, args.rows, args.heads, ops,
            pick_shape(args.path, args.device, listed_q_tile_rows), args.out, stream, 0, eff_kv, extra);
}

}
