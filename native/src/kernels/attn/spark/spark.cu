#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace h3::attn {
namespace {

using spark::Buffers;
using spark::Dims;

Dims dims_of(int rows, int heads) {
  Dims dims;
  dims.rows = rows, dims.queries = rows, dims.heads = heads;
  dims.tiles = div_up(rows, tile);
  dims.padded = round_up(dims.tiles, 64);
  dims.words = div_up(dims.tiles, 32);
  return dims;
}

int count_topk(float topk, int video_tiles) {
  return std::max(0, std::min(video_tiles - 1, std::max(1, int(std::nearbyint(double(topk) * video_tiles)))));
}

Dims validate(const Source& src, const SparkArgs& a) {
  if (src.input == Input::centred) throw std::runtime_error("run_spark: Input::centred is not supported");
  if (src.input == Input::qkv && (!src.q_norm || !src.k_norm || !src.rope))
    throw std::runtime_error("run_spark: Input::qkv requires q_norm, k_norm, and rope");
  if (a.rows < 1 || a.heads < 1 || a.heads > 65535) throw std::runtime_error("run_spark: rows and heads must be positive");
  if (src.queries < 1 || src.queries > a.rows) throw std::runtime_error("run_spark: queries outside [1, rows]");
  if (div_up(a.rows, tile) > k_spark_max_tiles) throw std::runtime_error("run_spark: more rows than 16-bit key tile ids reach");
  if (a.video_tokens < 1 || a.video_tokens > a.rows) throw std::runtime_error("run_spark: video_tokens outside [1, rows]");
  if (!(a.topk > 0.f && a.topk < 1.f)) throw std::runtime_error("run_spark: topk must be in (0, 1)");
  if (!a.query_permutation || !a.key_permutation) throw std::runtime_error("run_spark: the reblock permutations are required");
  Dims dims = dims_of(a.rows, a.heads);
  dims.queries = src.queries;
  dims.video_tokens = a.video_tokens;
  dims.sink_first = a.video_tokens / tile;
  dims.topk = count_topk(a.topk, dims.sink_first);
  if (dims.topk == 0) throw std::runtime_error("run_spark: fewer than two video tiles leave nothing to route");
  return dims;
}

}

namespace spark {

Dims make_dims(int rows, int queries, int heads, int video_tokens, float topk) {
  Dims dims = dims_of(rows, heads);
  dims.queries = queries;
  dims.video_tokens = video_tokens;
  dims.sink_first = video_tokens / tile;
  dims.topk = count_topk(topk, dims.sink_first);
  return dims;
}

Buffers carve(void* workspace, const Dims& dims) {
  const std::size_t rows = dims.rows, heads = dims.heads, tiles = dims.tiles, padded = dims.padded, words = dims.words;
  const std::size_t rows_p = tiles * tile;
  std::size_t used = 0;
  auto take = [&](std::size_t bytes) {
    char* p = reinterpret_cast<char*>(reinterpret_cast<std::uintptr_t>(workspace) + used);
    used += round_up(bytes, 256);
    return p;
  };
  Buffers b;
  b.q = reinterpret_cast<std::int8_t*>(take(rows * heads * head_dim));
  b.q_scale = reinterpret_cast<float*>(take(rows * heads * 4));
  b.eff_sink = reinterpret_cast<float*>(take(rows * heads * 4));
  b.k = reinterpret_cast<std::int8_t*>(take(heads * rows_p * head_dim));
  b.k_scale = reinterpret_cast<float2*>(take(heads * rows_p * 8));
  b.v_scale = reinterpret_cast<float*>(take(heads * head_dim * 4));
  const std::size_t split_begin = used;
  b.pool_mean = reinterpret_cast<float*>(take(heads * padded * head_dim * 4));
  b.k_mean = reinterpret_cast<float*>(take(heads * head_dim * 4));
  b.pool_k = reinterpret_cast<std::int8_t*>(take(heads * padded * head_dim));
  b.pool_scale = reinterpret_cast<float*>(take(heads * padded * 4));
  b.centroid = reinterpret_cast<std::int8_t*>(take(heads * tiles * head_dim));
  b.centroid_scale = reinterpret_cast<float*>(take(heads * tiles * 4));
  b.centroid_mean = reinterpret_cast<float*>(take(heads * padded * head_dim * 4));
  b.anchor = reinterpret_cast<float*>(take(heads * head_dim * 4));
  b.split_scratch = reinterpret_cast<std::byte*>(b.pool_mean);
  b.split_scratch_bytes = used - split_begin;
  b.summary_k = reinterpret_cast<std::int8_t*>(take(heads * padded * head_dim));
  b.summary_scale = reinterpret_cast<float2*>(take(heads * padded * 8));
  b.summary_v = reinterpret_cast<std::int8_t*>(take(heads * head_dim * padded));
  b.keys = reinterpret_cast<std::uint16_t*>(take(heads * tiles * tiles * 2));
  b.key_count = reinterpret_cast<std::int32_t*>(take(heads * tiles * 4));
  b.unrouted = reinterpret_cast<std::uint32_t*>(take(heads * tiles * words * 4));
  b.v_t = reinterpret_cast<std::int8_t*>(take(heads * head_dim * rows_p));
  b.bytes = used;
  return b;
}

void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace, __nv_bfloat16* out,
                       Path path, cudaStream_t stream) {
  const Dims dims = validate(src, a);
  const Buffers b = carve(workspace, dims);
  if (path == Path::mma_fp4) {
    run_spark_fp4_120a(src, dims, a.query_permutation, a.key_permutation, order, b, out, k_default_fp4_pv_mode, stream,
                       0, a.attn_sinks);
    return;
  }
  const bool is_fp8_v = (path == Path::mma_fp8) && ptx::device_has_fp8();
  if (src.input == Input::qkv) {
    CUDA_CHECK(cudaMemsetAsync(b.v_scale, 0, std::size_t(dims.heads) * head_dim * sizeof(float), stream));
    quantize_qkv_fast(src, dims, a.query_permutation, order, b, stream);
    quantize_and_summarize_kv(src, dims, a.key_permutation, order, b, stream, is_fp8_v, true);
  } else {
    quantize(src, dims, a.query_permutation, a.key_permutation, order, b, stream);
    quantize_and_summarize_kv(src, dims, a.key_permutation, order, b, stream, is_fp8_v, false);
  }
  if (a.attn_sinks != nullptr) compute_eff_sink_int8(dims, b, a.attn_sinks, stream);
  route(dims, b, stream);
  run_exact(dims, a.query_permutation, order, b, out, path, stream, is_fp8_v, 0,
            a.attn_sinks != nullptr ? b.eff_sink : nullptr);
}

void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace, __nv_bfloat16* out,
                       cudaStream_t stream) {
  const Path path = ptx::device_has_fp8() ? Path::mma_fp8 : Path::mma_int8;
  run_spark_ordered(src, a, order, workspace, out, path, stream);
}

void attend(const Source& src, const SparkArgs& a, void* workspace, __nv_bfloat16* out, cudaStream_t stream) {
  run_spark_ordered(src, a, nullptr, workspace, out, stream);
}

}

std::size_t spark_bytes(int rows, int heads) { return spark::carve(nullptr, dims_of(rows, heads)).bytes; }

}
