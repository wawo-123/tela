#pragma once

#include "kernels/attn/attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn {

inline constexpr int k_head_dim = 128;
inline constexpr int head_dim = k_head_dim;
inline constexpr int k_spark_min_sparse_rows = 17 * tile;
inline constexpr int k_spark_max_tiles = 65535;
inline constexpr int k_spark_max_rows = k_spark_max_tiles * tile;

enum class Input : std::uint8_t {
  qkv,
  normed,
  centred,
};

struct Source {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long row_stride = 0, head_stride = 0;
  Input input = Input::qkv;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0;
  int queries = 0;
  bool reuse_tail = false;
  long long kv_row_stride = 0;
};

struct DenseOperands {
  std::int8_t* k = nullptr;

  float2* k_scale = nullptr;

  void* v = nullptr;

  float* k_sum = nullptr;
  float* k_mean = nullptr;
  float* v_peak = nullptr;

  float* v_scale = nullptr;
  std::int8_t* q = nullptr;
  float* q_scale = nullptr;
  float* k_tile_s2 = nullptr;
  std::uint32_t* v_sf = nullptr;
  float* v_mean = nullptr;
  std::uint32_t* q_sf = nullptr;
};

enum class Fp4PvMode : std::uint8_t {
  fp8,
  fp4,
};

inline constexpr Fp4PvMode k_default_fp4_pv_mode = Fp4PvMode::fp4;

struct Shape {
  int warps = 4, stages = 2;
};

struct DenseExtra {
  int kv_heads = 0;
  const float* attn_sinks = nullptr;
  const std::int32_t* tile_offsets = nullptr;
  const std::int32_t* tile_keys = nullptr;
  bool listed_per_head = false;
  const std::uint64_t* tile_valid_mask = nullptr;
};

Source source(const Args& args, int queries);

Shape pick_shape(Path path, const Device& device, int listed_q_tile_rows = 0);
std::size_t dense_bytes(Path path, int rows, int heads);
DenseOperands carve_dense(Path path, void* workspace, int rows, int heads);
void prepare_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                   cudaStream_t stream, const std::uint64_t* tile_valid_mask = nullptr, bool center_v = true);
void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads = 0, int kv_rows = 0,
               const DenseExtra& extra = {});

void prepare_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                            Fp4PvMode pv_mode, cudaStream_t stream, const std::uint64_t* tile_valid_mask = nullptr,
                            bool center_v = true);
void run_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                        Shape shape, Fp4PvMode pv_mode, __nv_bfloat16* out, cudaStream_t stream, int out_heads = 0,
                        int kv_rows = 0, const DenseExtra& extra = {});
void repack_dense_int8_to_fp4_120a(const DenseOperands& ops, int rows, int heads, cudaStream_t stream);
Shape pick_fp4_shape_120a(const Device& device, Fp4PvMode pv_mode, int listed_q_tile_rows = 0);

struct SparkArgs {
  int rows = 0, heads = 0;
  int video_tokens = 0;
  float topk = 0;
  const std::int32_t* query_permutation = nullptr;
  const std::int32_t* key_permutation = nullptr;
  const float* attn_sinks = nullptr;
};

std::size_t spark_bytes(int rows, int heads);
namespace spark {
void attend(const Source& src, const SparkArgs& a, void* workspace, __nv_bfloat16* out, cudaStream_t stream);
}

}
