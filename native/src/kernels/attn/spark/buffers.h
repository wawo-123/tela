#pragma once

#include "kernels/attn/phases.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn::spark {

struct Dims {
  int rows = 0, queries = 0, heads = 0, video_tokens = 0;
  int tiles = 0, padded = 0, words = 0;
  int topk = 0;
  int sink_first = 0;
};

struct Buffers {
  std::int8_t* q = nullptr;
  float* q_scale = nullptr;
  float* eff_sink = nullptr;
  std::int8_t* k = nullptr;
  float2* k_scale = nullptr;
  std::int8_t* v_t = nullptr;
  float* v_scale = nullptr;
  float* pool_mean = nullptr;
  float* k_mean = nullptr;
  std::int8_t* pool_k = nullptr;
  float* pool_scale = nullptr;
  std::int8_t* centroid = nullptr;
  float* centroid_scale = nullptr;
  float* centroid_mean = nullptr;
  float* anchor = nullptr;
  std::int8_t* summary_k = nullptr;
  float2* summary_scale = nullptr;
  std::int8_t* summary_v = nullptr;
  std::uint16_t* keys = nullptr;
  std::int32_t* key_count = nullptr;
  std::uint32_t* unrouted = nullptr;
  std::byte* split_scratch = nullptr;
  std::size_t split_scratch_bytes = 0;
  std::size_t bytes = 0;
};

Dims make_dims(int rows, int queries, int heads, int video_tokens, float topk);
Buffers carve(void* workspace, const Dims& dims);

void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace, __nv_bfloat16* out,
                       cudaStream_t stream);
void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace, __nv_bfloat16* out,
                       Path path, cudaStream_t stream);

void quantize(const Source& src, const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* key_permutation,
              const std::int32_t* order, const Buffers& buffers, cudaStream_t stream);

void quantize_qkv_fast(const Source& src, const Dims& dims, const std::int32_t* query_permutation,
                       const std::int32_t* order, const Buffers& buffers, cudaStream_t stream);
void quantize_and_summarize_kv(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                               const std::int32_t* order, const Buffers& buffers, cudaStream_t stream,
                               bool is_fp8_v = false, bool fuse_pool = false);
void route(const Dims& dims, const Buffers& buffers, cudaStream_t stream);
void compute_eff_sink_int8(const Dims& dims, const Buffers& buffers, const float* attn_sinks, cudaStream_t stream);
void run_exact(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order, const Buffers& buffers,
               __nv_bfloat16* out, Path path, cudaStream_t stream, bool v_already_fp8 = false, int out_heads = 0,
               const float* eff_sink = nullptr);

void run_spark_fp4_120a(const Source& src, const Dims& dims, const std::int32_t* query_permutation,
                        const std::int32_t* key_permutation, const std::int32_t* order, const Buffers& buffers,
                        __nv_bfloat16* out, Fp4PvMode pv_mode, cudaStream_t stream, int out_heads = 0,
                        const float* attn_sinks = nullptr);
void run_exact_fp4_from_int8_120a(const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* order,
                                  const Buffers& buffers, __nv_bfloat16* out, Fp4PvMode pv_mode, cudaStream_t stream,
                                  bool v_already_fp8, int out_heads = 0, const float* eff_sink = nullptr);

}
