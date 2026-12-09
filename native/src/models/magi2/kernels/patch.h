#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace h3::magi2::kernels {

struct BlockWindowSpec {
  int t = 0;
  int h = 0;
  int w = 0;
  int block_t = 8;
  int block_h = 4;
  int block_w = 4;
  int radius_t = 2;
  int radius_h = 2;
  int radius_w = 2;
  int tail_tokens = 0;
  int q_tile_rows = h3::attn::tile;
};

struct BlockWindowCsr {
  int nt = 0;
  int nh = 0;
  int nw = 0;
  int num_blocks = 0;
  int block_tokens = 0;
  int video_tokens = 0;
  int padded_video_tokens = 0;
  int tail_tokens = 0;
  int total_padded_tokens = 0;
  int q_tiles = 0;
  int kv_tiles = 0;
  std::vector<std::int32_t> tile_offsets;
  std::vector<std::int32_t> tile_keys;
  std::vector<std::uint64_t> tile_valid_mask;
};

inline BlockWindowCsr build_block_window_csr(const BlockWindowSpec& spec) {
  constexpr int k_kv_tile = h3::attn::tile;
  H3_CHECK(spec.t > 0 && spec.h > 0 && spec.w > 0, "build_block_window_csr: video grid dims must be positive");
  H3_CHECK(spec.block_t > 0 && spec.block_h > 0 && spec.block_w > 0,
           "build_block_window_csr: block dims must be positive");
  H3_CHECK(spec.radius_t >= 0 && spec.radius_h >= 0 && spec.radius_w >= 0,
           "build_block_window_csr: window radii must be non-negative");
  H3_CHECK(spec.tail_tokens >= 0, "build_block_window_csr: tail_tokens must be non-negative");
  H3_CHECK(spec.q_tile_rows == k_kv_tile || spec.q_tile_rows == 2 * k_kv_tile,
           "build_block_window_csr: q_tile_rows must be 64 or 128");

  const int block_tokens = spec.block_t * spec.block_h * spec.block_w;
  H3_CHECK(block_tokens % k_kv_tile == 0 && block_tokens % spec.q_tile_rows == 0,
           "build_block_window_csr: block_tokens must be a multiple of kv_tile and q_tile_rows");

  BlockWindowCsr out;
  out.nt = div_up(spec.t, spec.block_t);
  out.nh = div_up(spec.h, spec.block_h);
  out.nw = div_up(spec.w, spec.block_w);
  out.num_blocks = out.nt * out.nh * out.nw;
  out.block_tokens = block_tokens;
  out.video_tokens = spec.t * spec.h * spec.w;
  out.padded_video_tokens = out.num_blocks * block_tokens;
  out.tail_tokens = spec.tail_tokens;

  const int kv_tiles_per_block = block_tokens / k_kv_tile;
  const int q_tiles_per_block = block_tokens / spec.q_tile_rows;
  const int video_kv_tiles = out.num_blocks * kv_tiles_per_block;
  const int tail_kv_tiles = spec.tail_tokens > 0 ? div_up(spec.tail_tokens, k_kv_tile) : 0;
  const int tail_q_tiles = spec.tail_tokens > 0 ? div_up(spec.tail_tokens, spec.q_tile_rows) : 0;

  out.kv_tiles = video_kv_tiles + tail_kv_tiles;
  out.q_tiles = out.num_blocks * q_tiles_per_block + tail_q_tiles;
  out.total_padded_tokens = out.padded_video_tokens + tail_kv_tiles * k_kv_tile;

  out.tile_valid_mask.assign(static_cast<std::size_t>(out.kv_tiles), 0ull);
  for (int tb = 0; tb < out.nt; ++tb) {
    for (int hb = 0; hb < out.nh; ++hb) {
      for (int wb = 0; wb < out.nw; ++wb) {
        const int b = (tb * out.nh + hb) * out.nw + wb;
        const int base_kv = b * kv_tiles_per_block;
        for (int lt = 0; lt < spec.block_t; ++lt) {
          const int gt = tb * spec.block_t + lt;
          if (gt >= spec.t) continue;
          for (int lh = 0; lh < spec.block_h; ++lh) {
            const int gh = hb * spec.block_h + lh;
            if (gh >= spec.h) continue;
            for (int lw = 0; lw < spec.block_w; ++lw) {
              const int gw = wb * spec.block_w + lw;
              if (gw >= spec.w) continue;
              const int local = (lt * spec.block_h + lh) * spec.block_w + lw;
              out.tile_valid_mask[static_cast<std::size_t>(base_kv + local / k_kv_tile)] |=
                  (1ull << (local % k_kv_tile));
            }
          }
        }
      }
    }
  }
  for (int i = 0; i < spec.tail_tokens; ++i) {
    out.tile_valid_mask[static_cast<std::size_t>(video_kv_tiles + i / k_kv_tile)] |= (1ull << (i % k_kv_tile));
  }

  out.tile_offsets.reserve(static_cast<std::size_t>(out.q_tiles + 1));
  out.tile_offsets.push_back(0);
  std::vector<std::int32_t> block_keys;
  for (int tb = 0; tb < out.nt; ++tb) {
    const int t0 = std::max(0, tb - spec.radius_t);
    const int t1 = std::min(out.nt - 1, tb + spec.radius_t);
    for (int hb = 0; hb < out.nh; ++hb) {
      const int h0 = std::max(0, hb - spec.radius_h);
      const int h1 = std::min(out.nh - 1, hb + spec.radius_h);
      for (int wb = 0; wb < out.nw; ++wb) {
        const int w0 = std::max(0, wb - spec.radius_w);
        const int w1 = std::min(out.nw - 1, wb + spec.radius_w);
        block_keys.clear();
        for (int kt = t0; kt <= t1; ++kt) {
          for (int kh = h0; kh <= h1; ++kh) {
            for (int kw = w0; kw <= w1; ++kw) {
              const int kb = (kt * out.nh + kh) * out.nw + kw;
              for (int sub = 0; sub < kv_tiles_per_block; ++sub) {
                block_keys.push_back(kb * kv_tiles_per_block + sub);
              }
            }
          }
        }
        for (int tk = 0; tk < tail_kv_tiles; ++tk) block_keys.push_back(video_kv_tiles + tk);
        for (int qt = 0; qt < q_tiles_per_block; ++qt) {
          out.tile_keys.insert(out.tile_keys.end(), block_keys.begin(), block_keys.end());
          out.tile_offsets.push_back(static_cast<std::int32_t>(out.tile_keys.size()));
        }
      }
    }
  }
  for (int qt = 0; qt < tail_q_tiles; ++qt) {
    for (int kv = 0; kv < out.kv_tiles; ++kv) out.tile_keys.push_back(kv);
    out.tile_offsets.push_back(static_cast<std::int32_t>(out.tile_keys.size()));
  }
  return out;
}

void patchify_3d_f32(const float* src_cthw, float* dst_tokens, int c, int t, int h, int w, int pt, int ph, int pw,
                     cudaStream_t stream);

void unpatchify_3d_f32(const float* src_tokens, float* dst_cthw, int c, int t, int h, int w, int pt, int ph, int pw,
                       cudaStream_t stream);

void patchify_1d_f32(const float* src_cl, float* dst_tokens, int c, int l, int pl, cudaStream_t stream);

void unpatchify_1d_f32(const float* src_tokens, float* dst_cl, int c, int l, int pl, cudaStream_t stream);

void block_reorder_pad_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int t, int h, int w, int block_t, int block_h,
                            int block_w, int cols, cudaStream_t stream);

void block_unreorder_unpad_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int t, int h, int w, int block_t,
                                int block_h, int block_w, int cols, cudaStream_t stream);

void block_reorder_pad_f32(const float* src, float* dst, int t, int h, int w, int block_t, int block_h, int block_w,
                           int cols, cudaStream_t stream);

void block_unreorder_unpad_f32(const float* src, float* dst, int t, int h, int w, int block_t, int block_h, int block_w,
                               int cols, cudaStream_t stream);

void swiglu7_interleaved(const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int in_cols, cudaStream_t stream);

void swiglu7_split(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int rows, int cols,
                   cudaStream_t stream);

void apply_head_sigmoid_gate(const __nv_bfloat16* src, const __nv_bfloat16* gate, __nv_bfloat16* dst, int rows,
                             int heads, int head_dim, cudaStream_t stream);

void apply_sigmoid_gate(const __nv_bfloat16* src, const __nv_bfloat16* gate, __nv_bfloat16* dst, int rows, int cols,
                        cudaStream_t stream);

void sinusoidal_embedding_1d(const float* positions, float* out, int rows, int dim, cudaStream_t stream,
                             float pos_scale = 1000.0f);

}  // namespace h3::magi2::kernels
