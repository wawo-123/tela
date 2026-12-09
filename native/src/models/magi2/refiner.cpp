#include "models/magi2/refiner.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/graph.h"
#include "models/common/linear_slot.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/magi2/kernels/patch.h"
#include "models/magi2/preview.h"
#include "nn/ctx.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::magi2 {

namespace fs = std::filesystem;

namespace {

constexpr float k_rms_eps = 1e-6f;
constexpr int k_q_tile_rows = attn::tile;
constexpr int k_q_chunk = 32768;
constexpr int k_mlp_chunk = 8192;
constexpr int k_post_chunk = 8192;
constexpr double k_pcie_gbps_default = 24.0;
constexpr double k_block_compute_ms_default = 20.0;

struct CsrKey {
  int t_tok = 0, h_tok = 0, w_tok = 0;
  int tail_tokens = 0;
  bool operator==(const CsrKey&) const = default;
};

struct DeviceCsr {
  CsrKey key{};
  kernels::BlockWindowCsr host{};
  Arena arena;
  std::size_t off_offsets = 0;
  std::size_t off_keys = 0;
  std::size_t off_mask = 0;

  const std::int32_t* offsets() const noexcept {
    return reinterpret_cast<const std::int32_t*>(arena.at(off_offsets));
  }
  const std::int32_t* keys() const noexcept { return reinterpret_cast<const std::int32_t*>(arena.at(off_keys)); }
  const std::uint64_t* mask() const noexcept { return reinterpret_cast<const std::uint64_t*>(arena.at(off_mask)); }
};

struct WarmShapeKey {
  int video_t = 0, video_h = 0, video_w = 0;
  int audio_len = 0, text_len = 0;
  bool operator==(const WarmShapeKey&) const = default;
};

struct GraphKey {
  int video_t = 0, video_h = 0, video_w = 0;
  int audio_len = 0, text_len = 0;
  int attn_path = 0;
  bool is_uncond = false;
  const void* x_ptr = nullptr;
  const void* pos_ptr = nullptr;
  const void* weights_ptr = nullptr;
  const void* scratch_ptr = nullptr;
  const void* csr_ptr = nullptr;
  bool operator==(const GraphKey&) const = default;
};

template <class Fn>
void for_each_chunk_mod(const detail::ModSegs& segs, int num_mod, int r0, int rows, Fn&& fn) {
  const int r1 = r0 + rows;
  if (num_mod == 1) {
    const int valid_end = segs.total;
    const int a = std::max(r0, 0);
    const int b = std::min(r1, valid_end);
    if (b > a) fn(0, a - r0, a, b - a);
    return;
  }
  for (int m = 0; m < num_mod; ++m) {
    const auto [sb, sc] = detail::seg_range(segs, m);
    const int a = std::max(r0, sb);
    const int b = std::min(r1, sb + sc);
    if (b > a) fn(m, a - r0, a, b - a);
  }
}

void run_refiner_layer(nn::Ctx& c, const BackboneConfig& cfg, const detail::RefinerLayerLayout& lay, const std::byte* base,
                       const detail::ModSegs& segs, int s_pad, const std::int64_t* pos_3d,
                       const attn::Device& attn_dev, attn::Path attn_path, const std::int32_t* tile_offsets,
                       const std::int32_t* tile_keys, const std::uint64_t* tile_valid_mask, __nv_bfloat16* x) {
  const int H = cfg.hidden;
  const int Q = cfg.q_heads;
  const int KV = cfg.kv_heads;
  const int D = cfg.head_dim;
  const int q_size = Q * D;
  const int kv_size = KV * D;
  const int qkv_per_mod = q_size + 2 * kv_size;
  const int gate_dim = lay.headwise_gate ? Q : q_size;

  const auto f32_at = [&](std::size_t off) -> const float* {
    return base ? reinterpret_cast<const float*>(base + off) : nullptr;
  };
  const model::LinearSlot qkv_slot = detail::bind_linear(base, lay.linear_qkv);
  const model::LinearSlot g_slot = cfg.has_attn_gate ? detail::bind_linear(base, lay.linear_g) : model::LinearSlot{};
  const model::LinearSlot proj_slot = detail::bind_linear(base, lay.linear_proj);

  {
    auto attn_scope = c.scope();
    const std::size_t kv_ws_bytes = attn::dense_bytes(attn_path, s_pad, KV);
    auto kv_ws = c.alloc_ws(kv_ws_bytes, detail::k_magi2_align_bytes);
    const attn::DenseOperands ops =
        c.is_measuring() ? attn::DenseOperands{} : attn::carve_dense(attn_path, kv_ws.data, s_pad, KV);

    {
      auto kv_scope = c.scope();
      auto k_buf = c.alloc<__nv_bfloat16>(s_pad, kv_size);
      auto v_buf = c.alloc<__nv_bfloat16>(s_pad, kv_size);
      const int max_kv_chunk = std::min(s_pad, k_q_chunk);
      auto x_norm_kv = c.alloc<__nv_bfloat16>(max_kv_chunk, H);

      for (int r0 = 0; r0 < s_pad; r0 += k_q_chunk) {
        const int rows = std::min(k_q_chunk, s_pad - r0);
        for_each_chunk_mod(segs, lay.attn_mod, r0, rows, [&](int m, int loc, int glob, int cnt) {
          const int base_row = m * qkv_per_mod;
          const __nv_bfloat16* xm = x ? (x + std::size_t(glob) * std::size_t(H)) : nullptr;
          __nv_bfloat16* xn = x_norm_kv.data ? (x_norm_kv.data + std::size_t(loc) * std::size_t(H)) : nullptr;
          if (!c.is_measuring()) {
            norm::rms_norm(xm, f32_at(lay.attn_pre_norm) + std::size_t(m) * H, cnt, H, k_rms_eps, xn, c.stream);
          }
          __nv_bfloat16* km = k_buf.data ? (k_buf.data + std::size_t(glob) * std::size_t(kv_size)) : nullptr;
          __nv_bfloat16* vm = v_buf.data ? (v_buf.data + std::size_t(glob) * std::size_t(kv_size)) : nullptr;
          model::linear_forward(c, detail::slice_linear_rows(qkv_slot, base_row + q_size, kv_size), {xn, cnt, H},
                                {km, cnt, kv_size});
          model::linear_forward(c, detail::slice_linear_rows(qkv_slot, base_row + q_size + kv_size, kv_size),
                                {xn, cnt, H}, {vm, cnt, kv_size});
          if (!c.is_measuring()) {
            norm::rms_norm(km, f32_at(lay.k_norm) + std::size_t(m) * D, cnt * KV, D, k_rms_eps, km, c.stream);
          }
        });
      }

      if (!c.is_measuring()) {
        if (segs.total < s_pad) {
          const std::size_t pad_bytes = std::size_t(s_pad - segs.total) * std::size_t(kv_size) * sizeof(__nv_bfloat16);
          CUDA_CHECK(cudaMemsetAsync(k_buf.data + std::size_t(segs.total) * std::size_t(kv_size), 0, pad_bytes,
                                     c.stream));
          CUDA_CHECK(cudaMemsetAsync(v_buf.data + std::size_t(segs.total) * std::size_t(kv_size), 0, pad_bytes,
                                     c.stream));
        }
        detail::apply_3d_rope(k_buf.data, nullptr, s_pad, KV, 0, D, pos_3d, c.stream);
        const attn::Source src_kv{.q = nullptr,
                                  .k = k_buf.data,
                                  .v = v_buf.data,
                                  .row_stride = q_size,
                                  .head_stride = D,
                                  .input = attn::Input::normed,
                                  .queries = 0,
                                  .kv_row_stride = kv_size};
        attn::prepare_dense(attn_path, src_kv, nullptr, s_pad, KV, ops, c.stream, tile_valid_mask, !cfg.has_sinks);
      }
    }

    {
      auto q_scope = c.scope();
      const int max_q = std::min(s_pad, k_q_chunk);
      auto x_norm_q = c.alloc<__nv_bfloat16>(max_q, H);
      auto q_chunk = c.alloc<__nv_bfloat16>(max_q, q_size);
      auto g_chunk = cfg.has_attn_gate ? c.alloc<__nv_bfloat16>(max_q, gate_dim) : nn::Tensor<__nv_bfloat16>{};
      auto attn_out = c.alloc<__nv_bfloat16>(max_q, q_size);
      auto proj_out = c.alloc<__nv_bfloat16>(max_q, H);

      const attn::Shape shape = attn::pick_shape(attn_path, attn_dev, lay.local_attn ? k_q_tile_rows : 0);
      for (int q_row0 = 0; q_row0 < s_pad; q_row0 += k_q_chunk) {
        const int rows = std::min(k_q_chunk, s_pad - q_row0);
        for_each_chunk_mod(segs, lay.attn_mod, q_row0, rows, [&](int m, int loc, int glob, int cnt) {
          const int base_row = m * qkv_per_mod;
          const __nv_bfloat16* xm = x ? (x + std::size_t(glob) * std::size_t(H)) : nullptr;
          __nv_bfloat16* xn = x_norm_q.data ? (x_norm_q.data + std::size_t(loc) * std::size_t(H)) : nullptr;
          __nv_bfloat16* qm = q_chunk.data ? (q_chunk.data + std::size_t(loc) * std::size_t(q_size)) : nullptr;
          if (!c.is_measuring()) {
            norm::rms_norm(xm, f32_at(lay.attn_pre_norm) + std::size_t(m) * H, cnt, H, k_rms_eps, xn, c.stream);
          }
          model::linear_forward(c, detail::slice_linear_rows(qkv_slot, base_row, q_size), {xn, cnt, H},
                                {qm, cnt, q_size});
          if (cfg.has_attn_gate) {
            __nv_bfloat16* gm = g_chunk.data ? (g_chunk.data + std::size_t(loc) * std::size_t(gate_dim)) : nullptr;
            const model::LinearSlot g_m =
                (lay.attn_mod == 1) ? g_slot : detail::slice_linear_rows(g_slot, m * gate_dim, gate_dim);
            model::linear_forward(c, g_m, {xn, cnt, H}, {gm, cnt, gate_dim});
          }
          if (!c.is_measuring()) {
            norm::rms_norm(qm, f32_at(lay.q_norm) + std::size_t(m) * D, cnt * Q, D, k_rms_eps, qm, c.stream);
          }
        });

        if (!c.is_measuring()) {
          const int valid_in_chunk = std::clamp(segs.total - q_row0, 0, rows);
          if (valid_in_chunk < rows) {
            const std::size_t tail_bytes = std::size_t(rows - valid_in_chunk) * std::size_t(q_size) * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemsetAsync(q_chunk.data + std::size_t(valid_in_chunk) * std::size_t(q_size), 0, tail_bytes,
                                       c.stream));
          }
          detail::apply_3d_rope(q_chunk.data, nullptr, rows, Q, 0, D, pos_3d + std::size_t(q_row0) * 3u, c.stream);

          const attn::Source src_q{.q = q_chunk.data,
                                   .k = nullptr,
                                   .v = nullptr,
                                   .row_stride = q_size,
                                   .head_stride = D,
                                   .input = attn::Input::normed,
                                   .queries = rows,
                                   .kv_row_stride = kv_size};
          const attn::DenseExtra extra{
              .kv_heads = KV,
              .attn_sinks = cfg.has_sinks ? f32_at(lay.sinks) : nullptr,
              .tile_offsets = lay.local_attn ? (tile_offsets + (q_row0 / k_q_tile_rows)) : nullptr,
              .tile_keys = lay.local_attn ? tile_keys : nullptr,
              .listed_per_head = false,
              .tile_valid_mask = tile_valid_mask,
          };
          attn::run_dense(attn_path, src_q, nullptr, rows, Q, ops, shape, attn_out.data, c.stream, 0, s_pad, extra);
          if (cfg.has_attn_gate) {
            if (lay.headwise_gate) {
              kernels::apply_head_sigmoid_gate(attn_out.data, g_chunk.data, attn_out.data, rows, Q, D, c.stream);
            } else {
              kernels::apply_sigmoid_gate(attn_out.data, g_chunk.data, attn_out.data, rows, q_size, c.stream);
            }
          }
        }

        for_each_chunk_mod(segs, lay.attn_mod, q_row0, rows, [&](int m, int loc, int glob, int cnt) {
          const model::LinearSlot p_m =
              (lay.attn_mod == 1) ? proj_slot : detail::slice_linear_rows(proj_slot, m * H, H);
          const __nv_bfloat16* am = attn_out.data ? (attn_out.data + std::size_t(loc) * std::size_t(q_size)) : nullptr;
          __nv_bfloat16* pm = proj_out.data ? (proj_out.data + std::size_t(loc) * std::size_t(H)) : nullptr;
          model::linear_forward(c, p_m, {am, cnt, q_size}, {pm, cnt, H});
          if (!c.is_measuring()) {
            norm::add_inplace(x + std::size_t(glob) * std::size_t(H), pm, std::size_t(cnt) * std::size_t(H), c.stream);
          }
        });
      }
    }
  }

  {
    auto mlp_scope = c.scope();
    const int inter = cfg.dense_inter;
    const int max_m = std::min(segs.total, k_mlp_chunk);
    auto x_norm = c.alloc<__nv_bfloat16>(max_m, H);
    auto up_buf = c.alloc<__nv_bfloat16>(max_m, 2 * inter);
    auto act_buf = c.alloc<__nv_bfloat16>(max_m, inter);
    auto dn_buf = c.alloc<__nv_bfloat16>(max_m, H);

    const model::LinearSlot up_slot = detail::bind_linear(base, lay.up_gate_proj);
    const model::LinearSlot dn_slot = detail::bind_linear(base, lay.down_proj);
    for (int m = 0; m < lay.mlp_mod; ++m) {
      const int beg = (lay.mlp_mod == 1) ? 0 : detail::seg_range(segs, m).first;
      const int cnt = (lay.mlp_mod == 1) ? segs.total : detail::seg_range(segs, m).second;
      if (cnt <= 0) continue;
      const model::LinearSlot up_m =
          (lay.mlp_mod == 1) ? up_slot : detail::slice_linear_rows(up_slot, m * (2 * inter), 2 * inter);
      const model::LinearSlot dn_m = (lay.mlp_mod == 1) ? dn_slot : detail::slice_linear_rows(dn_slot, m * H, H);
      const float* nw = f32_at(lay.mlp_pre_norm) ? (f32_at(lay.mlp_pre_norm) + std::size_t(m) * H) : nullptr;
      for (int off = 0; off < cnt; off += k_mlp_chunk) {
        const int rows = std::min(k_mlp_chunk, cnt - off);
        const int r0 = beg + off;
        if (!c.is_measuring()) {
          norm::rms_norm(x + std::size_t(r0) * std::size_t(H), nw, rows, H, k_rms_eps, x_norm.data, c.stream);
        }
        model::linear_forward(c, up_m, {x_norm.data, rows, H}, {up_buf.data, rows, 2 * inter});
        if (!c.is_measuring()) kernels::swiglu7_interleaved(up_buf.data, act_buf.data, rows, 2 * inter, c.stream);
        model::linear_forward(c, dn_m, {act_buf.data, rows, inter}, {dn_buf.data, rows, H});
        if (!c.is_measuring()) {
          norm::add_inplace(x + std::size_t(r0) * std::size_t(H), dn_buf.data, std::size_t(rows) * std::size_t(H),
                            c.stream);
        }
      }
    }
  }
}

}  // namespace

struct RefinerDit::Impl {
  BackboneConfig cfg{};
  int device = 0;
  attn::Device attn_dev{};
  attn::Path attn_path = attn::Path::mma_int8;
  bool allow_cuda_graph = true;
  std::size_t vram_budget_bytes = 0;
  std::size_t slot_bytes = 0;
  bool direct_stream = false;
  bool quant_fallback_noted = false;
  bool q_chunk_noted = false;
  bool ring_noted = false;
  cudaStream_t last_stream = nullptr;

  detail::AdapterLayout adapters_lay{};
  std::vector<std::byte> adapters_host;
  Arena adapters_arena;

  std::vector<detail::RefinerLayerLayout> layouts;
  std::vector<std::size_t> layer_bytes;

  std::unique_ptr<Safetensors> st_direct;
  std::vector<std::vector<std::byte>> direct_meta;
  std::vector<std::vector<Copy>> direct_copies;

  LayerTable table;
  PinnedUploader uploader{"magi2_refiner_upload"};
  Arena weights_arena;
  Arena scratch_arena;
  DeviceCsr csr_cond;
  DeviceCsr csr_uncond;
  model::GraphCache<GraphKey, std::monostate, model::k_max_graph_entries, WarmShapeKey> graph_cache;

  int resident_layers = 0;
  int ring_slots = 0;

  ~Impl() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    if (last_stream) gpu::drain_teardown(last_stream);
    release_vram();
  }

  void release_vram() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    graph_cache.clear();
    uploader.release_gpu();
    weights_arena.release();
    scratch_arena.release();
    adapters_arena.release();
    csr_cond.arena.release();
    csr_cond.key = {};
    csr_uncond.arena.release();
    csr_uncond.key = {};
    resident_layers = 0;
    ring_slots = 0;
  }

  void ensure_csr(DeviceCsr& slot, int t_tok, int h_tok, int w_tok, int tail_tokens, cudaStream_t stream) {
    const CsrKey key{t_tok, h_tok, w_tok, tail_tokens};
    if (slot.arena.capacity() > 0 && slot.key == key) return;

    const kernels::BlockWindowSpec spec{
        .t = t_tok,
        .h = h_tok,
        .w = w_tok,
        .block_t = cfg.block_t_size,
        .block_h = cfg.block_spatial_size,
        .block_w = cfg.block_spatial_size,
        .radius_t = cfg.window_radius,
        .radius_h = cfg.window_radius,
        .radius_w = cfg.window_radius,
        .tail_tokens = tail_tokens,
        .q_tile_rows = k_q_tile_rows,
    };
    kernels::BlockWindowCsr csr = kernels::build_block_window_csr(spec);
    attn::validate_listed_tiles(csr.tile_offsets, csr.tile_keys, csr.q_tiles, csr.kv_tiles);

    Bump b = Bump::measure();
    const std::size_t off_o = detail::bump_off(b, csr.tile_offsets.size() * sizeof(std::int32_t));
    const std::size_t off_k = detail::bump_off(b, csr.tile_keys.size() * sizeof(std::int32_t));
    const std::size_t off_m = detail::bump_off(b, csr.tile_valid_mask.size() * sizeof(std::uint64_t));
    const std::size_t total = round_up(b.bytes(), detail::k_magi2_align_bytes);

    graph_cache.clear();
    slot.arena.resize(total);
    slot.off_offsets = off_o;
    slot.off_keys = off_k;
    slot.off_mask = off_m;
    slot.host = std::move(csr);
    slot.key = key;

    std::vector<DevCopy> batch;
    batch.push_back(DevCopy{slot.arena.at(off_o),
                            {reinterpret_cast<const std::byte*>(slot.host.tile_offsets.data()),
                             slot.host.tile_offsets.size() * sizeof(std::int32_t), nullptr, 0}});
    if (!slot.host.tile_keys.empty()) {
      batch.push_back(DevCopy{slot.arena.at(off_k),
                              {reinterpret_cast<const std::byte*>(slot.host.tile_keys.data()),
                               slot.host.tile_keys.size() * sizeof(std::int32_t), nullptr, 0}});
    }
    batch.push_back(DevCopy{slot.arena.at(off_m),
                            {reinterpret_cast<const std::byte*>(slot.host.tile_valid_mask.data()),
                             slot.host.tile_valid_mask.size() * sizeof(std::uint64_t), nullptr, 0}});
    uploader.upload_batch(batch, stream);
  }

  std::size_t measure_scratch(int t_tok, int h_tok, int w_tok, int n_aud, int n_txt_cond, int n_txt_uncond,
                              bool cfg_dual) const {
    const int nt = div_up(t_tok, cfg.block_t_size);
    const int nh = div_up(h_tok, cfg.block_spatial_size);
    const int nw = div_up(w_tok, cfg.block_spatial_size);
    const int block_toks = cfg.block_t_size * cfg.block_spatial_size * cfg.block_spatial_size;
    const int pad_vid = nt * nh * nw * block_toks;
    const int tail_c = n_aud + n_txt_cond;
    const int tail_u = cfg_dual ? (n_aud + n_txt_uncond) : 0;
    const int s_pad_c = pad_vid + (tail_c > 0 ? div_up(tail_c, attn::tile) * attn::tile : 0);
    const int s_pad_u = cfg_dual ? (pad_vid + (tail_u > 0 ? div_up(tail_u, attn::tile) * attn::tile : 0)) : 0;
    const int s_pad_max = std::max(s_pad_c, s_pad_u);
    const int n_vid_raw = t_tok * h_tok * w_tok;
    const int H = cfg.hidden;

    nn::Ctx meas = nn::Ctx::measure();
    (void)meas.alloc<__nv_bfloat16>(s_pad_c, H);
    if (cfg_dual) (void)meas.alloc<__nv_bfloat16>(s_pad_u, H);
    (void)meas.alloc<std::int64_t>(s_pad_c, 3);
    if (cfg_dual) (void)meas.alloc<std::int64_t>(s_pad_u, 3);
    if (cfg_dual) {
      (void)meas.alloc<float>(n_vid_raw, cfg.video_ch);
      if (n_aud > 0) (void)meas.alloc<float>(n_aud, cfg.audio_ch);
    }

    {
      auto pre_s = meas.scope();
      (void)meas.alloc<float>(n_vid_raw, cfg.video_ch);
      (void)meas.alloc<__nv_bfloat16>(n_vid_raw, H);
      const int chunk_v = std::min(n_vid_raw, k_post_chunk);
      (void)meas.alloc<float>(chunk_v, H);
      if (n_aud > 0) (void)meas.alloc<float>(n_aud, H);
      if (n_txt_cond > 0 || n_txt_uncond > 0) {
        const int max_t = std::max(n_txt_cond, n_txt_uncond);
        (void)meas.alloc<float>(max_t, cfg.text_ch);
        (void)meas.alloc<float>(max_t, H);
      }
    }

    const detail::ModSegs seg_max{0, pad_vid, pad_vid, n_aud, pad_vid + n_aud, std::max(n_txt_cond, n_txt_uncond),
                                  pad_vid + n_aud + std::max(n_txt_cond, n_txt_uncond)};
    for (int l = 0; l < cfg.layers; ++l) {
      auto ls = meas.scope();
      run_refiner_layer(meas, cfg, layouts[static_cast<std::size_t>(l)], nullptr, seg_max, s_pad_max, nullptr,
                        attn_dev, attn_path, nullptr, nullptr, nullptr, nullptr);
    }

    {
      auto post_s = meas.scope();
      (void)meas.alloc<__nv_bfloat16>(n_vid_raw, H);
      const int chunk = std::min(std::max(n_vid_raw, n_aud), k_post_chunk);
      (void)meas.alloc<__nv_bfloat16>(chunk, H);
      (void)meas.alloc<float>(chunk, H);
      (void)meas.alloc<float>(n_vid_raw, cfg.video_ch);
    }
    return meas.total_bytes(detail::k_magi2_align_bytes);
  }

  void ensure_plan(std::size_t scratch_need, std::size_t csr_bytes, cudaStream_t stream) {
    if (adapters_arena.capacity() < adapters_lay.total_bytes) {
      adapters_arena.resize(adapters_lay.total_bytes);
      uploader.upload(adapters_arena.at(0), adapters_host.data(), adapters_host.size(), stream);
    }
    const std::size_t owned =
        weights_arena.capacity() + scratch_arena.capacity() + adapters_arena.capacity() + csr_bytes;
    const std::size_t reserve = scratch_need + adapters_lay.total_bytes + csr_bytes;
    const std::size_t avail = vram::usable_bytes(device, owned, vram_budget_bytes, reserve);
    const vram::RingPlan plan =
        vram::pick_ring_plan(avail, layer_bytes, slot_bytes, k_pcie_gbps_default, k_block_compute_ms_default);
    if (plan.resident_layers < cfg.layers && avail < slot_bytes) {
      throw std::runtime_error(oom_message(device, "magi2::RefinerDit: insufficient VRAM for a single ring slot"));
    }

    if (plan.resident_layers != resident_layers || plan.ring_slots != ring_slots || weights_arena.capacity() == 0) {
      graph_cache.clear();
      uploader.drain();
      std::size_t res_bytes = 0;
      for (int i = 0; i < plan.resident_layers; ++i) res_bytes += layer_bytes[static_cast<std::size_t>(i)];
      weights_arena.resize(res_bytes + std::size_t(plan.ring_slots) * slot_bytes);
      std::size_t off = 0;
      for (int i = 0; i < plan.resident_layers; ++i) {
        if (direct_stream) detail::upload_layer_direct(uploader, direct_copies[static_cast<std::size_t>(i)], weights_arena.at(off), stream);
        else uploader.upload(weights_arena.at(off), table.source(i), stream);
        off += layer_bytes[static_cast<std::size_t>(i)];
      }
      resident_layers = plan.resident_layers;
      ring_slots = plan.ring_slots;
      if (resident_layers < cfg.layers && !ring_noted) {
        perf::state().note("magi2.ring_stream", direct_stream ? "refiner_direct_ring" : "refiner_table_ring");
        ring_noted = true;
      }
    }
    if (scratch_arena.capacity() < scratch_need) {
      graph_cache.clear();
      scratch_arena.resize(scratch_need);
    }
  }

  void run_pre_adapter(nn::Ctx& c, const RefinerStepInput& in, bool is_uncond, int t_tok, int h_tok, int w_tok,
                       int pad_vid, int s_pad, const detail::ModSegs& segs, __nv_bfloat16* x_pad) {
    const int H = cfg.hidden;
    const int n_vid_raw = t_tok * h_tok * w_tok;
    const auto* abase = adapters_arena.at(0);
    const auto f32_a = [&](std::size_t off) { return reinterpret_cast<const float*>(abase + off); };
    auto scope = c.scope();

    auto vid_toks = c.alloc<float>(n_vid_raw, cfg.video_ch);
    kernels::patchify_3d_f32(in.video_latent, vid_toks.data, cfg.video_ch, in.video_t, in.video_h, in.video_w,
                             cfg.patch_t, cfg.patch_h, cfg.patch_w, c.stream);

    auto vid_bf16 = c.alloc<__nv_bfloat16>(n_vid_raw, H);
    const int chunk_v = std::min(n_vid_raw, k_post_chunk);
    auto chunk_f32 = c.alloc<float>(chunk_v, H);
    for (int r0 = 0; r0 < n_vid_raw; r0 += k_post_chunk) {
      const int rows = std::min(k_post_chunk, n_vid_raw - r0);
      detail::run_f32_linear(f32_a(adapters_lay.vid_w), vid_toks.data + std::size_t(r0) * std::size_t(cfg.video_ch),
                             chunk_f32.data, f32_a(adapters_lay.vid_b), rows, H, cfg.video_ch, c.stream);
      norm::f32_to_bf16(chunk_f32.data, vid_bf16.data + std::size_t(r0) * std::size_t(H),
                        std::size_t(rows) * std::size_t(H), c.stream);
    }
    kernels::block_reorder_pad_bf16(vid_bf16.data, x_pad, t_tok, h_tok, w_tok, cfg.block_t_size, cfg.block_spatial_size,
                                    cfg.block_spatial_size, H, c.stream);

    if (segs.audio_count > 0) {
      auto aud_f32 = c.alloc<float>(segs.audio_count, H);
      detail::run_f32_linear(f32_a(adapters_lay.aud_w), in.audio_latent, aud_f32.data, f32_a(adapters_lay.aud_b),
                             segs.audio_count, H, cfg.audio_ch, c.stream);
      norm::f32_to_bf16(aud_f32.data, x_pad + std::size_t(pad_vid) * std::size_t(H),
                        std::size_t(segs.audio_count) * std::size_t(H), c.stream);
    }

    if (segs.text_count > 0 && in.cond) {
      const std::vector<float>& src_txt = is_uncond ? in.cond->neg_text_embeds : in.cond->text_embeds;
      auto d_txt = c.alloc<float>(segs.text_count, cfg.text_ch);
      auto txt_f32 = c.alloc<float>(segs.text_count, H);
      uploader.upload(d_txt.data, src_txt.data(),
                      std::size_t(segs.text_count) * std::size_t(cfg.text_ch) * sizeof(float), c.stream);
      detail::run_f32_linear(f32_a(adapters_lay.txt_w), d_txt.data, txt_f32.data, f32_a(adapters_lay.txt_b),
                             segs.text_count, H, cfg.text_ch, c.stream);
      norm::f32_to_bf16(txt_f32.data, x_pad + std::size_t(segs.text_begin) * std::size_t(H),
                        std::size_t(segs.text_count) * std::size_t(H), c.stream);
    }

    if (segs.total < s_pad) {
      const std::size_t tail_bytes = std::size_t(s_pad - segs.total) * std::size_t(H) * sizeof(__nv_bfloat16);
      CUDA_CHECK(cudaMemsetAsync(x_pad + std::size_t(segs.total) * std::size_t(H), 0, tail_bytes, c.stream));
    }
  }

  void run_post_adapter(nn::Ctx& c, const __nv_bfloat16* x_pad, int t_tok, int h_tok, int w_tok,
                        const detail::ModSegs& segs, int video_t, int video_h, int video_w, float* vid_out,
                        float* aud_out) {
    const int H = cfg.hidden;
    const int n_vid_raw = t_tok * h_tok * w_tok;
    const auto* abase = adapters_arena.at(0);
    const auto f32_a = [&](std::size_t off) { return reinterpret_cast<const float*>(abase + off); };
    auto scope = c.scope();

    auto vid_bf16 = c.alloc<__nv_bfloat16>(n_vid_raw, H);
    kernels::block_unreorder_unpad_bf16(x_pad, vid_bf16.data, t_tok, h_tok, w_tok, cfg.block_t_size,
                                        cfg.block_spatial_size, cfg.block_spatial_size, H, c.stream);

    const int chunk = std::min(std::max(n_vid_raw, segs.audio_count), k_post_chunk);
    auto norm_bf16 = c.alloc<__nv_bfloat16>(chunk, H);
    auto norm_f32 = c.alloc<float>(chunk, H);
    auto vid_toks = c.alloc<float>(n_vid_raw, cfg.video_ch);

    for (int r0 = 0; r0 < n_vid_raw; r0 += k_post_chunk) {
      const int rows = std::min(k_post_chunk, n_vid_raw - r0);
      norm::rms_norm(vid_bf16.data + std::size_t(r0) * std::size_t(H), f32_a(adapters_lay.final_norm_v), rows, H,
                     k_rms_eps, norm_bf16.data, c.stream);
      norm::bf16_to_f32(norm_bf16.data, norm_f32.data, std::size_t(rows) * std::size_t(H), c.stream);
      detail::run_f32_linear(f32_a(adapters_lay.final_lin_v), norm_f32.data,
                             vid_toks.data + std::size_t(r0) * std::size_t(cfg.video_ch), nullptr, rows, cfg.video_ch,
                             H, c.stream);
    }
    kernels::unpatchify_3d_f32(vid_toks.data, vid_out, cfg.video_ch, video_t, video_h, video_w, cfg.patch_t, cfg.patch_h,
                               cfg.patch_w, c.stream);

    if (segs.audio_count > 0 && aud_out != nullptr) {
      for (int r0 = 0; r0 < segs.audio_count; r0 += k_post_chunk) {
        const int rows = std::min(k_post_chunk, segs.audio_count - r0);
        norm::rms_norm(x_pad + std::size_t(segs.audio_begin + r0) * std::size_t(H), f32_a(adapters_lay.final_norm_a),
                       rows, H, k_rms_eps, norm_bf16.data, c.stream);
        norm::bf16_to_f32(norm_bf16.data, norm_f32.data, std::size_t(rows) * std::size_t(H), c.stream);
        detail::run_f32_linear(f32_a(adapters_lay.final_lin_a), norm_f32.data,
                               aud_out + std::size_t(r0) * std::size_t(cfg.audio_ch), nullptr, rows, cfg.audio_ch, H,
                               c.stream);
      }
    }
  }
};

RefinerDit::RefinerDit(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
RefinerDit::~RefinerDit() noexcept = default;
RefinerDit::RefinerDit(RefinerDit&& other) noexcept = default;
RefinerDit& RefinerDit::operator=(RefinerDit&& other) noexcept = default;

std::unique_ptr<RefinerDit> RefinerDit::open(const fs::path& checkpoint, const RefinerOpenOptions& opts) {
  const fs::path resolved = Safetensors::resolve_checkpoint_path(checkpoint);
  auto st = std::make_unique<Safetensors>(resolved);
  validate_refiner_checkpoint(*st);

  auto impl = std::make_unique<Impl>();
  impl->cfg = BackboneConfig::load(*st, opts.config_json.empty() ? resolved : opts.config_json);
  impl->vram_budget_bytes = opts.vram_budget_bytes;
  impl->attn_path = opts.attn_path;
  impl->allow_cuda_graph = opts.allow_cuda_graph;
  if (opts.device >= 0) impl->device = opts.device;
  else CUDA_CHECK(cudaGetDevice(&impl->device));

  gpu::DeviceGuard dg(impl->device);
  const gpu::Facts facts = gpu::read(impl->device);
  impl->attn_dev = gpu::device(facts);
  if (!gpu::supported(impl->attn_path, facts)) impl->attn_path = attn::Path::mma_int8;

  detail::load_adapters(*st, impl->uploader, impl->cfg, impl->adapters_lay, impl->adapters_host);

  bool any_quant_fallback = false;
  impl->layouts.reserve(static_cast<std::size_t>(impl->cfg.layers));
  impl->layer_bytes.reserve(static_cast<std::size_t>(impl->cfg.layers));
  for (int i = 0; i < impl->cfg.layers; ++i) {
    detail::RefinerLayerLayout lay = detail::build_refiner_layer_layout(*st, impl->cfg, i, any_quant_fallback);
    impl->slot_bytes = std::max(impl->slot_bytes, lay.total_bytes);
    impl->layer_bytes.push_back(lay.total_bytes);
    impl->layouts.push_back(std::move(lay));
  }
  if (any_quant_fallback && !impl->quant_fallback_noted) {
    perf::state().note("magi2.quant_fallback", "refiner_bf16_tensor_in_quant_ckpt");
    impl->quant_fallback_noted = true;
  }

  impl->direct_stream = (st->shard_count() == 1);
  if (impl->direct_stream) {
    impl->direct_meta.resize(static_cast<std::size_t>(impl->cfg.layers));
    impl->direct_copies.resize(static_cast<std::size_t>(impl->cfg.layers));
    for (int i = 0; i < impl->cfg.layers; ++i) {
      const auto& lay = impl->layouts[static_cast<std::size_t>(i)];
      auto& meta = impl->direct_meta[static_cast<std::size_t>(i)];
      meta.assign(lay.meta_bytes, std::byte{0});
      detail::stage_refiner_layer_meta(*st, impl->uploader, impl->cfg, lay, i, meta.data());

      auto& cps = impl->direct_copies[static_cast<std::size_t>(i)];
      cps.push_back(Copy{meta.data(), 0, meta.size(), nullptr});
      std::vector<std::pair<std::size_t, ByteSource>> slices;
      detail::collect_refiner_layer_slices(*st, impl->cfg, lay, i, slices);
      for (const auto& [off, src] : slices) cps.push_back(Copy{src.ptr(), off, src.bytes, src.file});
    }
    impl->st_direct = std::move(st);
  } else {
    impl->table = LayerTable::open(impl->layer_bytes, opts.spill_dir);
    for (int i = 0; i < impl->cfg.layers; ++i) {
      const auto& lay = impl->layouts[static_cast<std::size_t>(i)];
      std::byte* dst = impl->table.stage(i);
      std::memset(dst, 0, lay.meta_bytes);
      detail::stage_refiner_layer_meta(*st, impl->uploader, impl->cfg, lay, i, dst);

      std::vector<std::pair<std::size_t, ByteSource>> slices;
      detail::collect_refiner_layer_slices(*st, impl->cfg, lay, i, slices);
      std::vector<HostCopy> host_copies;
      host_copies.reserve(slices.size());
      for (const auto& [off, src] : slices) host_copies.push_back({dst + off, src});
      if (!host_copies.empty()) impl->uploader.read_host_batch(host_copies);
      impl->table.commit(i);
      st->drop_pages();
    }
    if (!impl->table.spilled()) (void)impl->table.pin(0, "magi2.host_pin_fallback");
  }

  return std::unique_ptr<RefinerDit>(new RefinerDit(std::move(impl)));
}

const BackboneConfig& RefinerDit::config() const noexcept { return impl_->cfg; }
int RefinerDit::device() const noexcept { return impl_->device; }
int RefinerDit::resident_layers() const noexcept { return impl_->resident_layers; }
int RefinerDit::ring_slots() const noexcept { return impl_->ring_slots; }
bool RefinerDit::is_direct_stream() const noexcept { return impl_->direct_stream; }
std::size_t RefinerDit::vram_budget_bytes() const noexcept { return impl_->vram_budget_bytes; }
std::size_t RefinerDit::graph_cache_size() const noexcept { return impl_->graph_cache.entries.size(); }

std::size_t RefinerDit::scratch_bytes(int video_t, int video_h, int video_w, int audio_tokens, int text_tokens,
                                      bool cfg_dual) const {
  return impl_->measure_scratch(video_t / impl_->cfg.patch_t, video_h / impl_->cfg.patch_h,
                                video_w / impl_->cfg.patch_w, audio_tokens, text_tokens, text_tokens, cfg_dual);
}

void RefinerDit::set_vram_budget(std::size_t bytes) {
  gpu::DeviceGuard dg(impl_->device);
  if (bytes == impl_->vram_budget_bytes) return;
  if (impl_->last_stream) gpu::drain_teardown(impl_->last_stream);
  impl_->vram_budget_bytes = bytes;
  impl_->release_vram();
}

void RefinerDit::release_vram() noexcept {
  if (!impl_) return;
  gpu::NothrowDeviceGuard dg(impl_->device);
  if (impl_->last_stream) gpu::drain_teardown(impl_->last_stream);
  impl_->release_vram();
}

void RefinerDit::step_cfg(const RefinerStepInput& in, const RefinerStepOutput& out, cudaStream_t stream,
                          const std::atomic<bool>* cancel, std::function<void(int, int)> on_layer) {
  H3_CHECK(in.video_latent != nullptr && out.video_velocity != nullptr,
           "magi2::RefinerDit::step_cfg: null video pointer");
  H3_CHECK(in.video_t > 0 && in.video_h > 0 && in.video_w > 0, "magi2::RefinerDit::step_cfg: invalid video shape");
  H3_CHECK(in.audio_len >= 0 && (in.audio_len == 0 || (in.audio_latent != nullptr && out.audio_velocity != nullptr)),
           "magi2::RefinerDit::step_cfg: invalid audio buffers");

  gpu::DeviceGuard dg(impl_->device);
  impl_->last_stream = stream;
  const auto& cfg = impl_->cfg;
  const int t_tok = in.video_t / cfg.patch_t;
  const int h_tok = in.video_h / cfg.patch_h;
  const int w_tok = in.video_w / cfg.patch_w;
  const int n_aud = in.audio_len;

  const bool uncond_only = (in.video_cfg == 0.0f) && (n_aud == 0 || in.audio_cfg == 0.0f);
  const bool cfg_dual = !uncond_only && ((in.video_cfg != 1.0f) || (n_aud > 0 && in.audio_cfg != 1.0f));
  const int n_txt_primary = in.cond ? (uncond_only ? in.cond->neg_text_len : in.cond->text_len) : 0;
  const int n_txt_uncond = (cfg_dual && in.cond) ? in.cond->neg_text_len : 0;

  impl_->ensure_csr(impl_->csr_cond, t_tok, h_tok, w_tok, n_aud + n_txt_primary, stream);
  if (cfg_dual) impl_->ensure_csr(impl_->csr_uncond, t_tok, h_tok, w_tok, n_aud + n_txt_uncond, stream);

  const int pad_vid = impl_->csr_cond.host.padded_video_tokens;
  const int s_pad_c = impl_->csr_cond.host.total_padded_tokens;
  const int s_pad_u = cfg_dual ? impl_->csr_uncond.host.total_padded_tokens : 0;
  const detail::ModSegs seg_c{0, pad_vid, pad_vid, n_aud, pad_vid + n_aud, n_txt_primary,
                              pad_vid + n_aud + n_txt_primary};
  const detail::ModSegs seg_u{0, pad_vid, pad_vid, n_aud, pad_vid + n_aud, n_txt_uncond,
                              pad_vid + n_aud + n_txt_uncond};

  if (std::max(s_pad_c, s_pad_u) > k_q_chunk && !impl_->q_chunk_noted) {
    perf::state().note("magi2.refiner_q_chunk", "q_chunk_32768");
    impl_->q_chunk_noted = true;
  }

  const std::size_t csr_bytes = impl_->csr_cond.arena.capacity() + impl_->csr_uncond.arena.capacity();
  const std::size_t need_scratch =
      impl_->measure_scratch(t_tok, h_tok, w_tok, n_aud, n_txt_primary, n_txt_uncond, cfg_dual);
  impl_->ensure_plan(need_scratch, csr_bytes, stream);

  nn::Ctx c = nn::Ctx::over(impl_->scratch_arena.at(0), impl_->scratch_arena.capacity(), stream);
  auto x_c = c.alloc<__nv_bfloat16>(s_pad_c, cfg.hidden);
  auto x_u = cfg_dual ? c.alloc<__nv_bfloat16>(s_pad_u, cfg.hidden) : nn::Tensor<__nv_bfloat16>{};
  auto pos_c = c.alloc<std::int64_t>(s_pad_c, 3);
  auto pos_u = cfg_dual ? c.alloc<std::int64_t>(s_pad_u, 3) : nn::Tensor<std::int64_t>{};
  {
    const auto h_pos_c = detail::build_refiner_positions_padded(t_tok, h_tok, w_tok, cfg.block_t_size,
                                                                cfg.block_spatial_size, cfg.block_spatial_size, n_aud,
                                                                n_txt_primary, s_pad_c);
    impl_->uploader.upload(pos_c.data, h_pos_c.data(), h_pos_c.size() * sizeof(std::int64_t), stream);
    if (cfg_dual) {
      const auto h_pos_u = detail::build_refiner_positions_padded(t_tok, h_tok, w_tok, cfg.block_t_size,
                                                                  cfg.block_spatial_size, cfg.block_spatial_size, n_aud,
                                                                  n_txt_uncond, s_pad_u);
      impl_->uploader.upload(pos_u.data, h_pos_u.data(), h_pos_u.size() * sizeof(std::int64_t), stream);
    }
  }
  const int n_vid_raw = t_tok * h_tok * w_tok;
  auto uncond_vid = cfg_dual ? c.alloc<float>(n_vid_raw, cfg.video_ch) : nn::Tensor<float>{};
  auto uncond_aud = (cfg_dual && n_aud > 0) ? c.alloc<float>(n_aud, cfg.audio_ch) : nn::Tensor<float>{};

  impl_->run_pre_adapter(c, in, uncond_only, t_tok, h_tok, w_tok, pad_vid, s_pad_c, seg_c, x_c.data);
  if (cfg_dual) impl_->run_pre_adapter(c, in, true, t_tok, h_tok, w_tok, pad_vid, s_pad_u, seg_u, x_u.data);

  const bool can_graph =
      impl_->allow_cuda_graph && impl_->resident_layers == cfg.layers && !on_layer && cancel == nullptr;

  if (can_graph) {
    auto run_stack_graph = [&](bool is_uncond_pass, const detail::ModSegs& segs, int s_pad, const std::int64_t* pos_ptr,
                               const DeviceCsr& csr, __nv_bfloat16* x_ptr, int txt_len) {
      const WarmShapeKey wkey{in.video_t, in.video_h, in.video_w, n_aud, txt_len};
      const GraphKey gkey{in.video_t,
                          in.video_h,
                          in.video_w,
                          n_aud,
                          txt_len,
                          static_cast<int>(impl_->attn_path),
                          is_uncond_pass,
                          x_ptr,
                          pos_ptr,
                          impl_->weights_arena.at(0),
                          impl_->scratch_arena.at(0),
                          csr.arena.at(0)};
      auto run_all = [&]() {
        std::size_t res_off = 0;
        for (int l = 0; l < cfg.layers; ++l) {
          auto ls = c.scope();
          run_refiner_layer(c, cfg, impl_->layouts[static_cast<std::size_t>(l)], impl_->weights_arena.at(res_off), segs,
                            s_pad, pos_ptr, impl_->attn_dev, impl_->attn_path, csr.offsets(), csr.keys(), csr.mask(),
                            x_ptr);
          res_off += impl_->layer_bytes[static_cast<std::size_t>(l)];
        }
      };
      if (!impl_->graph_cache.is_warmed(wkey)) {
        run_all();
        impl_->graph_cache.mark_warmed(wkey);
        return;
      }
      const model::GraphCaptureResult res = model::capture_or_replay(impl_->graph_cache, gkey, stream, run_all);
      if (res.status == model::GraphReplay::hit) {
        perf::state().cuda_graph.record_replay();
      } else if (res.status == model::GraphReplay::captured) {
        perf::state().cuda_graph.record_capture();
      } else {
        perf::state().cuda_graph.record_off(res.error ? res.error : "capture_failed", true);
        run_all();
      }
    };
    run_stack_graph(uncond_only, seg_c, s_pad_c, pos_c.data, impl_->csr_cond, x_c.data, n_txt_primary);
    if (cfg_dual) run_stack_graph(true, seg_u, s_pad_u, pos_u.data, impl_->csr_uncond, x_u.data, n_txt_uncond);
  } else {
    perf::state().cuda_graph.record_off(impl_->resident_layers < cfg.layers ? "ring_stream" : "graph_disabled");
    std::size_t res_bytes = 0;
    for (int i = 0; i < impl_->resident_layers; ++i) res_bytes += impl_->layer_bytes[static_cast<std::size_t>(i)];

    std::unique_ptr<Ring> ring;
    if (impl_->resident_layers < cfg.layers) {
      const Pieces stream_pieces = detail::build_stream_pieces(
          impl_->resident_layers, cfg.layers, impl_->slot_bytes, impl_->direct_stream, impl_->direct_copies,
          impl_->table);
      ring = std::make_unique<Ring>(stream_pieces, impl_->ring_slots, impl_->weights_arena.at(res_bytes), stream,
                                    &impl_->uploader);
      ring->prefetch();
    }

    std::size_t res_off = 0;
    for (int l = 0; l < cfg.layers; ++l) {
      if (cancel && cancel->load(std::memory_order_acquire)) throw std::runtime_error("magi2: render cancelled");
      const auto& lay = impl_->layouts[static_cast<std::size_t>(l)];
      if (l < impl_->resident_layers) {
        const std::byte* base = impl_->weights_arena.at(res_off);
        {
          auto ls = c.scope();
          run_refiner_layer(c, cfg, lay, base, seg_c, s_pad_c, pos_c.data, impl_->attn_dev, impl_->attn_path,
                            impl_->csr_cond.offsets(), impl_->csr_cond.keys(), impl_->csr_cond.mask(), x_c.data);
        }
        if (cfg_dual) {
          auto ls = c.scope();
          run_refiner_layer(c, cfg, lay, base, seg_u, s_pad_u, pos_u.data, impl_->attn_dev, impl_->attn_path,
                            impl_->csr_uncond.offsets(), impl_->csr_uncond.keys(), impl_->csr_uncond.mask(), x_u.data);
        }
        res_off += impl_->layer_bytes[static_cast<std::size_t>(l)];
      } else {
        Ring::Guard g = ring->lease(l - impl_->resident_layers);
        {
          auto ls = c.scope();
          run_refiner_layer(c, cfg, lay, g.ptr, seg_c, s_pad_c, pos_c.data, impl_->attn_dev, impl_->attn_path,
                            impl_->csr_cond.offsets(), impl_->csr_cond.keys(), impl_->csr_cond.mask(), x_c.data);
        }
        if (cfg_dual) {
          auto ls = c.scope();
          run_refiner_layer(c, cfg, lay, g.ptr, seg_u, s_pad_u, pos_u.data, impl_->attn_dev, impl_->attn_path,
                            impl_->csr_uncond.offsets(), impl_->csr_uncond.keys(), impl_->csr_uncond.mask(), x_u.data);
        }
        g.release();
      }
      if (on_layer) on_layer(l + 1, cfg.layers);
    }
  }

  impl_->run_post_adapter(c, x_c.data, t_tok, h_tok, w_tok, seg_c, in.video_t, in.video_h, in.video_w,
                          out.video_velocity, out.audio_velocity);
  if (cfg_dual) {
    impl_->run_post_adapter(c, x_u.data, t_tok, h_tok, w_tok, seg_u, in.video_t, in.video_h, in.video_w,
                            uncond_vid.data, n_aud > 0 ? uncond_aud.data : nullptr);
    const std::size_t vid_floats =
        std::size_t(cfg.video_ch) * std::size_t(in.video_t) * std::size_t(in.video_h) * std::size_t(in.video_w);
    model::steps::cfg_combine(out.video_velocity, uncond_vid.data, in.video_cfg, vid_floats, stream);
    if (n_aud > 0) {
      model::steps::cfg_combine(out.audio_velocity, uncond_aud.data, in.audio_cfg,
                                std::size_t(n_aud) * std::size_t(cfg.audio_ch), stream);
    }
  }
}

}  // namespace h3::magi2
