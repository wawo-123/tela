#include "models/magi2/preview.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/spill_file.h"
#include "gpu/profile.h"
#include "kernels/attn/spark/reblock.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/common/sampler.h"
#include "models/common/vram.h"
#include "models/magi2/kernels/mhc.h"
#include "models/magi2/kernels/patch.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace h3::magi2 {

namespace fs = std::filesystem;
namespace moe = h3::kernels::moe;

namespace {

constexpr float k_rms_eps = 1e-6f;
constexpr int k_sinkhorn_iters = 20;
constexpr float k_sinkhorn_eps = 1e-12f;
constexpr int k_mhc_chunk = 16384;
constexpr int k_dense_mlp_chunk = 8192;
constexpr int k_moe_chunk = 16384;
constexpr int k_post_chunk = 8192;
constexpr double k_pcie_gbps_default = 24.0;
constexpr double k_block_compute_ms_default = 18.0;

struct SparkRuntime {
  bool active = false;
  int sparse_rows = 0;
  float topk = 0.25f;
  const std::int32_t* order = nullptr;
  const std::int32_t* q_samples = nullptr;
};

void compute_mhc_fused(nn::Ctx& c, const __nv_bfloat16* x_flat, const float* mhc_norm_w, const float* phi_fused,
                       int attn_mod, const detail::ModSegs& segs, int flat_dim, int mhc_out_dim, float* h_fused) {
  auto scope = c.scope();
  const int max_chunk = std::min(segs.total, k_mhc_chunk);
  auto chunk_bf16 = c.alloc<__nv_bfloat16>(max_chunk, flat_dim);
  auto chunk_f32 = c.alloc<float>(max_chunk, flat_dim);
  if (c.is_measuring()) return;

  const int n_segs = (attn_mod == 1) ? 1 : attn_mod;
  for (int m = 0; m < n_segs; ++m) {
    const int seg_beg = (attn_mod == 1) ? 0 : detail::seg_range(segs, m).first;
    const int seg_cnt = (attn_mod == 1) ? segs.total : detail::seg_range(segs, m).second;
    const float* norm_w = mhc_norm_w + std::size_t(m) * std::size_t(flat_dim);
    for (int off = 0; off < seg_cnt; off += k_mhc_chunk) {
      const int rows = std::min(k_mhc_chunk, seg_cnt - off);
      const int r0 = seg_beg + off;
      norm::rms_norm(x_flat + std::size_t(r0) * std::size_t(flat_dim), norm_w, rows, flat_dim, k_rms_eps,
                     chunk_bf16.data, c.stream);
      norm::bf16_to_f32(chunk_bf16.data, chunk_f32.data, std::size_t(rows) * std::size_t(flat_dim), c.stream);
      linear::sgemm_rm(false, false, rows, mhc_out_dim, flat_dim, 1.0f, chunk_f32.data, flat_dim, phi_fused,
                       mhc_out_dim, 0.0f, h_fused + std::size_t(r0) * std::size_t(mhc_out_dim), mhc_out_dim, false,
                       nullptr, 0, c.stream);
    }
  }
}

void run_dense_mlp(nn::Ctx& c, const BackboneConfig& cfg, const detail::PreviewLayerLayout& lay, const std::byte* base,
                   const detail::ModSegs& segs, const __nv_bfloat16* x_in, __nv_bfloat16* out) {
  const int H = cfg.hidden;
  const int inter = cfg.dense_inter;
  const model::LinearSlot up_slot = detail::bind_linear(base, lay.up_gate_proj);
  const model::LinearSlot dn_slot = detail::bind_linear(base, lay.down_proj);
  const float* pre_norm_w = base ? reinterpret_cast<const float*>(base + lay.mlp_pre_norm) : nullptr;

  auto scope = c.scope();
  const int max_chunk = std::min(segs.total, k_dense_mlp_chunk);
  auto x_norm = c.alloc<__nv_bfloat16>(max_chunk, H);
  auto up_buf = c.alloc<__nv_bfloat16>(max_chunk, 2 * inter);
  auto act_buf = c.alloc<__nv_bfloat16>(max_chunk, inter);

  const int n_segs = (lay.mlp_mod == 1) ? 1 : lay.mlp_mod;
  for (int m = 0; m < n_segs; ++m) {
    const int seg_beg = (lay.mlp_mod == 1) ? 0 : detail::seg_range(segs, m).first;
    const int seg_cnt = (lay.mlp_mod == 1) ? segs.total : detail::seg_range(segs, m).second;
    const model::LinearSlot up_m =
        (lay.mlp_mod == 1) ? up_slot : detail::slice_linear_rows(up_slot, m * (2 * inter), 2 * inter);
    const model::LinearSlot dn_m = (lay.mlp_mod == 1) ? dn_slot : detail::slice_linear_rows(dn_slot, m * H, H);
    const float* nw = pre_norm_w ? (pre_norm_w + std::size_t(m) * std::size_t(H)) : nullptr;

    for (int off = 0; off < seg_cnt; off += k_dense_mlp_chunk) {
      const int rows = std::min(k_dense_mlp_chunk, seg_cnt - off);
      const int r0 = seg_beg + off;
      if (!c.is_measuring()) {
        norm::rms_norm(x_in + std::size_t(r0) * std::size_t(H), nw, rows, H, k_rms_eps, x_norm.data, c.stream);
      }
      model::linear_forward(c, up_m, {x_norm.data, rows, H}, {up_buf.data, rows, 2 * inter});
      if (!c.is_measuring()) kernels::swiglu7_interleaved(up_buf.data, act_buf.data, rows, 2 * inter, c.stream);
      __nv_bfloat16* om = out ? (out + std::size_t(r0) * std::size_t(H)) : nullptr;
      model::linear_forward(c, dn_m, {act_buf.data, rows, inter}, {om, rows, H});
    }
  }
}

void run_mh_moe_mlp(nn::Ctx& c, const BackboneConfig& cfg, const detail::PreviewLayerLayout& lay, const std::byte* base,
                    const detail::ModSegs& segs, const __nv_bfloat16* x_in, __nv_bfloat16* out) {
  const int S = segs.total;
  const int H = cfg.hidden;
  const int split_dim = cfg.moe_split_dim;
  const int d_head = cfg.moe_d_head;
  const int d_exp = cfg.moe_d_expert;
  const int n_heads = cfg.moe_heads;
  const int n_exp = cfg.moe_experts;
  const int top_k = cfg.moe_top_k;

  auto scope = c.scope();
  auto norm_out = c.alloc<__nv_bfloat16>(S, H);
  if (!c.is_measuring()) {
    detail::run_mm_rms_norm(x_in, reinterpret_cast<const float*>(base + lay.mlp_pre_norm), 3, segs, H, k_rms_eps,
                            norm_out.data, c.stream);
  }

  {
    auto moe_scope = c.scope();
    auto moe_in = c.alloc<__nv_bfloat16>(S, split_dim);
    auto moe_raw = c.alloc<__nv_bfloat16>(S, split_dim);
    model::linear_forward(c, detail::bind_linear(base, lay.split_linear), {norm_out.data, S, H},
                          {moe_in.data, S, split_dim});

    const int max_chunk = std::min(S, k_moe_chunk);
    const moe::Shape moe_shape{.hidden = d_head,
                               .inter = d_exp,
                               .experts = n_exp,
                               .top_k = top_k,
                               .fmt = lay.w_gate.fmt,
                               .act = moe::ActKind::swiglu7};
    const moe::ExpertWeight probe_up = detail::bind_moe_head(nullptr, lay.w_gate, 0, n_exp);
    const moe::ExpertWeight probe_dn = detail::bind_moe_head(nullptr, lay.w_down, 0, n_exp);
    const std::size_t wgemm_ws_bytes = std::max(moe::wgemm_workspace_bytes(max_chunk, moe_shape, probe_up),
                                                moe::wgemm_workspace_bytes(max_chunk, moe_shape, probe_dn));
    const std::size_t route_ws_bytes = moe::route_bytes(max_chunk, moe_shape);

    auto x_head_bf16 = c.alloc<__nv_bfloat16>(max_chunk, d_head);
    auto x_head_f32 = c.alloc<float>(max_chunk, d_head);
    auto logits_f32 = c.alloc<float>(max_chunk, n_exp);
    auto idx_i32 = c.alloc<std::int32_t>(max_chunk, top_k);
    auto wts_f32 = c.alloc<float>(max_chunk, top_k);
    auto route_ws = c.alloc_ws(route_ws_bytes, detail::k_magi2_align_bytes);
    auto act_bf16 = c.alloc<__nv_bfloat16>(max_chunk * top_k, d_exp);
    auto down_bf16 = c.alloc<__nv_bfloat16>(max_chunk * top_k, d_head);
    auto wgemm_ws = c.alloc_ws(wgemm_ws_bytes, detail::k_magi2_align_bytes);

    if (!c.is_measuring()) {
      const moe::RouteWork work = moe::bind_route_work(route_ws.data, route_ws.bytes, max_chunk, moe_shape);
      const float* rg_all = reinterpret_cast<const float*>(base + lay.router_gate);
      const float* rb_all = lay.has_expert_bias ? reinterpret_cast<const float*>(base + lay.router_bias) : nullptr;
      for (int r0 = 0; r0 < S; r0 += k_moe_chunk) {
        const int rows = std::min(k_moe_chunk, S - r0);
        for (int h = 0; h < n_heads; ++h) {
          const __nv_bfloat16* x_h = moe_in.data + std::size_t(r0) * std::size_t(split_dim) + h * d_head;
          __nv_bfloat16* o_h = moe_raw.data + std::size_t(r0) * std::size_t(split_dim) + h * d_head;
          CUDA_CHECK(cudaMemcpy2DAsync(x_head_bf16.data, std::size_t(d_head) * sizeof(__nv_bfloat16), x_h,
                                       std::size_t(split_dim) * sizeof(__nv_bfloat16),
                                       std::size_t(d_head) * sizeof(__nv_bfloat16), static_cast<std::size_t>(rows),
                                       cudaMemcpyDeviceToDevice, c.stream));
          norm::bf16_to_f32(x_head_bf16.data, x_head_f32.data, std::size_t(rows) * std::size_t(d_head), c.stream);
          const float* rg_h = rg_all + std::size_t(h) * std::size_t(n_exp) * std::size_t(d_head);
          const float* rb_h = rb_all ? (rb_all + std::size_t(h) * std::size_t(n_exp)) : nullptr;
          linear::sgemm_rm(false, true, rows, n_exp, d_head, 1.0f, x_head_f32.data, d_head, rg_h, d_head, 0.0f,
                           logits_f32.data, n_exp, false, nullptr, 0, c.stream);
          moe::topk(logits_f32.data, rb_h, rows, idx_i32.data, wts_f32.data, work.counts, c.stream, moe_shape,
                    cfg.moe_route_scale);
          moe::route(idx_i32.data, rows, work, c.stream);
          const moe::ExpertWeight wg_h = detail::bind_moe_head(base, lay.w_gate, h, n_exp);
          const moe::ExpertWeight wu_h = detail::bind_moe_head(base, lay.w_up, h, n_exp);
          const moe::ExpertWeight wd_h = detail::bind_moe_head(base, lay.w_down, h, n_exp);
          moe::wgemm_gate_up(wg_h, wu_h, x_h, rows, work, act_bf16.data, wgemm_ws.data, c.stream, split_dim);
          moe::wgemm_down(wd_h, act_bf16.data, rows, work, down_bf16.data, wgemm_ws.data, c.stream);
          moe::combine(down_bf16.data, wts_f32.data, rows, o_h, c.stream, moe_shape, split_dim);
        }
      }
    }
    model::linear_forward(c, detail::bind_linear(base, lay.merge_linear), {moe_raw.data, S, split_dim}, {out, S, H});
  }

  const int sh_inter = cfg.moe_shared_inter;
  const int mm_inter = cfg.moe_mm_shared_inter;
  if (sh_inter > 0 || mm_inter > 0) {
    auto sh_scope = c.scope();
    const int max_chunk = std::min(S, k_dense_mlp_chunk);
    const int max_inter = std::max(sh_inter, mm_inter);
    auto up_buf = c.alloc<__nv_bfloat16>(max_chunk, 2 * max_inter);
    auto act_buf = c.alloc<__nv_bfloat16>(max_chunk, max_inter);
    auto tmp_out = c.alloc<__nv_bfloat16>(max_chunk, H);

    if (sh_inter > 0) {
      const model::LinearSlot fc1 = detail::bind_linear(base, lay.shared_fc1);
      const model::LinearSlot fc2 = detail::bind_linear(base, lay.shared_fc2);
      for (int r0 = 0; r0 < S; r0 += k_dense_mlp_chunk) {
        const int rows = std::min(k_dense_mlp_chunk, S - r0);
        const __nv_bfloat16* xc = norm_out.data ? (norm_out.data + std::size_t(r0) * std::size_t(H)) : nullptr;
        model::linear_forward(c, fc1, {xc, rows, H}, {up_buf.data, rows, 2 * sh_inter});
        if (!c.is_measuring()) kernels::swiglu7_interleaved(up_buf.data, act_buf.data, rows, 2 * sh_inter, c.stream);
        model::linear_forward(c, fc2, {act_buf.data, rows, sh_inter}, {tmp_out.data, rows, H});
        if (!c.is_measuring()) {
          norm::add_inplace(out + std::size_t(r0) * std::size_t(H), tmp_out.data,
                            std::size_t(rows) * std::size_t(H), c.stream);
        }
      }
    }
    if (mm_inter > 0) {
      const model::LinearSlot fc1 = detail::bind_linear(base, lay.mm_shared_fc1);
      const model::LinearSlot fc2 = detail::bind_linear(base, lay.mm_shared_fc2);
      for (int m = 0; m < 3; ++m) {
        const auto [seg_beg, seg_cnt] = detail::seg_range(segs, m);
        if (seg_cnt <= 0) continue;
        const model::LinearSlot fc1_m = detail::slice_linear_rows(fc1, m * (2 * mm_inter), 2 * mm_inter);
        const model::LinearSlot fc2_m = detail::slice_linear_rows(fc2, m * H, H);
        for (int off = 0; off < seg_cnt; off += k_dense_mlp_chunk) {
          const int rows = std::min(k_dense_mlp_chunk, seg_cnt - off);
          const int r0 = seg_beg + off;
          const __nv_bfloat16* xc = norm_out.data ? (norm_out.data + std::size_t(r0) * std::size_t(H)) : nullptr;
          model::linear_forward(c, fc1_m, {xc, rows, H}, {up_buf.data, rows, 2 * mm_inter});
          if (!c.is_measuring()) kernels::swiglu7_interleaved(up_buf.data, act_buf.data, rows, 2 * mm_inter, c.stream);
          model::linear_forward(c, fc2_m, {act_buf.data, rows, mm_inter}, {tmp_out.data, rows, H});
          if (!c.is_measuring()) {
            norm::add_inplace(out + std::size_t(r0) * std::size_t(H), tmp_out.data,
                              std::size_t(rows) * std::size_t(H), c.stream);
          }
        }
      }
    }
  }
}

void run_layer(nn::Ctx& c, const BackboneConfig& cfg, const detail::PreviewLayerLayout& lay, const std::byte* base,
               const detail::ModSegs& segs, const std::int64_t* pos_3d, const attn::Device& attn_dev,
               attn::Path attn_path, const SparkRuntime& spark, __nv_bfloat16* x, __nv_bfloat16* x_next) {
  const int S = segs.total;
  const int H = cfg.hidden;
  const int n = cfg.mhc_streams;
  const int flat_dim = n * H;
  const int mhc_out_dim = 2 * n + n * n;
  const int Q = cfg.q_heads;
  const int KV = cfg.kv_heads;
  const int D = cfg.head_dim;
  const int q_size = Q * D;
  const int kv_size = KV * D;
  const float scale = kernels::mhc_matmul_scale(n, H);

  const auto f32_at = [&](std::size_t off) -> const float* {
    return base ? reinterpret_cast<const float*>(base + off) : nullptr;
  };

  auto layer_scope = c.scope();
  auto h_fused = (n > 1) ? c.alloc<float>(S, mhc_out_dim) : nn::Tensor<float>{};
  auto h_pre = (n > 1) ? c.alloc<float>(S, n) : nn::Tensor<float>{};
  auto h_post = (n > 1) ? c.alloc<float>(S, n) : nn::Tensor<float>{};
  auto h_res = (n > 1) ? c.alloc<float>(S, n * n) : nn::Tensor<float>{};
  auto sub_in = (n > 1) ? c.alloc<__nv_bfloat16>(S, H) : nn::Tensor<__nv_bfloat16>{};
  auto sub_out = c.alloc<__nv_bfloat16>(S, H);

  if (n > 1) {
    compute_mhc_fused(c, x, f32_at(lay.mhc_norm), f32_at(lay.phi_attn), lay.attn_mod, segs, flat_dim, mhc_out_dim,
                      h_fused.data);
    if (!c.is_measuring()) {
      kernels::mhc_sigmoid_affine(h_fused.data, f32_at(lay.alpha_pre_attn), f32_at(lay.bias_pre_attn), h_pre.data, S, n,
                                  scale, 1.0f, c.stream, mhc_out_dim);
      kernels::mhc_apply_hpre(h_pre.data, x, sub_in.data, S, n, H, c.stream);
    }
  }

  {
    auto attn_scope = c.scope();
    const __nv_bfloat16* attn_src = (n > 1) ? sub_in.data : x;
    auto x_norm = c.alloc<__nv_bfloat16>(S, H);
    if (!c.is_measuring()) {
      detail::run_mm_rms_norm(attn_src, f32_at(lay.attn_pre_norm), lay.attn_mod, segs, H, k_rms_eps, x_norm.data,
                              c.stream);
    }

    auto q = c.alloc<__nv_bfloat16>(S, q_size);
    auto k = c.alloc<__nv_bfloat16>(S, kv_size);
    auto v = c.alloc<__nv_bfloat16>(S, kv_size);
    auto g = cfg.has_attn_gate ? c.alloc<__nv_bfloat16>(S, Q) : nn::Tensor<__nv_bfloat16>{};

    const model::LinearSlot qkv_slot = detail::bind_linear(base, lay.linear_qkv);
    const int qkv_per_mod = q_size + 2 * kv_size;
    for (int m = 0; m < lay.attn_mod; ++m) {
      const int beg = (lay.attn_mod == 1) ? 0 : detail::seg_range(segs, m).first;
      const int cnt = (lay.attn_mod == 1) ? S : detail::seg_range(segs, m).second;
      if (cnt <= 0) continue;
      const int base_row = m * qkv_per_mod;
      const __nv_bfloat16* xm = x_norm.data ? (x_norm.data + std::size_t(beg) * std::size_t(H)) : nullptr;
      model::linear_forward(c, detail::slice_linear_rows(qkv_slot, base_row, q_size), {xm, cnt, H},
                            {q.data ? (q.data + std::size_t(beg) * std::size_t(q_size)) : nullptr, cnt, q_size});
      model::linear_forward(c, detail::slice_linear_rows(qkv_slot, base_row + q_size, kv_size), {xm, cnt, H},
                            {k.data ? (k.data + std::size_t(beg) * std::size_t(kv_size)) : nullptr, cnt, kv_size});
      model::linear_forward(c, detail::slice_linear_rows(qkv_slot, base_row + q_size + kv_size, kv_size), {xm, cnt, H},
                            {v.data ? (v.data + std::size_t(beg) * std::size_t(kv_size)) : nullptr, cnt, kv_size});
    }
    if (cfg.has_attn_gate) {
      detail::run_mm_linear(c, detail::bind_linear(base, lay.linear_g), lay.attn_mod, segs, x_norm.data, g.data);
    }

    auto attn_core = c.alloc<__nv_bfloat16>(S, q_size);
    const bool use_spark = spark.active && spark.sparse_rows >= attn::tile && Q == KV &&
                           (attn_path == attn::Path::mma_int8 || attn_path == attn::Path::mma_fp8 ||
                            attn_path == attn::Path::mma_fp4);
    const attn::Keys keys_kind = use_spark ? attn::Keys::routed : attn::Keys::all;
    std::size_t attn_ws_bytes = attn::workspace_bytes(attn_path, S, Q, S, KV, keys_kind);
    if (use_spark) attn_ws_bytes = std::max(attn_ws_bytes, attn::reblock_bytes(spark.sparse_rows, Q));
    auto attn_ws = c.alloc_ws(attn_ws_bytes, detail::k_magi2_align_bytes);
    auto perm_buf = use_spark ? c.alloc<std::int32_t>(Q, spark.sparse_rows) : nn::Tensor<std::int32_t>{};

    if (!c.is_measuring()) {
      for (int m = 0; m < lay.attn_mod; ++m) {
        const int beg = (lay.attn_mod == 1) ? 0 : detail::seg_range(segs, m).first;
        const int cnt = (lay.attn_mod == 1) ? S : detail::seg_range(segs, m).second;
        if (cnt <= 0) continue;
        norm::rms_norm(q.data + std::size_t(beg) * std::size_t(q_size), f32_at(lay.q_norm) + std::size_t(m) * D,
                       cnt * Q, D, k_rms_eps, q.data + std::size_t(beg) * std::size_t(q_size), c.stream);
        norm::rms_norm(k.data + std::size_t(beg) * std::size_t(kv_size), f32_at(lay.k_norm) + std::size_t(m) * D,
                       cnt * KV, D, k_rms_eps, k.data + std::size_t(beg) * std::size_t(kv_size), c.stream);
      }
      detail::apply_3d_rope(q.data, k.data, S, Q, KV, D, pos_3d, c.stream);

      attn::Args a{};
      a.q = q.data;
      a.k = k.data;
      a.v = v.data;
      a.q_row_stride = q_size;
      a.kv_row_stride = kv_size;
      a.rows = S;
      a.kv_rows = S;
      a.heads = Q;
      a.kv_heads = KV;
      a.device = attn_dev;
      a.path = attn_path;
      a.workspace = attn_ws.data;
      a.workspace_bytes = attn_ws.bytes;
      a.out = attn_core.data;
      a.attn_sinks = cfg.has_sinks ? f32_at(lay.sinks) : nullptr;

      attn::Plan p{};
      p.rows = {.active_rows = S, .reuse = attn::Reuse::none};
      if (use_spark) {
        const attn::Domain dom{.rows = spark.order, .samples = spark.q_samples, .video_tokens = spark.sparse_rows, .heads = Q};
        attn::reblock(attn::source(a, S), dom, nullptr, attn_ws.data, perm_buf.data, perm_buf.data, c.stream);
        p.keys = attn::Keys::routed;
        p.order = spark.order;
        p.sparse_rows = spark.sparse_rows;
        p.topk = spark.topk;
        p.query_permutation = perm_buf.data;
        p.key_permutation = perm_buf.data;
      } else {
        p.keys = attn::Keys::all;
      }
      attn::attend(a, p, c.stream);
      if (cfg.has_attn_gate) kernels::apply_head_sigmoid_gate(attn_core.data, g.data, attn_core.data, S, Q, D, c.stream);
    }
    detail::run_mm_linear(c, detail::bind_linear(base, lay.linear_proj), lay.attn_mod, segs, attn_core.data,
                          sub_out.data);
  }

  if (n > 1) {
    if (!c.is_measuring()) {
      kernels::mhc_sigmoid_affine(h_fused.data + n, f32_at(lay.alpha_post_attn), f32_at(lay.bias_post_attn), h_post.data,
                                  S, n, scale, 2.0f, c.stream, mhc_out_dim);
      kernels::mhc_sinkhorn_knopp_affine(h_fused.data + 2 * n, f32_at(lay.alpha_res_attn), f32_at(lay.bias_res_attn),
                                         h_res.data, S, n, scale, k_sinkhorn_iters, k_sinkhorn_eps, c.stream,
                                         mhc_out_dim);
      kernels::mhc_hyper_connect(x, sub_out.data, h_post.data, h_res.data, x_next, S, n, H, c.stream);
    }
    compute_mhc_fused(c, x_next, f32_at(lay.mhc_norm), f32_at(lay.phi_mlp), lay.attn_mod, segs, flat_dim, mhc_out_dim,
                      h_fused.data);
    if (!c.is_measuring()) {
      kernels::mhc_sigmoid_affine(h_fused.data, f32_at(lay.alpha_pre_mlp), f32_at(lay.bias_pre_mlp), h_pre.data, S, n,
                                  scale, 1.0f, c.stream, mhc_out_dim);
      kernels::mhc_apply_hpre(h_pre.data, x_next, sub_in.data, S, n, H, c.stream);
    }
  } else if (!c.is_measuring()) {
    norm::add_inplace(x, sub_out.data, std::size_t(S) * std::size_t(H), c.stream);
  }

  const __nv_bfloat16* mlp_src = (n > 1) ? sub_in.data : x;
  if (lay.kind == BlockKind::mh_moe) run_mh_moe_mlp(c, cfg, lay, base, segs, mlp_src, sub_out.data);
  else run_dense_mlp(c, cfg, lay, base, segs, mlp_src, sub_out.data);

  if (n > 1) {
    if (!c.is_measuring()) {
      kernels::mhc_sigmoid_affine(h_fused.data + n, f32_at(lay.alpha_post_mlp), f32_at(lay.bias_post_mlp), h_post.data,
                                  S, n, scale, 2.0f, c.stream, mhc_out_dim);
      kernels::mhc_sinkhorn_knopp_affine(h_fused.data + 2 * n, f32_at(lay.alpha_res_mlp), f32_at(lay.bias_res_mlp),
                                         h_res.data, S, n, scale, k_sinkhorn_iters, k_sinkhorn_eps, c.stream,
                                         mhc_out_dim);
      kernels::mhc_hyper_connect(x_next, sub_out.data, h_post.data, h_res.data, x, S, n, H, c.stream);
    }
  } else if (!c.is_measuring()) {
    norm::add_inplace(x, sub_out.data, std::size_t(S) * std::size_t(H), c.stream);
  }
}

}  // namespace

struct PreviewDit::Impl {
  BackboneConfig cfg{};
  int device = 0;
  attn::Device attn_dev{};
  attn::Path attn_path = attn::Path::mma_int8;
  bool use_spark = false;
  float spark_topk = 0.25f;
  std::size_t vram_budget_bytes = 0;
  std::size_t slot_bytes = 0;
  bool direct_stream = false;
  bool quant_fallback_noted = false;
  bool attn_mode_noted = false;
  bool ring_noted = false;
  cudaStream_t last_stream = nullptr;

  detail::AdapterLayout adapters_lay{};
  std::vector<std::byte> adapters_host;
  Arena adapters_arena;

  std::vector<detail::PreviewLayerLayout> layouts;
  std::vector<std::size_t> layer_bytes;

  std::unique_ptr<Safetensors> st_direct;
  std::vector<std::vector<std::byte>> direct_meta;
  std::vector<std::vector<Copy>> direct_copies;

  LayerTable table;
  PinnedUploader uploader{"magi2_preview_upload"};
  Arena weights_arena;
  Arena scratch_arena;
  int resident_layers = 0;
  int ring_slots = 0;

  ~Impl() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    if (last_stream) gpu::drain_teardown(last_stream);
    release_vram();
  }

  void release_vram() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    uploader.release_gpu();
    weights_arena.release();
    scratch_arena.release();
    adapters_arena.release();
    resident_layers = 0;
    ring_slots = 0;
  }

  std::size_t measure_scratch(int n_vid_main, int n_refs, int n_aud, int n_txt_cond, int n_txt_uncond,
                              bool cfg_dual) const {
    const int n_vid = n_vid_main + n_refs;
    const int s_cond = n_vid + n_aud + n_txt_cond;
    const int s_uncond = cfg_dual ? (n_vid + n_aud + n_txt_uncond) : 0;
    const int flat_dim = cfg.mhc_streams * cfg.hidden;
    const int s_max = std::max(s_cond, s_uncond);

    nn::Ctx meas = nn::Ctx::measure();
    (void)meas.alloc<__nv_bfloat16>(s_cond, flat_dim);
    if (cfg_dual) (void)meas.alloc<__nv_bfloat16>(s_uncond, flat_dim);
    if (cfg.mhc_streams > 1) (void)meas.alloc<__nv_bfloat16>(s_max, flat_dim);
    (void)meas.alloc<std::int64_t>(s_cond, 3);
    if (cfg_dual) (void)meas.alloc<std::int64_t>(s_uncond, 3);
    if (cfg_dual) {
      (void)meas.alloc<float>(n_vid_main, cfg.video_ch);
      if (n_aud > 0) (void)meas.alloc<float>(n_aud, cfg.audio_ch);
    }
    const bool spark_ok = use_spark && n_vid_main >= attn::tile && cfg.q_heads == cfg.kv_heads &&
                          (attn_path == attn::Path::mma_int8 || attn_path == attn::Path::mma_fp8 ||
                           attn_path == attn::Path::mma_fp4);
    if (spark_ok) {
      (void)meas.alloc<std::int32_t>(cfg.q_heads, s_cond);
      if (cfg_dual) (void)meas.alloc<std::int32_t>(cfg.q_heads, s_uncond);
      (void)meas.alloc<std::int32_t>(1, n_vid_main / attn::tile);
    }

    {
      auto pre_s = meas.scope();
      (void)meas.alloc<float>(n_vid, cfg.video_ch);
      if (n_txt_cond > 0 || n_txt_uncond > 0) (void)meas.alloc<float>(std::max(n_txt_cond, n_txt_uncond), cfg.text_ch);
      (void)meas.alloc<float>(s_max, flat_dim);
      if (cfg.time_channel_dim > 0) {
        (void)meas.alloc<float>(s_max, 1);
        (void)meas.alloc<float>(s_max, cfg.time_channel_dim);
      }
    }

    const SparkRuntime sr{.active = spark_ok, .sparse_rows = n_vid_main, .topk = spark_topk};
    const detail::ModSegs seg_max{0, n_vid, n_vid, n_aud, n_vid + n_aud, std::max(n_txt_cond, n_txt_uncond), s_max};
    for (int l = 0; l < cfg.layers; ++l) {
      auto ls = meas.scope();
      run_layer(meas, cfg, layouts[static_cast<std::size_t>(l)], nullptr, seg_max, nullptr, attn_dev, attn_path, sr,
                nullptr, nullptr);
    }

    {
      auto post_s = meas.scope();
      const int chunk = std::min(std::max(n_vid_main, n_aud), k_post_chunk);
      (void)meas.alloc<__nv_bfloat16>(chunk, flat_dim);
      (void)meas.alloc<float>(chunk, flat_dim);
      (void)meas.alloc<float>(n_vid_main, cfg.video_ch);
    }
    return meas.total_bytes(detail::k_magi2_align_bytes);
  }

  void ensure_plan(std::size_t scratch_need, cudaStream_t stream) {
    if (adapters_arena.capacity() < adapters_lay.total_bytes) {
      adapters_arena.resize(adapters_lay.total_bytes);
      uploader.upload(adapters_arena.at(0), adapters_host.data(), adapters_host.size(), stream);
    }
    const std::size_t owned = weights_arena.capacity() + scratch_arena.capacity() + adapters_arena.capacity();
    const std::size_t avail = vram::usable_bytes(device, owned, vram_budget_bytes, scratch_need + adapters_lay.total_bytes);
    const vram::RingPlan plan =
        vram::pick_ring_plan(avail, layer_bytes, slot_bytes, k_pcie_gbps_default, k_block_compute_ms_default);
    if (plan.resident_layers < cfg.layers && avail < slot_bytes) {
      throw std::runtime_error(oom_message(device, "magi2::PreviewDit: insufficient VRAM for a single ring slot"));
    }

    if (plan.resident_layers != resident_layers || plan.ring_slots != ring_slots || weights_arena.capacity() == 0) {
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
        perf::state().note("magi2.ring_stream", direct_stream ? "direct_safetensors_ring" : "layer_table_ring");
        ring_noted = true;
      }
    }
    if (scratch_arena.capacity() < scratch_need) scratch_arena.resize(scratch_need);
  }

  void run_pre_adapter(nn::Ctx& c, const PreviewStepInput& in, bool is_uncond, int n_vid_main, int n_refs,
                       const detail::ModSegs& segs, __nv_bfloat16* x_out) {
    const int flat_dim = cfg.mhc_streams * cfg.hidden;
    const auto* abase = adapters_arena.at(0);
    const auto f32_a = [&](std::size_t off) { return reinterpret_cast<const float*>(abase + off); };
    auto scope = c.scope();

    auto vid_toks = c.alloc<float>(segs.video_count, cfg.video_ch);
    kernels::patchify_3d_f32(in.video_latent, vid_toks.data, cfg.video_ch, in.video_t, in.video_h, in.video_w,
                             cfg.patch_t, cfg.patch_h, cfg.patch_w, c.stream);
    if (n_refs > 0 && in.cond) {
      const std::size_t ref_off = std::size_t(n_vid_main) * std::size_t(cfg.video_ch);
      if (is_uncond && !in.use_ref_for_uncond) {
        CUDA_CHECK(cudaMemsetAsync(vid_toks.data + ref_off, 0,
                                   std::size_t(n_refs) * std::size_t(cfg.video_ch) * sizeof(float), c.stream));
      } else {
        const int c_raw = cfg.video_ch / (cfg.patch_t * cfg.patch_h * cfg.patch_w);
        std::vector<float> h_refs;
        h_refs.reserve(std::size_t(n_refs) * std::size_t(cfg.video_ch));
        for (const auto& r : in.cond->ref_latents) {
          const int rh_tok = r.h / cfg.patch_h;
          const int rw_tok = r.w / cfg.patch_w;
          const std::size_t cur = h_refs.size();
          h_refs.resize(cur + std::size_t(rh_tok) * std::size_t(rw_tok) * std::size_t(cfg.video_ch));
          for (int ht = 0; ht < rh_tok; ++ht) {
            for (int wt = 0; wt < rw_tok; ++wt) {
              const std::size_t tok = std::size_t(ht) * std::size_t(rw_tok) + wt;
              std::size_t dst_ch = 0;
              for (int ch = 0; ch < c_raw; ++ch) {
                for (int ph = 0; ph < cfg.patch_h; ++ph) {
                  for (int pw = 0; pw < cfg.patch_w; ++pw) {
                    const int hi = ht * cfg.patch_h + ph;
                    const int wi = wt * cfg.patch_w + pw;
                    h_refs[cur + tok * std::size_t(cfg.video_ch) + dst_ch++] =
                        r.latent[(std::size_t(ch) * std::size_t(r.h) + hi) * std::size_t(r.w) + wi];
                  }
                }
              }
            }
          }
        }
        uploader.upload(vid_toks.data + ref_off, h_refs.data(), h_refs.size() * sizeof(float), c.stream);
      }
    }

    auto x_f32 = c.alloc<float>(segs.total, flat_dim);
    detail::run_f32_linear(f32_a(adapters_lay.vid_w), vid_toks.data, x_f32.data, f32_a(adapters_lay.vid_b),
                           segs.video_count, flat_dim, cfg.video_ch, c.stream);

    if (segs.audio_count > 0) {
      detail::run_f32_linear(f32_a(adapters_lay.aud_w), in.audio_latent,
                             x_f32.data + std::size_t(segs.audio_begin) * std::size_t(flat_dim),
                             f32_a(adapters_lay.aud_b), segs.audio_count, flat_dim, cfg.audio_ch, c.stream);
    }

    if (segs.text_count > 0 && in.cond) {
      const std::vector<float>& src_txt = is_uncond ? in.cond->neg_text_embeds : in.cond->text_embeds;
      const int n_prompt = is_uncond ? in.cond->neg_text_len : in.cond->text_len;
      std::vector<float> h_txt(std::size_t(segs.text_count) * std::size_t(cfg.text_ch), 0.0f);
      if (n_prompt > 0) {
        std::memcpy(h_txt.data(), src_txt.data(), std::size_t(n_prompt) * std::size_t(cfg.text_ch) * sizeof(float));
      }
      for (std::size_t k = 0; k < in.cond->ref_latents.size(); ++k) {
        const auto& sp = in.cond->ref_latents[k].special_token;
        if (sp.size() == static_cast<std::size_t>(cfg.text_ch)) {
          std::memcpy(h_txt.data() + std::size_t(n_prompt + static_cast<int>(k)) * std::size_t(cfg.text_ch), sp.data(),
                      sp.size() * sizeof(float));
        }
      }
      auto d_txt = c.alloc<float>(segs.text_count, cfg.text_ch);
      uploader.upload(d_txt.data, h_txt.data(), h_txt.size() * sizeof(float), c.stream);
      detail::run_f32_linear(f32_a(adapters_lay.txt_w), d_txt.data,
                             x_f32.data + std::size_t(segs.text_begin) * std::size_t(flat_dim),
                             f32_a(adapters_lay.txt_b), segs.text_count, flat_dim, cfg.text_ch, c.stream);
    }

    if (cfg.time_channel_dim > 0) {
      std::vector<float> h_t(static_cast<std::size_t>(segs.total), 0.0f);
      for (int i = 0; i < n_vid_main; ++i) h_t[static_cast<std::size_t>(i)] = in.timestep;
      for (int i = 0; i < segs.audio_count; ++i) h_t[static_cast<std::size_t>(segs.audio_begin + i)] = in.timestep;
      auto d_t = c.alloc<float>(segs.total, 1);
      auto d_emb = c.alloc<float>(segs.total, cfg.time_channel_dim);
      uploader.upload(d_t.data, h_t.data(), h_t.size() * sizeof(float), c.stream);
      kernels::sinusoidal_embedding_1d(d_t.data, d_emb.data, segs.total, cfg.time_channel_dim, c.stream, 1000.0f);
      CUDA_CHECK(cudaMemcpy2DAsync(x_f32.data, std::size_t(flat_dim) * sizeof(float), d_emb.data,
                                   std::size_t(cfg.time_channel_dim) * sizeof(float),
                                   std::size_t(cfg.time_channel_dim) * sizeof(float), static_cast<std::size_t>(segs.total),
                                   cudaMemcpyDeviceToDevice, c.stream));
    }
    norm::f32_to_bf16(x_f32.data, x_out, std::size_t(segs.total) * std::size_t(flat_dim), c.stream);
  }

  void run_post_adapter(nn::Ctx& c, const __nv_bfloat16* x_in, int n_vid_main, const detail::ModSegs& segs,
                        int video_t, int video_h, int video_w, float* vid_out, float* aud_out) {
    const int flat_dim = cfg.mhc_streams * cfg.hidden;
    const auto* abase = adapters_arena.at(0);
    const auto f32_a = [&](std::size_t off) { return reinterpret_cast<const float*>(abase + off); };
    auto scope = c.scope();

    const int chunk = std::min(std::max(n_vid_main, segs.audio_count), k_post_chunk);
    auto norm_bf16 = c.alloc<__nv_bfloat16>(chunk, flat_dim);
    auto norm_f32 = c.alloc<float>(chunk, flat_dim);
    auto vid_toks = c.alloc<float>(n_vid_main, cfg.video_ch);

    for (int r0 = 0; r0 < n_vid_main; r0 += k_post_chunk) {
      const int rows = std::min(k_post_chunk, n_vid_main - r0);
      norm::rms_norm(x_in + std::size_t(r0) * std::size_t(flat_dim), f32_a(adapters_lay.final_norm_v), rows, flat_dim,
                     k_rms_eps, norm_bf16.data, c.stream);
      norm::bf16_to_f32(norm_bf16.data, norm_f32.data, std::size_t(rows) * std::size_t(flat_dim), c.stream);
      detail::run_f32_linear(f32_a(adapters_lay.final_lin_v), norm_f32.data,
                             vid_toks.data + std::size_t(r0) * std::size_t(cfg.video_ch), nullptr, rows, cfg.video_ch,
                             flat_dim, c.stream);
    }
    kernels::unpatchify_3d_f32(vid_toks.data, vid_out, cfg.video_ch, video_t, video_h, video_w, cfg.patch_t, cfg.patch_h,
                               cfg.patch_w, c.stream);

    if (segs.audio_count > 0 && aud_out != nullptr) {
      for (int r0 = 0; r0 < segs.audio_count; r0 += k_post_chunk) {
        const int rows = std::min(k_post_chunk, segs.audio_count - r0);
        norm::rms_norm(x_in + std::size_t(segs.audio_begin + r0) * std::size_t(flat_dim),
                       f32_a(adapters_lay.final_norm_a), rows, flat_dim, k_rms_eps, norm_bf16.data, c.stream);
        norm::bf16_to_f32(norm_bf16.data, norm_f32.data, std::size_t(rows) * std::size_t(flat_dim), c.stream);
        detail::run_f32_linear(f32_a(adapters_lay.final_lin_a), norm_f32.data,
                               aud_out + std::size_t(r0) * std::size_t(cfg.audio_ch), nullptr, rows, cfg.audio_ch,
                               flat_dim, c.stream);
      }
    }
  }
};

PreviewDit::PreviewDit(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
PreviewDit::~PreviewDit() noexcept = default;
PreviewDit::PreviewDit(PreviewDit&& other) noexcept = default;
PreviewDit& PreviewDit::operator=(PreviewDit&& other) noexcept = default;

std::unique_ptr<PreviewDit> PreviewDit::open(const fs::path& checkpoint, const PreviewOpenOptions& opts) {
  const fs::path resolved = Safetensors::resolve_checkpoint_path(checkpoint);
  auto st = std::make_unique<Safetensors>(resolved);
  validate_preview_checkpoint(*st);

  auto impl = std::make_unique<Impl>();
  impl->cfg = BackboneConfig::load(*st, opts.config_json.empty() ? resolved : opts.config_json);
  impl->vram_budget_bytes = opts.vram_budget_bytes;
  impl->attn_path = opts.attn_path;
  impl->use_spark = opts.use_spark;
  impl->spark_topk = opts.spark_topk;
  if (opts.device >= 0) impl->device = opts.device;
  else CUDA_CHECK(cudaGetDevice(&impl->device));

  gpu::DeviceGuard dg(impl->device);
  const gpu::Facts facts = gpu::read(impl->device);
  impl->attn_dev = gpu::device(facts);
  if (!gpu::supported(impl->attn_path, facts)) impl->attn_path = attn::Path::mma_int8;

  detail::load_adapters(*st, impl->uploader, impl->cfg, impl->adapters_lay, impl->adapters_host);

  bool any_quant_fallback = false;
  bool can_direct = (st->shard_count() == 1);
  impl->layouts.reserve(static_cast<std::size_t>(impl->cfg.layers));
  impl->layer_bytes.reserve(static_cast<std::size_t>(impl->cfg.layers));
  for (int i = 0; i < impl->cfg.layers; ++i) {
    detail::PreviewLayerLayout lay =
        detail::build_preview_layer_layout(*st, impl->cfg, i, any_quant_fallback, can_direct);
    impl->slot_bytes = std::max(impl->slot_bytes, lay.total_bytes);
    impl->layer_bytes.push_back(lay.total_bytes);
    impl->layouts.push_back(std::move(lay));
  }
  if (any_quant_fallback && !impl->quant_fallback_noted) {
    perf::state().note("magi2.quant_fallback", "bf16_tensor_in_quant_ckpt");
    impl->quant_fallback_noted = true;
  }

  impl->direct_stream = can_direct;
  if (can_direct) {
    impl->direct_meta.resize(static_cast<std::size_t>(impl->cfg.layers));
    impl->direct_copies.resize(static_cast<std::size_t>(impl->cfg.layers));
    for (int i = 0; i < impl->cfg.layers; ++i) {
      const auto& lay = impl->layouts[static_cast<std::size_t>(i)];
      auto& meta = impl->direct_meta[static_cast<std::size_t>(i)];
      meta.assign(lay.meta_bytes, std::byte{0});
      detail::stage_preview_layer_meta(*st, impl->uploader, impl->cfg, lay, i, meta.data());

      auto& cps = impl->direct_copies[static_cast<std::size_t>(i)];
      cps.push_back(Copy{meta.data(), 0, meta.size(), nullptr});
      std::vector<std::pair<std::size_t, ByteSource>> slices;
      std::vector<HostCopy> unused_host;
      detail::collect_preview_layer_bulk(*st, impl->uploader, impl->cfg, lay, i, nullptr, slices, unused_host, false);
      for (const auto& [off, src] : slices) cps.push_back(Copy{src.ptr(), off, src.bytes, src.file});
    }
    impl->st_direct = std::move(st);
  } else {
    impl->table = LayerTable::open(impl->layer_bytes, opts.spill_dir);
    for (int i = 0; i < impl->cfg.layers; ++i) {
      const auto& lay = impl->layouts[static_cast<std::size_t>(i)];
      std::byte* dst = impl->table.stage(i);
      std::memset(dst, 0, lay.meta_bytes);
      detail::stage_preview_layer_meta(*st, impl->uploader, impl->cfg, lay, i, dst);

      std::vector<std::pair<std::size_t, ByteSource>> slices;
      std::vector<HostCopy> host_copies;
      detail::collect_preview_layer_bulk(*st, impl->uploader, impl->cfg, lay, i, dst, slices, host_copies, true);
      for (const auto& [off, src] : slices) host_copies.push_back({dst + off, src});
      if (!host_copies.empty()) impl->uploader.read_host_batch(host_copies);
      impl->table.commit(i);
      st->drop_pages();
    }
    if (!impl->table.spilled()) (void)impl->table.pin(0, "magi2.host_pin_fallback");
  }

  return std::unique_ptr<PreviewDit>(new PreviewDit(std::move(impl)));
}

const BackboneConfig& PreviewDit::config() const noexcept { return impl_->cfg; }
int PreviewDit::device() const noexcept { return impl_->device; }
int PreviewDit::resident_layers() const noexcept { return impl_->resident_layers; }
int PreviewDit::ring_slots() const noexcept { return impl_->ring_slots; }
bool PreviewDit::is_direct_stream() const noexcept { return impl_->direct_stream; }
std::size_t PreviewDit::vram_budget_bytes() const noexcept { return impl_->vram_budget_bytes; }

std::size_t PreviewDit::scratch_bytes(int video_tokens, int ref_tokens, int audio_tokens, int text_tokens,
                                      bool cfg_dual) const {
  return impl_->measure_scratch(video_tokens, ref_tokens, audio_tokens, text_tokens, text_tokens, cfg_dual);
}

void PreviewDit::set_vram_budget(std::size_t bytes) {
  gpu::DeviceGuard dg(impl_->device);
  if (bytes == impl_->vram_budget_bytes) return;
  if (impl_->last_stream) gpu::drain_teardown(impl_->last_stream);
  impl_->vram_budget_bytes = bytes;
  impl_->release_vram();
}

void PreviewDit::release_vram() noexcept {
  if (!impl_) return;
  gpu::NothrowDeviceGuard dg(impl_->device);
  if (impl_->last_stream) gpu::drain_teardown(impl_->last_stream);
  impl_->release_vram();
}

void PreviewDit::step_cfg(const PreviewStepInput& in, const PreviewStepOutput& out, cudaStream_t stream,
                          const std::atomic<bool>* cancel, std::function<void(int, int)> on_layer) {
  H3_CHECK(in.video_latent != nullptr && out.video_velocity != nullptr,
           "magi2::PreviewDit::step_cfg: null video pointer");
  H3_CHECK(in.video_t > 0 && in.video_h > 0 && in.video_w > 0, "magi2::PreviewDit::step_cfg: invalid video shape");
  H3_CHECK(in.audio_len >= 0 && (in.audio_len == 0 || (in.audio_latent != nullptr && out.audio_velocity != nullptr)),
           "magi2::PreviewDit::step_cfg: invalid audio buffers");

  gpu::DeviceGuard dg(impl_->device);
  impl_->last_stream = stream;
  const auto& cfg = impl_->cfg;
  const int t_tok = in.video_t / cfg.patch_t;
  const int h_tok = in.video_h / cfg.patch_h;
  const int w_tok = in.video_w / cfg.patch_w;
  const int n_vid_main = t_tok * h_tok * w_tok;

  const std::vector<RefImageLatent> empty_refs;
  const auto& refs = in.cond ? in.cond->ref_latents : empty_refs;
  int n_refs = 0;
  for (const auto& r : refs) n_refs += (r.h / cfg.patch_h) * (r.w / cfg.patch_w);
  const int n_vid = n_vid_main + n_refs;
  const int n_aud = in.audio_len;
  const int n_ref_sp = static_cast<int>(refs.size());
  const int n_txt_cond = (in.cond ? in.cond->text_len : 0) + n_ref_sp;
  const bool cfg_dual = (in.video_cfg != 1.0f) || (n_aud > 0 && in.audio_cfg != 1.0f);
  const int n_txt_uncond = cfg_dual ? ((in.cond ? in.cond->neg_text_len : 0) + n_ref_sp) : 0;

  const detail::ModSegs seg_cond{0, n_vid, n_vid, n_aud, n_vid + n_aud, n_txt_cond, n_vid + n_aud + n_txt_cond};
  const detail::ModSegs seg_uncond{0, n_vid, n_vid, n_aud, n_vid + n_aud, n_txt_uncond, n_vid + n_aud + n_txt_uncond};

  const std::size_t need_scratch = impl_->measure_scratch(n_vid_main, n_refs, n_aud, n_txt_cond, n_txt_uncond, cfg_dual);
  impl_->ensure_plan(need_scratch, stream);

  const bool spark_ok = impl_->use_spark && n_vid_main >= attn::tile && cfg.q_heads == cfg.kv_heads &&
                        (impl_->attn_path == attn::Path::mma_int8 || impl_->attn_path == attn::Path::mma_fp8 ||
                         impl_->attn_path == attn::Path::mma_fp4);
  if (!impl_->attn_mode_noted) {
    perf::state().note("magi2.attn_mode", spark_ok ? "preview_spark" : "preview_dense");
    impl_->attn_mode_noted = true;
  }
  perf::state().cuda_graph.record_off(impl_->resident_layers < cfg.layers ? "ring_stream" : "moe_dynamic_route");

  nn::Ctx c = nn::Ctx::over(impl_->scratch_arena.at(0), impl_->scratch_arena.capacity(), stream);
  const int flat_dim = cfg.mhc_streams * cfg.hidden;
  const int s_max = std::max(seg_cond.total, cfg_dual ? seg_uncond.total : 0);

  auto x_cond = c.alloc<__nv_bfloat16>(seg_cond.total, flat_dim);
  auto x_uncond = cfg_dual ? c.alloc<__nv_bfloat16>(seg_uncond.total, flat_dim) : nn::Tensor<__nv_bfloat16>{};
  auto x_next = (cfg.mhc_streams > 1) ? c.alloc<__nv_bfloat16>(s_max, flat_dim) : nn::Tensor<__nv_bfloat16>{};

  auto pos_cond_d = c.alloc<std::int64_t>(seg_cond.total, 3);
  auto pos_uncond_d = cfg_dual ? c.alloc<std::int64_t>(seg_uncond.total, 3) : nn::Tensor<std::int64_t>{};
  {
    const auto h_pos_c = detail::build_preview_positions(t_tok, h_tok, w_tok, refs, cfg.patch_h, cfg.patch_w, n_aud,
                                                         in.cond ? in.cond->text_len : 0);
    impl_->uploader.upload(pos_cond_d.data, h_pos_c.data(), h_pos_c.size() * sizeof(std::int64_t), stream);
    if (cfg_dual) {
      const auto h_pos_u = detail::build_preview_positions(t_tok, h_tok, w_tok, refs, cfg.patch_h, cfg.patch_w, n_aud,
                                                           in.cond ? in.cond->neg_text_len : 0);
      impl_->uploader.upload(pos_uncond_d.data, h_pos_u.data(), h_pos_u.size() * sizeof(std::int64_t), stream);
    }
  }

  auto uncond_vid = cfg_dual ? c.alloc<float>(n_vid_main, cfg.video_ch) : nn::Tensor<float>{};
  auto uncond_aud = (cfg_dual && n_aud > 0) ? c.alloc<float>(n_aud, cfg.audio_ch) : nn::Tensor<float>{};

  SparkRuntime sr_cond{.active = spark_ok, .sparse_rows = n_vid_main, .topk = impl_->spark_topk};
  SparkRuntime sr_uncond{.active = spark_ok, .sparse_rows = n_vid_main, .topk = impl_->spark_topk};
  if (spark_ok) {
    auto d_ord_c = c.alloc<std::int32_t>(cfg.q_heads, seg_cond.total);
    auto d_ord_u = cfg_dual ? c.alloc<std::int32_t>(cfg.q_heads, seg_uncond.total) : nn::Tensor<std::int32_t>{};
    auto d_smp = c.alloc<std::int32_t>(1, n_vid_main / attn::tile);
    auto upload_identity = [&](std::int32_t* dst, int rows) {
      std::vector<std::int32_t> h_ord(std::size_t(cfg.q_heads) * std::size_t(rows));
      for (int h = 0; h < cfg.q_heads; ++h) {
        for (int r = 0; r < rows; ++r) h_ord[std::size_t(h) * std::size_t(rows) + r] = r;
      }
      impl_->uploader.upload(dst, h_ord.data(), h_ord.size() * sizeof(std::int32_t), stream);
    };
    upload_identity(d_ord_c.data, seg_cond.total);
    if (cfg_dual) upload_identity(d_ord_u.data, seg_uncond.total);
    const std::vector<std::int32_t> h_smp = attn::hilbert_samples({t_tok, h_tok, w_tok});
    impl_->uploader.upload(d_smp.data, h_smp.data(), h_smp.size() * sizeof(std::int32_t), stream);
    sr_cond.order = d_ord_c.data;
    sr_cond.q_samples = d_smp.data;
    sr_uncond.order = d_ord_u.data;
    sr_uncond.q_samples = d_smp.data;
  }

  impl_->run_pre_adapter(c, in, false, n_vid_main, n_refs, seg_cond, x_cond.data);
  if (cfg_dual) impl_->run_pre_adapter(c, in, true, n_vid_main, n_refs, seg_uncond, x_uncond.data);

  std::size_t res_bytes = 0;
  for (int i = 0; i < impl_->resident_layers; ++i) res_bytes += impl_->layer_bytes[static_cast<std::size_t>(i)];

  std::unique_ptr<Ring> ring;
  if (impl_->resident_layers < cfg.layers) {
    const Pieces stream_pieces = detail::build_stream_pieces(
        impl_->resident_layers, cfg.layers, impl_->slot_bytes, impl_->direct_stream, impl_->direct_copies, impl_->table);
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
      run_layer(c, cfg, lay, base, seg_cond, pos_cond_d.data, impl_->attn_dev, impl_->attn_path, sr_cond, x_cond.data,
                x_next.data);
      if (cfg_dual) {
        run_layer(c, cfg, lay, base, seg_uncond, pos_uncond_d.data, impl_->attn_dev, impl_->attn_path, sr_uncond,
                  x_uncond.data, x_next.data);
      }
      res_off += impl_->layer_bytes[static_cast<std::size_t>(l)];
    } else {
      Ring::Guard g = ring->lease(l - impl_->resident_layers);
      run_layer(c, cfg, lay, g.ptr, seg_cond, pos_cond_d.data, impl_->attn_dev, impl_->attn_path, sr_cond, x_cond.data,
                x_next.data);
      if (cfg_dual) {
        run_layer(c, cfg, lay, g.ptr, seg_uncond, pos_uncond_d.data, impl_->attn_dev, impl_->attn_path, sr_uncond,
                  x_uncond.data, x_next.data);
      }
      g.release();
    }
    if (on_layer) on_layer(l + 1, cfg.layers);
  }

  impl_->run_post_adapter(c, x_cond.data, n_vid_main, seg_cond, in.video_t, in.video_h, in.video_w, out.video_velocity,
                          out.audio_velocity);
  if (cfg_dual) {
    impl_->run_post_adapter(c, x_uncond.data, n_vid_main, seg_uncond, in.video_t, in.video_h, in.video_w,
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
