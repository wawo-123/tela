#include "models/h3/dit_graph.h"
#include "models/h3/dit.h"
#include "models/h3/hessian_h3.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/dit_sampler_internal.h"

#include "core/check.h"
#include "core/duty.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/reuse.h"
#include "models/h3/kernels/dit_embed.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"
#include "nn/norm.h"
#include "plan/cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::model {
namespace {

constexpr int k_inner = heads * head_dim;
constexpr float k_visual_pin = 0.999f;
constexpr float k_audio_pin = 1.f;
constexpr int k_mask_levels = 32;
constexpr std::size_t k_row_mod_threshold = 16;

void add_block_linears(std::vector<lora::Linear>& out, const std::string& prefix) {
  out.push_back({prefix + "attn.qkv_proj", 3 * k_inner, hidden});
  out.push_back({prefix + "attn.out_proj", hidden, k_inner});
  out.push_back({prefix + "mlp.fc1", 2 * ffn, hidden});
  out.push_back({prefix + "mlp.fc2", hidden, ffn});
}

void require_audio_stream(bool available) {
  if (!available)
    throw std::runtime_error("evaluate: image-only checkpoint has no audio stream (pass --frames 1 --audio none)");
}

int tag_of(layout::Kind kind) {
  switch (kind) {
    case layout::Kind::text: return 1;
    case layout::Kind::audio:
    case layout::Kind::cond_audio:
    case layout::Kind::ref_audio: return 2;
    case layout::Kind::video:
    case layout::Kind::cond:
    case layout::Kind::ref_img: return 0;
  }
  throw std::runtime_error("modulation: unknown segment kind");
}

std::vector<float> video_row_timesteps(std::span<const float> mask, int frames, int h, int w, float stream_t,
                                       float sigma, float pin, float diff_threshold) {
  if (frames <= 0 || h <= 0 || w <= 0 || (h % patch) != 0 || (w % patch) != 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t expected = std::size_t(latent_channels) * std::size_t(frames) * std::size_t(h) * std::size_t(w);
  if (mask.size() != expected) throw std::runtime_error("request: video mask shape does not match latent dimensions");

  const int ph = h / patch, pw = w / patch;
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  const std::size_t t_hw = std::size_t(frames) * hw;
  std::vector<float> out(std::size_t(frames) * ph * pw, stream_t);
  for (int t = 0; t < frames; ++t) {
    for (int py = 0; py < ph; ++py) {
      for (int px = 0; px < pw; ++px) {
        float m = 0.f;
        const std::size_t cell = std::size_t(t) * hw + std::size_t(2 * py) * w + std::size_t(2 * px);
        for (int c = 0; c < latent_channels; ++c) {
          const float* p = mask.data() + std::size_t(c) * t_hw + cell;
          m = std::max({m, p[0], p[1], p[w], p[w + 1]});
        }
        m = std::clamp(m, 0.f, 1.f);
        float t_row = stream_t;
        if (diff_threshold >= 0.f) {
          t_row = (m > 1e-6f && m > diff_threshold) ? stream_t : pin;
        } else if (m >= 1.f - 1e-3f) {
          t_row = stream_t;
        } else if (m <= 1e-6f) {
          t_row = pin;
        } else {
          const double q = std::ceil(double(m) * double(k_mask_levels)) / double(k_mask_levels);
          t_row = (q >= 1.0 - 1e-6) ? stream_t : float(std::min(1.0 - q * double(sigma), double(pin)));
        }
        out[(std::size_t(t) * ph + py) * pw + px] = t_row;
      }
    }
  }
  return out;
}

std::vector<float> frame_timesteps(std::span<const float> mask, int frames, std::size_t channels, float stream_t,
                                   float sigma, float pin) {
  if (frames <= 0 || mask.empty()) return {};
  if (std::all_of(mask.begin(), mask.end(), [](float m) { return m >= 1.f - 1e-3f; })) return {};
  const std::size_t denom = channels * std::size_t(frames);
  if (denom == 0 || mask.size() % denom != 0)
    throw std::runtime_error("request: per-row denoise mask levels are not supported");
  const std::size_t spatial = mask.size() / denom;
  const auto label = [&](float m) { return m >= 1.f - 1e-3f ? stream_t : std::min(1.f - m * sigma, pin); };
  std::vector<float> out(std::size_t(frames), stream_t);
  for (int t = 0; t < frames; ++t) {
    const float first = label(mask[std::size_t(t) * spatial]);
    for (std::size_t c = 0; c < channels; ++c) {
      const std::size_t base = (c * std::size_t(frames) + std::size_t(t)) * spatial;
      for (std::size_t s = 0; s < spatial; ++s)
        if (label(mask[base + s]) != first)
          throw std::runtime_error("request: per-row denoise mask levels are not supported");
    }
    out[std::size_t(t)] = first;
  }
  return out;
}

float active_stream_timestep(std::span<const float> per_frame, float stream_t) {
  if (per_frame.empty()) return stream_t;
  for (float t : per_frame)
    if (t == stream_t) return stream_t;
  return per_frame.front();
}

int count_ranges(const Modulation& mod, int rows) {
  return int(std::count_if(mod.ranges.begin(), mod.ranges.end(), [&](const norm::Range& r) { return r.begin < rows; }));
}

bool should_fuse_gate(const gpu::Profile& profile) noexcept {
  return linear::is_quantized(profile.precision.weights);
}

nn::Linear make_linear(const linear::Weight& w, linear::Format format, linear::Path path,
                       std::span<const lora::Factors> branch) noexcept {
  return {.w = w, .format = format, .path = path, .branch = branch, .chunk_rows = 0};
}

nn::Mlp make_mlp(const linear::Weight& fc1, const linear::Weight& fc2, linear::Format format, linear::Path path,
                 std::span<const lora::Factors> fc1_branch, std::span<const lora::Factors> fc2_branch,
                 int fused_chunk_rows) noexcept {
  return {.fc1 = make_linear(fc1, format, path, fc1_branch),
          .fc2 = make_linear(fc2, format, path, fc2_branch),
          .act = nn::Activation::swiglu,
          .chunk_rows = mlp_rows,
          .fused_chunk_rows = fused_chunk_rows};
}

linear::Weight sized_weight(const linear::Weight& w, int rows, int cols) noexcept {
  if (w.rows > 0 && w.cols > 0) return w;
  linear::Weight out = w;
  out.rows = rows;
  out.cols = cols;
  return out;
}

nn::AdaNorm refiner_norm(const __nv_bfloat16* weight, const Buffers& b) noexcept {
  return {.weight = weight, .eps = eps, .shift = b.zeros, .scale = b.zeros, .stride = 0,
          .ranges = b.text_range, .count = 1};
}

struct RefPostCtx {
  const RefLora* ref_lora = nullptr;
  const RefBlock* blk = nullptr;
  const nn::AdaNorm* norm = nullptr;
  const __nv_bfloat16* h = nullptr;
  void* scratch = nullptr;
};

void post_ref_qkv(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate*,
                  nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  r->ref_lora->add_qkv(*r->blk, r->norm->raw(), r->h, row_begin, row_begin + out.rows, out.data, r->scratch, stream,
                       row_begin);
}

void post_ref_out(void* raw, int, nn::Tensor<__nv_bfloat16> out, const nn::Gate* gate,
                  nn::Tensor<const __nv_bfloat16> in, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  if (gate) r->ref_lora->add_out_gate(*r->blk, in.data, 0, in.rows, gate->raw(), r->scratch, stream);
  else r->ref_lora->add_out(*r->blk, in.data, 0, in.rows, out.data, r->scratch, stream);
}

void post_ref_fc1(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate*,
                  nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  r->ref_lora->add_fc1(*r->blk, r->norm->raw(), r->h, row_begin, out.rows, row_begin, row_begin + out.rows, out.data,
                       r->scratch, stream);
}

void post_ref_fc2(void* raw, int row_begin, nn::Tensor<__nv_bfloat16> out, const nn::Gate* gate,
                  nn::Tensor<const __nv_bfloat16> in, linear::Input in_kind, cudaStream_t stream) {
  const auto* r = static_cast<const RefPostCtx*>(raw);
  if (gate)
    r->ref_lora->add_fc2_gate(*r->blk, in.data, row_begin, in.rows, row_begin, row_begin + in.rows, gate->raw(),
                              r->scratch, stream, in_kind);
  else
    r->ref_lora->add_fc2(*r->blk, in.data, row_begin, in.rows, row_begin, row_begin + in.rows, out.data, r->scratch,
                         stream, in_kind);
}

template <class T>
T* shift_ptr(T* ptr, std::intptr_t delta) noexcept {
  return ptr ? reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(ptr) + delta) : nullptr;
}

std::span<const lora::Factors> rebase_branch_span(std::span<const lora::Factors> src, std::uintptr_t old_base,
                                                  std::uintptr_t new_base, std::vector<lora::Factors>& dst) {
  if (src.empty()) return {};
  const std::size_t begin = dst.size();
  for (const lora::Factors& f : src) dst.push_back(lora::rebase(f, old_base, new_base));
  return {dst.data() + begin, src.size()};
}

void run_qkv_chunked_attn(Model& model, const Block& block, const plan::Position& at, const plan::Settings& attention,
                          const attn::Rows& rows, const nn::AdaNorm& norm1, nn::Tensor<__nv_bfloat16> h,
                          const nn::Linear& qkv_lin, const nn::LinearHooks& qkv_hooks, nn::Ctx& ac) {
  const gpu::Precision& precision = model.profile.precision;
  Buffers& b = model.buffers;
  const cudaStream_t stream = ac.stream;
  const int n = rows.active_rows, total_rows = at.layout->rows;
  const int stat_slot = at.block * 2 + b.qkv_cfg_branch;
  float* lagged_k_mean = b.qkv_stats + std::size_t(stat_slot) * attn::chunked::stats_floats_per_slot(heads);
  float* lagged_v_peak = lagged_k_mean + std::size_t(heads) * attn::head_dim;
  const bool has_lagged = b.qkv_stats_valid[stat_slot];
  const int tail_begin = plan::reusable_begin(*at.layout);
  const int G = std::max(1, b.head_groups);
  const int g_heads = heads / G;
  const int g_dim = g_heads * head_dim;
  const bool unaliased = G > 1;
  const bool is_dense = plan::is_dense_step(attention, at);

  __nv_bfloat16* reuse_store =
      rows.reuse == attn::Reuse::store ? model.plan.cache->acquire_store(at.block, stream) : nullptr;
  const __nv_bfloat16* reuse_load =
      rows.reuse == attn::Reuse::load ? model.plan.cache->acquire_load(at.block, stream) : nullptr;

  plan::SparkTables st{};
  std::int32_t *query_perm = nullptr, *key_perm = nullptr;
  plan::ReblockCache* rb_cache = nullptr;
  int warmup = 0, spark_idx = -1;
  bool want_reuse = false;
  if (!is_dense) {
    const void* spark_state = static_cast<const char*>(b.plan_state) + plan::dense_state_bytes(*at.layout, heads);
    st = plan::spark::tables(*at.layout, heads, spark_state);
    const std::size_t perm_stride = round_up(std::size_t(heads) * st.sparse_rows * 4, std::size_t(256));
    query_perm = static_cast<std::int32_t*>(b.plan_scratch);
    key_perm = reinterpret_cast<std::int32_t*>(static_cast<char*>(b.plan_scratch) + perm_stride);
    rb_cache = model.plan.reblock_cache.get();
    if (rb_cache) rb_cache->wait_d2h(stream);
    warmup = plan::warmup_steps(attention, at.steps);
    spark_idx = at.step - warmup;
    want_reuse = rb_cache && at.steps >= warmup + 2 && spark_idx > 0 &&
                 rb_cache->can_reuse(at.block, at.step, st.sparse_rows, heads);
    if (want_reuse) {
      rb_cache->load_async(at.block, at.step, key_perm, stream);
      if (rows.reuse == attn::Reuse::load)
        attn::compact_query_permutation(key_perm, st.order, total_rows, st.sparse_rows, heads, n, query_perm, stream);
      else
        query_perm = key_perm;
    }
  }

  perf::state().qkv_chunk.hit(true);
  std::array<std::vector<lora::Factors>, 3> br_sub;
  const attn::Shape dense_shape = attn::pick_shape(precision.dense, gpu::device(model.profile.facts));
  const auto* dense_order = is_dense ? static_cast<const std::int32_t*>(b.plan_state) : nullptr;
  const auto* dense_inv = is_dense ? (dense_order + std::size_t(heads) * total_rows) : nullptr;

  for (int g = 0; g < G; ++g) {
    const int h0 = g * g_heads, d0 = h0 * head_dim;
    nn::Ctx g_ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream, g == 0 ? ac.tap : nn::Tap{},
                                 g == 0 && ac.record_perf);
    auto attn_ws = g_ac.alloc_ws(b.attn_ws_bytes);
    float* g_k_mean = lagged_k_mean + std::size_t(h0) * attn::head_dim;
    float* g_v_peak = lagged_v_peak + std::size_t(h0) * attn::head_dim;
    float* g_v_next = b.qkv_v_peak_next + std::size_t(h0) * attn::head_dim;
    __nv_bfloat16* g_out = b.attn + std::size_t(h0) * attn::head_dim;

    std::array<nn::Linear, 3> qkv_sub{};
    if (G > 1) {
      for (int p = 0; p < 3; ++p) {
        const int row0 = p * k_inner + d0;
        if (qkv_lin.has_branch() && !lora::try_slice_factors(qkv_lin.branch, row0, g_dim, br_sub[p]))
          throw std::logic_error("run_qkv_chunked_attn: unslicable branch factor with head_groups > 1");
        qkv_sub[p] = make_linear(linear::slice_rows(qkv_lin.w, precision.weights, row0, g_dim),
                                 precision.weights, precision.linear, br_sub[p]);
      }
    }

    auto feed_chunks = [&](auto&& consume_chunk, auto&& consume_tail) {
      perf::Range nvtx_lin("linear");
      for (int r0 = 0; r0 < n; r0 += b.qkv_chunk) {
        auto cs = g_ac.scope();
        const int len = std::min(b.qkv_chunk, n - r0);
        attn::chunked::QkvChunkView view{};
        if (G == 1) {
          auto qkv = g_ac.alloc<__nv_bfloat16>(len, 3 * k_inner);
          qkv_lin.forward_slice(g_ac, norm1, h, r0, len, qkv, qkv_hooks);
          view = attn::chunked::QkvChunkView::interleaved(qkv.data, heads);
        } else {
          const nn::CodedTensor xq = qkv_lin.quantize_norm(g_ac, norm1, h, r0, len, qkv_hooks.tap_slot);
          std::array<nn::Tensor<__nv_bfloat16>, 3> parts;
          for (int p = 0; p < 3; ++p) {
            parts[p] = g_ac.alloc<__nv_bfloat16>(len, g_dim);
            qkv_sub[p].forward_coded(g_ac, xq, parts[p]);
          }
          view = attn::chunked::QkvChunkView::planar(parts[0].data, parts[1].data, parts[2].data, g_heads);
        }
        if (reuse_store)
          attn::chunked::extract_reuse_kv_chunk(view, block.k_norm, b.rope, eps, r0, len, tail_begin, total_rows,
                                                g_heads, reuse_store, stream, heads, h0);
        consume_chunk(view, r0, len);
      }
      if (reuse_load) consume_tail(reuse_load);
    };

    if (is_dense) {
      const attn::chunked::DenseCtx dctx = attn::chunked::dense_begin(
          precision.dense, total_rows, n, g_heads, has_lagged, attn_ws.data,
          dense_order + std::size_t(h0) * total_rows, dense_inv + std::size_t(h0) * total_rows, block.q_norm,
          block.k_norm, b.rope, eps, b.attn, g_k_mean, g_v_peak, g_v_next, stream, unaliased, heads, h0);
      feed_chunks([&](const attn::chunked::QkvChunkView& qkv, int r0, int len) {
                    attn::chunked::dense_consume_chunk(dctx, qkv, r0, len, stream);
                  },
                  [&](const __nv_bfloat16* tail) { attn::chunked::dense_consume_reuse_tail(dctx, tail, stream); });
      perf::Range nvtx_attn("attention");
      attn::chunked::dense_finish_and_run(dctx, dense_shape, g_out, stream, heads);
    } else {
      std::int32_t* g_key_perm = key_perm + std::size_t(h0) * st.sparse_rows;
      std::int32_t* g_query_perm =
          (want_reuse && rows.reuse != attn::Reuse::load) ? g_key_perm : (query_perm + std::size_t(h0) * st.sparse_rows);
      attn::chunked::SparkCtx sctx = attn::chunked::spark_begin(
          precision.sparse, total_rows, n, g_heads, st.sparse_rows, attention.topk, want_reuse, has_lagged,
          attn_ws.data, b.attn, st.order + std::size_t(h0) * total_rows, st.q_samples, st.sample_slot,
          st.sample_count, g_query_perm, g_key_perm, block.q_norm, block.k_norm, b.rope, eps, g_k_mean, g_v_peak,
          g_v_next, stream, unaliased, heads, h0);
      feed_chunks([&](const attn::chunked::QkvChunkView& qkv, int r0, int len) {
                    attn::chunked::spark_consume_chunk(sctx, qkv, r0, len, stream);
                  },
                  [&](const __nv_bfloat16* tail) { attn::chunked::spark_consume_reuse_tail(sctx, tail, stream); });
      perf::Range nvtx_attn("attention");
      if (!want_reuse) {
        attn::chunked::spark_even_reblock(sctx, stream);
        if (rows.reuse == attn::Reuse::load)
          attn::compact_query_permutation(g_key_perm, st.order + std::size_t(h0) * total_rows, total_rows,
                                          st.sparse_rows, g_heads, n, g_query_perm, stream);
        else
          sctx.query_perm = g_key_perm;
      }
      attn::chunked::spark_finish_and_run(sctx, g_out, stream, heads);
    }
  }

  if (reuse_store) model.plan.cache->commit_store(at.block, stream);
  if (reuse_load)
    model.plan.cache->release_load(at.block, stream, at.block + 1 < plan::reuse_blocks_for_step(attention, at));
  if (!is_dense && rb_cache) {
    if (!want_reuse && at.steps >= warmup + 2 && spark_idx >= 0 && at.step + 1 < at.steps)
      rb_cache->store_async(at.block, at.step, key_perm, stream);
    rb_cache->wait_d2h(stream);
  }
  b.qkv_stats_valid[stat_slot] = true;
}

void run_full_attn(Model& model, const Block& block, const plan::Position& at, const plan::Settings& attention,
                   const attn::Rows& rows, const nn::AdaNorm& norm1, nn::Tensor<__nv_bfloat16> h,
                   const nn::Linear& qkv_lin, const nn::LinearHooks& qkv_hooks, nn::Ctx& ac) {
  const gpu::Precision& precision = model.profile.precision;
  const Buffers& b = model.buffers;
  const cudaStream_t stream = ac.stream;
  perf::state().qkv_chunk.hit(false, b.qkv_chunk <= 0 ? "rows<=32k" : "bf16", false);

  auto qkv_full = ac.alloc<__nv_bfloat16>(at.layout->rows, 3 * k_inner);
  {
    perf::Range nvtx_lin("linear");
    qkv_lin.forward_slice(ac, norm1, h, 0, rows.active_rows, qkv_full.slice(0, rows.active_rows), qkv_hooks);
  }
  auto attn_ws = ac.alloc_ws(b.attn_ws_bytes);
  attn::Args args{.qkv = qkv_full.data, .q_norm = block.q_norm, .k_norm = block.k_norm, .rope = b.rope, .eps = eps,
                  .rows = at.layout->rows, .heads = heads, .device = gpu::device(model.profile.facts),
                  .path = precision.dense, .workspace = attn_ws.data, .workspace_bytes = attn_ws.bytes, .out = b.attn};
  perf::Range nvtx_attn("attention");
  const attn::Plan plan = plan::make(attention, at, rows, args, model.plan, b.plan_state, b.plan_scratch, stream);
  if (plan.keys != attn::Keys::all) args.path = precision.sparse;
  attn::attend(args, plan, stream);
  plan::finish(attention, at, plan, model.plan, b.plan_state, b.attn, stream);
}

void embed_layout_inputs(const Weights& w, const Buffers& b, const Request& request, float sigma, const float* x_in,
                         cudaStream_t stream) {
  const bool drop_kf = request.use_no_kf_layout(sigma);
  const layout::Layout& layout = drop_kf ? request.layout_no_kf : request.layout;
  const float* x_audio = x_in + b.latents.video_floats;
  const float sigma_v = std::max(sigma, 1e-6f);
  const float carry =
      request.audio_scale == 1.f ? 1.f : shift_sigma(sigma_v, request.shift_video, request.shift_audio) / sigma_v;
  embed::patchify(x_in, request.video_t, request.video_h, request.video_w, b.video_rows, stream);
  if (request.audio_t > 0) embed::pack_audio(x_audio, request.audio_t, carry, b.audio_rows, stream);

  int cond_video = drop_kf ? request.cond_video_no_kf_rows : 0, cond_audio = 0;
  for (const layout::Segment& segment : layout.segments) {
    const int n = segment.end - segment.begin;
    __nv_bfloat16* to = b.h + std::size_t(layout.engine_row[segment.begin]) * hidden;
    switch (segment.kind) {
      case layout::Kind::text:
        CUDA_CHECK(cudaMemcpyAsync(to, b.text, std::size_t(n) * hidden * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   stream));
        break;
      case layout::Kind::cond:
      case layout::Kind::ref_img:
        embed::project(b.cond_video + std::size_t(cond_video) * video_in, n, video_in, w.io.video_patch,
                       w.io.video_patch_bias, to, stream);
        cond_video += n;
        break;
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio:
        require_audio_stream(w.io.audio_patch != nullptr);
        embed::project(b.cond_audio + std::size_t(cond_audio) * audio_in, n, audio_in, w.io.audio_patch,
                       w.io.audio_patch_bias, to, stream);
        cond_audio += n;
        break;
      case layout::Kind::audio:
        require_audio_stream(w.io.audio_patch != nullptr);
        embed::project(b.audio_rows, n, audio_in, w.io.audio_patch, w.io.audio_patch_bias, to, stream);
        break;
      case layout::Kind::video:
        embed::project(b.video_rows, n, video_in, w.io.video_patch, w.io.video_patch_bias, to, stream);
        break;
    }
  }
}

void run_block_impl(Model& model, const Block& block_in, const plan::Position& at, const Modulation& mod,
                    const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
                    const layout::Layout* h3_layout, Ring* linear_ring, int linear_p_base);

void run_dit_blocks_eager(Model& model, const Request& request, int step, const Modulation& mod,
                          const plan::Settings& attention, bool allow_block_progress, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  const layout::Layout& layout = request.active_layout(request.sigmas[step]);
  const int steps = int(request.sigmas.size()) - 1;
  std::optional<Ring> ring;
  const bool linear_2slot = b.ring_mode == RingMode::linear_2slot;
  const std::size_t pieces_per_block = linear_2slot ? 4 : 1;
  if (model.resident_blocks < block_count) {
    const std::size_t expected_pieces = std::size_t(block_count - model.resident_blocks) * pieces_per_block;
    if (b.stream_ring == nullptr || model.stream_pieces.copies.size() != expected_pieces)
      throw std::logic_error("evaluate: stream_ring or stream_pieces not prepared for streamed blocks");
    PinnedUploader* ring_up = model.heap.stream_uploader() ? model.heap.stream_uploader() : model.branch_heap.stream_uploader();
    ring.emplace(model.stream_pieces, 2, static_cast<std::byte*>(b.stream_ring), stream, ring_up);
    ring->prefetch();
  }
  gpu::PaceWindow pace_window;
  for (int block = 0; block < block_count; ++block) {
    const plan::Position at{.step = step, .steps = steps, .block = block, .blocks = block_count, .layout = &layout.plan};
    if (block < model.resident_blocks) {
      run_block(model, w.blocks[block], at, mod, attention, b.h, stream, &layout);
    } else if (linear_2slot) {
      const int p_base = (block - model.resident_blocks) * 4;
      run_block_impl(model, w.blocks[block], at, mod, attention, b.h, stream, &layout, &*ring, p_base);
    } else {
      auto guard = ring->lease(block - model.resident_blocks);
      Block local =
          rebase_block(w.blocks[block], model.heap.base_address() + w.block_offset[block], std::uintptr_t(guard.ptr));
      if (b.branch_streamed && w.branch_block_bytes[block] > 0) {
        model.branch_rebase_buf.clear();
        const std::uintptr_t br_old = model.branch_heap.base_address() + w.branch_block_offset[block];
        const std::uintptr_t br_new = std::uintptr_t(guard.ptr) + round_up(w.block_bytes[block], std::size_t(256));
        for (int j = 0; j < 4; ++j)
          local.branch[j] = rebase_branch_span(w.blocks[block].branch[j], br_old, br_new, model.branch_rebase_buf);
      }
      run_block(model, local, at, mod, attention, b.h, stream, &layout);
    }
    gpu::pace(stream);
    if (allow_block_progress && model.progress && model.progress->on_block &&
        (((block + 1) % 5 == 0) || block + 1 == block_count)) {
      model.progress->on_block(model.progress->ctx, step, steps, block + 1, block_count, stream);
    }
  }
}

void run_dit_blocks(Model& model, const Request& request, int step, const Modulation& mod,
                    const plan::Settings& attention, cudaStream_t stream) {
  struct EagerCtx {
    Model* model;
    const Request* request;
    int step;
    const Modulation* mod;
    const plan::Settings* attention;
    cudaStream_t stream;
  };
  EagerCtx ctx{&model, &request, step, &mod, &attention, stream};
  dispatch_dit_blocks(
      model, request, step, int(request.sigmas.size()) - 1, attention, stream,
      [](void* raw, bool allow_block_progress) {
        auto* c = static_cast<EagerCtx*>(raw);
        run_dit_blocks_eager(*c->model, *c->request, c->step, *c->mod, *c->attention, allow_block_progress, c->stream);
      },
      &ctx);
}

void capture_head_outputs(const Weights& w, const Buffers& b, const Request& request, int step, float sigma,
                          const Modulation& mod, const float* x_in, float* denoised, const DwdCapture* capture,
                          cudaStream_t stream) {
  const layout::Layout& layout = request.active_layout(sigma);
  const auto video = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::video; });
  const float* curve = b.curve + std::size_t(step) * b.timesteps * curve_dim;
  if (capture != nullptr) {
    const int v_rows = video->end - video->begin;
    const __nv_bfloat16* vh = b.h + std::size_t(layout.engine_row[video->begin]) * hidden;
    if (capture->video_h)
      CUDA_CHECK(cudaMemcpyAsync(capture->video_h, vh, std::size_t(v_rows) * hidden * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    if (capture->t_emb)
      CUDA_CHECK(cudaMemcpyAsync(capture->t_emb, curve + std::size_t(mod.video_t) * curve_dim,
                                 std::size_t(curve_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  norm::project_adaln(curve, int(mod.timesteps.size()), w.io.head_adaln, w.io.head_adaln_bias, 2 * hidden, b.head_adaln,
                      stream);
  const float sigma_next = request.sigmas[std::min(step + 1, int(request.sigmas.size()) - 1)];
  const int v_rows = video->end - video->begin;
  const bool per_row_head = (b.video_head_t != nullptr && b.video_head_stride == v_rows);
  const float* shift = per_row_head ? b.head_adaln : (b.head_adaln + std::size_t(mod.video_t) * 2 * hidden);
  const std::int32_t* head_row_t = per_row_head ? (b.video_head_t + std::size_t(step) * b.video_head_stride) : nullptr;
  const StepInterval v_iv{sigma, sigma_next, request.shift_video, request.shift_video};
  const HeadView vh = select_head(w.head, false, v_iv, b.head_scratch, stream);
  embed::run_head(b.h + std::size_t(layout.engine_row[video->begin]) * hidden, v_rows, w.head_norm,
                  eps, shift, shift + hidden, vh.weight, vh.bias, video_in, b.head_rows, stream, head_row_t);
  const float* vel_mask = (!request.diff_diffusion && b.latents.mask != nullptr && !request.mask_video.empty())
                              ? b.latents.mask
                              : nullptr;
  embed::denoise(b.head_rows, request.video_t, request.video_h, request.video_w, x_in, sigma, denoised, stream, vel_mask);
  if (request.audio_t <= 0) return;

  const float* x_audio = x_in + b.latents.video_floats;
  const bool audio_forced = !request.mask_audio.empty() &&
                            std::all_of(request.mask_audio.begin(), request.mask_audio.end(), [](float m) { return m == 0.f; });
  if (audio_forced) {
    CUDA_CHECK(cudaMemcpyAsync(denoised + b.latents.video_floats, x_audio,
                               (b.latents.floats - b.latents.video_floats) * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    return;
  }
  const auto audio = std::find_if(layout.segments.begin(), layout.segments.end(),
                                  [](const layout::Segment& segment) { return segment.kind == layout::Kind::audio; });
  const float* ashift = b.head_adaln + std::size_t(mod.audio_t) * 2 * hidden;
  const float audio_shift_to = request.audio_scale == 1.f ? request.shift_video : request.shift_audio;
  const StepInterval a_iv{sigma, sigma_next, request.shift_video, audio_shift_to};
  const HeadView ah = select_head(w.head, true, a_iv, b.head_scratch, stream);
  embed::run_head(b.h + std::size_t(layout.engine_row[audio->begin]) * hidden, audio->end - audio->begin, w.head_norm,
                  eps, ashift, ashift + hidden, ah.weight, ah.bias, audio_in, b.head_rows, stream);
  const float sigma_v = std::max(sigma, 1e-6f);
  const float sigma_a =
      request.audio_scale == 1.f ? sigma_v : shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  embed::denoise_audio(b.head_rows, request.audio_t, x_audio, sigma, sigma_a, request.audio_scale,
                       denoised + b.latents.video_floats, stream);
}

}

namespace detail {

DitScratchBytes measure_dit_scratch(const Model& model, int rows, int text, int ref_rows,
                                    const plan::Settings& attention, int max_sparse_rows,
                                    const H3Mode& mode) {
  const gpu::Precision& precision = model.profile.precision;
  const linear::Format format = precision.weights;
  const linear::Path lin_path = precision.linear;
  const bool fused_quant = linear::is_quantized(format);
  const bool fuse_gate = should_fuse_gate(model.profile);

  DitScratchBytes out;
  out.needs_full_y = !fuse_gate;
  out.qkv_chunk = fused_quant ? mode.qkv_chunk : 0;
  out.head_groups = (out.qkv_chunk > 0 && fused_quant) ? std::max(1, mode.head_groups) : 1;
  out.swiglu_chunk = fused_quant ? std::min(rows, model.profile.facts.l2 >= (32ull << 20) ? 6144 : 8192)
                                 : std::min(mlp_rows, rows);
  if (out.qkv_chunk > 0) out.swiglu_chunk = std::min(out.swiglu_chunk, out.qkv_chunk);

  const int g_heads = heads / out.head_groups;
  const bool unaliased = out.head_groups > 1;
  if (out.qkv_chunk > 0) {
    out.attn_ws = attn::chunked::dense_workspace_bytes(precision.dense, rows, g_heads, unaliased);
    if (attention.variant == plan::Variant::spark)
      out.attn_ws =
          std::max(out.attn_ws, attn::chunked::spark_workspace_bytes(rows, max_sparse_rows, g_heads, unaliased));
  } else {
    out.attn_ws = attn::workspace_bytes(precision.dense, rows, heads);
    if (attention.variant == plan::Variant::spark)
      out.attn_ws = std::max(out.attn_ws, attn::workspace_bytes(precision.sparse, rows, heads, 0, 0, attn::Keys::routed));
  }
  out.attn_ws = round_up(out.attn_ws, std::size_t(256));

  static constexpr __nv_bfloat16 k_dummy_bf16{};
  static constexpr float k_dummy_f32 = 0.f;
  static constexpr norm::Range k_dummy_range{0, 1, 0};
  const auto dummy_tap = +[](void*, int, const __nv_bfloat16*, int, int, cudaStream_t) {};
  const auto dummy_post = +[](void*, int, nn::Tensor<__nv_bfloat16>, const nn::Gate*,
                              nn::Tensor<const __nv_bfloat16>, linear::Input, cudaStream_t) {};

  const nn::AdaNorm ada{.weight = &k_dummy_bf16, .eps = eps, .shift = &k_dummy_f32, .scale = &k_dummy_f32,
                        .stride = 6 * hidden, .ranges = &k_dummy_range, .count = 1};
  const nn::Tensor<__nv_bfloat16> h_text{nullptr, text, hidden}, attn_text{nullptr, text, k_inner};
  const nn::Tensor<__nv_bfloat16> h_full{nullptr, rows, hidden}, attn_full{nullptr, rows, k_inner};
  const nn::Gate gate = nn::Gate::ranged(h_full, &k_dummy_f32, 6 * hidden, &k_dummy_range, 1);
  const Weights& w = model.weights;

  nn::Ctx ref_ac = nn::Ctx::measure(), ref_oc = nn::Ctx::measure(), ref_mc = nn::Ctx::measure();
  auto scoped = [](nn::Ctx& c, auto&& fn) { auto s = c.scope(); fn(); };

  if (text > 0) {
    const std::size_t ref_attn_ws = round_up(attn::workspace_bytes(precision.dense, text, heads), std::size_t(256));
    scoped(ref_ac, [&] {
      make_linear(sized_weight(w.condition, hidden, text_dim), linear::Format::bf16, lin_path, w.condition_branch)
          .forward(ref_ac, {nullptr, text, text_dim}, h_text);
    });
    for (const RefinerBlock& rb : w.refiner) {
      const linear::Weight fc1 = sized_weight(rb.fc1, 2 * ffn, hidden), fc2 = sized_weight(rb.fc2, hidden, ffn);
      scoped(ref_ac, [&] {
        auto qkv = ref_ac.alloc<__nv_bfloat16>(text, 3 * k_inner);
        make_linear(sized_weight(rb.qkv, 3 * k_inner, hidden), linear::Format::bf16, lin_path, rb.branch[0])
            .forward(ref_ac, ada, h_text, qkv);
        ref_ac.alloc_ws(ref_attn_ws);
      });
      scoped(ref_oc, [&] {
        make_linear(sized_weight(rb.out, hidden, k_inner), linear::Format::bf16, lin_path, rb.branch[1])
            .forward(ref_oc, attn_text, h_text);
      });
      scoped(ref_mc, [&] { make_mlp(fc1, fc2, linear::Format::bf16, lin_path, rb.branch[2], rb.branch[3], 0).forward(ref_mc, ada, h_text, h_text); });
      if (model.refiner_pinned != nullptr) {
        scoped(ref_mc, [&] {
          const int n = std::min(mlp_rows, text);
          auto fc1_buf = ref_mc.alloc<__nv_bfloat16>(n, 2 * ffn);
          make_linear(fc1, linear::Format::bf16, lin_path, rb.branch[2]).forward_slice(ref_mc, ada, h_text, 0, n, fc1_buf);
          const nn::Linear fc2_lin = make_linear(fc2, linear::Format::bf16, lin_path, rb.branch[3]);
          fc2_lin.forward_coded(ref_mc, fc2_lin.quantize(ref_mc, fc1_buf, linear::Input::swiglu), {nullptr, n, hidden});
        });
      }
    }
  }

  const nn::Tap dit_tap = model.hessian_capture ? nn::Tap{dummy_tap, nullptr, 0} : nn::Tap{};
  nn::Ctx ac = nn::Ctx::measure(dit_tap), oc = nn::Ctx::measure(dit_tap), mc = nn::Ctx::measure(dit_tap);
  for (int i = 0; rows > 0 && i < block_count; ++i) {
    const Block& blk = w.blocks[i];
    scoped(ac, [&] {
      const nn::Linear qkv_lin = make_linear(sized_weight(blk.qkv, 3 * k_inner, hidden), format, lin_path, blk.branch[0]);
      if (out.qkv_chunk > 0) {
        ac.alloc_ws(out.attn_ws);
        const int len = std::min(out.qkv_chunk, rows);
        if (out.head_groups == 1) {
          qkv_lin.forward_slice(ac, ada, h_full, 0, len, ac.alloc<__nv_bfloat16>(len, 3 * k_inner));
        } else {
          const int g_dim = g_heads * head_dim;
          const nn::CodedTensor xq = qkv_lin.quantize_norm(ac, ada, h_full, 0, len);
          auto q_g = ac.alloc<__nv_bfloat16>(len, g_dim);
          auto k_g = ac.alloc<__nv_bfloat16>(len, g_dim);
          auto v_g = ac.alloc<__nv_bfloat16>(len, g_dim);
          std::vector<lora::Factors> br_s;
          for (int p_idx = 0; p_idx < 3; ++p_idx) {
            (void)lora::try_slice_factors(blk.branch[0], p_idx * k_inner, g_dim, br_s);
            const nn::Linear sub =
                make_linear(linear::slice_rows(qkv_lin.w, format, p_idx * k_inner, g_dim), format, lin_path, br_s);
            sub.forward_coded(ac, xq, p_idx == 0 ? q_g : (p_idx == 1 ? k_g : v_g));
          }
        }
      } else {
        qkv_lin.forward(ac, ada, h_full, ac.alloc<__nv_bfloat16>(rows, 3 * k_inner));
        ac.alloc_ws(out.attn_ws);
      }
    });
    scoped(oc, [&] {
      nn::Linear out_lin = make_linear(sized_weight(blk.out, hidden, k_inner), format, lin_path, blk.branch[1]);
      out_lin.chunk_rows = out.qkv_chunk;
      if (fuse_gate) out_lin.add_to(oc, attn_full, gate);
      else out_lin.forward(oc, attn_full, h_full);
    });
    const nn::Mlp mlp = make_mlp(sized_weight(blk.fc1, 2 * ffn, hidden), sized_weight(blk.fc2, hidden, ffn), format,
                                 lin_path, blk.branch[2], blk.branch[3], out.swiglu_chunk);
    auto measure_mlp = [&](const nn::MlpHooks& hooks) {
      scoped(mc, [&] {
        if (fuse_gate) mlp.add_to(mc, ada, gate, hooks);
        else mlp.forward(mc, ada, h_full, h_full, hooks);
      });
    };
    measure_mlp(nn::MlpHooks{.tap_fc1_slot = 2});
    if (model.ref_lora != nullptr && ref_rows > 0) {
      const bool has_fc1 = model.ref_lora->has_fc1(i);
      const bool has_fc2 = model.ref_lora->has_fc2(i);
      if (has_fc1 || has_fc2) {
        measure_mlp(nn::MlpHooks{.tap_fc1_slot = 2,
                                 .post_fc1_pre_act = has_fc1 ? dummy_post : nullptr,
                                 .post_fc2 = has_fc2 ? dummy_post : nullptr,
                                 .post_begin = 0,
                                 .post_end = rows});
      }
    }
  }

  const std::size_t ref_ctx = std::max({ref_ac.total_bytes(), ref_oc.total_bytes(), ref_mc.total_bytes(), std::size_t(256)});
  if (text > 0) {
    Bump rm = Bump::measure();
    rm.alloc<__nv_bfloat16>(std::size_t(text) * hidden, 256);
    rm.alloc<__nv_bfloat16>(std::size_t(text) * k_inner, 256);
    rm.alloc<__nv_bfloat16>(std::size_t(text) * hidden, 256);
    rm.alloc<std::byte>(ref_ctx, 256);
    out.refiner_work = round_up(rm.bytes(), std::size_t(256));
  }
  out.attn_scratch = std::max(model.refiner_pinned ? std::size_t(0) : ref_ac.total_bytes(), ac.total_bytes());
  out.out_scratch = std::max(model.refiner_pinned ? std::size_t(0) : ref_oc.total_bytes(), oc.total_bytes());
  out.mlp_scratch = std::max(model.refiner_pinned ? std::size_t(0) : ref_mc.total_bytes(), mc.total_bytes());
  return out;
}

}

H3Linears linears_for(bool has_audio, int pdd_steps, int pdd_audio_steps) {
  H3Linears h{};
  h.all.reserve(264);
  h.block_gemms_begin = 0;
  for (int block = 0; block < block_count; ++block)
    add_block_linears(h.all, "diffusion_model.blocks." + std::to_string(block) + ".");
  h.block_gemms_count = h.all.size() - h.block_gemms_begin;

  h.block_adalns_begin = h.all.size();
  for (int block = 0; block < block_count; ++block) {
    h.all.push_back({"diffusion_model.blocks." + std::to_string(block) + ".adaln_proj.linear",
                     6 * modalities * hidden, curve_dim, 0, lora::BranchKind::shadow_fold, true});
  }
  h.block_adalns_count = h.all.size() - h.block_adalns_begin;

  h.refiner_gemms_begin = h.all.size();
  for (int block = 0; block < refiner_block_count; ++block)
    add_block_linears(h.all, "diffusion_model.token_refiner.blocks." + std::to_string(block) + ".");
  h.refiner_gemms_count = h.all.size() - h.refiner_gemms_begin;

  h.condition_idx = h.all.size();
  h.all.push_back({"diffusion_model.condition_proj", hidden, text_dim, 0, lora::BranchKind::kernel, true});

  h.head_io_begin = h.all.size();
  h.all.push_back({"diffusion_model.video_patch_proj", hidden, video_in, 0, lora::BranchKind::shadow_fold, true});
  if (has_audio)
    h.all.push_back({"diffusion_model.audio_patch_proj", hidden, audio_in, 0, lora::BranchKind::shadow_fold, true});
  h.all.push_back({"diffusion_model.final_layer.adaln_proj.linear", 2 * hidden, curve_dim, 0,
                   lora::BranchKind::shadow_fold, true});
  const int v_steps = std::max(1, pdd_steps);
  h.all.push_back({"diffusion_model.final_layer.video_out", v_steps * video_in, hidden, video_in,
                   lora::BranchKind::shadow_fold, true});
  if (has_audio) {
    const int a_steps = std::max(1, pdd_audio_steps);
    h.all.push_back({"diffusion_model.final_layer.audio_out", a_steps * audio_in, hidden, audio_in,
                     lora::BranchKind::shadow_fold, true});
  }
  h.head_io_count = h.all.size() - h.head_io_begin;
  return h;
}

H3Linears linears_for(const Safetensors& ckpt) {
  bool has_audio = true;
  const PddConfig pdd = probe_checkpoint_pdd(ckpt, has_audio);
  return linears_for(has_audio, pdd.steps, has_audio ? pdd.audio_steps : 1);
}

H3Linears linears_for(const Weights& w) {
  return linears_for(w.has_audio, w.head.pdd_steps, w.has_audio ? w.head.pdd_audio_steps : 1);
}

std::vector<lora::Linear> linears() { return linears_for().all; }

std::vector<hessian::LayerSpec> default_dit_layers(int blocks) {
  static constexpr std::pair<const char*, int> k_kinds[4] = {
      {"attn.qkv_proj", hidden},
      {"attn.out_proj", k_inner},
      {"mlp.fc1", hidden},
      {"mlp.fc2", ffn},
  };
  std::vector<hessian::LayerSpec> out;
  out.reserve(std::size_t(blocks) * 4);
  for (int b = 0; b < blocks; ++b)
    for (const auto& [suf, dim] : k_kinds)
      out.push_back(hessian::LayerSpec{.name = "blocks." + std::to_string(b) + "." + suf, .block = b, .dim = dim});
  return out;
}

float diff_threshold_for_step(const Request& request, int step, bool for_output) noexcept {
  if (!request.diff_diffusion || request.sigmas.size() < 2 || !(request.sigmas.front() > 0.f)) return -1.f;
  const int steps = int(request.sigmas.size()) - 1;
  if (step < 0 || step >= steps) return -1.f;
  const float sigma_next = request.sigmas[std::size_t(step + 1)];
  if (for_output && (step + 1 >= steps || sigma_next <= 0.f)) return -1.f;
  return std::clamp(sigma_next / request.sigmas.front(), 0.f, 1.f);
}

Modulation assign_modulation(const Request& request, float sigma, float diff_threshold) {
  const float sigma_v = std::max(sigma, 1e-6f);
  const float t_v = 1.f - sigma_v;
  const float t_a = 1.f - shift_sigma(sigma_v, request.shift_video, request.shift_audio);
  const std::vector<float> video_rows_t =
      video_row_timesteps(request.mask_video, request.video_t, request.video_h, request.video_w, t_v, sigma_v,
                          std::max(t_v, k_visual_pin), diff_threshold);
  const std::vector<float> audio_frames_t =
      frame_timesteps(request.mask_audio, request.audio_t, std::size_t(audio_in) * audio_streams, t_a, 1.f - t_a,
                      std::max(t_a, k_audio_pin));
  const float video = active_stream_timestep(video_rows_t, t_v);
  const float audio = active_stream_timestep(audio_frames_t, t_a);

  const auto timestep_of = [&](layout::Kind kind) {
    switch (kind) {
      case layout::Kind::text: return t_v;
      case layout::Kind::video: return video;
      case layout::Kind::audio: return audio;
      case layout::Kind::cond:
      case layout::Kind::ref_img: return std::max(t_v, request.visual_aug);
      case layout::Kind::cond_audio:
      case layout::Kind::ref_audio: return std::max(t_a, request.audio_aug);
    }
    throw std::runtime_error("modulation: unknown segment kind");
  };

  const layout::Layout& layout = request.active_layout(sigma);
  Modulation mod;
  mod.timesteps = {t_v, t_a};
  for (const layout::Segment& segment : layout.segments) mod.timesteps.push_back(timestep_of(segment.kind));
  mod.timesteps.insert(mod.timesteps.end(), video_rows_t.begin(), video_rows_t.end());
  mod.timesteps.insert(mod.timesteps.end(), audio_frames_t.begin(), audio_frames_t.end());
  std::sort(mod.timesteps.begin(), mod.timesteps.end());
  mod.timesteps.erase(std::unique(mod.timesteps.begin(), mod.timesteps.end()), mod.timesteps.end());
  const auto row_of = [&](float timestep) {
    return int(std::lower_bound(mod.timesteps.begin(), mod.timesteps.end(), timestep) - mod.timesteps.begin());
  };
  mod.video_t = row_of(video);
  mod.audio_t = row_of(audio);

  auto emit_frame_runs = [&](int first, int total_rows, std::span<const float> per_frame, int tag) {
    const int frames = int(per_frame.size()), rows_per_frame = total_rows / frames;
    for (int f = 0, run = 0; f < frames; ++f) {
      if (f + 1 == frames || per_frame[f + 1] != per_frame[run]) {
        mod.ranges.push_back({first + run * rows_per_frame, first + (f + 1) * rows_per_frame,
                              row_of(per_frame[run]) * modalities + tag});
        run = f + 1;
      }
    }
  };
  auto emit_row_runs = [&](int first, std::span<const float> per_row, int tag) {
    const int n = int(per_row.size());
    for (int r = 0, run = 0; r < n; ++r) {
      if (r + 1 == n || per_row[r + 1] != per_row[run]) {
        mod.ranges.push_back({first + run, first + r + 1, row_of(per_row[run]) * modalities + tag});
        run = r + 1;
      }
    }
  };
  for (const layout::Segment& segment : layout.segments) {
    const int first = layout.engine_row[segment.begin], count = segment.end - segment.begin;
    if (segment.kind == layout::Kind::video && !video_rows_t.empty()) {
      emit_row_runs(first, video_rows_t, tag_of(segment.kind));
      const bool uniform = std::all_of(video_rows_t.begin(), video_rows_t.end(),
                                       [&](float v) { return v == video_rows_t.front(); });
      if (!uniform) {
        mod.video_head_t.resize(video_rows_t.size());
        for (std::size_t i = 0; i < video_rows_t.size(); ++i) mod.video_head_t[i] = row_of(video_rows_t[i]);
      }
      continue;
    }
    if (segment.kind == layout::Kind::audio && !audio_frames_t.empty()) {
      const bool uniform = std::all_of(audio_frames_t.begin(), audio_frames_t.end(),
                                       [&](float v) { return v == audio_frames_t.front(); });
      if (uniform) {
        mod.ranges.push_back({first, first + count, row_of(audio_frames_t.front()) * modalities + tag_of(segment.kind)});
        continue;
      }
      const int frames = int(audio_frames_t.size());
      const int streams = (frames > 0 && count % frames == 0) ? (count / frames) : 1;
      for (int s = 0; s < streams; ++s) emit_frame_runs(first + s * frames, frames, audio_frames_t, tag_of(segment.kind));
      continue;
    }
    const int base = row_of(timestep_of(segment.kind)) * modalities;
    if (segment.kind != layout::Kind::text) {
      mod.ranges.push_back({first, first + count, base + tag_of(segment.kind)});
      continue;
    }
    for (int row = 0, run = 0; row < count; ++row)
      if (row + 1 == count || layout.tags[row + 1] != layout.tags[run]) {
        mod.ranges.push_back({first + run, first + row + 1, base + layout.tags[run]});
        run = row + 1;
      }
  }
  std::sort(mod.ranges.begin(), mod.ranges.end(), [](const norm::Range& a, const norm::Range& b) { return a.begin < b.begin; });
  mod.row_mod.assign(std::size_t(layout.rows), 0);
  for (const norm::Range& rng : mod.ranges) {
    const int lo = std::max(0, rng.begin), hi = std::min(layout.rows, rng.end);
    for (int r = lo; r < hi; ++r) mod.row_mod[std::size_t(r)] = rng.mod;
  }
  mod.use_row_mod = mod.ranges.size() > k_row_mod_threshold;
  return mod;
}

linear::Weight rebase_linear(linear::Weight w, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  w.codes = shift_ptr(w.codes, d); w.scale = shift_ptr(w.scale, d); w.bias = shift_ptr(w.bias, d);
  w.w_scale = shift_ptr(w.w_scale, d); w.block_scale = shift_ptr(w.block_scale, d);
  w.lora_up = shift_ptr(w.lora_up, d); w.lora_down = shift_ptr(w.lora_down, d);
  w.smooth_scale = shift_ptr(w.smooth_scale, d);
  return w;
}

Block rebase_block_header(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  const std::intptr_t d = std::intptr_t(new_base) - std::intptr_t(old_base);
  Block dst = src;
  dst.norm1 = shift_ptr(src.norm1, d); dst.norm2 = shift_ptr(src.norm2, d);
  dst.q_norm = shift_ptr(src.q_norm, d); dst.k_norm = shift_ptr(src.k_norm, d);
  if (src.base_adaln == nullptr || src.adaln == src.base_adaln) dst.adaln = shift_ptr(src.adaln, d);
  if (src.base_adaln_bias == nullptr || src.adaln_bias == src.base_adaln_bias) dst.adaln_bias = shift_ptr(src.adaln_bias, d);
  return dst;
}

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base) {
  Block dst = rebase_block_header(src, old_base, new_base);
  dst.qkv = rebase_linear(src.qkv, old_base, new_base);
  dst.out = rebase_linear(src.out, old_base, new_base);
  dst.fc1 = rebase_linear(src.fc1, old_base, new_base);
  dst.fc2 = rebase_linear(src.fc2, old_base, new_base);
  return dst;
}

namespace {

void run_block_impl(Model& model, const Block& block_in, const plan::Position& at, const Modulation& mod,
                    const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
                    const layout::Layout* h3_layout, Ring* linear_ring, int linear_p_base) {
  Buffers& b = model.buffers;
  const Weights& w = model.weights;
  const gpu::Precision& precision = model.profile.precision;
  const attn::Rows rows = plan::begin_block(attention, at, model.plan, b.plan_state, h, stream);
  const int n = rows.active_rows;
  const int count = b.use_step_staging ? b.range_count : count_ranges(mod, n);
  const int num_timesteps = b.use_step_staging ? b.timesteps : int(mod.timesteps.size());
  const int ref_begin = h3_layout ? h3_layout->ref_video_begin : 0;
  const int ref_end = h3_layout ? std::min(h3_layout->ref_video_end, n) : 0;
  const bool ref_active = model.ref_lora != nullptr && ref_end > ref_begin && model.ref_lora->has_block(at.block);
  const RefBlock ref_blk =
      ref_active ? model.ref_lora->acquire(at.block, b.ref_branch_scratch, stream) : RefBlock{};
  const norm::Range* ranges = b.use_step_staging ? b.step_ranges : (b.ranges + std::size_t(at.step) * b.range_count);
  const std::int32_t* row_mod =
      b.row_mod ? (b.use_step_staging ? b.step_row_mod : (b.row_mod + std::size_t(at.step) * b.row_mod_stride))
                : nullptr;
  const float* curve = b.use_step_staging ? b.step_curve : (b.curve + std::size_t(at.step) * b.timesteps * curve_dim);

  const BlockSpan& sp = w.block_span[at.block];
  const std::uintptr_t blk_old = model.heap.base_address() + w.block_offset[at.block];
  const std::uintptr_t br_old = model.branch_heap.base_address() + w.branch_block_offset[at.block];

  Block block = block_in;
  auto bind_slot = [&](int j, linear::Weight& dst, const linear::Weight& src, const std::byte* base,
                       std::size_t lin_off) {
    dst = rebase_linear(src, blk_old + sp.linear_offset[j], std::uintptr_t(base) + lin_off);
    if (b.branch_streamed && sp.branch_bytes[j] > 0) {
      const std::size_t br_off = round_up(lin_off + sp.linear_bytes[j], std::size_t(256));
      block.branch[j] = rebase_branch_span(block_in.branch[j], br_old + sp.branch_offset[j],
                                           std::uintptr_t(base) + br_off, model.branch_rebase_buf);
    }
  };
  Ring::Guard g0;
  if (linear_ring) {
    if (!b.block_hdr_stage) throw std::logic_error("run_block: block_hdr_stage not prepared for linear_2slot");
    g0 = linear_ring->lease(linear_p_base + 0);
    CUDA_CHECK(cudaMemcpyAsync(b.block_hdr_stage, g0.ptr, sp.header_bytes, cudaMemcpyDeviceToDevice, stream));
    block = rebase_block_header(block_in, blk_old, std::uintptr_t(b.block_hdr_stage));
    model.branch_rebase_buf.clear();
    bind_slot(0, block.qkv, block_in.qkv, g0.ptr, round_up(sp.header_bytes, std::size_t(256)));
  }

  constexpr int stride = 6 * hidden;
  norm::project_adaln(curve, num_timesteps, block.adaln, block.adaln_bias, modalities * stride, b.adaln, stream);
  const float* table = b.adaln;
  const bool fused_quant = linear::is_quantized(precision.weights);

  const nn::Tensor<__nv_bfloat16> h_t{h, n, hidden}, attn_t{b.attn, n, k_inner}, y_t{b.y, n, hidden};
  const nn::AdaNorm norm1{.weight = block.norm1, .eps = eps, .shift = table, .scale = table + hidden,
                          .stride = stride, .ranges = ranges, .count = count, .row_mod = row_mod};
  nn::AdaNorm norm2{.weight = block.norm2, .eps = eps, .shift = table + 3 * hidden, .scale = table + 4 * hidden,
                    .stride = stride, .ranges = ranges, .count = count, .row_mod = row_mod};
  const nn::Gate attn_gate = nn::Gate::ranged(h_t, table + 2 * hidden, stride, ranges, count, 0, row_mod);
  const nn::Gate mlp_gate = nn::Gate::ranged(h_t, table + 5 * hidden, stride, ranges, count, 0, row_mod);

  struct LayoutTap {
    hessian::Capture* capture = nullptr;
    const layout::Layout* layout = nullptr;
    static void emit(void* ctx, int slot, const __nv_bfloat16* x, int rows, int row_begin, cudaStream_t s) {
      auto* self = static_cast<LayoutTap*>(ctx);
      hessian::record_layout(*self->capture, slot, x, rows, row_begin, *self->layout, s);
    }
    nn::Tap tap(int slot_base) noexcept { return (capture && layout) ? nn::Tap{&emit, this, slot_base} : nn::Tap{}; }
  };
  LayoutTap htap{model.hessian_capture, h3_layout};
  const nn::Tap block_tap = htap.tap(at.block * 4);
  RefPostCtx ref_post{model.ref_lora.get(), &ref_blk, &norm1, h, b.ref_branch_scratch};

  const nn::Linear qkv_lin = make_linear(block.qkv, precision.weights, precision.linear, block.branch[0]);
  const nn::LinearHooks qkv_hooks{.tap_slot = 0, .post = ref_active ? &post_ref_qkv : nullptr,
                                  .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end,
                                  .post_needs_input = false};
  {
    nn::Ctx ac = nn::Ctx::over(b.attn_scratch, b.attn_scratch_bytes, stream, block_tap, true);
    if (b.qkv_chunk > 0 && fused_quant)
      run_qkv_chunked_attn(model, block, at, attention, rows, norm1, h_t, qkv_lin, qkv_hooks, ac);
    else
      run_full_attn(model, block, at, attention, rows, norm1, h_t, qkv_lin, qkv_hooks, ac);
  }
  g0.release();

  const bool fuse_gate = should_fuse_gate(model.profile);
  const char* gate_off = !fused_quant ? "bf16" : "small_l2";
  perf::state().attn_gate.hit(fuse_gate, gate_off, false);
  perf::state().mlp_gate.hit(fuse_gate, gate_off, false);

  {
    Ring::Guard g1;
    if (linear_ring) {
      g1 = linear_ring->lease(linear_p_base + 1);
      model.branch_rebase_buf.clear();
      bind_slot(1, block.out, block_in.out, g1.ptr, 0);
    }
    nn::Linear out_lin = make_linear(block.out, precision.weights, precision.linear, block.branch[1]);
    out_lin.chunk_rows = b.qkv_chunk;
    const nn::LinearHooks out_hooks{.tap_slot = 1, .post = ref_active ? &post_ref_out : nullptr,
                                    .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end};
    perf::Range nvtx_lin("linear");
    nn::Ctx oc = nn::Ctx::over(b.out_scratch, b.out_scratch_bytes, stream, block_tap, true);
    if (fuse_gate) out_lin.add_to(oc, attn_t, attn_gate, out_hooks);
    else out_lin.forward(oc, attn_t, y_t, out_hooks);
    g1.release();
  }

  if (!fuse_gate) norm2.residual = linear::Residual{.y = b.y, .gate = table + 2 * hidden};
  ref_post.norm = &norm2;

  {
    Ring::DualGuard g23;
    if (linear_ring) {
      g23 = linear_ring->lease_pair(linear_p_base + 2, linear_p_base + 3);
      model.branch_rebase_buf.clear();
      bind_slot(2, block.fc1, block_in.fc1, g23.first, 0);
      bind_slot(3, block.fc2, block_in.fc2, g23.second, 0);
    }
    const nn::Mlp mlp = make_mlp(block.fc1, block.fc2, precision.weights, precision.linear, block.branch[2],
                                 block.branch[3], b.swiglu_chunk);
    const nn::MlpHooks mlp_hooks{.tap_fc1_slot = 2,
                                 .post_fc1_pre_act = (ref_active && ref_blk.fc1.out_rows > 0) ? &post_ref_fc1 : nullptr,
                                 .post_fc2 = (ref_active && ref_blk.fc2.out_rows > 0) ? &post_ref_fc2 : nullptr,
                                 .post_ctx = &ref_post, .post_begin = ref_begin, .post_end = ref_end};
    perf::Range nvtx_lin("linear");
    nn::Ctx mc = nn::Ctx::over(b.mlp_scratch, b.mlp_scratch_bytes, stream, block_tap, true);
    if (fuse_gate) {
      mlp.add_to(mc, norm2, mlp_gate, mlp_hooks);
    } else {
      mlp.forward(mc, norm2, h_t, y_t, mlp_hooks);
      nn::add_gated(mc, mlp_gate, y_t);
    }
    g23.release();
  }
  if (ref_active) model.ref_lora->release(at.block, stream);
}

}

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
               const layout::Layout* h3_layout) {
  run_block_impl(model, block, at, mod, attention, h, stream, h3_layout, nullptr, 0);
}

void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream, const layout::Layout* h3_layout) {
  run_block(model, model.weights.blocks[at.block], at, mod, attention, h, stream, h3_layout);
}

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream) {
  using bf16 = __nv_bfloat16;
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  constexpr linear::Format format = linear::Format::bf16;
  const linear::Path path = model.profile.precision.linear;

  const bool offloaded = model.refiner_pinned != nullptr;
  bf16 *d_norm1 = nullptr, *d_norm2 = nullptr, *d_q_norm = nullptr, *d_k_norm = nullptr;
  std::byte* d_lin = nullptr;
  std::size_t avail_lin = 0;
  bf16 *x_ptr = b.h, *attn_ptr = b.attn, *y_ptr = b.y;
  void *ac_ptr = b.attn_scratch, *oc_ptr = b.out_scratch, *mc_ptr = b.mlp_scratch;
  std::size_t ac_bytes = b.attn_scratch_bytes, oc_bytes = b.out_scratch_bytes, mc_bytes = b.mlp_scratch_bytes;

  if (offloaded) {
    const detail::RefinerStageLayout rl = detail::refiner_stage_layout(w);
    const std::size_t lin_b = round_up(rl.bytes_for(rows) - rl.norm_bytes, std::size_t(256));
    if (b.refiner_stage == nullptr || b.refiner_stage_bytes < rl.norm_bytes + lin_b)
      throw std::logic_error("run_refiner: arena refiner_stage not prepared for offloaded refiner");
    Bump rb = Bump::over(b.refiner_stage, b.refiner_stage_bytes);
    d_norm1 = rb.alloc<bf16>(hidden, 256);
    d_norm2 = rb.alloc<bf16>(hidden, 256);
    d_q_norm = rb.alloc<bf16>(head_dim, 256);
    d_k_norm = rb.alloc<bf16>(head_dim, 256);
    d_lin = rb.alloc<std::byte>(lin_b, 256);
    avail_lin = lin_b;
    x_ptr = rb.alloc<bf16>(std::size_t(rows) * hidden, 256);
    attn_ptr = rb.alloc<bf16>(std::size_t(rows) * k_inner, 256);
    y_ptr = rb.alloc<bf16>(std::size_t(rows) * hidden, 256);
    const std::size_t used_aligned = round_up(rb.bytes(), std::size_t(256));
    const std::size_t ctx_b = b.refiner_stage_bytes > used_aligned ? b.refiner_stage_bytes - used_aligned : 0;
    ac_ptr = oc_ptr = mc_ptr = rb.alloc<std::byte>(ctx_b, 256);
    ac_bytes = oc_bytes = mc_bytes = ctx_b;
  }

  const nn::Tensor<bf16> x{x_ptr, rows, hidden}, attn_t{attn_ptr, rows, k_inner}, y_t{y_ptr, rows, hidden};
  const nn::Gate g_one = nn::Gate::ranged(x, b.ones, 0, b.text_range, 1);
  nn::Ctx ac = nn::Ctx::over(ac_ptr, ac_bytes, stream);
  nn::Ctx oc = nn::Ctx::over(oc_ptr, oc_bytes, stream);
  nn::Ctx mc = nn::Ctx::over(mc_ptr, mc_bytes, stream);
  const attn::Plan plan{.keys = attn::Keys::all, .order = b.text_order, .inverse = b.text_order,
                        .rows = {rows, attn::Reuse::none}};
  const std::size_t attn_ws_bytes =
      round_up(attn::workspace_bytes(model.profile.precision.dense, rows, heads), std::size_t(256));

  auto stage_vec = [&](bf16* dst, const bf16* src, int count) -> const bf16* {
    if (!offloaded) return src;
    CUDA_CHECK(cudaMemcpyAsync(dst, src, std::size_t(count) * sizeof(bf16), cudaMemcpyHostToDevice, stream));
    return dst;
  };
  auto stage_w = [&](const linear::Weight& hw, std::byte* dst) {
    if (!offloaded) return hw;
    CUDA_CHECK(cudaMemcpyAsync(dst, hw.codes, linear::weight_bytes(format, hw.rows, hw.cols), cudaMemcpyHostToDevice, stream));
    linear::Weight dw = hw;
    dw.codes = dst;
    return dw;
  };
  {
    auto s = ac.scope();
    make_linear(stage_w(w.condition, d_lin), format, path, w.condition_branch).forward(ac, {states, rows, text_dim}, x);
  }

  for (const RefinerBlock& block : w.refiner) {
    const nn::AdaNorm n1 = refiner_norm(stage_vec(d_norm1, block.norm1, hidden), b);
    const nn::AdaNorm n2 = refiner_norm(stage_vec(d_norm2, block.norm2, hidden), b);
    const bf16* q_norm = stage_vec(d_q_norm, block.q_norm, head_dim);
    const bf16* k_norm = stage_vec(d_k_norm, block.k_norm, head_dim);

    {
      auto s = ac.scope();
      auto qkv = ac.alloc<bf16>(rows, 3 * k_inner);
      make_linear(stage_w(block.qkv, d_lin), format, path, block.branch[0]).forward(ac, n1, x, qkv);
      auto ws = ac.alloc_ws(attn_ws_bytes);
      const attn::Args args{.qkv = qkv.data, .q_norm = q_norm, .k_norm = k_norm, .rope = b.text_rope, .eps = eps,
                            .rows = rows, .heads = heads, .device = gpu::device(model.profile.facts),
                            .path = model.profile.precision.dense, .workspace = ws.data, .workspace_bytes = ws.bytes,
                            .out = attn_ptr};
      attn::attend(args, plan, stream);
    }
    {
      auto s = oc.scope();
      make_linear(stage_w(block.out, d_lin), format, path, block.branch[1]).forward(oc, attn_t, y_t);
      nn::add_gated(oc, g_one, y_t);
    }

    const std::size_t fc1_b = round_up(linear::weight_bytes(format, block.fc1.rows, block.fc1.cols), std::size_t(256));
    const std::size_t fc2_b = round_up(linear::weight_bytes(format, block.fc2.rows, block.fc2.cols), std::size_t(256));
    if (!offloaded || avail_lin >= fc1_b + fc2_b) {
      auto s = mc.scope();
      make_mlp(stage_w(block.fc1, d_lin), stage_w(block.fc2, d_lin + fc1_b), format, path, block.branch[2],
               block.branch[3], 0)
          .forward(mc, n2, x, y_t);
    } else {
      for (int begin = 0; begin < rows; begin += mlp_rows) {
        auto s = mc.scope();
        const int n = std::min(mlp_rows, rows - begin);
        auto fc1_buf = mc.alloc<bf16>(n, 2 * ffn);
        make_linear(stage_w(block.fc1, d_lin), format, path, block.branch[2]).forward_slice(mc, n2, x, begin, n, fc1_buf);
        const nn::Linear fc2_lin = make_linear(stage_w(block.fc2, d_lin), format, path, block.branch[3]);
        fc2_lin.forward_coded(mc, fc2_lin.quantize(mc, fc1_buf, linear::Input::swiglu), y_t.slice(begin, n));
      }
    }
    nn::add_gated(mc, g_one, y_t);
  }
  refiner_norm(w.refiner_norm, b).forward(ac, x, {text, rows, hidden});
}

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream) {
  evaluate_with_capture(model, request, step, attention, x_in, denoised, nullptr, stream);
}

void evaluate_with_capture(Model& model, const Request& request, int step, const plan::Settings& attention,
                           const float* x_in, float* denoised, const DwdCapture* capture, cudaStream_t stream) {
  const Weights& w = model.weights;
  const Buffers& b = model.buffers;
  if (step < 0 || std::size_t(step) >= request.sigmas.size())
    throw std::runtime_error("evaluate: step out of range for request.sigmas");
  if (request.audio_t > 0 || !request.cond_audio.empty()) require_audio_stream(w.has_audio);
  const float sigma = request.sigmas[step];
  const Modulation mod = assign_modulation(request, sigma, diff_threshold_for_step(request, step));
  embed_layout_inputs(w, b, request, sigma, x_in, stream);
  run_dit_blocks(model, request, step, mod, attention, stream);
  capture_head_outputs(w, b, request, step, sigma, mod, x_in, denoised, capture, stream);
}

}
