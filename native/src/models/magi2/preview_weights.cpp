#include "models/magi2/preview.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace h3::magi2::detail {

namespace moe = h3::kernels::moe;

namespace {

constexpr float k_rope_theta = 10000.0f;

MoeWeightOffs probe_moe_weight(const Safetensors& st, const std::string& base, int flat_experts, int out_dim,
                               int in_dim, bool& any_quant_fallback, model::WeightKind expected_kind) {
  MoeWeightOffs o{};
  o.flat_experts = flat_experts;
  o.rows = out_dim;
  o.cols = in_dim;
  o.padded_cols = in_dim;

  if (st.has(base + ".packed") || (st.has(base + ".qweight") && st.at(base + ".qweight").dtype == Dtype::u8)) {
    o.fmt = moe::Format::w4a8_signmag;
    o.main_key = st.has(base + ".packed") ? (base + ".packed") : (base + ".qweight");
    o.gs_key = base + ".group_scale";
    o.cs_key = base + ".channel_scale";
    o.inv_key = base + ".inv_smooth";
    const TensorView& pk = st.at(o.main_key);
    H3_CHECK(pk.dtype == Dtype::u8 && pk.shape.size() == 3 && pk.shape[0] == flat_experts && pk.shape[1] == out_dim,
             base + ": invalid w4a8 MoE tensor shape");
    o.padded_cols = static_cast<int>(pk.shape[2] * 2);
    o.has_inv_smooth = st.has(o.inv_key);
    if (o.has_inv_smooth) o.inv_smooth_1d = (st.at(o.inv_key).shape.size() == 1);
    return o;
  }

  if (st.has(base)) o.main_key = base;
  else if (st.has(base + ".weight")) o.main_key = base + ".weight";
  else if (st.has(base + ".qweight")) o.main_key = base + ".qweight";
  else throw std::runtime_error("magi2::PreviewDit: missing MoE weight " + base);

  const TensorView& w = st.at(o.main_key);
  H3_CHECK(w.shape.size() == 3 && w.shape[0] == flat_experts, base + ": MoE weight must be 3D [E, *, *]");
  if (w.dtype == Dtype::i8) {
    o.fmt = moe::Format::int8;
    H3_CHECK(w.shape[1] == out_dim && w.shape[2] == in_dim, base + ": INT8 MoE weight must be [E, out, in]");
    o.scale_key = st.has(base + ".weight_scale") ? (base + ".weight_scale") : (base + ".scale");
    const TensorView& sc = st.at(o.scale_key);
    H3_CHECK(sc.dtype == Dtype::f32, base + ": INT8 MoE scale must be F32");
    if (sc.shape.size() == 3 && sc.shape[2] > 1) o.group_size = in_dim / static_cast<int>(sc.shape[2]);
    o.padded_cols = round_up(in_dim, 64);
    H3_CHECK(o.padded_cols == in_dim, base + ": INT8 MoE cols must be multiple of 64");
    return o;
  }

  H3_CHECK(w.dtype == Dtype::bf16, base + ": unsupported MoE weight dtype");
  o.fmt = moe::Format::bf16;
  if (expected_kind != model::WeightKind::bf16) any_quant_fallback = true;
  if (w.shape[1] == out_dim && w.shape[2] == in_dim) o.needs_bf16_transpose = false;
  else if (w.shape[1] == in_dim && w.shape[2] == out_dim) o.needs_bf16_transpose = true;
  else throw std::runtime_error(base + ": unexpected MoE weight shape");
  return o;
}

void place_moe_weight_offs(Bump& bump, MoeWeightOffs& o) {
  const std::size_t er = std::size_t(o.flat_experts) * std::size_t(o.rows);
  if (o.fmt == moe::Format::bf16) {
    o.weights = bump_off(bump, er * std::size_t(o.cols) * sizeof(__nv_bfloat16));
  } else if (o.fmt == moe::Format::int8) {
    const int groups = o.group_size > 0 ? (o.cols / o.group_size) : 1;
    o.weights = bump_off(bump, er * std::size_t(o.cols));
    o.channel_scale = bump_off(bump, er * std::size_t(groups) * sizeof(float));
  } else {
    o.weights = bump_off(bump, er * std::size_t(o.padded_cols / 2));
    o.group_scale = bump_off(bump, er * std::size_t(o.padded_cols / 16));
    o.channel_scale = bump_off(bump, er * sizeof(float));
    o.inv_smooth = bump_off(bump, std::size_t(o.flat_experts) * std::size_t(o.padded_cols) * sizeof(float));
  }
}

void stage_moe_weight_host(const Safetensors& st, PinnedUploader& loader, const MoeWeightOffs& o, std::byte* dst,
                           std::vector<HostCopy>& copies) {
  if (o.fmt == moe::Format::bf16) {
    if (!o.needs_bf16_transpose) {
      copies.push_back({dst + o.weights, st.slice(st.at(o.main_key))});
      return;
    }
    const std::size_t elems = std::size_t(o.flat_experts) * std::size_t(o.rows) * std::size_t(o.cols);
    std::vector<__nv_bfloat16> raw(elems);
    loader.read_host(raw.data(), st.slice(st.at(o.main_key)));
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst + o.weights);
    for (int e = 0; e < o.flat_experts; ++e) {
      const __nv_bfloat16* src_e = raw.data() + std::size_t(e) * std::size_t(o.cols) * std::size_t(o.rows);
      __nv_bfloat16* dst_e = out + std::size_t(e) * std::size_t(o.rows) * std::size_t(o.cols);
      for (int k = 0; k < o.cols; ++k) {
        for (int n = 0; n < o.rows; ++n) {
          dst_e[std::size_t(n) * std::size_t(o.cols) + k] = src_e[std::size_t(k) * std::size_t(o.rows) + n];
        }
      }
    }
    return;
  }
  if (o.fmt == moe::Format::int8) {
    copies.push_back({dst + o.weights, st.slice(st.at(o.main_key))});
    copies.push_back({dst + o.channel_scale, st.slice(st.at(o.scale_key))});
    return;
  }
  copies.push_back({dst + o.weights, st.slice(st.at(o.main_key))});
  copies.push_back({dst + o.group_scale, st.slice(st.at(o.gs_key))});
  copies.push_back({dst + o.channel_scale, st.slice(st.at(o.cs_key))});
  if (o.has_inv_smooth && !o.inv_smooth_1d) {
    copies.push_back({dst + o.inv_smooth, st.slice(st.at(o.inv_key))});
  } else {
    std::vector<float> one_row(static_cast<std::size_t>(o.padded_cols), 1.0f);
    if (o.has_inv_smooth) read_f32_vec(st, loader, o.inv_key, static_cast<std::size_t>(o.padded_cols), 0.0f, one_row.data());
    auto* out = reinterpret_cast<float*>(dst + o.inv_smooth);
    for (int e = 0; e < o.flat_experts; ++e) {
      std::memcpy(out + std::size_t(e) * std::size_t(o.padded_cols), one_row.data(),
                  static_cast<std::size_t>(o.padded_cols) * sizeof(float));
    }
  }
}

}  // namespace

std::string layer_pfx(int idx) { return "block.layers." + std::to_string(idx) + "."; }

std::size_t bump_off(Bump& bump, std::size_t bytes) {
  const std::size_t off = round_up(bump.offset, k_magi2_align_bytes);
  (void)bump.alloc<std::byte>(bytes, k_magi2_align_bytes);
  return off;
}

LinearOffs probe_linear(const Safetensors& st, const std::string& stem, int expected_rows, int expected_cols,
                        bool& any_quant_fallback, model::WeightKind expected_kind) {
  LinearOffs out{};
  auto& lay = out.layout;
  if (st.has(stem + ".packed") || (st.has(stem + ".qweight") && st.at(stem + ".qweight").dtype == Dtype::u8)) {
    out.use_packed_name = st.has(stem + ".packed");
    out.use_qweight_name = !out.use_packed_name;
    const TensorView& pk = st.at(out.use_packed_name ? (stem + ".packed") : (stem + ".qweight"));
    const TensorView& gs = st.at(stem + ".group_scale");
    const TensorView& cs = st.at(stem + ".channel_scale");
    H3_CHECK(pk.dtype == Dtype::u8 && pk.shape.size() == 2, stem + ": invalid w4a8 packed tensor");
    H3_CHECK(gs.dtype == Dtype::u8 && gs.shape.size() == 2, stem + ": invalid w4a8 group_scale tensor");
    H3_CHECK(cs.dtype == Dtype::f32 && cs.shape.size() == 1, stem + ": invalid w4a8 channel_scale tensor");
    lay.kind = model::WeightKind::w4a8_signmag;
    lay.rows = static_cast<int>(pk.shape[0]);
    lay.padded_cols = static_cast<int>(pk.shape[1] * 2);
    lay.cols = expected_cols > 0 ? expected_cols : lay.padded_cols;
    lay.has_inv_smooth = st.has(stem + ".inv_smooth");
  } else {
    out.use_qweight_name = st.has(stem + ".qweight");
    const TensorView& w = st.at(out.use_qweight_name ? (stem + ".qweight") : (stem + ".weight"));
    H3_CHECK(w.shape.size() == 2, stem + ": linear weight must be 2D");
    lay.rows = static_cast<int>(w.shape[0]);
    lay.cols = static_cast<int>(w.shape[1]);
    lay.padded_cols = lay.cols;
    if (w.dtype == Dtype::i8) {
      out.use_scale_short = !st.has(stem + ".weight_scale") && st.has(stem + ".scale");
      const TensorView& sc = st.at(out.use_scale_short ? (stem + ".scale") : (stem + ".weight_scale"));
      H3_CHECK(sc.dtype == Dtype::f32, stem + ": int8 scale must be F32");
      if (sc.shape.size() == 2 && sc.shape[1] > 1) {
        const int groups = static_cast<int>(sc.shape[1]);
        H3_CHECK(sc.shape[0] == lay.rows && (lay.cols % groups) == 0, stem + ": invalid groupwise scale shape");
        lay.kind = model::WeightKind::int8_groupwise;
        lay.group_size = lay.cols / groups;
      } else {
        lay.kind = model::WeightKind::int8_per_row;
      }
    } else {
      H3_CHECK(w.dtype == Dtype::bf16, stem + ": linear weight must be BF16, I8, or U8");
      lay.kind = model::WeightKind::bf16;
      if (expected_kind != model::WeightKind::bf16) any_quant_fallback = true;
    }
  }
  if (expected_rows > 0) H3_CHECK(lay.rows == expected_rows, stem + ": row count mismatch");
  if (expected_cols > 0) H3_CHECK(lay.cols == expected_cols, stem + ": col count mismatch");
  return out;
}

void place_linear_offs(Bump& bump, LinearOffs& o) {
  const auto& l = o.layout;
  switch (l.kind) {
    case model::WeightKind::bf16:
      o.codes = bump_off(bump, std::size_t(l.rows) * std::size_t(l.cols) * sizeof(__nv_bfloat16));
      break;
    case model::WeightKind::int8_per_row:
      o.codes = bump_off(bump, std::size_t(l.rows) * std::size_t(l.cols));
      o.scale = bump_off(bump, std::size_t(l.rows) * sizeof(float));
      break;
    case model::WeightKind::int8_groupwise:
      o.codes = bump_off(bump, std::size_t(l.rows) * std::size_t(l.cols));
      o.scale = bump_off(bump, std::size_t(l.rows) * std::size_t(l.cols / l.group_size) * sizeof(float));
      break;
    case model::WeightKind::w4a8_signmag:
      o.codes = bump_off(bump, std::size_t(l.rows) * std::size_t(l.padded_cols / 2));
      o.group_scale = bump_off(bump, std::size_t(l.rows) * std::size_t(l.padded_cols / 16));
      o.channel_scale = bump_off(bump, std::size_t(l.rows) * sizeof(float));
      if (l.has_inv_smooth) o.inv_smooth = bump_off(bump, std::size_t(l.padded_cols) * sizeof(float));
      break;
  }
}

model::LinearSlot bind_linear(const std::byte* base, const LinearOffs& o) noexcept {
  model::LinearSlot s{};
  s.kind = o.layout.kind;
  s.rows = o.layout.rows;
  s.cols = o.layout.cols;
  s.group_size = o.layout.group_size;
  s.padded_cols = o.layout.padded_cols;
  s.num_ranks = 1;
  s.row_sharded = false;
  if (!base) return s;
  auto* b = const_cast<std::byte*>(base);
  s.codes = b + o.codes;
  if (s.kind == model::WeightKind::int8_per_row || s.kind == model::WeightKind::int8_groupwise) {
    s.scale = reinterpret_cast<float*>(b + o.scale);
  } else if (s.kind == model::WeightKind::w4a8_signmag) {
    s.group_scale = reinterpret_cast<std::uint8_t*>(b + o.group_scale);
    s.channel_scale = reinterpret_cast<float*>(b + o.channel_scale);
    if (o.layout.has_inv_smooth) s.inv_smooth = reinterpret_cast<float*>(b + o.inv_smooth);
  }
  return s;
}

model::LinearSlot slice_linear_rows(const model::LinearSlot& s, int row_begin, int row_count) noexcept {
  model::LinearSlot sub = s;
  sub.rows = row_count;
  if (!s.codes) return sub;
  auto* c = static_cast<std::byte*>(s.codes);
  switch (s.kind) {
    case model::WeightKind::bf16:
      sub.codes = c + std::size_t(row_begin) * std::size_t(s.cols) * sizeof(__nv_bfloat16);
      break;
    case model::WeightKind::int8_per_row:
      sub.codes = c + std::size_t(row_begin) * std::size_t(s.cols);
      sub.scale = s.scale + row_begin;
      break;
    case model::WeightKind::int8_groupwise:
      sub.codes = c + std::size_t(row_begin) * std::size_t(s.cols);
      sub.scale = s.scale + std::size_t(row_begin) * std::size_t(s.cols / s.group_size);
      break;
    case model::WeightKind::w4a8_signmag: {
      const int pcols = s.padded_cols > 0 ? s.padded_cols : round_up(s.cols, 128);
      sub.codes = c + std::size_t(row_begin) * std::size_t(pcols / 2);
      sub.group_scale = s.group_scale + std::size_t(row_begin) * std::size_t(pcols / 16);
      sub.channel_scale = s.channel_scale + row_begin;
      break;
    }
  }
  if (s.bias) sub.bias = s.bias + row_begin;
  return sub;
}

void collect_linear_slices(const Safetensors& st, const std::string& stem, const LinearOffs& o,
                           std::vector<std::pair<std::size_t, ByteSource>>& out) {
  const std::string wkey = o.use_packed_name ? (stem + ".packed")
                                             : (o.use_qweight_name ? (stem + ".qweight") : (stem + ".weight"));
  out.push_back({o.codes, st.slice(st.at(wkey))});
  if (o.layout.kind == model::WeightKind::int8_per_row || o.layout.kind == model::WeightKind::int8_groupwise) {
    const std::string skey = o.use_scale_short ? (stem + ".scale") : (stem + ".weight_scale");
    out.push_back({o.scale, st.slice(st.at(skey))});
  } else if (o.layout.kind == model::WeightKind::w4a8_signmag) {
    out.push_back({o.group_scale, st.slice(st.at(stem + ".group_scale"))});
    out.push_back({o.channel_scale, st.slice(st.at(stem + ".channel_scale"))});
    if (o.layout.has_inv_smooth) out.push_back({o.inv_smooth, st.slice(st.at(stem + ".inv_smooth"))});
  }
}

void read_f32_vec(const Safetensors& st, PinnedUploader& loader, const std::string& name, std::size_t expected_elems,
                  float add_bias, float* dst) {
  const TensorView& v = st.at(name);
  std::size_t elems = 1;
  for (std::int64_t d : v.shape) elems *= static_cast<std::size_t>(d);
  H3_CHECK(elems == expected_elems, name + ": element count mismatch");
  H3_CHECK(is_float_dtype(v.dtype), name + ": expected float tensor");
  const ByteSource src = st.slice(v);
  if (v.dtype == Dtype::f32) {
    loader.read_host(dst, src);
    if (add_bias != 0.0f) {
      for (std::size_t i = 0; i < elems; ++i) dst[i] += add_bias;
    }
  } else if (v.dtype == Dtype::bf16) {
    std::vector<__nv_bfloat16> tmp(elems);
    loader.read_host(tmp.data(), src);
    for (std::size_t i = 0; i < elems; ++i) dst[i] = h3::to_f32(tmp[i]) + add_bias;
  } else {
    std::vector<__half> tmp(elems);
    loader.read_host(tmp.data(), src);
    for (std::size_t i = 0; i < elems; ++i) dst[i] = h3::to_f32(tmp[i]) + add_bias;
  }
}

void apply_3d_rope(__nv_bfloat16* q, __nv_bfloat16* k, int tokens, int q_heads, int kv_heads, int head_dim,
                   const std::int64_t* pos_3d, cudaStream_t stream) {
  const int axis_dim = (head_dim / 4) & ~1;
  H3_CHECK(axis_dim >= 2 && 3 * axis_dim <= head_dim, "magi2: head_dim too small for 3D RoPE");
  const int q_stride = q_heads * head_dim;
  const int k_stride = kv_heads * head_dim;
  for (int axis = 0; axis < 3; ++axis) {
    kernels::rope::Args ra{};
    ra.q = q + axis * axis_dim;
    ra.k = k ? (k + axis * axis_dim) : nullptr;
    ra.tokens = tokens;
    ra.q_heads = q_heads;
    ra.kv_heads = kv_heads;
    ra.q_row_stride = q_stride;
    ra.k_row_stride = k_stride;
    ra.positions = pos_3d + axis;
    ra.pos_stride = 3;
    ra.params = {.theta = k_rope_theta, .head_dim = head_dim, .rotary_dim = axis_dim};
    kernels::rope::apply_neox(ra, stream);
  }
}

void load_adapters(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg, AdapterLayout& lay,
                   std::vector<std::byte>& host_out) {
  const int flat_dim = cfg.mhc_streams * cfg.hidden;
  Bump ab = Bump::measure();
  lay.vid_w = bump_off(ab, std::size_t(flat_dim) * std::size_t(cfg.video_ch) * sizeof(float));
  lay.vid_b = bump_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.aud_w = bump_off(ab, std::size_t(flat_dim) * std::size_t(cfg.audio_ch) * sizeof(float));
  lay.aud_b = bump_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.txt_w = bump_off(ab, std::size_t(flat_dim) * std::size_t(cfg.text_ch) * sizeof(float));
  lay.txt_b = bump_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.final_norm_v = bump_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.final_lin_v = bump_off(ab, std::size_t(cfg.video_ch) * std::size_t(flat_dim) * sizeof(float));
  lay.final_norm_a = bump_off(ab, std::size_t(flat_dim) * sizeof(float));
  lay.final_lin_a = bump_off(ab, std::size_t(cfg.audio_ch) * std::size_t(flat_dim) * sizeof(float));
  lay.total_bytes = round_up(ab.bytes(), k_magi2_align_bytes);
  host_out.assign(lay.total_bytes, std::byte{0});

  auto adst = [&](std::size_t off) { return reinterpret_cast<float*>(host_out.data() + off); };
  read_f32_vec(st, loader, "pre_adapter.video_embedder.weight", std::size_t(flat_dim) * cfg.video_ch, 0.0f, adst(lay.vid_w));
  read_f32_vec(st, loader, "pre_adapter.video_embedder.bias", static_cast<std::size_t>(flat_dim), 0.0f, adst(lay.vid_b));
  read_f32_vec(st, loader, "pre_adapter.audio_embedder.weight", std::size_t(flat_dim) * cfg.audio_ch, 0.0f, adst(lay.aud_w));
  read_f32_vec(st, loader, "pre_adapter.audio_embedder.bias", static_cast<std::size_t>(flat_dim), 0.0f, adst(lay.aud_b));
  read_f32_vec(st, loader, "pre_adapter.text_embedder.weight", std::size_t(flat_dim) * cfg.text_ch, 0.0f, adst(lay.txt_w));
  read_f32_vec(st, loader, "pre_adapter.text_embedder.bias", static_cast<std::size_t>(flat_dim), 0.0f, adst(lay.txt_b));
  read_f32_vec(st, loader, "post_adapter.final_norm_video.weight", static_cast<std::size_t>(flat_dim), 1.0f, adst(lay.final_norm_v));
  read_f32_vec(st, loader, "post_adapter.final_linear_video.weight", std::size_t(cfg.video_ch) * flat_dim, 0.0f, adst(lay.final_lin_v));
  read_f32_vec(st, loader, "post_adapter.final_norm_audio.weight", static_cast<std::size_t>(flat_dim), 1.0f, adst(lay.final_norm_a));
  read_f32_vec(st, loader, "post_adapter.final_linear_audio.weight", std::size_t(cfg.audio_ch) * flat_dim, 0.0f, adst(lay.final_lin_a));
}

moe::ExpertWeight bind_moe_head(const std::byte* base, const MoeWeightOffs& o, int head_idx, int experts_per_head) noexcept {
  moe::ExpertWeight w{};
  w.rows = o.rows;
  w.cols = o.cols;
  w.padded_cols = o.padded_cols;
  w.group_size = o.group_size;
  w.num_ranks = 1;
  w.row_sharded = false;
  if (!base) return w;
  const std::size_t e0 = std::size_t(head_idx) * std::size_t(experts_per_head);
  const std::size_t r0 = e0 * std::size_t(o.rows);
  if (o.fmt == moe::Format::bf16) {
    w.weights = base + o.weights + r0 * std::size_t(o.cols) * sizeof(__nv_bfloat16);
  } else if (o.fmt == moe::Format::int8) {
    const int groups = o.group_size > 0 ? (o.cols / o.group_size) : 1;
    w.weights = base + o.weights + r0 * std::size_t(o.cols);
    w.channel_scale = reinterpret_cast<const float*>(base + o.channel_scale) + r0 * std::size_t(groups);
  } else {
    w.weights = base + o.weights + r0 * std::size_t(o.padded_cols / 2);
    w.group_scale = reinterpret_cast<const std::uint8_t*>(base + o.group_scale) + r0 * std::size_t(o.padded_cols / 16);
    w.channel_scale = reinterpret_cast<const float*>(base + o.channel_scale) + r0;
    w.inv_smooth = reinterpret_cast<const float*>(base + o.inv_smooth) + e0 * std::size_t(o.padded_cols);
  }
  return w;
}

PreviewLayerLayout build_preview_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback, bool& can_direct) {
  const std::string p = layer_pfx(idx);
  const int H = cfg.hidden;
  const int D = cfg.head_dim;
  const int Q = cfg.q_heads;
  const int KV = cfg.kv_heads;
  const int n = cfg.mhc_streams;
  const model::WeightKind exp_kind = to_model_weight_kind(cfg.weight_kind);

  PreviewLayerLayout lay{};
  lay.kind = cfg.block_kinds[static_cast<std::size_t>(idx)];
  lay.attn_mod = (lay.kind == BlockKind::mm_dense) ? 3 : 1;
  lay.mlp_mod = (lay.kind == BlockKind::mm_dense || lay.kind == BlockKind::mh_moe) ? 3 : 1;
  lay.has_expert_bias = (lay.kind == BlockKind::mh_moe) && st.has(p + "mlp.moe_mlp.router.expert_bias");

  Bump bump = Bump::measure();
  lay.attn_pre_norm = bump_off(bump, std::size_t(lay.attn_mod) * H * sizeof(float));
  lay.q_norm = bump_off(bump, std::size_t(lay.attn_mod) * D * sizeof(float));
  lay.k_norm = bump_off(bump, std::size_t(lay.attn_mod) * D * sizeof(float));
  if (cfg.has_sinks) lay.sinks = bump_off(bump, std::size_t(Q) * sizeof(float));
  if (n > 1) {
    const int flat_dim = n * H;
    const int mhc_out = 2 * n + n * n;
    lay.mhc_norm = bump_off(bump, std::size_t(lay.attn_mod) * flat_dim * sizeof(float));
    lay.alpha_pre_attn = bump_off(bump, sizeof(float));
    lay.alpha_post_attn = bump_off(bump, sizeof(float));
    lay.alpha_res_attn = bump_off(bump, sizeof(float));
    lay.alpha_pre_mlp = bump_off(bump, sizeof(float));
    lay.alpha_post_mlp = bump_off(bump, sizeof(float));
    lay.alpha_res_mlp = bump_off(bump, sizeof(float));
    lay.bias_pre_attn = bump_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_post_attn = bump_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_res_attn = bump_off(bump, std::size_t(n) * n * sizeof(float));
    lay.bias_pre_mlp = bump_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_post_mlp = bump_off(bump, std::size_t(n) * sizeof(float));
    lay.bias_res_mlp = bump_off(bump, std::size_t(n) * n * sizeof(float));
    lay.phi_attn = bump_off(bump, std::size_t(flat_dim) * mhc_out * sizeof(float));
    lay.phi_mlp = bump_off(bump, std::size_t(flat_dim) * mhc_out * sizeof(float));
  }
  lay.mlp_pre_norm = bump_off(bump, std::size_t(lay.mlp_mod) * H * sizeof(float));
  if (lay.kind == BlockKind::mh_moe) {
    const std::size_t flat_e = std::size_t(cfg.moe_heads) * std::size_t(cfg.moe_experts);
    lay.router_gate = bump_off(bump, flat_e * std::size_t(cfg.moe_d_head) * sizeof(float));
    if (lay.has_expert_bias) lay.router_bias = bump_off(bump, flat_e * sizeof(float));
  }
  lay.meta_bytes = round_up(bump.bytes(), k_magi2_align_bytes);

  const int q_size = Q * D;
  const int kv_size = KV * D;
  lay.linear_qkv = probe_linear(st, p + "attention.linear_qkv", lay.attn_mod * (q_size + 2 * kv_size), H,
                                any_quant_fallback, exp_kind);
  place_linear_offs(bump, lay.linear_qkv);
  if (cfg.has_attn_gate) {
    lay.linear_g = probe_linear(st, p + "attention.linear_g", lay.attn_mod * Q, H, any_quant_fallback, exp_kind);
    place_linear_offs(bump, lay.linear_g);
  }
  lay.linear_proj = probe_linear(st, p + "attention.linear_proj", lay.attn_mod * H, q_size, any_quant_fallback, exp_kind);
  place_linear_offs(bump, lay.linear_proj);

  if (lay.kind == BlockKind::mh_moe) {
    lay.split_linear = probe_linear(st, p + "mlp.split_linear", cfg.moe_split_dim, H, any_quant_fallback, exp_kind);
    lay.merge_linear = probe_linear(st, p + "mlp.merge_linear", H, cfg.moe_split_dim, any_quant_fallback, exp_kind);
    place_linear_offs(bump, lay.split_linear);
    place_linear_offs(bump, lay.merge_linear);
    if (cfg.moe_shared_inter > 0) {
      lay.shared_fc1 = probe_linear(st, p + "mlp.shared_expert_fc1", 2 * cfg.moe_shared_inter, H, any_quant_fallback, exp_kind);
      lay.shared_fc2 = probe_linear(st, p + "mlp.shared_expert_fc2", H, cfg.moe_shared_inter, any_quant_fallback, exp_kind);
      place_linear_offs(bump, lay.shared_fc1);
      place_linear_offs(bump, lay.shared_fc2);
    }
    if (cfg.moe_mm_shared_inter > 0) {
      lay.mm_shared_fc1 = probe_linear(st, p + "mlp.modality_specific_shared_expert_fc1",
                                       3 * 2 * cfg.moe_mm_shared_inter, H, any_quant_fallback, exp_kind);
      lay.mm_shared_fc2 = probe_linear(st, p + "mlp.modality_specific_shared_expert_fc2", 3 * H,
                                       cfg.moe_mm_shared_inter, any_quant_fallback, exp_kind);
      place_linear_offs(bump, lay.mm_shared_fc1);
      place_linear_offs(bump, lay.mm_shared_fc2);
    }
    const int flat_e = cfg.moe_heads * cfg.moe_experts;
    lay.w_gate = probe_moe_weight(st, p + "mlp.moe_mlp.W_gate", flat_e, cfg.moe_d_expert, cfg.moe_d_head,
                                  any_quant_fallback, exp_kind);
    lay.w_up = probe_moe_weight(st, p + "mlp.moe_mlp.W_up", flat_e, cfg.moe_d_expert, cfg.moe_d_head,
                                any_quant_fallback, exp_kind);
    lay.w_down = probe_moe_weight(st, p + "mlp.moe_mlp.W_down", flat_e, cfg.moe_d_head, cfg.moe_d_expert,
                                  any_quant_fallback, exp_kind);
    place_moe_weight_offs(bump, lay.w_gate);
    place_moe_weight_offs(bump, lay.w_up);
    place_moe_weight_offs(bump, lay.w_down);
    auto moe_ok = [](const MoeWeightOffs& m) {
      if (m.fmt == moe::Format::bf16) return !m.needs_bf16_transpose;
      if (m.fmt == moe::Format::w4a8_signmag) return m.has_inv_smooth && !m.inv_smooth_1d;
      return true;
    };
    if (!moe_ok(lay.w_gate) || !moe_ok(lay.w_up) || !moe_ok(lay.w_down)) can_direct = false;
  } else {
    lay.up_gate_proj = probe_linear(st, p + "mlp.up_gate_proj", lay.mlp_mod * 2 * cfg.dense_inter, H,
                                    any_quant_fallback, exp_kind);
    lay.down_proj = probe_linear(st, p + "mlp.down_proj", lay.mlp_mod * H, cfg.dense_inter, any_quant_fallback, exp_kind);
    place_linear_offs(bump, lay.up_gate_proj);
    place_linear_offs(bump, lay.down_proj);
  }
  lay.total_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
  return lay;
}

void stage_preview_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const PreviewLayerLayout& lay, int layer_idx, std::byte* dst) {
  const std::string p = layer_pfx(layer_idx);
  const int H = cfg.hidden;
  const int D = cfg.head_dim;
  const int n = cfg.mhc_streams;
  const auto f32_dst = [&](std::size_t off) { return reinterpret_cast<float*>(dst + off); };

  read_f32_vec(st, loader, p + "attention.pre_norm.weight", std::size_t(lay.attn_mod) * H, 1.0f, f32_dst(lay.attn_pre_norm));
  read_f32_vec(st, loader, p + "attention.q_norm.weight", std::size_t(lay.attn_mod) * D, 1.0f, f32_dst(lay.q_norm));
  read_f32_vec(st, loader, p + "attention.k_norm.weight", std::size_t(lay.attn_mod) * D, 1.0f, f32_dst(lay.k_norm));
  if (cfg.has_sinks) read_f32_vec(st, loader, p + "attention.sinks", static_cast<std::size_t>(cfg.q_heads), 0.0f, f32_dst(lay.sinks));

  if (n > 1) {
    const int flat_dim = n * H;
    const int mhc_out = 2 * n + n * n;
    read_f32_vec(st, loader, p + "mhc_norm.weight", std::size_t(lay.attn_mod) * flat_dim, 1.0f, f32_dst(lay.mhc_norm));
    read_f32_vec(st, loader, p + "mhc_alpha_pre_attn", 1, 0.0f, f32_dst(lay.alpha_pre_attn));
    read_f32_vec(st, loader, p + "mhc_alpha_post_attn", 1, 0.0f, f32_dst(lay.alpha_post_attn));
    read_f32_vec(st, loader, p + "mhc_alpha_res_attn", 1, 0.0f, f32_dst(lay.alpha_res_attn));
    read_f32_vec(st, loader, p + "mhc_alpha_pre_mlp", 1, 0.0f, f32_dst(lay.alpha_pre_mlp));
    read_f32_vec(st, loader, p + "mhc_alpha_post_mlp", 1, 0.0f, f32_dst(lay.alpha_post_mlp));
    read_f32_vec(st, loader, p + "mhc_alpha_res_mlp", 1, 0.0f, f32_dst(lay.alpha_res_mlp));
    read_f32_vec(st, loader, p + "mhc_bias_pre_attn", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_pre_attn));
    read_f32_vec(st, loader, p + "mhc_bias_post_attn", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_post_attn));
    read_f32_vec(st, loader, p + "mhc_bias_res_attn", std::size_t(n) * n, 0.0f, f32_dst(lay.bias_res_attn));
    read_f32_vec(st, loader, p + "mhc_bias_pre_mlp", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_pre_mlp));
    read_f32_vec(st, loader, p + "mhc_bias_post_mlp", static_cast<std::size_t>(n), 0.0f, f32_dst(lay.bias_post_mlp));
    read_f32_vec(st, loader, p + "mhc_bias_res_mlp", std::size_t(n) * n, 0.0f, f32_dst(lay.bias_res_mlp));
    read_f32_vec(st, loader, p + "mhc_phi_fused_attn", std::size_t(flat_dim) * mhc_out, 0.0f, f32_dst(lay.phi_attn));
    read_f32_vec(st, loader, p + "mhc_phi_fused_mlp", std::size_t(flat_dim) * mhc_out, 0.0f, f32_dst(lay.phi_mlp));
  }

  read_f32_vec(st, loader, p + "mlp.pre_norm.weight", std::size_t(lay.mlp_mod) * H, 1.0f, f32_dst(lay.mlp_pre_norm));
  if (lay.kind == BlockKind::mh_moe) {
    const std::size_t flat_e = std::size_t(cfg.moe_heads) * std::size_t(cfg.moe_experts);
    read_f32_vec(st, loader, p + "mlp.moe_mlp.gate", flat_e * std::size_t(cfg.moe_d_head), 0.0f, f32_dst(lay.router_gate));
    if (lay.has_expert_bias) {
      read_f32_vec(st, loader, p + "mlp.moe_mlp.router.expert_bias", flat_e, 0.0f, f32_dst(lay.router_bias));
    }
  }
}

void collect_preview_layer_bulk(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                                const PreviewLayerLayout& lay, int layer_idx, std::byte* dst,
                                std::vector<std::pair<std::size_t, ByteSource>>& slices,
                                std::vector<HostCopy>& host_copies, bool stage_moe_to_host) {
  const std::string p = layer_pfx(layer_idx);
  collect_linear_slices(st, p + "attention.linear_qkv", lay.linear_qkv, slices);
  if (cfg.has_attn_gate) collect_linear_slices(st, p + "attention.linear_g", lay.linear_g, slices);
  collect_linear_slices(st, p + "attention.linear_proj", lay.linear_proj, slices);
  if (lay.kind == BlockKind::mh_moe) {
    collect_linear_slices(st, p + "mlp.split_linear", lay.split_linear, slices);
    collect_linear_slices(st, p + "mlp.merge_linear", lay.merge_linear, slices);
    if (cfg.moe_shared_inter > 0) {
      collect_linear_slices(st, p + "mlp.shared_expert_fc1", lay.shared_fc1, slices);
      collect_linear_slices(st, p + "mlp.shared_expert_fc2", lay.shared_fc2, slices);
    }
    if (cfg.moe_mm_shared_inter > 0) {
      collect_linear_slices(st, p + "mlp.modality_specific_shared_expert_fc1", lay.mm_shared_fc1, slices);
      collect_linear_slices(st, p + "mlp.modality_specific_shared_expert_fc2", lay.mm_shared_fc2, slices);
    }
    if (stage_moe_to_host) {
      stage_moe_weight_host(st, loader, lay.w_gate, dst, host_copies);
      stage_moe_weight_host(st, loader, lay.w_up, dst, host_copies);
      stage_moe_weight_host(st, loader, lay.w_down, dst, host_copies);
    } else {
      auto add_moe = [&](const MoeWeightOffs& m) {
        slices.push_back({m.weights, st.slice(st.at(m.main_key))});
        if (m.fmt == moe::Format::int8) {
          slices.push_back({m.channel_scale, st.slice(st.at(m.scale_key))});
        } else if (m.fmt == moe::Format::w4a8_signmag) {
          slices.push_back({m.group_scale, st.slice(st.at(m.gs_key))});
          slices.push_back({m.channel_scale, st.slice(st.at(m.cs_key))});
          slices.push_back({m.inv_smooth, st.slice(st.at(m.inv_key))});
        }
      };
      add_moe(lay.w_gate);
      add_moe(lay.w_up);
      add_moe(lay.w_down);
    }
  } else {
    collect_linear_slices(st, p + "mlp.up_gate_proj", lay.up_gate_proj, slices);
    collect_linear_slices(st, p + "mlp.down_proj", lay.down_proj, slices);
  }
}

std::vector<std::int64_t> build_preview_positions(int t_tok, int h_tok, int w_tok,
                                                  const std::vector<RefImageLatent>& refs, int patch_h, int patch_w,
                                                  int n_audio, int n_text_prompt) {
  std::vector<std::int64_t> pos;
  int total = t_tok * h_tok * w_tok + n_audio + n_text_prompt;
  for (const auto& r : refs) total += (r.h / patch_h) * (r.w / patch_w) + 1;
  pos.reserve(std::size_t(total) * 3u);

  const int hc = (h_tok - 1) / 2;
  const int wc = (w_tok - 1) / 2;
  for (int t = 0; t < t_tok; ++t) {
    for (int h = 0; h < h_tok; ++h) {
      for (int w = 0; w < w_tok; ++w) {
        pos.push_back(t);
        pos.push_back(h - hc);
        pos.push_back(w - wc);
      }
    }
  }
  for (std::size_t k = 0; k < refs.size(); ++k) {
    const int rh = refs[k].h / patch_h;
    const int rw = refs[k].w / patch_w;
    const int t_off = t_tok + 2 + static_cast<int>(k);
    const int rhc = (rh - 1) / 2;
    const int rwc = (rw - 1) / 2;
    for (int h = 0; h < rh; ++h) {
      for (int w = 0; w < rw; ++w) {
        pos.push_back(t_off);
        pos.push_back(h - rhc);
        pos.push_back(w - rwc);
      }
    }
  }
  if (n_audio > 0) {
    const int magic_ref_t = (n_audio - 1) / 8 + 1;
    const double scale = (n_audio > 1) ? (double(magic_ref_t - 1) / double(n_audio - 1)) : 1.0;
    for (int i = 0; i < n_audio; ++i) {
      pos.push_back(static_cast<std::int64_t>(std::llround(double(i) * scale)));
      pos.push_back(0);
      pos.push_back(0);
    }
  }
  for (int i = 0; i < n_text_prompt; ++i) {
    pos.push_back(n_text_prompt == 1 ? -1 : 0);
    pos.push_back(0);
    pos.push_back(0);
  }
  for (std::size_t k = 0; k < refs.size(); ++k) {
    const int rh = refs[k].h / patch_h;
    const int rw = refs[k].w / patch_w;
    const int t_off = t_tok + 2 + static_cast<int>(k);
    pos.push_back(t_off);
    pos.push_back(-1 - (rh - 1) / 2);
    pos.push_back(-1 - (rw - 1) / 2);
  }
  return pos;
}

void run_mm_rms_norm(const __nv_bfloat16* x, const float* w, int num_mod, const ModSegs& segs, int cols, float eps,
                     __nv_bfloat16* out, cudaStream_t stream) {
  if (num_mod == 1) {
    if (segs.total > 0) norm::rms_norm(x, w, segs.total, cols, eps, out, stream);
    return;
  }
  for (int m = 0; m < num_mod; ++m) {
    const auto [beg, cnt] = seg_range(segs, m);
    if (cnt <= 0) continue;
    norm::rms_norm(x + std::size_t(beg) * std::size_t(cols), w + std::size_t(m) * std::size_t(cols), cnt, cols, eps,
                   out + std::size_t(beg) * std::size_t(cols), stream);
  }
}

void run_mm_linear(nn::Ctx& c, const model::LinearSlot& full_slot, int num_mod, const ModSegs& segs,
                   const __nv_bfloat16* x, __nv_bfloat16* y) {
  const int in_cols = full_slot.cols;
  const int out_per_mod = full_slot.rows / num_mod;
  if (num_mod == 1) {
    if (segs.total > 0) {
      model::linear_forward(c, full_slot, {x, segs.total, in_cols}, {y, segs.total, out_per_mod});
    }
    return;
  }
  const bool need_stage_y = (out_per_mod & 7) != 0;
  for (int m = 0; m < num_mod; ++m) {
    const auto [beg, cnt] = seg_range(segs, m);
    if (cnt <= 0) continue;
    const model::LinearSlot sub = slice_linear_rows(full_slot, m * out_per_mod, out_per_mod);
    const __nv_bfloat16* xm = x ? (x + std::size_t(beg) * std::size_t(in_cols)) : nullptr;
    __nv_bfloat16* ym = y ? (y + std::size_t(beg) * std::size_t(out_per_mod)) : nullptr;
    if (!need_stage_y) {
      model::linear_forward(c, sub, {xm, cnt, in_cols}, {ym, cnt, out_per_mod});
    } else {
      auto sc = c.scope();
      auto tmp = c.alloc<__nv_bfloat16>(cnt, out_per_mod);
      model::linear_forward(c, sub, {xm, cnt, in_cols}, tmp);
      if (!c.is_measuring() && ym != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(ym, tmp.data, std::size_t(cnt) * std::size_t(out_per_mod) * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, c.stream));
      }
    }
  }
}

void upload_layer_direct(PinnedUploader& uploader, const std::vector<Copy>& copies, std::byte* dst_dev,
                         cudaStream_t stream) {
  std::vector<DevCopy> batch;
  batch.reserve(copies.size());
  for (const Copy& cp : copies) {
    if (cp.file) {
      const auto off = cp.file->offset_of(cp.host, cp.bytes);
      H3_CHECK(off.has_value(), "magi2: direct slice outside mapped shard");
      batch.push_back(DevCopy{dst_dev + cp.offset, {cp.host, cp.bytes, cp.file, *off}});
    } else {
      batch.push_back(DevCopy{dst_dev + cp.offset, {cp.host, cp.bytes, nullptr, 0}});
    }
  }
  uploader.upload_batch(batch, stream);
}

void run_f32_linear(const float* w, const float* x, float* y, const float* bias, int m, int n, int k,
                    cudaStream_t stream) {
  linear::dense_gemm({.w = w,
                      .x = x,
                      .y = y,
                      .bias = bias,
                      .m = m,
                      .n = n,
                      .k = k,
                      .ab_type = CUDA_R_32F,
                      .cd_type = CUDA_R_32F,
                      .compute = CUBLAS_COMPUTE_32F,
                      .trans_w = true},
                     stream);
}

Pieces build_stream_pieces(int resident_layers, int total_layers, std::size_t slot_bytes, bool direct_stream,
                           const std::vector<std::vector<Copy>>& direct_copies, const LayerTable& table) {
  Pieces p;
  p.slot_bytes = slot_bytes;
  p.copies.reserve(static_cast<std::size_t>(total_layers - resident_layers));
  for (int l = resident_layers; l < total_layers; ++l) {
    if (direct_stream) {
      p.copies.push_back(direct_copies[static_cast<std::size_t>(l)]);
    } else {
      const ByteSource src = table.source(l);
      p.copies.push_back({Copy{src.ptr(), 0, src.bytes, src.file}});
    }
  }
  return p;
}

RefinerLayerLayout build_refiner_layer_layout(const Safetensors& st, const BackboneConfig& cfg, int idx,
                                              bool& any_quant_fallback) {
  RefinerLayerLayout lay{};
  const std::string p = layer_pfx(idx);
  const bool is_mm = (cfg.block_kinds[static_cast<std::size_t>(idx)] == BlockKind::mm_dense);
  lay.attn_mod = is_mm ? 3 : 1;
  lay.mlp_mod = is_mm ? 3 : 1;
  lay.local_attn = (static_cast<std::size_t>(idx) < cfg.local_attn_layers.size())
                       ? (cfg.local_attn_layers[static_cast<std::size_t>(idx)] != 0)
                       : true;

  const int H = cfg.hidden, Q = cfg.q_heads, KV = cfg.kv_heads, D = cfg.head_dim;
  const model::WeightKind exp_kind = to_model_weight_kind(cfg.weight_kind);

  Bump bump = Bump::measure();
  lay.attn_pre_norm = bump_off(bump, std::size_t(lay.attn_mod) * std::size_t(H) * sizeof(float));
  lay.q_norm = bump_off(bump, std::size_t(lay.attn_mod) * std::size_t(D) * sizeof(float));
  lay.k_norm = bump_off(bump, std::size_t(lay.attn_mod) * std::size_t(D) * sizeof(float));
  if (cfg.has_sinks) lay.sinks = bump_off(bump, std::size_t(Q) * sizeof(float));
  lay.mlp_pre_norm = bump_off(bump, std::size_t(lay.mlp_mod) * std::size_t(H) * sizeof(float));
  lay.meta_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
  (void)bump.alloc<std::byte>(lay.meta_bytes - bump.bytes(), 1);

  lay.linear_qkv =
      probe_linear(st, p + "attention.linear_qkv", lay.attn_mod * (Q * D + 2 * KV * D), H, any_quant_fallback, exp_kind);
  place_linear_offs(bump, lay.linear_qkv);
  if (cfg.has_attn_gate) {
    const std::string gs = p + "attention.linear_g";
    const TensorView* gv = st.has(gs + ".weight") ? &st.at(gs + ".weight")
                                                  : (st.has(gs + ".qweight") ? &st.at(gs + ".qweight") : nullptr);
    const int g_rows = (gv && !gv->shape.empty()) ? static_cast<int>(gv->shape[0]) : (lay.attn_mod * Q);
    lay.headwise_gate = (g_rows == lay.attn_mod * Q);
    lay.linear_g = probe_linear(st, gs, g_rows, H, any_quant_fallback, exp_kind);
    place_linear_offs(bump, lay.linear_g);
  }
  lay.linear_proj = probe_linear(st, p + "attention.linear_proj", lay.attn_mod * H, Q * D, any_quant_fallback, exp_kind);
  place_linear_offs(bump, lay.linear_proj);
  lay.up_gate_proj =
      probe_linear(st, p + "mlp.up_gate_proj", lay.mlp_mod * 2 * cfg.dense_inter, H, any_quant_fallback, exp_kind);
  lay.down_proj = probe_linear(st, p + "mlp.down_proj", lay.mlp_mod * H, cfg.dense_inter, any_quant_fallback, exp_kind);
  place_linear_offs(bump, lay.up_gate_proj);
  place_linear_offs(bump, lay.down_proj);
  lay.total_bytes = round_up(bump.bytes(), k_magi2_align_bytes);
  return lay;
}

void stage_refiner_layer_meta(const Safetensors& st, PinnedUploader& loader, const BackboneConfig& cfg,
                              const RefinerLayerLayout& lay, int layer_idx, std::byte* dst) {
  const std::string p = layer_pfx(layer_idx);
  const auto f32_dst = [&](std::size_t off) { return reinterpret_cast<float*>(dst + off); };
  read_f32_vec(st, loader, p + "attention.pre_norm.weight", std::size_t(lay.attn_mod) * cfg.hidden, 1.0f,
               f32_dst(lay.attn_pre_norm));
  read_f32_vec(st, loader, p + "attention.q_norm.weight", std::size_t(lay.attn_mod) * cfg.head_dim, 1.0f,
               f32_dst(lay.q_norm));
  read_f32_vec(st, loader, p + "attention.k_norm.weight", std::size_t(lay.attn_mod) * cfg.head_dim, 1.0f,
               f32_dst(lay.k_norm));
  if (cfg.has_sinks) {
    read_f32_vec(st, loader, p + "attention.sinks", static_cast<std::size_t>(cfg.q_heads), 0.0f, f32_dst(lay.sinks));
  }
  read_f32_vec(st, loader, p + "mlp.pre_norm.weight", std::size_t(lay.mlp_mod) * cfg.hidden, 1.0f,
               f32_dst(lay.mlp_pre_norm));
}

void collect_refiner_layer_slices(const Safetensors& st, const BackboneConfig& cfg, const RefinerLayerLayout& lay,
                                  int layer_idx, std::vector<std::pair<std::size_t, ByteSource>>& slices) {
  const std::string p = layer_pfx(layer_idx);
  collect_linear_slices(st, p + "attention.linear_qkv", lay.linear_qkv, slices);
  if (cfg.has_attn_gate) collect_linear_slices(st, p + "attention.linear_g", lay.linear_g, slices);
  collect_linear_slices(st, p + "attention.linear_proj", lay.linear_proj, slices);
  collect_linear_slices(st, p + "mlp.up_gate_proj", lay.up_gate_proj, slices);
  collect_linear_slices(st, p + "mlp.down_proj", lay.down_proj, slices);
}

std::vector<std::int64_t> build_refiner_positions_padded(int t_tok, int h_tok, int w_tok, int block_t, int block_h,
                                                         int block_w, int n_audio, int n_text, int total_padded) {
  const int nt = div_up(t_tok, block_t), nh = div_up(h_tok, block_h), nw = div_up(w_tok, block_w);
  const int hc = (h_tok - 1) / 2, wc = (w_tok - 1) / 2;
  std::vector<std::int64_t> pos(std::size_t(total_padded) * 3u, 0);
  std::size_t out_idx = 0;
  for (int tb = 0; tb < nt; ++tb) {
    for (int hb = 0; hb < nh; ++hb) {
      for (int wb = 0; wb < nw; ++wb) {
        for (int lt = 0; lt < block_t; ++lt) {
          const int gt = tb * block_t + lt;
          for (int lh = 0; lh < block_h; ++lh) {
            const int gh = hb * block_h + lh;
            for (int lw = 0; lw < block_w; ++lw) {
              const int gw = wb * block_w + lw;
              if (gt < t_tok && gh < h_tok && gw < w_tok) {
                pos[out_idx * 3u + 0] = gt;
                pos[out_idx * 3u + 1] = gh - hc;
                pos[out_idx * 3u + 2] = gw - wc;
              }
              ++out_idx;
            }
          }
        }
      }
    }
  }
  if (n_audio > 0) {
    const int magic_ref_t = (n_audio - 1) / 8 + 1;
    const double scale = (n_audio > 1) ? (double(magic_ref_t - 1) / double(n_audio - 1)) : 1.0;
    for (int i = 0; i < n_audio; ++i) {
      pos[out_idx * 3u + 0] = static_cast<std::int64_t>(std::llround(double(i) * scale));
      ++out_idx;
    }
  }
  for (int i = 0; i < n_text; ++i) pos[(out_idx++) * 3u + 0] = (n_text == 1) ? -1 : 0;
  return pos;
}

}  // namespace h3::magi2::detail
