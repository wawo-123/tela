#include "models/magi2/config.h"

#include "core/os.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>

namespace h3::magi2 {

namespace {

using parse::ValidationError;

std::string layer_key(int idx, std::string_view suffix) {
  return "block.layers." + std::to_string(idx) + "." + std::string(suffix);
}

const TensorView* find_linear_weight(const Safetensors& st, std::string_view prefix) {
  const std::string p(prefix);
  if (st.has(p + ".weight")) return &st.at(p + ".weight");
  if (st.has(p + ".qweight")) return &st.at(p + ".qweight");
  return nullptr;
}

WeightKind detect_weight_kind(const Safetensors& st, std::string_view prefix) {
  const std::string p(prefix);
  if (st.has(p + ".qweight")) {
    const TensorView& qw = st.at(p + ".qweight");
    if (qw.dtype == Dtype::u8) return WeightKind::w4a8_signmag;
    if (qw.dtype == Dtype::i8) {
      const TensorView* sc = st.has(p + ".weight_scale") ? &st.at(p + ".weight_scale")
                           : (st.has(p + ".scale") ? &st.at(p + ".scale") : nullptr);
      if (sc && sc->shape.size() >= 2 && sc->shape[1] > 1) return WeightKind::int8_groupwise;
      return WeightKind::int8_per_row;
    }
  }
  if (st.has(p + ".weight")) {
    const TensorView& w = st.at(p + ".weight");
    if (w.dtype == Dtype::u8) return WeightKind::w4a8_signmag;
    if (w.dtype == Dtype::i8) {
      const TensorView* sc = st.has(p + ".weight_scale") ? &st.at(p + ".weight_scale")
                           : (st.has(p + ".scale") ? &st.at(p + ".scale") : nullptr);
      if (sc && sc->shape.size() >= 2 && sc->shape[1] > 1) return WeightKind::int8_groupwise;
      return WeightKind::int8_per_row;
    }
  }
  return WeightKind::bf16;
}

int unpacked_in_dim(const TensorView& w, WeightKind kind) {
  if (w.shape.size() < 2) throw ValidationError("magi2::BackboneConfig: expected 2D linear weight");
  const int raw = static_cast<int>(w.shape[1]);
  return (kind == WeightKind::w4a8_signmag && w.dtype == Dtype::u8) ? (raw * 2) : raw;
}

bool has_moe_at(const Safetensors& st, int idx) {
  return st.has(layer_key(idx, "mlp.moe_mlp.W_gate")) || st.has(layer_key(idx, "mlp.moe_mlp.W_gate.qweight")) ||
         st.has(layer_key(idx, "mlp.moe_mlp.W_gate.packed")) || st.has(layer_key(idx, "mlp.moe_mlp.W_gate.weight"));
}

const TensorView* find_moe_wgate(const Safetensors& st, int idx) {
  const std::string base = layer_key(idx, "mlp.moe_mlp.W_gate");
  if (st.has(base)) return &st.at(base);
  if (st.has(base + ".packed")) return &st.at(base + ".packed");
  if (st.has(base + ".qweight")) return &st.at(base + ".qweight");
  if (st.has(base + ".weight")) return &st.at(base + ".weight");
  return nullptr;
}

std::filesystem::path find_sidecar_json(const Safetensors& st, const std::filesystem::path& ckpt_path,
                                        bool is_preview) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!ckpt_path.empty()) {
    if (ckpt_path.extension() == ".json" && fs::is_regular_file(ckpt_path, ec)) return ckpt_path;
    const fs::path dir = fs::is_directory(ckpt_path, ec) ? ckpt_path : ckpt_path.parent_path();
    for (const char* name : {"config.json", is_preview ? "magi2_preview.json" : "magi2_refiner.json"}) {
      const fs::path cand = dir / name;
      if (fs::is_regular_file(cand, ec)) return cand;
    }
  }
  const fs::path dir = st.config_dir();
  if (!dir.empty()) {
    for (const char* name : {"config.json", is_preview ? "magi2_preview.json" : "magi2_refiner.json"}) {
      const fs::path cand = dir / name;
      if (fs::is_regular_file(cand, ec)) return cand;
    }
  }
  return {};
}

void check_match(std::string_view field, int json_val, int tensor_val) {
  if (json_val != tensor_val) {
    throw ValidationError("magi2::BackboneConfig: sidecar JSON " + std::string(field) + "=" +
                              std::to_string(json_val) + " mismatches checkpoint tensor shape (" +
                              std::to_string(tensor_val) + ")",
                          std::string(field));
  }
}

void apply_sidecar_json(const std::filesystem::path& json_path, BackboneConfig& cfg) {
  os::MappedFile map(json_path);
  const std::string_view text(reinterpret_cast<const char*>(map.data()), map.size());
  const nlohmann::json root = nlohmann::json::parse(text.begin(), text.end());
  if (!root.is_object()) throw ValidationError("magi2::BackboneConfig: sidecar JSON must be an object");

  const nlohmann::json* arch = &root;
  if (cfg.is_refiner() && root.contains("magi2_refiner_arch_config") && root["magi2_refiner_arch_config"].is_object()) {
    arch = &root["magi2_refiner_arch_config"];
  } else if (root.contains("arch_config") && root["arch_config"].is_object()) {
    arch = &root["arch_config"];
  }

  if (arch->contains("num_layers")) check_match("num_layers", arch->at("num_layers").get<int>(), cfg.layers);
  if (arch->contains("hidden_size")) check_match("hidden_size", arch->at("hidden_size").get<int>(), cfg.hidden);
  if (arch->contains("head_dim")) check_match("head_dim", arch->at("head_dim").get<int>(), cfg.head_dim);
  if (arch->contains("num_query_groups"))
    check_match("num_query_groups", arch->at("num_query_groups").get<int>(), cfg.kv_heads);
  if (arch->contains("video_in_channels"))
    check_match("video_in_channels", arch->at("video_in_channels").get<int>(), cfg.video_ch);
  if (arch->contains("audio_in_channels"))
    check_match("audio_in_channels", arch->at("audio_in_channels").get<int>(), cfg.audio_ch);
  if (arch->contains("text_in_channels"))
    check_match("text_in_channels", arch->at("text_in_channels").get<int>(), cfg.text_ch);

  if (arch->contains("mhc_config") && arch->at("mhc_config").is_object()) {
    const auto& mhc = arch->at("mhc_config");
    if (mhc.contains("num_stream") && mhc.value("enable", true))
      check_match("mhc_config.num_stream", mhc.at("num_stream").get<int>(), cfg.mhc_streams);
  }
  if (arch->contains("moe_config") && arch->at("moe_config").is_object()) {
    const auto& moe = arch->at("moe_config");
    if (cfg.moe_experts > 0) {
      if (moe.contains("num_experts")) check_match("moe_config.num_experts", moe.at("num_experts").get<int>(), cfg.moe_experts);
      if (moe.contains("num_heads")) check_match("moe_config.num_heads", moe.at("num_heads").get<int>(), cfg.moe_heads);
      if (moe.contains("expert_intermediate_size"))
        check_match("moe_config.expert_intermediate_size", moe.at("expert_intermediate_size").get<int>(),
                    cfg.moe_d_expert);
    }
    if (moe.contains("top_k")) cfg.moe_top_k = moe.at("top_k").get<int>();
    if (moe.contains("route_scale")) cfg.moe_route_scale = moe.at("route_scale").get<float>();
  }
  if (arch->contains("local_attn_layers") && arch->at("local_attn_layers").is_array()) {
    cfg.local_attn_layers.assign(static_cast<std::size_t>(cfg.layers), 0);
    for (const auto& elem : arch->at("local_attn_layers")) {
      const int lid = elem.get<int>();
      if (lid < 0 || lid >= cfg.layers)
        throw ValidationError("magi2::BackboneConfig: local_attn_layers index out of range");
      cfg.local_attn_layers[static_cast<std::size_t>(lid)] = 1;
    }
  }

  if (root.contains("top_k")) cfg.moe_top_k = root.at("top_k").get<int>();
  if (root.contains("route_scale")) cfg.moe_route_scale = root.at("route_scale").get<float>();
  if (root.contains("shift")) cfg.shift = root.at("shift").get<float>();
  if (root.contains("window_radius")) cfg.window_radius = root.at("window_radius").get<int>();
  if (root.contains("fps")) cfg.fps = root.at("fps").get<float>();
  if (root.contains("time_channel_dim")) cfg.time_channel_dim = root.at("time_channel_dim").get<int>();

  if (root.contains("evaluation_config") && root["evaluation_config"].is_object()) {
    const auto& ev = root["evaluation_config"];
    if (cfg.is_refiner()) {
      if (ev.contains("magi2_refiner_shift") && !ev["magi2_refiner_shift"].is_null())
        cfg.shift = ev["magi2_refiner_shift"].get<float>();
      if (ev.contains("magi2_refiner_data_proxy_config") && ev["magi2_refiner_data_proxy_config"].is_object()) {
        const auto& dp = ev["magi2_refiner_data_proxy_config"];
        if (dp.contains("t_patch_size")) cfg.patch_t = dp["t_patch_size"].get<int>();
        if (dp.contains("patch_size")) {
          cfg.patch_h = dp["patch_size"].get<int>();
          cfg.patch_w = cfg.patch_h;
        }
        if (dp.contains("attn_config") && dp["attn_config"].is_object()) {
          const auto& ac = dp["attn_config"];
          if (ac.contains("block_t_size")) cfg.block_t_size = ac["block_t_size"].get<int>();
          if (ac.contains("block_size")) cfg.block_spatial_size = ac["block_size"].get<int>();
          if (ac.contains("window") && ac["window"].is_object()) {
            const auto& win = ac["window"];
            if (win.contains("block_t_radius")) cfg.window_radius = win["block_t_radius"].get<int>();
          }
        }
      }
    } else {
      if (ev.contains("shift")) cfg.shift = ev["shift"].get<float>();
      if (ev.contains("data_proxy_config") && ev["data_proxy_config"].is_object()) {
        const auto& dp = ev["data_proxy_config"];
        if (dp.contains("time_channel_dim")) cfg.time_channel_dim = dp["time_channel_dim"].get<int>();
        if (dp.contains("video_fps")) cfg.fps = dp["video_fps"].get<float>();
        if (dp.contains("t_patch_size")) cfg.patch_t = dp["t_patch_size"].get<int>();
        if (dp.contains("patch_size")) {
          cfg.patch_h = dp["patch_size"].get<int>();
          cfg.patch_w = cfg.patch_h;
        }
      } else if (ev.contains("fps")) {
        cfg.fps = ev["fps"].get<float>();
      }
    }
  }

  if (cfg.moe_experts > 0 && (cfg.moe_top_k <= 0 || cfg.moe_top_k > cfg.moe_experts))
    throw ValidationError("magi2::BackboneConfig: moe_top_k out of range");
  if (!(cfg.shift > 0.0f && std::isfinite(cfg.shift)))
    throw ValidationError("magi2::BackboneConfig: shift must be positive and finite");
  if (!(cfg.fps > 0.0f && std::isfinite(cfg.fps)))
    throw ValidationError("magi2::BackboneConfig: fps must be positive and finite");
  if (cfg.window_radius < 0) throw ValidationError("magi2::BackboneConfig: window_radius must be non-negative");
}

}  // namespace

bool is_magi2_checkpoint(const Safetensors& st) noexcept {
  return st.has("pre_adapter.video_embedder.weight") && st.has("post_adapter.final_linear_video.weight") &&
         st.has("block.layers.0.attention.pre_norm.weight") &&
         find_linear_weight(st, "block.layers.0.attention.linear_qkv") != nullptr;
}

bool is_preview_checkpoint(const Safetensors& st) noexcept {
  if (!is_magi2_checkpoint(st)) return false;
  if (st.has("block.layers.0.mhc_bias_pre_attn") || st.has("block.layers.0.attention.sinks")) return true;
  for (int i = 0; st.has(layer_key(i, "attention.pre_norm.weight")); ++i) {
    if (has_moe_at(st, i)) return true;
  }
  return false;
}

bool is_refiner_checkpoint(const Safetensors& st) noexcept {
  return is_magi2_checkpoint(st) && !is_preview_checkpoint(st);
}

void validate_preview_checkpoint(const Safetensors& st) {
  if (!is_magi2_checkpoint(st))
    throw ValidationError("checkpoint is not a MAGI-2 model (missing pre_adapter/post_adapter/block.layers.0)",
                          "checkpoint");
  if (is_refiner_checkpoint(st))
    throw ValidationError("MAGI-2 Refiner checkpoint passed to --checkpoint; pass Preview to --checkpoint and "
                          "Refiner to --refiner",
                          "checkpoint");
}

void validate_refiner_checkpoint(const Safetensors& st) {
  if (!is_magi2_checkpoint(st))
    throw ValidationError("refiner checkpoint is not a MAGI-2 model", "refiner");
  if (is_preview_checkpoint(st))
    throw ValidationError("MAGI-2 Preview checkpoint passed to --refiner; expected single-stream Refiner checkpoint",
                          "refiner");
}

BackboneConfig BackboneConfig::load(const Safetensors& st, const std::filesystem::path& ckpt_path) {
  if (!is_magi2_checkpoint(st))
    throw ValidationError("magi2::BackboneConfig::load: checkpoint is missing MAGI-2 adapter/layer tensors");

  BackboneConfig cfg;
  const TensorView& vid_emb = st.at("pre_adapter.video_embedder.weight");
  const TensorView& aud_emb = st.at("pre_adapter.audio_embedder.weight");
  const TensorView& txt_emb = st.at("pre_adapter.text_embedder.weight");
  if (vid_emb.shape.size() != 2 || aud_emb.shape.size() != 2 || txt_emb.shape.size() != 2)
    throw ValidationError("magi2::BackboneConfig::load: pre_adapter embedder weights must be 2D");

  const int adapter_dim = static_cast<int>(vid_emb.shape[0]);
  cfg.video_ch = static_cast<int>(vid_emb.shape[1]);
  cfg.audio_ch = static_cast<int>(aud_emb.shape[1]);
  cfg.text_ch = static_cast<int>(txt_emb.shape[1]);

  if (st.has("block.layers.0.mhc_bias_pre_attn")) {
    const TensorView& b_pre = st.at("block.layers.0.mhc_bias_pre_attn");
    if (b_pre.shape.size() != 1 || b_pre.shape[0] <= 0)
      throw ValidationError("magi2::BackboneConfig::load: invalid mhc_bias_pre_attn shape");
    cfg.mhc_streams = static_cast<int>(b_pre.shape[0]);
  } else {
    cfg.mhc_streams = 1;
  }
  if (cfg.mhc_streams != 1 && cfg.mhc_streams != 4 && cfg.mhc_streams != 8)
    throw ValidationError("magi2::BackboneConfig::load: unsupported mhc_streams=" + std::to_string(cfg.mhc_streams));
  if (adapter_dim <= 0 || adapter_dim % cfg.mhc_streams != 0)
    throw ValidationError("magi2::BackboneConfig::load: adapter_dim not divisible by mhc_streams");
  cfg.hidden = adapter_dim / cfg.mhc_streams;

  int n_layers = 0;
  while (st.has(layer_key(n_layers, "attention.pre_norm.weight"))) ++n_layers;
  if (n_layers <= 0) throw ValidationError("magi2::BackboneConfig::load: zero transformer layers found");
  cfg.layers = n_layers;

  cfg.weight_kind = detect_weight_kind(st, "block.layers.0.attention.linear_qkv");
  const TensorView& pre0 = st.at("block.layers.0.attention.pre_norm.weight");
  if (pre0.shape.size() != 1 || pre0.shape[0] % cfg.hidden != 0)
    throw ValidationError("magi2::BackboneConfig::load: layer 0 attention.pre_norm.weight mismatch");
  const int mod0 = static_cast<int>(pre0.shape[0]) / cfg.hidden;
  if (mod0 <= 0) throw ValidationError("magi2::BackboneConfig::load: invalid modality count on layer 0");

  const TensorView& qn0 = st.at("block.layers.0.attention.q_norm.weight");
  if (qn0.shape.size() != 1 || qn0.shape[0] % mod0 != 0)
    throw ValidationError("magi2::BackboneConfig::load: invalid layer 0 q_norm.weight shape");
  cfg.head_dim = static_cast<int>(qn0.shape[0]) / mod0;
  if (cfg.head_dim <= 0) throw ValidationError("magi2::BackboneConfig::load: head_dim must be positive");

  const TensorView* proj0 = find_linear_weight(st, "block.layers.0.attention.linear_proj");
  const TensorView* qkv0 = find_linear_weight(st, "block.layers.0.attention.linear_qkv");
  if (!proj0 || !qkv0) throw ValidationError("magi2::BackboneConfig::load: missing layer 0 attention linear weights");
  const int q_size = unpacked_in_dim(*proj0, cfg.weight_kind);
  if (q_size <= 0 || q_size % cfg.head_dim != 0)
    throw ValidationError("magi2::BackboneConfig::load: q_size not divisible by head_dim");
  cfg.q_heads = q_size / cfg.head_dim;

  if (qkv0->shape.size() != 2 || qkv0->shape[0] % mod0 != 0)
    throw ValidationError("magi2::BackboneConfig::load: invalid layer 0 linear_qkv shape");
  const int qkv_out = static_cast<int>(qkv0->shape[0]) / mod0;
  if (qkv_out <= q_size || ((qkv_out - q_size) % (2 * cfg.head_dim)) != 0)
    throw ValidationError("magi2::BackboneConfig::load: invalid kv projection dimension");
  cfg.kv_heads = (qkv_out - q_size) / (2 * cfg.head_dim);
  if (cfg.kv_heads <= 0 || (cfg.q_heads % cfg.kv_heads) != 0)
    throw ValidationError("magi2::BackboneConfig::load: q_heads must be a positive multiple of kv_heads");

  cfg.has_sinks = st.has("block.layers.0.attention.sinks");
  cfg.has_attn_gate = find_linear_weight(st, "block.layers.0.attention.linear_g") != nullptr;

  cfg.block_kinds.resize(static_cast<std::size_t>(cfg.layers));
  for (int i = 0; i < cfg.layers; ++i) {
    const TensorView& pre_i = st.at(layer_key(i, "attention.pre_norm.weight"));
    if (pre_i.shape.size() != 1 || pre_i.shape[0] % cfg.hidden != 0)
      throw ValidationError("magi2::BackboneConfig::load: invalid attention.pre_norm.weight on layer " +
                            std::to_string(i));
    const int mod_i = static_cast<int>(pre_i.shape[0]) / cfg.hidden;
    if (has_moe_at(st, i)) {
      cfg.block_kinds[static_cast<std::size_t>(i)] = BlockKind::mh_moe;
      if (cfg.moe_experts == 0) {
        const TensorView* wg = find_moe_wgate(st, i);
        const TensorView* split_w = find_linear_weight(st, layer_key(i, "mlp.split_linear"));
        if (!wg || wg->shape.size() != 3 || !split_w || split_w->shape.size() != 2)
          throw ValidationError("magi2::BackboneConfig::load: invalid MoE tensor shapes on layer " + std::to_string(i));
        const int flat_experts = static_cast<int>(wg->shape[0]);
        cfg.moe_split_dim = static_cast<int>(split_w->shape[0]);
        const int dim1 = static_cast<int>(wg->shape[1]);
        const int dim2 = (cfg.weight_kind == WeightKind::w4a8_signmag && wg->dtype == Dtype::u8)
                             ? static_cast<int>(wg->shape[2]) * 2
                             : static_cast<int>(wg->shape[2]);
        int gate_d_head = 0;
        const std::string gate_k = layer_key(i, "mlp.moe_mlp.gate");
        if (st.has(gate_k) && !st.at(gate_k).shape.empty()) {
          gate_d_head = static_cast<int>(st.at(gate_k).shape.back());
        }
        if (gate_d_head > 0 && dim2 == gate_d_head) {
          cfg.moe_d_expert = dim1;
          cfg.moe_d_head = dim2;
        } else {
          cfg.moe_d_head = dim1;
          cfg.moe_d_expert = dim2;
        }
        if (cfg.moe_d_head <= 0 || cfg.moe_split_dim % cfg.moe_d_head != 0)
          throw ValidationError("magi2::BackboneConfig::load: moe_split_dim not divisible by moe_d_head");
        cfg.moe_heads = cfg.moe_split_dim / cfg.moe_d_head;
        if (cfg.moe_heads <= 0 || flat_experts % cfg.moe_heads != 0)
          throw ValidationError("magi2::BackboneConfig::load: flat_experts not divisible by moe_heads");
        cfg.moe_experts = flat_experts / cfg.moe_heads;
        cfg.moe_top_k = std::min(6, cfg.moe_experts);
        if (const TensorView* sh_fc2 = find_linear_weight(st, layer_key(i, "mlp.shared_expert_fc2")))
          cfg.moe_shared_inter = unpacked_in_dim(*sh_fc2, cfg.weight_kind);
        if (const TensorView* mm_fc2 = find_linear_weight(st, layer_key(i, "mlp.modality_specific_shared_expert_fc2")))
          cfg.moe_mm_shared_inter = unpacked_in_dim(*mm_fc2, cfg.weight_kind);
      }
    } else {
      cfg.block_kinds[static_cast<std::size_t>(i)] = (mod_i > 1) ? BlockKind::mm_dense : BlockKind::shared_dense;
      if (cfg.dense_inter == 0) {
        if (const TensorView* dp = find_linear_weight(st, layer_key(i, "mlp.down_proj")))
          cfg.dense_inter = unpacked_in_dim(*dp, cfg.weight_kind);
      }
    }
  }

  if (cfg.is_preview()) {
    cfg.time_channel_dim = 64;
    cfg.shift = 7.0f;
    cfg.local_attn_layers.assign(static_cast<std::size_t>(cfg.layers), 0);
  } else {
    cfg.time_channel_dim = 0;
    cfg.shift = 5.0f;
    cfg.local_attn_layers.assign(static_cast<std::size_t>(cfg.layers), 1);
  }

  const std::filesystem::path sidecar = find_sidecar_json(st, ckpt_path, cfg.is_preview());
  if (!sidecar.empty()) apply_sidecar_json(sidecar, cfg);

  return cfg;
}

}  // namespace h3::magi2
