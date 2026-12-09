#include "check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "models/common/vram.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/kernels/patch.h"
#include "models/magi2/pipeline.h"
#include "models/magi2/preview.h"
#include "models/magi2/prompt_format.h"
#include "models/magi2/refiner.h"
#include "models/magi2/schedule.h"
#include "models/qwen35/qwen35.h"
#include "synth_safetensors.h"
#include "test_gpu_utils.h"
#include "wan_vae_fixtures.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace m2 = h3::magi2;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;

constexpr int k_hidden = 256;
constexpr int k_head_dim = 128;
constexpr int k_video_ch = 48;
constexpr int k_audio_ch = 64;
constexpr int k_text_ch = 256;
constexpr int k_dense_inter = 256;

std::vector<__nv_bfloat16> rand_bf16(Rng& rng, std::size_t n, double scale = 0.04) {
  return test_gpu::rand_bf16(rng, n, scale);
}

std::vector<float> rand_f32_vec(Rng& rng, std::size_t n, double scale = 0.04, double bias = 0.0) {
  return test_gpu::rand_f32(rng, n, scale, bias);
}

void add_adapters(test_synth::StBuilder& st, Rng& rng, int flat_dim) {
  st.add_f32("pre_adapter.video_embedder.weight", {flat_dim, k_video_ch}, rand_f32_vec(rng, std::size_t(flat_dim) * k_video_ch));
  st.add_f32("pre_adapter.video_embedder.bias", {flat_dim}, rand_f32_vec(rng, std::size_t(flat_dim), 0.01));
  st.add_f32("pre_adapter.audio_embedder.weight", {flat_dim, k_audio_ch}, rand_f32_vec(rng, std::size_t(flat_dim) * k_audio_ch));
  st.add_f32("pre_adapter.audio_embedder.bias", {flat_dim}, rand_f32_vec(rng, std::size_t(flat_dim), 0.01));
  st.add_f32("pre_adapter.text_embedder.weight", {flat_dim, k_text_ch}, rand_f32_vec(rng, std::size_t(flat_dim) * k_text_ch));
  st.add_f32("pre_adapter.text_embedder.bias", {flat_dim}, rand_f32_vec(rng, std::size_t(flat_dim), 0.01));
  st.add_f32("post_adapter.final_norm_video.weight", {flat_dim}, rand_f32_vec(rng, std::size_t(flat_dim), 0.01));
  st.add_f32("post_adapter.final_linear_video.weight", {k_video_ch, flat_dim}, rand_f32_vec(rng, std::size_t(k_video_ch) * flat_dim));
  st.add_f32("post_adapter.final_norm_audio.weight", {flat_dim}, rand_f32_vec(rng, std::size_t(flat_dim), 0.01));
  st.add_f32("post_adapter.final_linear_audio.weight", {k_audio_ch, flat_dim}, rand_f32_vec(rng, std::size_t(k_audio_ch) * flat_dim));
}

void write_tiny_preview(const fs::path& dir, Rng& rng) {
  constexpr int k_layers = 4;
  constexpr int k_q = 2;
  constexpr int k_kv = 2;
  constexpr int k_mhc = 4;
  constexpr int k_flat = k_mhc * k_hidden;
  constexpr int k_mhc_out = 2 * k_mhc + k_mhc * k_mhc;
  constexpr int k_moe_h = 2;
  constexpr int k_moe_e = 4;
  constexpr int k_d_head = 128;
  constexpr int k_d_exp = 128;
  constexpr int k_split = k_moe_h * k_d_head;
  constexpr int k_sh_inter = 128;

  test_synth::StBuilder st;
  add_adapters(st, rng, k_flat);
  for (int i = 0; i < k_layers; ++i) {
    const std::string p = "block.layers." + std::to_string(i) + ".";
    const bool is_moe = (i == 1 || i == 2);
    const int attn_mod = is_moe ? 1 : 3;
    const int mlp_mod = 3;
    st.add_f32(p + "attention.pre_norm.weight", {attn_mod * k_hidden}, rand_f32_vec(rng, std::size_t(attn_mod) * k_hidden, 0.01));
    st.add_f32(p + "attention.q_norm.weight", {attn_mod * k_head_dim}, rand_f32_vec(rng, std::size_t(attn_mod) * k_head_dim, 0.01));
    st.add_f32(p + "attention.k_norm.weight", {attn_mod * k_head_dim}, rand_f32_vec(rng, std::size_t(attn_mod) * k_head_dim, 0.01));
    st.add_f32(p + "attention.sinks", {k_q}, rand_f32_vec(rng, k_q, 0.02));
    const int qkv_rows = attn_mod * (k_q + 2 * k_kv) * k_head_dim;
    st.add_bf16(p + "attention.linear_qkv.weight", {qkv_rows, k_hidden}, rand_bf16(rng, std::size_t(qkv_rows) * k_hidden));
    st.add_bf16(p + "attention.linear_g.weight", {attn_mod * k_q, k_hidden}, rand_bf16(rng, std::size_t(attn_mod) * k_q * k_hidden));
    st.add_bf16(p + "attention.linear_proj.weight", {attn_mod * k_hidden, k_q * k_head_dim},
                rand_bf16(rng, std::size_t(attn_mod) * k_hidden * k_q * k_head_dim));

    st.add_f32(p + "mhc_norm.weight", {attn_mod * k_flat}, rand_f32_vec(rng, std::size_t(attn_mod) * k_flat, 0.01));
    for (const char* a : {"mhc_alpha_pre_attn", "mhc_alpha_post_attn", "mhc_alpha_res_attn",
                          "mhc_alpha_pre_mlp", "mhc_alpha_post_mlp", "mhc_alpha_res_mlp"}) {
      st.add_f32(p + a, {1}, std::vector<float>{0.01f});
    }
    for (const char* b : {"mhc_bias_pre_attn", "mhc_bias_post_attn", "mhc_bias_pre_mlp", "mhc_bias_post_mlp"}) {
      st.add_f32(p + b, {k_mhc}, rand_f32_vec(rng, k_mhc, 0.01));
    }
    st.add_f32(p + "mhc_bias_res_attn", {k_mhc, k_mhc}, rand_f32_vec(rng, k_mhc * k_mhc, 0.01));
    st.add_f32(p + "mhc_bias_res_mlp", {k_mhc, k_mhc}, rand_f32_vec(rng, k_mhc * k_mhc, 0.01));
    st.add_f32(p + "mhc_phi_fused_attn", {k_flat, k_mhc_out}, rand_f32_vec(rng, std::size_t(k_flat) * k_mhc_out, 0.01));
    st.add_f32(p + "mhc_phi_fused_mlp", {k_flat, k_mhc_out}, rand_f32_vec(rng, std::size_t(k_flat) * k_mhc_out, 0.01));

    st.add_f32(p + "mlp.pre_norm.weight", {mlp_mod * k_hidden}, rand_f32_vec(rng, std::size_t(mlp_mod) * k_hidden, 0.01));
    if (is_moe) {
      st.add_bf16(p + "mlp.split_linear.weight", {k_split, k_hidden}, rand_bf16(rng, std::size_t(k_split) * k_hidden));
      st.add_bf16(p + "mlp.merge_linear.weight", {k_hidden, k_split}, rand_bf16(rng, std::size_t(k_hidden) * k_split));
      st.add_bf16(p + "mlp.shared_expert_fc1.weight", {2 * k_sh_inter, k_hidden},
                  rand_bf16(rng, std::size_t(2 * k_sh_inter) * k_hidden));
      st.add_bf16(p + "mlp.shared_expert_fc2.weight", {k_hidden, k_sh_inter},
                  rand_bf16(rng, std::size_t(k_hidden) * k_sh_inter));
      st.add_bf16(p + "mlp.modality_specific_shared_expert_fc1.weight", {3 * 2 * k_sh_inter, k_hidden},
                  rand_bf16(rng, std::size_t(3 * 2 * k_sh_inter) * k_hidden));
      st.add_bf16(p + "mlp.modality_specific_shared_expert_fc2.weight", {3 * k_hidden, k_sh_inter},
                  rand_bf16(rng, std::size_t(3 * k_hidden) * k_sh_inter));
      st.add_f32(p + "mlp.moe_mlp.gate", {k_moe_h, k_moe_e, k_d_head},
                 rand_f32_vec(rng, std::size_t(k_moe_h) * k_moe_e * k_d_head, 0.02));
      st.add_f32(p + "mlp.moe_mlp.router.expert_bias", {k_moe_h, k_moe_e},
                 rand_f32_vec(rng, std::size_t(k_moe_h) * k_moe_e, 0.01));
      const int flat_e = k_moe_h * k_moe_e;
      st.add_bf16(p + "mlp.moe_mlp.W_gate", {flat_e, k_d_exp, k_d_head},
                  rand_bf16(rng, std::size_t(flat_e) * k_d_exp * k_d_head));
      st.add_bf16(p + "mlp.moe_mlp.W_up", {flat_e, k_d_exp, k_d_head},
                  rand_bf16(rng, std::size_t(flat_e) * k_d_exp * k_d_head));
      st.add_bf16(p + "mlp.moe_mlp.W_down", {flat_e, k_d_head, k_d_exp},
                  rand_bf16(rng, std::size_t(flat_e) * k_d_head * k_d_exp));
    } else {
      st.add_bf16(p + "mlp.up_gate_proj.weight", {mlp_mod * 2 * k_dense_inter, k_hidden},
                  rand_bf16(rng, std::size_t(mlp_mod * 2 * k_dense_inter) * k_hidden));
      st.add_bf16(p + "mlp.down_proj.weight", {mlp_mod * k_hidden, k_dense_inter},
                  rand_bf16(rng, std::size_t(mlp_mod * k_hidden) * k_dense_inter));
    }
  }
  fs::create_directories(dir);
  st.write(dir / "model.safetensors");
  const nlohmann::json cfg = {
      {"arch_config",
       {{"num_layers", k_layers},
        {"hidden_size", k_hidden},
        {"head_dim", k_head_dim},
        {"num_query_groups", k_kv},
        {"video_in_channels", k_video_ch},
        {"audio_in_channels", k_audio_ch},
        {"text_in_channels", k_text_ch},
        {"mhc_config", {{"enable", true}, {"num_stream", k_mhc}}},
        {"moe_config",
         {{"num_experts", k_moe_e},
          {"num_heads", k_moe_h},
          {"expert_intermediate_size", k_d_exp},
          {"top_k", 2},
          {"route_scale", 2.0f}}}}},
      {"time_channel_dim", 64},
  };
  check::write_text(dir / "config.json", cfg.dump(2));
}

void write_tiny_refiner(const fs::path& dir, Rng& rng) {
  constexpr int k_layers = 4;
  constexpr int k_q = 2;
  constexpr int k_kv = 1;
  test_synth::StBuilder st;
  add_adapters(st, rng, k_hidden);
  for (int i = 0; i < k_layers; ++i) {
    const std::string p = "block.layers." + std::to_string(i) + ".";
    const int mod = (i == 0 || i == k_layers - 1) ? 3 : 1;
    st.add_f32(p + "attention.pre_norm.weight", {mod * k_hidden}, rand_f32_vec(rng, std::size_t(mod) * k_hidden, 0.01));
    st.add_f32(p + "attention.q_norm.weight", {mod * k_head_dim}, rand_f32_vec(rng, std::size_t(mod) * k_head_dim, 0.01));
    st.add_f32(p + "attention.k_norm.weight", {mod * k_head_dim}, rand_f32_vec(rng, std::size_t(mod) * k_head_dim, 0.01));
    const int qkv_rows = mod * (k_q + 2 * k_kv) * k_head_dim;
    st.add_bf16(p + "attention.linear_qkv.weight", {qkv_rows, k_hidden}, rand_bf16(rng, std::size_t(qkv_rows) * k_hidden));
    st.add_bf16(p + "attention.linear_g.weight", {mod * k_q, k_hidden}, rand_bf16(rng, std::size_t(mod) * k_q * k_hidden));
    st.add_bf16(p + "attention.linear_proj.weight", {mod * k_hidden, k_q * k_head_dim},
                rand_bf16(rng, std::size_t(mod) * k_hidden * k_q * k_head_dim));
    st.add_f32(p + "mlp.pre_norm.weight", {mod * k_hidden}, rand_f32_vec(rng, std::size_t(mod) * k_hidden, 0.01));
    st.add_bf16(p + "mlp.up_gate_proj.weight", {mod * 2 * k_dense_inter, k_hidden},
                rand_bf16(rng, std::size_t(mod * 2 * k_dense_inter) * k_hidden));
    st.add_bf16(p + "mlp.down_proj.weight", {mod * k_hidden, k_dense_inter},
                rand_bf16(rng, std::size_t(mod * k_hidden) * k_dense_inter));
  }
  fs::create_directories(dir);
  st.write(dir / "model.safetensors");
  const nlohmann::json cfg = {
      {"magi2_refiner_arch_config",
       {{"num_layers", k_layers},
        {"hidden_size", k_hidden},
        {"head_dim", k_head_dim},
        {"num_query_groups", k_kv},
        {"video_in_channels", k_video_ch},
        {"audio_in_channels", k_audio_ch},
        {"text_in_channels", k_text_ch},
        {"local_attn_layers", {0, 1, 2, 3}}}},
  };
  check::write_text(dir / "config.json", cfg.dump(2));
}

void write_tiny_qwen35(const fs::path& dir, Rng& rng) {
  constexpr int k_layers = 4;
  constexpr int k_vocab = 64;
  constexpr int k_ffn = 256;
  constexpr int k_q = 2;
  constexpr int k_kv = 1;
  constexpr int k_hd = 128;
  constexpr int k_lk = 2;
  constexpr int k_lv = 2;
  constexpr int k_lkd = 128;
  constexpr int k_lvd = 128;
  constexpr int k_conv = 4;
  constexpr int k_lqkv = 2 * k_lk * k_lkd + k_lv * k_lvd;

  test_synth::StBuilder st;
  const std::string lm = "model.language_model.";
  st.add_bf16(lm + "embed_tokens.weight", {k_vocab, k_text_ch}, rand_bf16(rng, std::size_t(k_vocab) * k_text_ch));
  for (int i = 0; i < k_layers; ++i) {
    const std::string p = lm + "layers." + std::to_string(i) + ".";
    st.add_f32(p + "input_layernorm.weight", {k_text_ch}, rand_f32_vec(rng, k_text_ch, 0.01));
    st.add_f32(p + "post_attention_layernorm.weight", {k_text_ch}, rand_f32_vec(rng, k_text_ch, 0.01));
    if (i < 3) {
      st.add_bf16(p + "linear_attn.in_proj_qkv.weight", {k_lqkv, k_text_ch}, rand_bf16(rng, std::size_t(k_lqkv) * k_text_ch));
      st.add_bf16(p + "linear_attn.in_proj_z.weight", {k_lv * k_lvd, k_text_ch},
                  rand_bf16(rng, std::size_t(k_lv * k_lvd) * k_text_ch));
      st.add_bf16(p + "linear_attn.in_proj_a.weight", {k_lv, k_text_ch}, rand_bf16(rng, std::size_t(k_lv) * k_text_ch));
      st.add_bf16(p + "linear_attn.in_proj_b.weight", {k_lv, k_text_ch}, rand_bf16(rng, std::size_t(k_lv) * k_text_ch));
      st.add_bf16(p + "linear_attn.out_proj.weight", {k_text_ch, k_lv * k_lvd},
                  rand_bf16(rng, std::size_t(k_text_ch) * k_lv * k_lvd));
      st.add_f32(p + "linear_attn.conv1d.weight", {k_lqkv, 1, k_conv}, rand_f32_vec(rng, std::size_t(k_lqkv) * k_conv, 0.02));
      st.add_f32(p + "linear_attn.A_log", {k_lv}, rand_f32_vec(rng, k_lv, 0.05, -1.0));
      st.add_f32(p + "linear_attn.dt_bias", {k_lv}, rand_f32_vec(rng, k_lv, 0.05));
      st.add_f32(p + "linear_attn.norm.weight", {k_lvd}, rand_f32_vec(rng, k_lvd, 0.02, 1.0));
    } else {
      st.add_bf16(p + "self_attn.q_proj.weight", {2 * k_q * k_hd, k_text_ch},
                  rand_bf16(rng, std::size_t(2 * k_q * k_hd) * k_text_ch));
      st.add_bf16(p + "self_attn.k_proj.weight", {k_kv * k_hd, k_text_ch},
                  rand_bf16(rng, std::size_t(k_kv * k_hd) * k_text_ch));
      st.add_bf16(p + "self_attn.v_proj.weight", {k_kv * k_hd, k_text_ch},
                  rand_bf16(rng, std::size_t(k_kv * k_hd) * k_text_ch));
      st.add_bf16(p + "self_attn.o_proj.weight", {k_text_ch, k_q * k_hd},
                  rand_bf16(rng, std::size_t(k_text_ch) * k_q * k_hd));
      st.add_f32(p + "self_attn.q_norm.weight", {k_hd}, rand_f32_vec(rng, k_hd, 0.01));
      st.add_f32(p + "self_attn.k_norm.weight", {k_hd}, rand_f32_vec(rng, k_hd, 0.01));
    }
    st.add_bf16(p + "mlp.gate_proj.weight", {k_ffn, k_text_ch}, rand_bf16(rng, std::size_t(k_ffn) * k_text_ch));
    st.add_bf16(p + "mlp.up_proj.weight", {k_ffn, k_text_ch}, rand_bf16(rng, std::size_t(k_ffn) * k_text_ch));
    st.add_bf16(p + "mlp.down_proj.weight", {k_text_ch, k_ffn}, rand_bf16(rng, std::size_t(k_text_ch) * k_ffn));
  }
  fs::create_directories(dir);
  st.write(dir / "model.safetensors");
  const nlohmann::json cfg = {
      {"text_config",
       {{"num_hidden_layers", k_layers},
        {"hidden_size", k_text_ch},
        {"intermediate_size", k_ffn},
        {"num_attention_heads", k_q},
        {"num_key_value_heads", k_kv},
        {"head_dim", k_hd},
        {"linear_num_key_heads", k_lk},
        {"linear_num_value_heads", k_lv},
        {"linear_key_head_dim", k_lkd},
        {"linear_value_head_dim", k_lvd},
        {"linear_conv_kernel_dim", k_conv},
        {"rope_theta", 10000000.0f},
        {"partial_rotary_factor", 0.5f},
        {"rms_norm_eps", 1e-6f}}},
  };
  check::write_text(dir / "config.json", cfg.dump(2));
  check::write_text(dir / "tokenizer.json", test_synth::make_gemma_tokenizer_json(false, false).dump(2));
}

void write_tiny_oobleck(const fs::path& path, Rng& rng) {
  test_synth::StBuilder st;
  auto add_wn_conv = [&](const std::string& p, int d0, int d1, int k) {
    st.add_f32(p + ".weight_g", {d0, 1, 1}, rand_f32_vec(rng, static_cast<std::size_t>(d0), 0.05, 0.5));
    st.add_f32(p + ".weight_v", {d0, d1, k}, rand_f32_vec(rng, std::size_t(d0) * d1 * k, 0.05));
    st.add_f32(p + ".bias", {d0 == 8 ? d0 : d1}, rand_f32_vec(rng, static_cast<std::size_t>(d0 == 8 ? d0 : d1), 0.01));
  };
  auto add_snake = [&](const std::string& p, int c) {
    st.add_f32(p + ".alpha", {c}, rand_f32_vec(rng, static_cast<std::size_t>(c), 0.05));
    st.add_f32(p + ".beta", {c}, rand_f32_vec(rng, static_cast<std::size_t>(c), 0.05));
  };
  st.add_f32("layers.0.weight_g", {8, 1, 1}, rand_f32_vec(rng, 8, 0.05, 0.5));
  st.add_f32("layers.0.weight_v", {8, k_audio_ch, 7}, rand_f32_vec(rng, 8u * k_audio_ch * 7u, 0.05));
  st.add_f32("layers.0.bias", {8}, rand_f32_vec(rng, 8, 0.01));

  add_snake("layers.1.layers.0", 8);
  st.add_f32("layers.1.layers.1.weight_g", {8, 1, 1}, rand_f32_vec(rng, 8, 0.05, 0.5));
  st.add_f32("layers.1.layers.1.weight_v", {8, 4, 4}, rand_f32_vec(rng, 8u * 4u * 4u, 0.05));
  st.add_f32("layers.1.layers.1.bias", {4}, rand_f32_vec(rng, 4, 0.01));
  for (int u = 0; u < 3; ++u) {
    const std::string up = "layers.1.layers." + std::to_string(2 + u) + ".";
    add_snake(up + "layers.0", 4);
    st.add_f32(up + "layers.1.weight_g", {4, 1, 1}, rand_f32_vec(rng, 4, 0.05, 0.5));
    st.add_f32(up + "layers.1.weight_v", {4, 4, 7}, rand_f32_vec(rng, 4u * 4u * 7u, 0.05));
    st.add_f32(up + "layers.1.bias", {4}, rand_f32_vec(rng, 4, 0.01));
    add_snake(up + "layers.2", 4);
    st.add_f32(up + "layers.3.weight_g", {4, 1, 1}, rand_f32_vec(rng, 4, 0.05, 0.5));
    st.add_f32(up + "layers.3.weight_v", {4, 4, 1}, rand_f32_vec(rng, 4u * 4u, 0.05));
    st.add_f32(up + "layers.3.bias", {4}, rand_f32_vec(rng, 4, 0.01));
  }
  add_snake("layers.2", 4);
  st.add_f32("layers.3.weight_g", {2, 1, 1}, rand_f32_vec(rng, 2, 0.05, 0.5));
  st.add_f32("layers.3.weight_v", {2, 4, 7}, rand_f32_vec(rng, 2u * 4u * 7u, 0.05));
  st.add_f32("layers.3.bias", {2}, rand_f32_vec(rng, 2, 0.01));
  (void)add_wn_conv;
  st.write(path);
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

void test_preview_ring_and_unwind(const fs::path& preview_dir, cudaStream_t stream) {
  m2::PreviewOpenOptions opts{};
  auto dit = m2::PreviewDit::open(preview_dir, opts);
  require(dit->config().layers == 4 && dit->config().is_preview(), "PreviewDit: expected 4L preview config");

  const int vt = 1, vh = 2, vw = 2, aud = 4, txt = 4;
  m2::Conditioning cond{};
  cond.text_len = txt;
  cond.text_ch = k_text_ch;
  cond.text_embeds.assign(std::size_t(txt) * k_text_ch, 0.05f);
  cond.neg_text_len = 2;
  cond.neg_text_embeds.assign(std::size_t(2) * k_text_ch, 0.01f);

  const std::vector<float> h_vid(std::size_t(k_video_ch) * vt * vh * vw, 0.1f);
  const std::vector<float> h_aud(std::size_t(aud) * k_audio_ch, 0.05f);
  DeviceBuf<float> d_vid(h_vid), d_aud(h_aud), d_vout(h_vid.size()), d_aout(h_aud.size());

  const std::size_t scratch_b = dit->scratch_bytes(vt * vh * vw, 0, aud, txt, true);
  dit->set_vram_budget(h3::vram::k_ctx_overhead_bytes + h3::vram::k_min_safety_bytes + scratch_b +
                       (std::size_t(16) << 20));

  m2::PreviewStepInput in{};
  in.video_latent = d_vid.ptr;
  in.audio_latent = d_aud.ptr;
  in.video_t = vt;
  in.video_h = vh;
  in.video_w = vw;
  in.audio_len = aud;
  in.timestep = 0.5f;
  in.cond = &cond;
  in.video_cfg = 3.0f;
  in.audio_cfg = 4.0f;
  m2::PreviewStepOutput out{d_vout.ptr, d_aout.ptr};

  dit->step_cfg(in, out, stream);
  h3::gpu::sync_download(stream);
  std::vector<float> v1(h_vid.size()), a1(h_aud.size());
  CUDA_CHECK(cudaMemcpy(v1.data(), d_vout.ptr, v1.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(a1.data(), d_aout.ptr, a1.size() * sizeof(float), cudaMemcpyDeviceToHost));
  require(all_finite(v1) && all_finite(a1), "PreviewDit: CFG step produced non-finite output");

  std::atomic<bool> cancel{false};
  const std::string err = error_of([&] {
    dit->step_cfg(in, out, stream, &cancel, [&](int done_l, int) {
      if (done_l == 2) cancel.store(true, std::memory_order_release);
    });
  });
  require(!err.empty(), "PreviewDit: mid-layer cancel must throw");

  cancel.store(false, std::memory_order_release);
  dit->step_cfg(in, out, stream, &cancel);
  h3::gpu::sync_download(stream);
  std::vector<float> v2(h_vid.size());
  CUDA_CHECK(cudaMemcpy(v2.data(), d_vout.ptr, v2.size() * sizeof(float), cudaMemcpyDeviceToHost));
  require(all_finite(v2), "PreviewDit: post-unwind step must remain valid");
  dit->release_vram();
  require(dit->resident_layers() == 0 && dit->ring_slots() == 0, "PreviewDit: release_vram must clear residency");
}

void test_refiner_budget_and_graph(const fs::path& refiner_dir, cudaStream_t stream) {
  m2::RefinerOpenOptions opts{};
  opts.allow_cuda_graph = true;
  auto ref = m2::RefinerDit::open(refiner_dir, opts);
  require(ref->config().layers == 4 && ref->config().is_refiner(), "RefinerDit: expected 4L refiner config");

  const int vt = 2, vh = 4, vw = 4;
  m2::Conditioning cond{};
  cond.text_len = 4;
  cond.text_ch = k_text_ch;
  cond.text_embeds.assign(std::size_t(4) * k_text_ch, 0.05f);
  cond.neg_text_len = 2;
  cond.neg_text_embeds.assign(std::size_t(2) * k_text_ch, 0.01f);

  const std::vector<float> h_vid(std::size_t(k_video_ch) * vt * vh * vw, 0.1f);
  DeviceBuf<float> d_vid(h_vid), d_vout(h_vid.size());
  m2::RefinerStepInput in{};
  in.video_latent = d_vid.ptr;
  in.video_t = vt;
  in.video_h = vh;
  in.video_w = vw;
  in.audio_len = 0;
  in.cond = &cond;
  in.video_cfg = 1.0f;
  m2::RefinerStepOutput out{d_vout.ptr, nullptr};

  ref->step_cfg(in, out, stream);
  ref->step_cfg(in, out, stream);
  h3::gpu::sync_download(stream);
  require(ref->resident_layers() == 4, "RefinerDit: full budget should keep all 4 layers resident");
  require(ref->graph_cache_size() >= 1, "RefinerDit: second step should capture CUDA graph");

  const std::size_t tight = h3::vram::k_ctx_overhead_bytes + h3::vram::k_min_safety_bytes +
                            ref->scratch_bytes(vt, vh, vw, 0, 4, false) + (std::size_t(12) << 20);
  ref->set_vram_budget(tight);
  require(ref->graph_cache_size() == 0, "RefinerDit: set_vram_budget must evict CUDA graph cache");
  ref->step_cfg(in, out, stream);
  h3::gpu::sync_download(stream);

  ref->set_vram_budget(0);
  ref->step_cfg(in, out, stream);
  h3::gpu::sync_download(stream);
  require(ref->resident_layers() == 4, "RefinerDit: reset budget must converge back to full residency");

  std::vector<float> h_out(h_vid.size());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_vout.ptr, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  require(all_finite(h_out), "RefinerDit: output must be finite");
  ref->release_vram();
  require(ref->resident_layers() == 0 && ref->graph_cache_size() == 0, "RefinerDit: release_vram must clear state");
}

void test_pipeline_e2e_lifecycle(const fs::path& root, cudaStream_t stream) {
  const fs::path prev_dir = root / "preview";
  const fs::path ref_dir = root / "refiner";
  const fs::path qwen_dir = root / "qwen35";
  const fs::path vae_path = root / "wan_vae.safetensors";
  const fs::path oobleck_path = root / "oobleck.safetensors";

  const auto& fam = h3::models::magi2::family();
  {
    h3::Safetensors st_ref(ref_dir / "model.safetensors");
    require(!error_of([&] { (void)fam.probe(st_ref); }).empty(),
            "magi2::family().probe must reject Refiner passed as Preview checkpoint");
    h3::Safetensors st_prev(prev_dir / "model.safetensors");
    const auto spec = fam.probe(st_prev);
    require(spec.has_value() && std::string(spec->family) == "magi2" && spec->supports_video && spec->supports_audio,
            "magi2::family().probe must recognize Preview checkpoint");
  }

  auto pipe = fam.create();
  h3::engine::Options opts{};
  opts.checkpoint = prev_dir;
  opts.text_encoder = qwen_dir;
  opts.tokenizer = qwen_dir / "tokenizer.json";
  opts.steps = 2;
  opts.cfg_scale = 2.0f;
  opts.extra = {"refiner=" + ref_dir.string(), "refiner_steps=2", "refiner_cfg=1.0",
                "video_vae=" + vae_path.string(), "audio_vae=" + oobleck_path.string()};

  const h3::gpu::Facts facts = h3::gpu::read(0);
  const h3::gpu::Profile prof = h3::engine::pick_profile(facts, opts);
  pipe->configure(opts, prof, stream, nullptr, nullptr);

  h3::engine::Options bad_opts = opts;
  bad_opts.checkpoint = ref_dir;
  require(!error_of([&] { pipe->configure(bad_opts, prof, stream, nullptr, nullptr); }).empty(),
          "Magi2Pipeline::configure must fail atomically on Refiner-as-Preview");
  require(pipe->spec().total_blocks == 4, "Magi2Pipeline::configure failure must preserve previous state");

  h3_inputs in{};
  in.prompt = "a calm ocean wave";
  in.width = 16;
  in.height = 16;
  in.frames = 5;
  in.seed = 42;
  const h3::engine::RenderResult res = pipe->render(in, stream, nullptr, nullptr);
  require(res.width == 16 && res.height == 16 && res.frame_count == 1, "Magi2Pipeline: unexpected output dimensions");
  require(res.frames.size() == std::size_t(res.frame_count) * res.width * res.height * 3u,
          "Magi2Pipeline: RGB24 frame buffer size mismatch");
  require(res.audio_rate == m2::k_audio_sample_rate && !res.audio.empty(), "Magi2Pipeline: missing 44.1kHz audio");
  require(all_finite(res.audio) && all_finite(res.latent), "Magi2Pipeline: non-finite render outputs");
  require(res.encode_ms >= 0.0 && res.sample_ms >= 0.0 && res.decode_ms >= 0.0, "Magi2Pipeline: missing stage timings");

  pipe->free_vram(stream);
  pipe.reset();
  require(h3::Pinned::total_pinned_bytes() == 0, "Magi2Pipeline: leaked pinned host bytes after teardown");
}

void test_concurrent_tsan(const fs::path& preview_dir) {
  std::atomic<bool> cancel{false};
  std::atomic<int> completed{0};
  auto worker = [&](int tid) {
    for (int iter = 0; iter < 8; ++iter) {
      h3::Safetensors st(preview_dir / "model.safetensors");
      const m2::BackboneConfig cfg = m2::BackboneConfig::load(st, preview_dir);
      require(cfg.layers == 4 && cfg.is_preview(), "TSan worker: BackboneConfig mismatch");
      const auto sched = m2::FlowUniPcSchedule::make(6, 7.0f);
      require(sched.steps() == 6, "TSan worker: schedule steps mismatch");
      const auto sigs = m2::zero_snr_ddpm_sigmas(1000, false, true);
      require(sigs.size() == 1000, "TSan worker: DDPM sigmas size mismatch");
      const std::string p = m2::format_prompt("test scene", {});
      require(!p.empty(), "TSan worker: formatted prompt empty");
      const auto csr = m2::kernels::build_block_window_csr({.t = 2, .h = 4, .w = 4, .tail_tokens = 4});
      h3::attn::validate_listed_tiles(csr.tile_offsets, csr.tile_keys, csr.q_tiles, csr.kv_tiles);
      h3::perf::state().note("magi2.tsan_probe", "ok");
      cancel.store(((tid + iter) & 1) != 0, std::memory_order_release);
      (void)cancel.load(std::memory_order_acquire);
    }
    completed.fetch_add(1, std::memory_order_acq_rel);
  };
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) threads.emplace_back(worker, t);
  for (auto& th : threads) th.join();
  require(completed.load(std::memory_order_acquire) == 4, "TSan stress: all 4 workers must complete");
}

}  // namespace

int main() {
  try {
    h3::gpu::DeviceGuard dg(0);
    h3::gpu::Stream stream = h3::gpu::Stream::create();
    check::ScratchDir tmp("magi2_l1_lifecycle");
    Rng rng(0x4D41474932ULL);

    write_tiny_preview(tmp.dir / "preview", rng);
    write_tiny_refiner(tmp.dir / "refiner", rng);
    write_tiny_qwen35(tmp.dir / "qwen35", rng);
    write_tiny_oobleck(tmp.dir / "oobleck.safetensors", rng);
    wan_synth::write_wan_decoder(tmp.dir / "wan_vae.safetensors", k_video_ch, 8, false, false, rng);

    test_preview_ring_and_unwind(tmp.dir / "preview", stream);
    test_refiner_budget_and_graph(tmp.dir / "refiner", stream);
    test_pipeline_e2e_lifecycle(tmp.dir, stream);
    test_concurrent_tsan(tmp.dir / "preview");

    std::printf("PASS: magi2_lifecycle_and_ring_tsan\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
