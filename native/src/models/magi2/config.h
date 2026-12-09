#pragma once

#include "core/parse.h"
#include "core/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3::magi2 {

enum class BlockKind : std::uint8_t { mm_dense, shared_dense, mh_moe };

enum class WeightKind : std::uint8_t { bf16, int8_per_row, int8_groupwise, w4a8_signmag };

struct BackboneConfig {
  int layers = 0;
  int hidden = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 128;
  int mhc_streams = 1;
  int time_channel_dim = 0;
  int video_ch = 48;
  int audio_ch = 64;
  int text_ch = 5120;
  int dense_inter = 0;
  int moe_heads = 0;
  int moe_experts = 0;
  int moe_d_head = 0;
  int moe_d_expert = 0;
  int moe_top_k = 0;
  int moe_split_dim = 0;
  int moe_shared_inter = 0;
  int moe_mm_shared_inter = 0;
  float moe_route_scale = 4.9f;
  float shift = 7.0f;
  float fps = 25.0f;
  int window_radius = 2;
  int block_t_size = 8;
  int block_spatial_size = 4;
  int patch_t = 1;
  int patch_h = 1;
  int patch_w = 1;
  bool has_sinks = false;
  bool has_attn_gate = true;
  WeightKind weight_kind = WeightKind::bf16;
  std::vector<BlockKind> block_kinds;
  std::vector<std::uint8_t> local_attn_layers;

  bool is_preview() const noexcept { return mhc_streams > 1 || has_sinks || moe_experts > 0; }
  bool is_refiner() const noexcept { return !is_preview(); }

  static BackboneConfig load(const Safetensors& st, const std::filesystem::path& ckpt_path = {});
};

bool is_magi2_checkpoint(const Safetensors& st) noexcept;
bool is_preview_checkpoint(const Safetensors& st) noexcept;
bool is_refiner_checkpoint(const Safetensors& st) noexcept;
void validate_preview_checkpoint(const Safetensors& st);
void validate_refiner_checkpoint(const Safetensors& st);

}  // namespace h3::magi2
