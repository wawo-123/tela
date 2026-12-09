#pragma once

#include "core/safetensors.h"
#include "models/common/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace h3::qwen35 {

enum class LayerKind : std::uint8_t {
  gated_deltanet = 0,
  full_gqa = 1,
};

enum class WeightKind : std::uint8_t {
  bf16 = 0,
  int8_per_row = 1,
  int8_groupwise = 2,
  w4a8_signmag = 3,
};

enum class KeyPrefix : std::uint8_t {
  model_language_model = 0,
  model = 1,
};

struct Config {
  int layers = 0;
  int hidden = 0;
  int ffn = 0;
  int vocab = 0;

  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 256;
  int rotary_dim = 64;
  float rope_theta = 10000000.0f;
  float rms_eps = 1e-6f;
  bool has_attn_gate = true;
  bool has_qk_norm = true;
  bool has_final_norm = false;

  int linear_k_heads = 0;
  int linear_v_heads = 0;
  int linear_k_head_dim = 128;
  int linear_v_head_dim = 128;
  int linear_conv_k = 4;

  KeyPrefix key_prefix = KeyPrefix::model_language_model;
  WeightKind weight_kind = WeightKind::bf16;
  int group_size = 64;
  std::vector<LayerKind> layer_kinds;

  constexpr int q_dim() const noexcept { return q_heads * head_dim; }
  constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
  constexpr int linear_key_dim() const noexcept { return linear_k_heads * linear_k_head_dim; }
  constexpr int linear_value_dim() const noexcept { return linear_v_heads * linear_v_head_dim; }
  constexpr int linear_qkv_dim() const noexcept { return 2 * linear_key_dim() + linear_value_dim(); }
  constexpr std::string_view lm_root() const noexcept {
    return key_prefix == KeyPrefix::model_language_model ? "model.language_model." : "model.";
  }

  static Config load(const Safetensors& st, const std::filesystem::path& config_json = {});
};

bool is_qwen35_checkpoint(const Safetensors& st);

struct OpenOptions {
  std::size_t vram_budget_bytes = 0;
  int max_layers = 0;
  int device = -1;
  std::filesystem::path config_json;
  std::filesystem::path spill_dir;
};

struct EncodeRequest {
  std::span<const std::int32_t> ids;
  std::span<const int> tap_layers;
  bool apply_final_norm = false;
};

struct EncodeResult {
  std::vector<std::vector<__nv_bfloat16>> taps;
  int tokens = 0;
  int hidden = 0;
};

class Encoder {
 public:
  static std::unique_ptr<Encoder> open(const std::filesystem::path& checkpoint,
                                       const std::filesystem::path& tokenizer_path = {},
                                       const OpenOptions& opts = {});

  ~Encoder() noexcept;
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  Encoder(Encoder&& other) noexcept;
  Encoder& operator=(Encoder&& other) noexcept;

  const Config& config() const noexcept;
  int loaded_layers() const noexcept;
  const text_encoder::Tokenizer* tokenizer() const noexcept;

  EncodeResult encode(const EncodeRequest& req, cudaStream_t stream);
  void set_vram_budget(std::size_t bytes);
  void release_vram() noexcept;

 private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::qwen35
